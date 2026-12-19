// SPDX-License-Identifier: MIT
/*
 * Neuron TFLite (.tflite) backend via libtflite_mtk.so (ANeuroPilotTFLite C API).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#include "npud_internal.h"

/*
 * Inside a minimal Debian-hosted bionic namespace there is no Android property
 * service, so __system_property_get("ro.build.version.sdk") returns 0 and
 * libtflite_mtk.so rejects Neuron/NNAPI (requires >= 27). Delegate to libc
 * first and only supply Android 12 (API 31) when the property is missing.
 */
static pthread_once_t property_once = PTHREAD_ONCE_INIT;
static int (*real_property_get)(const char *, char *);

static void resolve_property_get(void)
{
	real_property_get = dlsym(RTLD_NEXT, "__system_property_get");
}

__attribute__((visibility("default")))
int __system_property_get(const char *name, char *value)
{
	pthread_once(&property_once, resolve_property_get);
	if (real_property_get) {
		int rc = real_property_get(name, value);
		if (rc > 0)
			return rc;
	}
	if (name && strcmp(name, "ro.build.version.sdk") == 0 && value) {
		strcpy(value, "31");
		return 2;
	}
	if (value)
		value[0] = '\0';
	return 0;
}

enum {
	TFL_INPUT_TENSOR  = 0,
	TFL_OUTPUT_TENSOR = 1,
	TFL_ACCEL_CPU     = 0,
	TFL_ACCEL_NEURON  = 2,
};

struct tfl_api {
	void *so;
	int  (*options_create)(void **opt);
	int  (*options_set_accel_mode)(void *opt, int mode);
	int  (*options_set_allow_fp16)(void *opt, bool allow);
	int  (*options_set_use_ahwb)(void *opt, bool enable);
	int  (*options_set_use_ion)(void *opt, bool enable);
	int  (*options_set_boost_hint)(void *opt, uint8_t boost);
	int  (*options_set_boost_duration)(void *opt, uint32_t duration_ms);
	int  (*options_set_deep_fusion)(void *opt, bool enable);
	int  (*options_set_low_latency)(void *opt, bool enable);
	int  (*options_set_exec_priority)(void *opt, int priority);
	int  (*options_set_disallow_cpu)(void *opt, bool disallow);
	int  (*options_set_cache_dir)(void *opt, const char *dir);
	int  (*options_set_compile_opts)(void *opt, const char *opts);
	int  (*options_set_warmup_runs)(void *opt, uint32_t runs);
	int  (*options_set_max_exec_timeout)(void *opt, uint64_t timeout);
	int  (*options_set_max_compile_timeout)(void *opt, uint64_t timeout);
	int  (*options_set_max_partitions)(void *opt, int max_p);
	void (*options_free)(void *opt);
	int  (*create_adv)(void **tflite, const char *path, void *opt);
	int  (*get_tensor_count)(void *tflite, int btype, int32_t *count);
	int  (*get_tensor_rank)(void *tflite, int btype, int32_t idx, int32_t *rank);
	int  (*get_tensor_dims)(void *tflite, int btype, int32_t idx, int32_t *dims);
	int  (*get_tensor_type)(void *tflite, int btype, int32_t idx, int32_t *type);
	int  (*get_tensor_bytes)(void *tflite, int btype, int32_t idx, size_t *bytes);
	int  (*set_input_data)(void *tflite, int32_t idx, const void *data, size_t size);
	int  (*get_output_data)(void *tflite, int32_t idx, void *data, size_t size);
	int  (*invoke)(void *tflite);
	void (*free)(void *tflite);
};

static struct tfl_api g_tfl;

bool tflite_has_suffix(const char *path)
{
	size_t len = strlen(path);
	return len >= 7 && strcasecmp(path + len - 7, ".tflite") == 0;
}

static uint32_t map_tfl_dtype(int32_t tfl_type)
{
	/* MediaTek ANeuroPilotTFLite_getTensorType() codes (verified on libtflite_mtk.so). */
	switch (tfl_type) {
	case 1:  return NPU_DTYPE_FP32;
	case 2:  return NPU_DTYPE_UINT8;
	case 3:  return NPU_DTYPE_INT32;
	case 7:  return NPU_DTYPE_INT16;
	case 9:  return NPU_DTYPE_INT8;
	case 10: return NPU_DTYPE_FP16;
	default: return NPU_DTYPE_UNKNOWN;
	}
}

bool tflite_has_adapter(void)
{
	return access("/vendor/lib64/libneuron_adapter_mgvi.so", R_OK) == 0 ||
	       access("/vendor/lib64/libneuron_adapter.so", R_OK) == 0 ||
	       access("/vendor/lib64/libneuronusdk_adapter.mtk.so", R_OK) == 0;
}

static int ensure_tflite_loaded(void)
{
	if (g_tfl.so)
		return 0;
	void *so = dlopen(g_cfg.tflite_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.tflite_lib, dlerror());
		return -1;
	}
	g_tfl.options_create         = must_sym(so, "ANeuroPilotTFLiteOptions_create");
	g_tfl.options_set_accel_mode = must_sym(so, "ANeuroPilotTFLiteOptions_setAccelerationMode");
	g_tfl.options_set_allow_fp16 = must_sym(so, "ANeuroPilotTFLiteOptions_setAllowFp16PrecisionForFp32");
	g_tfl.options_set_use_ahwb   = must_sym(so, "ANeuroPilotTFLiteOptions_setUseAhwb");
	g_tfl.options_set_use_ion    = must_sym(so, "ANeuroPilotTFLiteOptions_setUseIon");
	g_tfl.options_set_boost_hint = must_sym(so, "ANeuroPilotTFLiteOptions_setBoostHint");
	/* Optional advanced ANeuroPilotTFLiteOptions setters (verified on MT6895 libtflite_mtk.so). */
	g_tfl.options_set_boost_duration    = dlsym(so, "ANeuroPilotTFLiteOptions_setBoostDuration");
	g_tfl.options_set_deep_fusion       = dlsym(so, "ANeuroPilotTFLiteOptions_setDeepFusion");
	g_tfl.options_set_low_latency       = dlsym(so, "ANeuroPilotTFLiteOptions_setLowLatency");
	g_tfl.options_set_exec_priority     = dlsym(so, "ANeuroPilotTFLiteOptions_setExecutionPriority");
	g_tfl.options_set_disallow_cpu      = dlsym(so, "ANeuroPilotTFLiteOptions_setDisallowNnApiCpu");
	g_tfl.options_set_cache_dir         = dlsym(so, "ANeuroPilotTFLiteOptions_setCacheDir");
	g_tfl.options_set_compile_opts      = dlsym(so, "ANeuroPilotTFLiteOptions_setCompileOptionByString");
	g_tfl.options_set_warmup_runs       = dlsym(so, "ANeuroPilotTFLiteOptions_setWarmupRuns");
	g_tfl.options_set_max_exec_timeout  = dlsym(so, "ANeuroPilotTFLiteOptions_setMaxExecutionTimeout");
	g_tfl.options_set_max_compile_timeout = dlsym(so, "ANeuroPilotTFLiteOptions_setMaxCompilationTimeout");
	g_tfl.options_set_max_partitions    = dlsym(so, "ANeuroPilotTFLiteOptions_setMaxNumberDelegatedPartitions");
	g_tfl.options_free           = must_sym(so, "ANeuroPilotTFLiteOptions_free");
	g_tfl.create_adv             = must_sym(so, "ANeuroPilotTFLite_createAdv");
	g_tfl.get_tensor_count       = must_sym(so, "ANeuroPilotTFLite_getTensorCount");
	g_tfl.get_tensor_rank        = must_sym(so, "ANeuroPilotTFLite_getTensorRank");
	g_tfl.get_tensor_dims        = must_sym(so, "ANeuroPilotTFLite_getTensorDimensions");
	g_tfl.get_tensor_type        = must_sym(so, "ANeuroPilotTFLite_getTensorType");
	g_tfl.get_tensor_bytes       = must_sym(so, "ANeuroPilotTFLite_getTensorByteSize");
	g_tfl.set_input_data         = must_sym(so, "ANeuroPilotTFLite_setInputTensorData");
	g_tfl.get_output_data        = must_sym(so, "ANeuroPilotTFLite_getOutputTensorData");
	g_tfl.invoke                 = must_sym(so, "ANeuroPilotTFLite_invoke");
	g_tfl.free                   = must_sym(so, "ANeuroPilotTFLite_free");
	if (!g_tfl.options_create || !g_tfl.options_set_accel_mode ||
	    !g_tfl.options_set_allow_fp16 || !g_tfl.options_set_use_ahwb ||
	    !g_tfl.options_set_use_ion || !g_tfl.options_set_boost_hint ||
	    !g_tfl.options_free || !g_tfl.create_adv || !g_tfl.get_tensor_count ||
	    !g_tfl.get_tensor_rank || !g_tfl.get_tensor_dims || !g_tfl.get_tensor_type ||
	    !g_tfl.get_tensor_bytes || !g_tfl.set_input_data || !g_tfl.get_output_data ||
	    !g_tfl.invoke || !g_tfl.free) {
		dlclose(so);
		memset(&g_tfl, 0, sizeof(g_tfl));
		return -1;
	}
	g_tfl.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_cfg.tflite_lib);
	return 0;
}

static int fill_tfl_tensors(void *rt, int btype, uint32_t count,
			    struct npu_tensor_desc *descs, const char *id)
{
	const char *dir = (btype == TFL_INPUT_TENSOR) ? "input" : "output";
	for (uint32_t i = 0; i < count; i++) {
		size_t sz = 0;
		int32_t rank = 0, type = 0;
		int32_t dims[NPU_MAX_DIMS] = {0};
		if (g_tfl.get_tensor_bytes(rt, btype, (int32_t)i, &sz) != 0 ||
		    !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid TFLite %s[%u] size for %s\n", dir, i, id);
			return -1;
		}
		memset(&descs[i], 0, sizeof(descs[i]));
		descs[i].bytes = sz;
		if (g_tfl.get_tensor_type(rt, btype, (int32_t)i, &type) == 0)
			descs[i].dtype = map_tfl_dtype(type);
		if (g_tfl.get_tensor_rank(rt, btype, (int32_t)i, &rank) == 0 &&
		    rank > 0 && rank <= (int32_t)NPU_MAX_DIMS) {
			descs[i].rank = (uint32_t)rank;
			if (g_tfl.get_tensor_dims(rt, btype, (int32_t)i, dims) == 0) {
				for (int32_t d = 0; d < rank; d++)
					descs[i].dims[d] = (dims[d] > 0) ? (uint32_t)dims[d] : 0u;
			}
		}
	}
	return 0;
}

static bool is_safe_abs_path(const char *s, size_t max_len)
{
	if (!s[0] || !memchr(s, '\0', max_len))
		return false;
	return s[0] == '/' && !strstr(s, "..");
}

static void apply_tfl_options(void *opt, const struct npu_open_opts *opts,
			      char cache_buf[128], char comp_buf[128])
{
	int accel = TFL_ACCEL_NEURON;
	bool allow_fp16 = true;
	uint8_t boost = 100;

	if (opts) {
		if (opts->accel_mode == NPU_ACCEL_CPU)
			accel = TFL_ACCEL_CPU;
		if (opts->flags & NPU_OPT_DISABLE_FP16)
			allow_fp16 = false;
		if (opts->boost_hint >= 1 && opts->boost_hint <= 100)
			boost = (uint8_t)opts->boost_hint;
	}

	/* Clear default NNAPI flag (opt+0x2=1) before enabling Neuron mode (opt+0x6c=1). */
	g_tfl.options_set_accel_mode(opt, TFL_ACCEL_CPU);
	if (accel != TFL_ACCEL_CPU)
		g_tfl.options_set_accel_mode(opt, accel);
	g_tfl.options_set_allow_fp16(opt, allow_fp16);
	g_tfl.options_set_use_ahwb(opt, false);
	g_tfl.options_set_use_ion(opt, false);
	g_tfl.options_set_boost_hint(opt, boost);

	if (!opts)
		return;
	if ((opts->flags & NPU_OPT_DEEP_FUSION) && g_tfl.options_set_deep_fusion)
		g_tfl.options_set_deep_fusion(opt, true);
	if ((opts->flags & NPU_OPT_LOW_LATENCY) && g_tfl.options_set_low_latency)
		g_tfl.options_set_low_latency(opt, true);
	if ((opts->flags & NPU_OPT_DISALLOW_CPU) && g_tfl.options_set_disallow_cpu)
		g_tfl.options_set_disallow_cpu(opt, true);
	if (opts->boost_duration_ms && g_tfl.options_set_boost_duration)
		g_tfl.options_set_boost_duration(opt, opts->boost_duration_ms);
	if (opts->priority && g_tfl.options_set_exec_priority) {
		int p = 0;
		switch (opts->priority) {
		case NPU_PRIO_LOW:    p = 90;  break;
		case NPU_PRIO_MEDIUM: p = 100; break;
		case NPU_PRIO_HIGH:   p = 110; break;
		default:              p = 0;   break;
		}
		if (p)
			g_tfl.options_set_exec_priority(opt, p);
	}
	if (opts->warmup_runs && g_tfl.options_set_warmup_runs)
		g_tfl.options_set_warmup_runs(opt, opts->warmup_runs);
	if (opts->exec_timeout_ms && g_tfl.options_set_max_exec_timeout)
		g_tfl.options_set_max_exec_timeout(opt, (uint64_t)opts->exec_timeout_ms * 1000000ULL);
	if (opts->compile_timeout_ms && g_tfl.options_set_max_compile_timeout)
		g_tfl.options_set_max_compile_timeout(opt, (uint64_t)opts->compile_timeout_ms * 1000000ULL);
	if (opts->max_partitions && g_tfl.options_set_max_partitions)
		g_tfl.options_set_max_partitions(opt, (int)opts->max_partitions);
	/* setCacheDir / setCompileOptionByString store raw pointers; keep buffers alive until createAdv returns. */
	if (opts->cache_dir[0] && g_tfl.options_set_cache_dir &&
	    is_safe_abs_path(opts->cache_dir, sizeof(opts->cache_dir))) {
		memcpy(cache_buf, opts->cache_dir, sizeof(opts->cache_dir));
		cache_buf[127] = '\0';
		g_tfl.options_set_cache_dir(opt, cache_buf);
	}
	if (opts->compile_opts[0] && g_tfl.options_set_compile_opts &&
	    memchr(opts->compile_opts, '\0', sizeof(opts->compile_opts))) {
		memcpy(comp_buf, opts->compile_opts, sizeof(opts->compile_opts));
		comp_buf[127] = '\0';
		g_tfl.options_set_compile_opts(opt, comp_buf);
	}
}

int tflite_load_model(struct model_entry *m, const struct npu_open_opts *opts)
{
	/* Without the adapter the stock delegate falls back to Android NNAPI,
	 * which is absent in our chroot and crashes during createAdv. */
	if ((!opts || opts->accel_mode != NPU_ACCEL_CPU) && !tflite_has_adapter()) {
		fprintf(stderr, "npud: missing TFLite Neuron adapter\n");
		return NPU_ERR_BACKEND;
	}
	if (ensure_tflite_loaded() != 0)
		return NPU_ERR_BACKEND;

	void *opt = NULL;
	if (g_tfl.options_create(&opt) != 0 || !opt) {
		fprintf(stderr, "npud: ANeuroPilotTFLiteOptions_create failed\n");
		return NPU_ERR_BACKEND;
	}
	char cache_buf[128] = {0};
	char comp_buf[128] = {0};
	apply_tfl_options(opt, opts, cache_buf, comp_buf);

	void *rt = NULL;
	int rc = g_tfl.create_adv(&rt, m->path, opt);
	g_tfl.options_free(opt);
	if (rc != 0 || !rt) {
		fprintf(stderr, "npud: ANeuroPilotTFLite_createAdv(%s) failed (%d)\n", m->path, rc);
		return NPU_ERR_BACKEND;
	}

	int32_t ni = 0, no = 0;
	if (g_tfl.get_tensor_count(rt, TFL_INPUT_TENSOR, &ni) != 0 ||
	    g_tfl.get_tensor_count(rt, TFL_OUTPUT_TENSOR, &no) != 0 ||
	    ni <= 0 || no <= 0 || (uint32_t)ni > NPU_MAX_IO || (uint32_t)no > NPU_MAX_IO) {
		fprintf(stderr, "npud: invalid TFLite I/O counts for %s (%d/%d)\n", m->id, ni, no);
		g_tfl.free(rt);
		return NPU_ERR_BACKEND;
	}
	if (fill_tfl_tensors(rt, TFL_INPUT_TENSOR, (uint32_t)ni, m->inputs, m->id) != 0 ||
	    fill_tfl_tensors(rt, TFL_OUTPUT_TENSOR, (uint32_t)no, m->outputs, m->id) != 0) {
		g_tfl.free(rt);
		return NPU_ERR_BACKEND;
	}

	m->num_inputs = (uint32_t)ni;
	m->num_outputs = (uint32_t)no;
	m->rt = rt;
	fprintf(stderr, "npud: loaded TFLite model '%s' (%u in, %u out, Neuron/MDLA)\n",
		m->id, m->num_inputs, m->num_outputs);
	return NPU_OK;
}

int tflite_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out)
{
	*status_out = NPU_OK;
	if (map_dmabuf_tensors(m, fds, nfds, mapped, map_len) != 0) {
		*status_out = NPU_ERR_IO;
		return -1;
	}
	for (uint32_t i = 0; i < m->num_inputs; i++) {
		sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		int trc = g_tfl.set_input_data(m->rt, (int32_t)i, mapped[i],
					       (size_t)m->inputs[i].bytes);
		sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
		if (trc != 0) {
			fprintf(stderr, "npud: setInputTensorData('%s', %u) failed (%d)\n",
				m->id, i, trc);
			return trc;
		}
	}
	int rc = g_tfl.invoke(m->rt);
	if (rc != 0) {
		fprintf(stderr, "npud: ANeuroPilotTFLite_invoke('%s') failed (%d)\n", m->id, rc);
		return rc;
	}
	for (uint32_t i = 0; i < m->num_outputs; i++) {
		int fd = fds[m->num_inputs + i];
		sync_buf(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		int trc = g_tfl.get_output_data(m->rt, (int32_t)i, mapped[m->num_inputs + i],
						(size_t)m->outputs[i].bytes);
		sync_buf(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		if (trc != 0) {
			fprintf(stderr, "npud: getOutputTensorData('%s', %u) failed (%d)\n",
				m->id, i, trc);
			return trc;
		}
	}
	return 0;
}

void tflite_release_model(struct model_entry *m)
{
	if (m->rt && g_tfl.free) {
		g_tfl.free(m->rt);
		m->rt = NULL;
		fprintf(stderr, "npud: released TFLite model '%s'\n", m->id);
	}
}
