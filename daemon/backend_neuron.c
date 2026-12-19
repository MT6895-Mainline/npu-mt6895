// SPDX-License-Identifier: MIT
/*
 * Neuron Runtime V2 (.dla) backend via libneuron_runtime.5.so.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <string.h>

#include "npud_internal.h"

struct nr_tensor {
	void  *buffer;
	size_t length;
	int    fd;
};

struct nr_request {
	struct nr_tensor *inputs;
	struct nr_tensor *outputs;
};

typedef int (*nr_size_fn)(void *, uint64_t, size_t *);
typedef int (*nr_rank_fn)(void *, uint64_t, uint32_t *);
typedef int (*nr_dims_fn)(void *, uint64_t, uint32_t *);
_Static_assert(sizeof(struct nr_tensor) == 24 && sizeof(struct nr_request) == 16,
	       "ARM64 Neuron Runtime V2 ABI required");

/* MediaTek Neuron Runtime V2 QoSOptions (32 bytes, verified via ldp q0, q1). */
struct nr_qos_options {
	uint8_t  preference;
	uint8_t  priority;
	uint8_t  boost_value;
	uint8_t  pad[5];
	uint32_t deadline;
	uint32_t abort_time;
	uint32_t max_fps;
	uint32_t min_fps;
	uint8_t  reserved[8];
};
_Static_assert(sizeof(struct nr_qos_options) == 32, "QoSOptions must be 32 bytes");

struct nr_api {
	void *so;
	int  (*create)(const char *, size_t, void **, size_t);
	void (*release)(void *);
	int  (*get_inputs)(void *, size_t *);
	int  (*get_outputs)(void *, size_t *);
	nr_size_fn input_size;
	nr_size_fn output_size;
	nr_size_fn input_padded_size;
	nr_size_fn output_padded_size;
	nr_rank_fn input_rank;
	nr_dims_fn input_padded_dims;
	nr_dims_fn output_padded_dims;
	int  (*set_qos)(void *, const struct nr_qos_options *);
	int  (*run)(void *, struct nr_request);
};

static struct nr_api g_nr;
/*
 * Direct DMA-BUF mode for NeuronRuntimeV2_run():
 *  -1 = untested
 *   2 = fd >= 0 with buffer = NULL (zero mmap, zero CPU sync in npud)
 *   1 = fd >= 0 with mmap buffer (no CPU sync in npud)
 *   0 = fd = -1 with mmap buffer + CPU DMA_BUF_IOCTL_SYNC fallback
 */
_Atomic int g_dmabuf_mode = -1;

static int ensure_neuron_loaded(void)
{
	if (g_nr.so)
		return 0;
	void *so = dlopen(g_cfg.runtime_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.runtime_lib, dlerror());
		return -1;
	}
	g_nr.create      = must_sym(so, "NeuronRuntimeV2_create");
	g_nr.release     = must_sym(so, "NeuronRuntimeV2_release");
	g_nr.get_inputs  = must_sym(so, "NeuronRuntimeV2_getInputNumber");
	g_nr.get_outputs = must_sym(so, "NeuronRuntimeV2_getOutputNumber");
	g_nr.input_size         = must_sym(so, "NeuronRuntimeV2_getInputSize");
	g_nr.output_size        = must_sym(so, "NeuronRuntimeV2_getOutputSize");
	g_nr.input_padded_size  = dlsym(so, "NeuronRuntimeV2_getInputPaddedSize");
	g_nr.output_padded_size = dlsym(so, "NeuronRuntimeV2_getOutputPaddedSize");
	g_nr.input_rank         = dlsym(so, "NeuronRuntimeV2_getInputRank");
	g_nr.input_padded_dims  = dlsym(so, "NeuronRuntimeV2_getInputPaddedDimensions");
	g_nr.output_padded_dims = dlsym(so, "NeuronRuntimeV2_getOutputPaddedDimensions");
	g_nr.set_qos            = dlsym(so, "NeuronRuntimeV2_setQoSOption");
	g_nr.run                = must_sym(so, "NeuronRuntimeV2_run");
	if (!g_nr.create || !g_nr.release || !g_nr.get_inputs ||
	    !g_nr.get_outputs || !g_nr.input_size || !g_nr.output_size || !g_nr.run) {
		dlclose(so);
		memset(&g_nr, 0, sizeof(g_nr));
		return -1;
	}
	g_nr.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_cfg.runtime_lib);
	return 0;
}

static void apply_neuron_qos(void *rt, const struct npu_open_opts *opts)
{
	if (!opts || !g_nr.set_qos)
		return;
	struct nr_qos_options qos = {0};
	qos.preference = (opts->flags & NPU_OPT_LOW_LATENCY) ? 2u : 0u;
	switch (opts->priority) {
	case NPU_PRIO_LOW:    qos.priority = 90u;  break;
	case NPU_PRIO_MEDIUM: qos.priority = 100u; break;
	case NPU_PRIO_HIGH:   qos.priority = 110u; break;
	default:              qos.priority = 100u; break;
	}
	qos.boost_value = (opts->boost_hint >= 1 && opts->boost_hint <= 100)
			  ? (uint8_t)opts->boost_hint : 100u;
	qos.deadline = opts->exec_timeout_ms;
	int qrc = g_nr.set_qos(rt, &qos);
	if (qrc != 0)
		fprintf(stderr, "npud: NeuronRuntimeV2_setQoSOption returned %d\n", qrc);
}

static void fill_nr_tensor_meta(void *rt, size_t idx, bool is_input,
				struct npu_tensor_desc *desc)
{
	size_t padded = 0;
	nr_size_fn psize = is_input ? g_nr.input_padded_size : g_nr.output_padded_size;
	if (psize && psize(rt, idx, &padded) == 0 && padded > desc->bytes)
		fprintf(stderr, "npud: %s[%zu] padded=%zu > logical=%" PRIu64 "\n",
			is_input ? "in" : "out", idx, padded, desc->bytes);

	uint32_t rank = 0;
	if (is_input && g_nr.input_rank && g_nr.input_rank(rt, idx, &rank) == 0 &&
	    rank > 0 && rank <= NPU_MAX_DIMS) {
		desc->rank = rank;
		if (g_nr.input_padded_dims) {
			uint32_t dims[16] = {0};
			if (g_nr.input_padded_dims(rt, idx, dims) == 0) {
				for (uint32_t d = 0; d < rank; d++)
					desc->dims[d] = dims[d];
			}
		}
	}
}

int neuron_load_model(struct model_entry *m, const struct npu_open_opts *opts)
{
	if (ensure_neuron_loaded() != 0)
		return NPU_ERR_BACKEND;

	void *rt = NULL;
	int rc = g_nr.create(m->path, 1, &rt, 2);
	if (rc != 0 || !rt) {
		fprintf(stderr, "npud: NeuronRuntimeV2_create(%s) failed (%d)\n", m->path, rc);
		return NPU_ERR_BACKEND;
	}
	apply_neuron_qos(rt, opts);

	size_t ni = 0, no = 0;
	if (g_nr.get_inputs(rt, &ni) != 0 || g_nr.get_outputs(rt, &no) != 0 ||
	    !ni || !no || ni > NPU_MAX_IO || no > NPU_MAX_IO) {
		fprintf(stderr, "npud: invalid I/O counts for %s (%zu/%zu)\n", m->id, ni, no);
		g_nr.release(rt);
		return NPU_ERR_BACKEND;
	}
	for (size_t i = 0; i < ni; i++) {
		size_t sz = 0;
		if (g_nr.input_size(rt, i, &sz) != 0 || !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid input[%zu] size for %s\n", i, m->id);
			g_nr.release(rt);
			return NPU_ERR_BACKEND;
		}
		memset(&m->inputs[i], 0, sizeof(m->inputs[i]));
		m->inputs[i].bytes = sz;
		fill_nr_tensor_meta(rt, i, true, &m->inputs[i]);
	}
	for (size_t i = 0; i < no; i++) {
		size_t sz = 0;
		if (g_nr.output_size(rt, i, &sz) != 0 || !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid output[%zu] size for %s\n", i, m->id);
			g_nr.release(rt);
			return NPU_ERR_BACKEND;
		}
		memset(&m->outputs[i], 0, sizeof(m->outputs[i]));
		m->outputs[i].bytes = sz;
		fill_nr_tensor_meta(rt, i, false, &m->outputs[i]);
	}

	m->num_inputs = (uint32_t)ni;
	m->num_outputs = (uint32_t)no;
	m->rt = rt;
	fprintf(stderr, "npud: loaded model '%s' (%u in, %u out)\n",
		m->id, m->num_inputs, m->num_outputs);
	return NPU_OK;
}

static void bind_mapped_ptrs(const struct model_entry *m, void **mapped,
			     struct nr_tensor *in_t, struct nr_tensor *out_t)
{
	for (uint32_t i = 0; i < m->num_inputs; i++)
		in_t[i].buffer = mapped[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out_t[i].buffer = mapped[m->num_inputs + i];
}

int neuron_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out)
{
	struct nr_tensor in_t[NPU_MAX_IO] = {0};
	struct nr_tensor out_t[NPU_MAX_IO] = {0};

	for (uint32_t i = 0; i < m->num_inputs; i++) {
		in_t[i].length = (size_t)m->inputs[i].bytes;
		in_t[i].fd = fds[i];
	}
	for (uint32_t i = 0; i < m->num_outputs; i++) {
		out_t[i].length = (size_t)m->outputs[i].bytes;
		out_t[i].fd = fds[m->num_inputs + i];
	}

	int rc = -1;
	*status_out = NPU_OK;

	if (!g_cfg.force_copy && (g_dmabuf_mode == -1 || g_dmabuf_mode == 2)) {
		struct nr_request nreq = { in_t, out_t };
		rc = g_nr.run(m->rt, nreq);
		if (g_dmabuf_mode == -1 && rc == 0) {
			g_dmabuf_mode = 2;
			fprintf(stderr, "npud: NeuronRuntimeV2 direct DMA-BUF fd with NULL buffer works\n");
		} else if (g_dmabuf_mode == -1) {
			fprintf(stderr, "npud: NeuronRuntimeV2 rejected NULL buffer (%d), trying mmap + fd\n", rc);
		}
	}

	if (rc != 0 && !g_cfg.force_copy && (g_dmabuf_mode == -1 || g_dmabuf_mode == 1)) {
		if (map_dmabuf_tensors(m, fds, nfds, mapped, map_len) != 0) {
			*status_out = NPU_ERR_IO;
			return -1;
		}
		bind_mapped_ptrs(m, mapped, in_t, out_t);
		struct nr_request nreq = { in_t, out_t };
		rc = g_nr.run(m->rt, nreq);
		if (g_dmabuf_mode == -1 && rc == 0) {
			g_dmabuf_mode = 1;
			fprintf(stderr, "npud: NeuronRuntimeV2 direct DMA-BUF fd with mmap buffer works\n");
		} else if (g_dmabuf_mode == -1) {
			g_dmabuf_mode = 0;
			fprintf(stderr, "npud: NeuronRuntimeV2 rejected DMA-BUF fd (%d), falling back to mmap copy\n", rc);
		}
	}

	if (rc != 0 && (g_cfg.force_copy || g_dmabuf_mode == 0)) {
		if (map_dmabuf_tensors(m, fds, nfds, mapped, map_len) != 0) {
			*status_out = NPU_ERR_IO;
			return -1;
		}
		bind_mapped_ptrs(m, mapped, in_t, out_t);
		for (uint32_t i = 0; i < m->num_inputs; i++) {
			in_t[i].fd = -1;
			sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		}
		for (uint32_t i = 0; i < m->num_outputs; i++) {
			out_t[i].fd = -1;
			sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		}
		struct nr_request nreq = { in_t, out_t };
		rc = g_nr.run(m->rt, nreq);
		for (uint32_t i = 0; i < m->num_inputs; i++)
			sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
		for (uint32_t i = 0; i < m->num_outputs; i++)
			sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
	}
	return rc;
}

void neuron_release_model(struct model_entry *m)
{
	if (m->rt && g_nr.release) {
		g_nr.release(m->rt);
		m->rt = NULL;
		fprintf(stderr, "npud: released model '%s'\n", m->id);
	}
}
