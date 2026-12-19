// SPDX-License-Identifier: MIT
/*
 * npud - Unified MT6895 NPU daemon (Neuron Runtime V2 + Neuron Adapter).
 *
 * Runs inside a zero-copy private bionic mount namespace launched by
 * rubens-bionic-run. Keeps /dev/apusys confined to this process and exposes a
 * SOCK_SEQPACKET socket for ordinary Debian glibc clients:
 *   - .dla models via libneuron_runtime.5.so (zero-copy direct DMA-BUF fds)
 *   - Built-in "rubens-preview-nr" stream via libneuron_adapter_mgvi.so
 *     (persistent bound DMA-BUFs, boost=100, single-packet per-frame trigger)
 *
 * Exits automatically after --idle-timeout seconds with no connected clients.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "npu_proto.h"

#define MAX_CLIENTS  32
#define MAX_SESSIONS 64

/* --- Vendor Neuron Runtime v5 (V2 API) ABI on MT6895 --- */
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
_Static_assert(sizeof(struct nr_tensor) == 24 && sizeof(struct nr_request) == 16,
	       "ARM64 Neuron Runtime V2 ABI required");

struct nr_api {
	void *so;
	int  (*create)(const char *, size_t, void **, size_t);
	void (*release)(void *);
	int  (*get_inputs)(void *, size_t *);
	int  (*get_outputs)(void *, size_t *);
	nr_size_fn input_size;
	nr_size_fn output_size;
	int  (*run)(void *, struct nr_request);
};

/* --- Vendor Neuron Adapter v5 ABI on MT6895 --- */
struct na_operand {
	int32_t         type;
	uint32_t        rank;
	const uint32_t *shape;
	float           scale;
	int32_t         zero;
};

enum { NA_INT32 = 1, NA_TENSOR_INT32 = 4, NA_QUANT8 = 5, NA_CONV_2D = 3, NA_SUSTAINED = 2 };

struct na_api {
	void *so;
	int  (*getDeviceCount)(uint32_t *);
	int  (*getDevice)(uint32_t, void **);
	int  (*Device_getName)(void *, const char **);
	int  (*Model_create)(void **);
	int  (*Model_addOperand)(void *, const struct na_operand *);
	int  (*Model_setOperandValue)(void *, int32_t, const void *, size_t);
	int  (*Model_addOperation)(void *, int, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
	int  (*Model_identifyInputsAndOutputs)(void *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
	int  (*Model_finish)(void *);
	int  (*Compilation_createForDevices)(void *, void **, uint32_t, void **);
	int  (*Compilation_setPreference)(void *, int);
	int  (*Compilation_finish)(void *);
	int  (*Compilation_getInputPaddedSize)(void *, int32_t, size_t *);
	int  (*Compilation_getOutputPaddedSize)(void *, int32_t, size_t *);
	int  (*Memory_createFromFd)(size_t, int, int, size_t, void **);
	int  (*Execution_create)(void *, void **);
	int  (*Execution_setInputFromMemory)(void *, uint32_t, void *, void *, size_t, size_t);
	int  (*Execution_setOutputFromMemory)(void *, uint32_t, void *, void *, size_t, size_t);
	int  (*Execution_setBoostHint)(void *, uint8_t);
	int  (*Execution_compute)(void *);
	void (*Execution_free)(void *);
	void (*Memory_free)(void *);
	void (*Compilation_free)(void *);
	void (*Model_free)(void *);
	/* Cached compiled Rubens preview NR model */
	void *nr_model;
	void *nr_compilation;
};

/* --- Vendor MVPU OpenCL 1.2 runtime ABI on MT6895 --- */
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint  cl_program_build_info;
typedef cl_uint  cl_bool;
typedef intptr_t cl_context_properties;
typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_event *cl_event;

enum {
	CL_OK = 0,
	CL_BOOL_TRUE = 1,
	CL_DEV_TYPE_ALL = 0xFFFFFFFFULL,
	CL_MEM_RW = 1ULL << 0,
	CL_MEM_WO = 1ULL << 1,
	CL_MEM_RO = 1ULL << 2,
	CL_PROG_BUILD_LOG = 0x1183,
};

struct cl_api {
	void *so;
	cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
	cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
	cl_context (*CreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
				    void (*)(const char *, const void *, size_t, void *), void *, cl_int *);
	cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
	cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
	cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
	cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
			       void (*)(cl_program, void *), void *);
	cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
	cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
	cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
	cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *,
				     cl_uint, const cl_event *, cl_event *);
	cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *,
				    cl_uint, const cl_event *, cl_event *);
	cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
				       const size_t *, cl_uint, const cl_event *, cl_event *);
	cl_int (*Finish)(cl_command_queue);
	cl_int (*ReleaseMemObject)(cl_mem);
	cl_int (*ReleaseKernel)(cl_kernel);
	cl_int (*ReleaseProgram)(cl_program);
	cl_int (*ReleaseCommandQueue)(cl_command_queue);
	cl_int (*ReleaseContext)(cl_context);
	cl_device_id dev;
	cl_context ctx;
	cl_command_queue q;
};

struct model_entry {
	char     id[NPU_MAX_NAME];
	char     path[256];
	void    *rt;
	uint32_t num_inputs;
	uint32_t num_outputs;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

struct session_entry {
	bool       in_use;
	bool       is_stream;
	bool       is_cl;
	int        client_idx;
	uint64_t   id;
	size_t     model_idx;
	/* Persistent stream resources (when is_stream == true) */
	int        stream_fd[2];
	void      *stream_mem[2];
	void      *stream_exec;
	/* MVPU OpenCL resources (when is_cl == true) */
	cl_program cl_prog;
	cl_kernel  cl_kern;
};

struct client_entry {
	int fd;
};

static volatile sig_atomic_t g_stop;
static struct nr_api g_nr;
static struct na_api g_na;
static struct cl_api g_cl;
static struct model_entry g_models[NPU_MAX_MODELS];
static size_t g_num_models;
static struct session_entry g_sessions[MAX_SESSIONS];
static uint64_t g_next_session = 1;
static int g_heap_fd = -1;
static const char *g_dma_heap = "/dev/dma_heap/system";
static const char *g_runtime_lib = "libneuron_runtime.5.so";
static const char *g_adapter_lib = "libneuron_adapter_mgvi.so";
static const char *g_mvpu_lib = "libmvpu_runtime.so";
static bool g_enable_mvpu = true;
/*
 * Direct DMA-BUF mode for NeuronRuntimeV2_run():
 *  -1 = untested
 *   2 = fd >= 0 with buffer = NULL (zero mmap, zero CPU sync in npud)
 *   1 = fd >= 0 with mmap buffer (no CPU sync in npud)
 *   0 = fd = -1 with mmap buffer + CPU DMA_BUF_IOCTL_SYNC fallback
 */
static int g_dmabuf_mode = -1;
static bool g_force_copy;

static void on_signal(int sig)
{
	(void)sig;
	g_stop = 1;
}

static uint64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void *must_sym(void *so, const char *name)
{
	void *fn = dlsym(so, name);
	if (!fn) {
		fprintf(stderr, "npud: missing %s (%s)\n", name, dlerror());
		return NULL;
	}
	return fn;
}

static int ensure_neuron_loaded(void)
{
	if (g_nr.so)
		return 0;
	void *so = dlopen(g_runtime_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_runtime_lib, dlerror());
		return -1;
	}
	g_nr.create      = must_sym(so, "NeuronRuntimeV2_create");
	g_nr.release     = must_sym(so, "NeuronRuntimeV2_release");
	g_nr.get_inputs  = must_sym(so, "NeuronRuntimeV2_getInputNumber");
	g_nr.get_outputs = must_sym(so, "NeuronRuntimeV2_getOutputNumber");
	g_nr.input_size  = must_sym(so, "NeuronRuntimeV2_getInputSize");
	g_nr.output_size = must_sym(so, "NeuronRuntimeV2_getOutputSize");
	g_nr.run         = must_sym(so, "NeuronRuntimeV2_run");
	if (!g_nr.create || !g_nr.release || !g_nr.get_inputs ||
	    !g_nr.get_outputs || !g_nr.input_size || !g_nr.output_size || !g_nr.run) {
		dlclose(so);
		memset(&g_nr, 0, sizeof(g_nr));
		return -1;
	}
	g_nr.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_runtime_lib);
	return 0;
}

static void *na_sym(void *so, const char *name)
{
	char sym[128];
	snprintf(sym, sizeof(sym), "Neuron%s%s", name[0] == 'g' ? "_" : "", name);
	return must_sym(so, sym);
}

static int ensure_adapter_loaded(void)
{
	if (g_na.so)
		return 0;
	void *so = dlopen(g_adapter_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_adapter_lib, dlerror());
		return -1;
	}
#define LOAD_NA(field) g_na.field = na_sym(so, #field)
	LOAD_NA(getDeviceCount);
	LOAD_NA(getDevice);
	LOAD_NA(Device_getName);
	LOAD_NA(Model_create);
	LOAD_NA(Model_addOperand);
	LOAD_NA(Model_setOperandValue);
	LOAD_NA(Model_addOperation);
	LOAD_NA(Model_identifyInputsAndOutputs);
	LOAD_NA(Model_finish);
	LOAD_NA(Compilation_createForDevices);
	LOAD_NA(Compilation_setPreference);
	LOAD_NA(Compilation_finish);
	LOAD_NA(Compilation_getInputPaddedSize);
	LOAD_NA(Compilation_getOutputPaddedSize);
	LOAD_NA(Memory_createFromFd);
	LOAD_NA(Execution_create);
	LOAD_NA(Execution_setInputFromMemory);
	LOAD_NA(Execution_setOutputFromMemory);
	LOAD_NA(Execution_setBoostHint);
	LOAD_NA(Execution_compute);
	LOAD_NA(Execution_free);
	LOAD_NA(Memory_free);
	LOAD_NA(Compilation_free);
	LOAD_NA(Model_free);
#undef LOAD_NA
	if (!g_na.getDeviceCount || !g_na.getDevice || !g_na.Device_getName ||
	    !g_na.Model_create || !g_na.Model_addOperand || !g_na.Model_setOperandValue ||
	    !g_na.Model_addOperation || !g_na.Model_identifyInputsAndOutputs ||
	    !g_na.Model_finish || !g_na.Compilation_createForDevices ||
	    !g_na.Compilation_setPreference || !g_na.Compilation_finish ||
	    !g_na.Compilation_getInputPaddedSize || !g_na.Compilation_getOutputPaddedSize ||
	    !g_na.Memory_createFromFd || !g_na.Execution_create ||
	    !g_na.Execution_setInputFromMemory || !g_na.Execution_setOutputFromMemory ||
	    !g_na.Execution_setBoostHint || !g_na.Execution_compute ||
	    !g_na.Execution_free || !g_na.Memory_free ||
	    !g_na.Compilation_free || !g_na.Model_free) {
		dlclose(so);
		memset(&g_na, 0, sizeof(g_na));
		return -1;
	}
	g_na.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_adapter_lib);
	return 0;
}

static int ensure_rubens_nr_compiled(void)
{
	if (g_na.nr_compilation)
		return NPU_OK;
	if (ensure_adapter_loaded() != 0)
		return NPU_ERR_BACKEND;

	uint32_t count = 0;
	void *mdla = NULL;
	if (g_na.getDeviceCount(&count) != 0)
		return NPU_ERR_BACKEND;
	for (uint32_t i = 0; i < count; i++) {
		void *d = NULL;
		const char *name = NULL;
		if (g_na.getDevice(i, &d) != 0 || g_na.Device_getName(d, &name) != 0)
			return NPU_ERR_BACKEND;
		if (name && !strcmp(name, "mtk-mdla")) {
			mdla = d;
			break;
		}
	}
	if (!mdla) {
		fprintf(stderr, "npud: mtk-mdla unavailable\n");
		return NPU_ERR_BACKEND;
	}

	/* Separable 3x3 binomial filter across 4 packed NHWC lanes. */
	enum { LANES = 4 };
	static const uint32_t shape[]    = { 1, NPU_NR_ROWS, NPU_NR_PITCH / LANES, LANES };
	static const uint32_t kernel[]   = { LANES, 3, 3, LANES };
	static const uint32_t channels[] = { LANES };
	static const int32_t  bias[LANES] = { 0 };
	static const int32_t  args[]     = { 1, 1, 1, 0 }; /* SAME, stride 1, no activation */
	static const uint8_t  binomial[] = { 1, 2, 1 };
	uint8_t weights[LANES][3][3][LANES];
	memset(weights, 128, sizeof(weights));
	for (int lane = 0; lane < LANES; lane++)
		for (int y = 0; y < 3; y++)
			for (int x = 0; x < 3; x++) {
				int col = LANES + lane + x - 1;
				weights[lane][y][col / LANES][col % LANES] +=
					(uint8_t)(8 * binomial[y] * binomial[x]);
			}

	const struct na_operand io      = { NA_QUANT8, 4, shape, 1.f, 128 };
	const struct na_operand filter  = { NA_QUANT8, 4, kernel, 1.f / 128.f, 128 };
	const struct na_operand offsets = { NA_TENSOR_INT32, 1, channels, 1.f / 128.f, 0 };
	const struct na_operand scalar  = { .type = NA_INT32 };
	void *model = NULL, *comp = NULL;

	if (g_na.Model_create(&model) != 0)
		goto fail;
	if (g_na.Model_addOperand(model, &io) != 0 ||
	    g_na.Model_addOperand(model, &filter) != 0 ||
	    g_na.Model_setOperandValue(model, 1, weights, sizeof(weights)) != 0 ||
	    g_na.Model_addOperand(model, &offsets) != 0 ||
	    g_na.Model_setOperandValue(model, 2, bias, sizeof(bias)) != 0)
		goto fail;
	for (int i = 0; i < 4; i++) {
		if (g_na.Model_addOperand(model, &scalar) != 0 ||
		    g_na.Model_setOperandValue(model, 3 + i, &args[i], sizeof(args[i])) != 0)
			goto fail;
	}
	const uint32_t inputs[] = { 0, 1, 2, 3, 4, 5, 6 }, output = 7;
	if (g_na.Model_addOperand(model, &io) != 0 ||
	    g_na.Model_addOperation(model, NA_CONV_2D, 7, inputs, 1, &output) != 0 ||
	    g_na.Model_identifyInputsAndOutputs(model, 1, inputs, 1, &output) != 0 ||
	    g_na.Model_finish(model) != 0)
		goto fail;
	if (g_na.Compilation_createForDevices(model, &mdla, 1, &comp) != 0 ||
	    g_na.Compilation_setPreference(comp, NA_SUSTAINED) != 0 ||
	    g_na.Compilation_finish(comp) != 0)
		goto fail;

	size_t in_sz = 0, out_sz = 0;
	if (g_na.Compilation_getInputPaddedSize(comp, 0, &in_sz) != 0 ||
	    g_na.Compilation_getOutputPaddedSize(comp, 0, &out_sz) != 0 ||
	    in_sz != NPU_NR_BYTES || out_sz != NPU_NR_BYTES) {
		fprintf(stderr, "npud: unexpected NR tensor sizes %zu/%zu\n", in_sz, out_sz);
		goto fail;
	}

	g_na.nr_model = model;
	g_na.nr_compilation = comp;
	fprintf(stderr, "npud: compiled '%s' on mtk-mdla (%u bytes/tensor)\n",
		NPU_STREAM_RUBENS_NR, NPU_NR_BYTES);
	return NPU_OK;

fail:
	if (comp)
		g_na.Compilation_free(comp);
	if (model)
		g_na.Model_free(model);
	return NPU_ERR_BACKEND;
}

static int ensure_mvpu_loaded(void)
{
	if (!g_enable_mvpu)
		return NPU_ERR_BACKEND;
	if (g_cl.ctx)
		return NPU_OK;
	void *so = dlopen(g_mvpu_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_mvpu_lib, dlerror());
		return NPU_ERR_BACKEND;
	}
#define LOAD_CL(name) g_cl.name = must_sym(so, "cl" #name)
	LOAD_CL(GetPlatformIDs);
	LOAD_CL(GetDeviceIDs);
	LOAD_CL(CreateContext);
	LOAD_CL(CreateCommandQueue);
	LOAD_CL(CreateBuffer);
	LOAD_CL(CreateProgramWithSource);
	LOAD_CL(BuildProgram);
	LOAD_CL(GetProgramBuildInfo);
	LOAD_CL(CreateKernel);
	LOAD_CL(SetKernelArg);
	LOAD_CL(EnqueueWriteBuffer);
	LOAD_CL(EnqueueReadBuffer);
	LOAD_CL(EnqueueNDRangeKernel);
	LOAD_CL(Finish);
	LOAD_CL(ReleaseMemObject);
	LOAD_CL(ReleaseKernel);
	LOAD_CL(ReleaseProgram);
	LOAD_CL(ReleaseCommandQueue);
	LOAD_CL(ReleaseContext);
#undef LOAD_CL
	if (!g_cl.GetPlatformIDs || !g_cl.GetDeviceIDs || !g_cl.CreateContext ||
	    !g_cl.CreateCommandQueue || !g_cl.CreateBuffer || !g_cl.CreateProgramWithSource ||
	    !g_cl.BuildProgram || !g_cl.GetProgramBuildInfo || !g_cl.CreateKernel ||
	    !g_cl.SetKernelArg || !g_cl.EnqueueWriteBuffer || !g_cl.EnqueueReadBuffer ||
	    !g_cl.EnqueueNDRangeKernel || !g_cl.Finish || !g_cl.ReleaseMemObject ||
	    !g_cl.ReleaseKernel || !g_cl.ReleaseProgram || !g_cl.ReleaseCommandQueue ||
	    !g_cl.ReleaseContext) {
		dlclose(so);
		memset(&g_cl, 0, sizeof(g_cl));
		return NPU_ERR_BACKEND;
	}
	g_cl.so = so;

	cl_uint np = 0, nd = 0;
	cl_platform_id plat = NULL;
	cl_device_id dev = NULL;
	cl_int err = 0;
	if (g_cl.GetPlatformIDs(1, &plat, &np) != CL_OK || !np ||
	    g_cl.GetDeviceIDs(plat, CL_DEV_TYPE_ALL, 1, &dev, &nd) != CL_OK || !nd) {
		fprintf(stderr, "npud: MVPU OpenCL discovery failed\n");
		return NPU_ERR_BACKEND;
	}
	cl_context ctx = g_cl.CreateContext(NULL, 1, &dev, NULL, NULL, &err);
	if (err != CL_OK || !ctx) {
		fprintf(stderr, "npud: MVPU clCreateContext failed (%d)\n", err);
		return NPU_ERR_BACKEND;
	}
	cl_command_queue q = g_cl.CreateCommandQueue(ctx, dev, 0, &err);
	if (err != CL_OK || !q) {
		fprintf(stderr, "npud: MVPU clCreateCommandQueue failed (%d)\n", err);
		g_cl.ReleaseContext(ctx);
		return NPU_ERR_BACKEND;
	}
	g_cl.dev = dev;
	g_cl.ctx = ctx;
	g_cl.q = q;
	fprintf(stderr, "npud: loaded %s (MVPU OpenCL 1.2)\n", g_mvpu_lib);
	return NPU_OK;
}

static int load_manifest(const char *path)
{
	FILE *fp = fopen(path, "r");
	if (!fp) {
		fprintf(stderr, "npud: cannot open models manifest %s: %m\n", path);
		return -1;
	}
	char line[512];
	unsigned int lineno = 0;
	while (fgets(line, sizeof(line), fp)) {
		lineno++;
		char *p = line;
		while (*p == ' ' || *p == '\t')
			p++;
		if (*p == '\0' || *p == '\n' || *p == '#')
			continue;
		char id[NPU_MAX_NAME], mpath[256];
		if (sscanf(p, "%63s %255s", id, mpath) != 2) {
			fprintf(stderr, "npud: %s:%u: invalid entry\n", path, lineno);
			fclose(fp);
			return -1;
		}
		if (mpath[0] != '/' || strstr(mpath, "..")) {
			fprintf(stderr, "npud: %s:%u: unsafe model path %s\n", path, lineno, mpath);
			fclose(fp);
			return -1;
		}
		if (g_num_models >= NPU_MAX_MODELS) {
			fprintf(stderr, "npud: too many models (max %u)\n", NPU_MAX_MODELS);
			fclose(fp);
			return -1;
		}
		for (size_t i = 0; i < g_num_models; i++) {
			if (!strcmp(g_models[i].id, id)) {
				fprintf(stderr, "npud: duplicate model id %s\n", id);
				fclose(fp);
				return -1;
			}
		}
		struct model_entry *m = &g_models[g_num_models++];
		memset(m, 0, sizeof(*m));
		strncpy(m->id, id, sizeof(m->id) - 1);
		strncpy(m->path, mpath, sizeof(m->path) - 1);
	}
	fclose(fp);
	fprintf(stderr, "npud: registered %zu model(s) from %s\n", g_num_models, path);
	return 0;
}

static int ensure_model_loaded(struct model_entry *m)
{
	if (m->rt)
		return 0;
	if (ensure_neuron_loaded() != 0)
		return NPU_ERR_BACKEND;

	void *rt = NULL;
	int rc = g_nr.create(m->path, 1, &rt, 2);
	if (rc != 0 || !rt) {
		fprintf(stderr, "npud: NeuronRuntimeV2_create(%s) failed (%d)\n", m->path, rc);
		return NPU_ERR_BACKEND;
	}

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
	}

	m->num_inputs = (uint32_t)ni;
	m->num_outputs = (uint32_t)no;
	m->rt = rt;
	fprintf(stderr, "npud: loaded model '%s' (%u in, %u out)\n",
		m->id, m->num_inputs, m->num_outputs);
	return NPU_OK;
}

static void release_session(struct session_entry *s)
{
	if (!s->in_use)
		return;
	if (s->is_stream) {
		if (s->stream_exec && g_na.Execution_free)
			g_na.Execution_free(s->stream_exec);
		for (int i = 0; i < 2; i++) {
			if (s->stream_mem[i] && g_na.Memory_free)
				g_na.Memory_free(s->stream_mem[i]);
			if (s->stream_fd[i] >= 0)
				close(s->stream_fd[i]);
		}
	}
	if (s->is_cl) {
		if (s->cl_kern && g_cl.ReleaseKernel)
			g_cl.ReleaseKernel(s->cl_kern);
		if (s->cl_prog && g_cl.ReleaseProgram)
			g_cl.ReleaseProgram(s->cl_prog);
	}
	memset(s, 0, sizeof(*s));
	s->stream_fd[0] = s->stream_fd[1] = -1;
}

static void release_all_models(void)
{
	if (g_nr.release) {
		for (size_t i = 0; i < g_num_models; i++) {
			if (g_models[i].rt) {
				g_nr.release(g_models[i].rt);
				g_models[i].rt = NULL;
				fprintf(stderr, "npud: released model '%s'\n", g_models[i].id);
			}
		}
	}
	if (g_na.nr_compilation) {
		g_na.Compilation_free(g_na.nr_compilation);
		g_na.nr_compilation = NULL;
		fprintf(stderr, "npud: released '%s'\n", NPU_STREAM_RUBENS_NR);
	}
	if (g_na.nr_model) {
		g_na.Model_free(g_na.nr_model);
		g_na.nr_model = NULL;
	}
	if (g_cl.q) {
		g_cl.ReleaseCommandQueue(g_cl.q);
		g_cl.q = NULL;
	}
	if (g_cl.ctx) {
		g_cl.ReleaseContext(g_cl.ctx);
		g_cl.ctx = NULL;
		fprintf(stderr, "npud: released MVPU OpenCL context\n");
	}
}

static int send_resp(int cfd, const struct npu_resp *resp, const int *fds, size_t nfds)
{
	struct iovec iov = { .iov_base = (void *)resp, .iov_len = sizeof(*resp) };
	struct msghdr msg = { .msg_iov = &iov, .msg_iovlen = 1 };
	char cbuf[CMSG_SPACE(sizeof(int) * 4)];

	if (nfds > 0) {
		if (nfds > 4)
			return -1;
		memset(cbuf, 0, sizeof(cbuf));
		msg.msg_control = cbuf;
		msg.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
		struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
		cmsg->cmsg_level = SOL_SOCKET;
		cmsg->cmsg_type = SCM_RIGHTS;
		cmsg->cmsg_len = CMSG_LEN(sizeof(int) * nfds);
		memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * nfds);
	}
	ssize_t n;
	do {
		n = sendmsg(cfd, &msg, MSG_NOSIGNAL);
	} while (n < 0 && errno == EINTR);
	return n == (ssize_t)sizeof(*resp) ? 0 : -1;
}

static int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds)
{
	struct iovec iov = { .iov_base = req, .iov_len = sizeof(*req) };
	char cbuf[CMSG_SPACE(sizeof(int) * (NPU_MAX_IO * 2))];
	struct msghdr msg = {
		.msg_iov = &iov,
		.msg_iovlen = 1,
		.msg_control = cbuf,
		.msg_controllen = sizeof(cbuf),
	};
	*nfds = 0;

	ssize_t n;
	do {
		n = recvmsg(cfd, &msg, MSG_CMSG_CLOEXEC);
	} while (n < 0 && errno == EINTR);
	if (n <= 0)
		return n == 0 ? 0 : -1;

	size_t got_fds = 0;
	for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
		if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
			size_t cnt = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
			const int *in = (const int *)CMSG_DATA(cmsg);
			for (size_t i = 0; i < cnt; i++) {
				if (got_fds < NPU_MAX_IO * 2)
					fds[got_fds++] = in[i];
				else
					close(in[i]);
			}
		}
	}
	*nfds = got_fds;

	if ((msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) || n != (ssize_t)sizeof(*req)) {
		for (size_t i = 0; i < got_fds; i++)
			close(fds[i]);
		*nfds = 0;
		return -2;
	}
	return 1;
}

static int alloc_dmabuf(size_t bytes)
{
	if (g_heap_fd < 0) {
		g_heap_fd = open(g_dma_heap, O_RDONLY | O_CLOEXEC);
		if (g_heap_fd < 0) {
			fprintf(stderr, "npud: open %s failed: %m\n", g_dma_heap);
			return -1;
		}
	}
	struct dma_heap_allocation_data data = {
		.len = bytes,
		.fd_flags = O_RDWR | O_CLOEXEC,
	};
	if (ioctl(g_heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) != 0) {
		fprintf(stderr, "npud: DMA_HEAP_IOCTL_ALLOC(%zu) failed: %m\n", bytes);
		return -1;
	}
	return (int)data.fd;
}

static void sync_buf(int fd, uint64_t flags)
{
	struct dma_buf_sync sync = { .flags = flags };
	while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) != 0 && errno == EINTR)
		;
}

static void fill_info(struct npu_resp_info *out, const struct session_entry *s,
		      const struct model_entry *m)
{
	memset(out, 0, sizeof(*out));
	out->session_id = s->id;
	if (s->is_stream) {
		out->num_inputs = 1;
		out->num_outputs = 1;
		out->dmabuf_direct = 1;
		out->inputs[0].bytes = NPU_NR_BYTES;
		out->outputs[0].bytes = NPU_NR_BYTES;
		return;
	}
	out->num_inputs = m->num_inputs;
	out->num_outputs = m->num_outputs;
	out->dmabuf_direct = (g_dmabuf_mode >= 1) ? 1u : 0u;
	for (uint32_t i = 0; i < m->num_inputs; i++)
		out->inputs[i] = m->inputs[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out->outputs[i] = m->outputs[i];
}

static struct session_entry *find_session(int cidx, uint64_t sid)
{
	if (!sid)
		return NULL;
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (g_sessions[i].in_use &&
		    g_sessions[i].client_idx == cidx &&
		    g_sessions[i].id == sid)
			return &g_sessions[i];
	}
	return NULL;
}

static struct session_entry *alloc_session_slot(void)
{
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (!g_sessions[i].in_use) {
			memset(&g_sessions[i], 0, sizeof(g_sessions[i]));
			g_sessions[i].stream_fd[0] = g_sessions[i].stream_fd[1] = -1;
			return &g_sessions[i];
		}
	}
	return NULL;
}

static void close_client_sessions(int cidx)
{
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (g_sessions[i].in_use && g_sessions[i].client_idx == cidx)
			release_session(&g_sessions[i]);
	}
}

static void init_resp(struct npu_resp *resp, int32_t status)
{
	memset(resp, 0, sizeof(*resp));
	resp->magic = NPU_PROTO_MAGIC;
	resp->version = NPU_PROTO_VERSION;
	resp->status = status;
}

static int map_tensors(struct model_entry *m, const int *fds, size_t nfds,
		       struct nr_tensor *in_t, struct nr_tensor *out_t,
		       void **mapped, size_t *map_len)
{
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i])
			continue;
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		size_t expected = (size_t)(is_in ? m->inputs[idx].bytes : m->outputs[idx].bytes);
		void *p = mmap(NULL, expected, PROT_READ | PROT_WRITE, MAP_SHARED, fds[i], 0);
		if (p == MAP_FAILED)
			return -1;
		mapped[i] = p;
		map_len[i] = expected;
		struct nr_tensor *t = is_in ? &in_t[idx] : &out_t[idx];
		t->buffer = p;
	}
	return 0;
}

static void handle_run(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || s->is_stream || s->is_cl) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto reply;
	}
	struct model_entry *m = &g_models[s->model_idx];
	if (req->num_inputs != m->num_inputs || req->num_outputs != m->num_outputs ||
	    nfds != (size_t)(m->num_inputs + m->num_outputs)) {
		init_resp(&resp, NPU_ERR_FDS);
		goto reply;
	}

	struct nr_tensor in_t[NPU_MAX_IO] = {0};
	struct nr_tensor out_t[NPU_MAX_IO] = {0};
	size_t map_len[NPU_MAX_IO * 2] = {0};
	void *mapped[NPU_MAX_IO * 2] = {0};

	for (size_t i = 0; i < nfds; i++) {
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		size_t expected = (size_t)(is_in ? m->inputs[idx].bytes : m->outputs[idx].bytes);
		off_t actual = lseek(fds[i], 0, SEEK_END);
		if (actual < 0 || (uint64_t)actual < expected) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto unmap;
		}
		struct nr_tensor *t = is_in ? &in_t[idx] : &out_t[idx];
		t->length = expected;
		t->fd = fds[i];
	}

	int rc = -1;
	uint64_t t0 = now_us();

	if (!g_force_copy && (g_dmabuf_mode == -1 || g_dmabuf_mode == 2)) {
		/* Fastest path: zero mmap, zero memset, zero CPU sync in npud. */
		struct nr_request nreq = { in_t, out_t };
		rc = g_nr.run(m->rt, nreq);
		if (g_dmabuf_mode == -1 && rc == 0) {
			g_dmabuf_mode = 2;
			fprintf(stderr, "npud: NeuronRuntimeV2 direct DMA-BUF fd with NULL buffer works\n");
		} else if (g_dmabuf_mode == -1) {
			fprintf(stderr, "npud: NeuronRuntimeV2 rejected NULL buffer (%d), trying mmap + fd\n", rc);
		}
	}

	if (rc != 0 && !g_force_copy && (g_dmabuf_mode == -1 || g_dmabuf_mode == 1)) {
		if (map_tensors(m, fds, nfds, in_t, out_t, mapped, map_len) != 0) {
			init_resp(&resp, NPU_ERR_IO);
			goto unmap;
		}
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

	if (rc != 0 && (g_force_copy || g_dmabuf_mode == 0)) {
		if (map_tensors(m, fds, nfds, in_t, out_t, mapped, map_len) != 0) {
			init_resp(&resp, NPU_ERR_IO);
			goto unmap;
		}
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
	uint64_t elapsed = now_us() - t0;

	if (rc != 0) {
		fprintf(stderr, "npud: NeuronRuntimeV2_run('%s') failed (%d)\n", m->id, rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}

unmap:
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i])
			munmap(mapped[i], map_len[i]);
	}
reply:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

static void handle_stream_open(int cidx, int cfd, const struct npu_req *req)
{
	struct npu_resp resp;
	if (!memchr(req->model_id, '\0', sizeof(req->model_id))) {
		init_resp(&resp, NPU_ERR_PROTO);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	if (strcmp(req->model_id, NPU_STREAM_RUBENS_NR) != 0) {
		init_resp(&resp, NPU_ERR_UNKNOWN_MODEL);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	struct session_entry *s = alloc_session_slot();
	if (!s) {
		init_resp(&resp, NPU_ERR_LIMIT);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	int rc = ensure_rubens_nr_compiled();
	if (rc != NPU_OK) {
		init_resp(&resp, rc);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}

	s->in_use = true;
	s->is_stream = true;
	s->client_idx = cidx;
	s->id = g_next_session++;
	for (int i = 0; i < 2; i++) {
		int fd = alloc_dmabuf(NPU_NR_BYTES);
		if (fd < 0) {
			release_session(s);
			init_resp(&resp, NPU_ERR_NOMEM);
			send_resp(cfd, &resp, NULL, 0);
			return;
		}
		s->stream_fd[i] = fd;
		if (g_na.Memory_createFromFd(NPU_NR_BYTES, PROT_READ | PROT_WRITE, fd, 0,
					     &s->stream_mem[i]) != 0) {
			release_session(s);
			init_resp(&resp, NPU_ERR_BACKEND);
			send_resp(cfd, &resp, NULL, 0);
			return;
		}
	}
	if (g_na.Execution_create(g_na.nr_compilation, &s->stream_exec) != 0 ||
	    g_na.Execution_setInputFromMemory(s->stream_exec, 0, NULL, s->stream_mem[0], 0, NPU_NR_BYTES) != 0 ||
	    g_na.Execution_setOutputFromMemory(s->stream_exec, 0, NULL, s->stream_mem[1], 0, NPU_NR_BYTES) != 0 ||
	    g_na.Execution_setBoostHint(s->stream_exec, 100) != 0) {
		release_session(s);
		init_resp(&resp, NPU_ERR_BACKEND);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}

	init_resp(&resp, NPU_OK);
	fill_info(&resp.payload.info, s, NULL);
	if (send_resp(cfd, &resp, s->stream_fd, 2) != 0)
		release_session(s);
}

static void handle_stream_run(int cidx, int cfd, const struct npu_req *req)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || !s->is_stream || !s->stream_exec) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	uint64_t t0 = now_us();
	int rc = g_na.Execution_compute(s->stream_exec);
	uint64_t elapsed = now_us() - t0;
	if (rc != 0) {
		fprintf(stderr, "npud: Execution_compute('%s') failed (%d)\n",
			NPU_STREAM_RUBENS_NR, rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}
	send_resp(cfd, &resp, NULL, 0);
}

static void handle_cl_build(int cidx, int cfd, const struct npu_req *req,
			    int *fds, size_t nfds)
{
	struct npu_resp resp;
	if (!g_enable_mvpu) {
		init_resp(&resp, NPU_ERR_BACKEND);
		goto reply;
	}
	if (nfds != 1 || !req->alloc_bytes || req->alloc_bytes > NPU_CL_MAX_SRC ||
	    !memchr(req->model_id, '\0', sizeof(req->model_id)) || !req->model_id[0]) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto reply;
	}
	struct session_entry *s = alloc_session_slot();
	if (!s) {
		init_resp(&resp, NPU_ERR_LIMIT);
		goto reply;
	}
	int mrc = ensure_mvpu_loaded();
	if (mrc != NPU_OK) {
		init_resp(&resp, mrc);
		goto reply;
	}

	size_t src_len = (size_t)req->alloc_bytes;
	char *src = calloc(1, src_len + 1);
	if (!src) {
		init_resp(&resp, NPU_ERR_NOMEM);
		goto reply;
	}
	if (lseek(fds[0], 0, SEEK_SET) < 0) {
		free(src);
		init_resp(&resp, NPU_ERR_IO);
		goto reply;
	}
	size_t off = 0;
	while (off < src_len) {
		ssize_t n = read(fds[0], src + off, src_len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			free(src);
			init_resp(&resp, NPU_ERR_IO);
			goto reply;
		}
		off += (size_t)n;
	}

	const char *csrc = src;
	cl_int err = 0;
	cl_program prog = g_cl.CreateProgramWithSource(g_cl.ctx, 1, &csrc, &src_len, &err);
	free(src);
	if (err != CL_OK || !prog) {
		fprintf(stderr, "npud: clCreateProgramWithSource failed (%d)\n", err);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto reply;
	}
	err = g_cl.BuildProgram(prog, 1, &g_cl.dev, "", NULL, NULL);
	if (err != CL_OK) {
		size_t log_sz = 0;
		g_cl.GetProgramBuildInfo(prog, g_cl.dev, CL_PROG_BUILD_LOG, 0, NULL, &log_sz);
		if (log_sz > 0 && log_sz <= 65536) {
			char *log = calloc(1, log_sz + 1);
			if (log) {
				g_cl.GetProgramBuildInfo(prog, g_cl.dev, CL_PROG_BUILD_LOG, log_sz, log, NULL);
				fprintf(stderr, "npud: MVPU build log:\n%s\n", log);
				free(log);
			}
		}
		g_cl.ReleaseProgram(prog);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto reply;
	}
	cl_kernel kern = g_cl.CreateKernel(prog, req->model_id, &err);
	if (err != CL_OK || !kern) {
		fprintf(stderr, "npud: clCreateKernel('%s') failed (%d)\n", req->model_id, err);
		g_cl.ReleaseProgram(prog);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto reply;
	}

	s->in_use = true;
	s->is_cl = true;
	s->client_idx = cidx;
	s->id = g_next_session++;
	s->cl_prog = prog;
	s->cl_kern = kern;
	init_resp(&resp, NPU_OK);
	resp.payload.info.session_id = s->id;

reply:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

static void handle_cl_run(int cidx, int cfd, const struct npu_req *req,
			  int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || !s->is_cl || !s->cl_kern) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto reply;
	}
	uint32_t dim = req->flags;
	uint32_t nbuf = req->num_inputs;
	uint32_t nsc = req->num_outputs;
	if (dim < 1 || dim > 3 || nbuf > NPU_MAX_IO || nfds != nbuf || nsc > NPU_CL_MAX_SCALARS) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto reply;
	}
	size_t gsz[3] = { 1, 1, 1 };
	for (uint32_t i = 0; i < dim; i++) {
		if (!req->cl.gsz[i]) {
			init_resp(&resp, NPU_ERR_PROTO);
			goto reply;
		}
		gsz[i] = req->cl.gsz[i];
	}

	cl_mem mems[NPU_MAX_IO] = {0};
	void *mapped[NPU_MAX_IO] = {0};
	size_t sizes[NPU_MAX_IO] = {0};
	uint32_t modes[NPU_MAX_IO] = {0};
	cl_int err = 0;

	for (uint32_t i = 0; i < nbuf; i++) {
		modes[i] = (req->cl.buf_modes >> (2 * i)) & 3u;
		if (!modes[i])
			modes[i] = NPU_CL_BUF_RW;
		off_t sz = lseek(fds[i], 0, SEEK_END);
		if (sz <= 0 || (uint64_t)sz > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto cleanup;
		}
		sizes[i] = (size_t)sz;
		void *p = mmap(NULL, sizes[i], PROT_READ | PROT_WRITE, MAP_SHARED, fds[i], 0);
		if (p == MAP_FAILED) {
			init_resp(&resp, NPU_ERR_IO);
			goto cleanup;
		}
		mapped[i] = p;
		cl_mem_flags flags = (modes[i] == NPU_CL_BUF_READ) ? CL_MEM_RO :
				     (modes[i] == NPU_CL_BUF_WRITE) ? CL_MEM_WO : CL_MEM_RW;
		mems[i] = g_cl.CreateBuffer(g_cl.ctx, flags, sizes[i], NULL, &err);
		if (err != CL_OK || !mems[i]) {
			fprintf(stderr, "npud: clCreateBuffer[%u] failed (%d)\n", i, err);
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
		if (modes[i] & NPU_CL_BUF_READ) {
			sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
			err = g_cl.EnqueueWriteBuffer(g_cl.q, mems[i], CL_BOOL_TRUE, 0, sizes[i],
						      mapped[i], 0, NULL, NULL);
			sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
			if (err != CL_OK) {
				fprintf(stderr, "npud: clEnqueueWriteBuffer[%u] failed (%d)\n", i, err);
				init_resp(&resp, NPU_ERR_BACKEND);
				goto cleanup;
			}
		}
		err = g_cl.SetKernelArg(s->cl_kern, i, sizeof(cl_mem), &mems[i]);
		if (err != CL_OK) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
	}
	for (uint32_t i = 0; i < nsc; i++) {
		uint32_t val = req->cl.scalars[i];
		err = g_cl.SetKernelArg(s->cl_kern, nbuf + i, sizeof(val), &val);
		if (err != CL_OK) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
	}

	uint64_t t0 = now_us();
	err = g_cl.EnqueueNDRangeKernel(g_cl.q, s->cl_kern, dim, NULL, gsz, NULL, 0, NULL, NULL);
	if (err == CL_OK)
		err = g_cl.Finish(g_cl.q);
	uint64_t elapsed = now_us() - t0;
	if (err != CL_OK) {
		fprintf(stderr, "npud: MVPU kernel launch failed (%d)\n", err);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto cleanup;
	}

	for (uint32_t i = 0; i < nbuf; i++) {
		if (!(modes[i] & NPU_CL_BUF_WRITE))
			continue;
		sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		err = g_cl.EnqueueReadBuffer(g_cl.q, mems[i], CL_BOOL_TRUE, 0, sizes[i],
					     mapped[i], 0, NULL, NULL);
		sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		if (err != CL_OK) {
			fprintf(stderr, "npud: clEnqueueReadBuffer[%u] failed (%d)\n", i, err);
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
	}
	init_resp(&resp, NPU_OK);
	resp.exec_us = elapsed;

cleanup:
	for (uint32_t i = 0; i < nbuf; i++) {
		if (mems[i])
			g_cl.ReleaseMemObject(mems[i]);
		if (mapped[i])
			munmap(mapped[i], sizes[i]);
	}
reply:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

static void handle_request(int cidx, int cfd, const struct npu_req *req,
			   int *fds, size_t nfds)
{
	struct npu_resp resp;

	if (req->magic != NPU_PROTO_MAGIC || req->version != NPU_PROTO_VERSION) {
		for (size_t i = 0; i < nfds; i++)
			close(fds[i]);
		init_resp(&resp, NPU_ERR_PROTO);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}

	if (req->type == NPU_MSG_RUN) {
		handle_run(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_CL_BUILD) {
		handle_cl_build(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_CL_RUN) {
		handle_cl_run(cidx, cfd, req, fds, nfds);
		return;
	}

	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);

	switch (req->type) {
	case NPU_MSG_LIST: {
		init_resp(&resp, NPU_OK);
		size_t n = 0;
		for (size_t i = 0; i < g_num_models && n < NPU_MAX_MODELS; i++)
			strncpy(resp.payload.list.names[n++], g_models[i].id, NPU_MAX_NAME - 1);
		if (n < NPU_MAX_MODELS)
			strncpy(resp.payload.list.names[n++], NPU_STREAM_RUBENS_NR, NPU_MAX_NAME - 1);
		resp.payload.list.count = (uint32_t)n;
		send_resp(cfd, &resp, NULL, 0);
		break;
	}

	case NPU_MSG_OPEN: {
		if (!memchr(req->model_id, '\0', sizeof(req->model_id))) {
			init_resp(&resp, NPU_ERR_PROTO);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		size_t midx = g_num_models;
		for (size_t i = 0; i < g_num_models; i++) {
			if (!strcmp(g_models[i].id, req->model_id)) {
				midx = i;
				break;
			}
		}
		if (midx == g_num_models) {
			init_resp(&resp, NPU_ERR_UNKNOWN_MODEL);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		struct session_entry *s = alloc_session_slot();
		if (!s) {
			init_resp(&resp, NPU_ERR_LIMIT);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		int rc = ensure_model_loaded(&g_models[midx]);
		if (rc != NPU_OK) {
			init_resp(&resp, rc);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		s->in_use = true;
		s->client_idx = cidx;
		s->id = g_next_session++;
		s->model_idx = midx;
		init_resp(&resp, NPU_OK);
		fill_info(&resp.payload.info, s, &g_models[midx]);
		send_resp(cfd, &resp, NULL, 0);
		break;
	}

	case NPU_MSG_STREAM_OPEN:
		handle_stream_open(cidx, cfd, req);
		break;

	case NPU_MSG_STREAM_RUN:
		handle_stream_run(cidx, cfd, req);
		break;

	case NPU_MSG_INFO: {
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s) {
			init_resp(&resp, NPU_ERR_INVALID_SESSION);
		} else {
			init_resp(&resp, NPU_OK);
			fill_info(&resp.payload.info, s, s->is_stream ? NULL : &g_models[s->model_idx]);
		}
		send_resp(cfd, &resp, NULL, 0);
		break;
	}

	case NPU_MSG_ALLOC: {
		if (!req->alloc_bytes || req->alloc_bytes > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		int fd = alloc_dmabuf((size_t)req->alloc_bytes);
		if (fd < 0) {
			init_resp(&resp, NPU_ERR_NOMEM);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		init_resp(&resp, NPU_OK);
		send_resp(cfd, &resp, &fd, 1);
		close(fd);
		break;
	}

	case NPU_MSG_CLOSE: {
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s) {
			init_resp(&resp, NPU_ERR_INVALID_SESSION);
		} else {
			release_session(s);
			init_resp(&resp, NPU_OK);
		}
		send_resp(cfd, &resp, NULL, 0);
		break;
	}

	default:
		init_resp(&resp, NPU_ERR_PROTO);
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
}

static int listen_standalone(const char *path, int gid)
{
	int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
	if (fd < 0) {
		perror("socket");
		return -1;
	}
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	if (strlen(path) >= sizeof(addr.sun_path)) {
		fprintf(stderr, "npud: socket path too long: %s\n", path);
		close(fd);
		return -1;
	}
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	unlink(path);
	if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		fprintf(stderr, "npud: bind(%s) failed: %m\n", path);
		close(fd);
		return -1;
	}
	if (gid >= 0 && chown(path, 0, (gid_t)gid) != 0)
		fprintf(stderr, "npud: chown(%s, 0:%d) failed: %m\n", path, gid);
	chmod(path, 0660);
	if (listen(fd, 8) != 0) {
		fprintf(stderr, "npud: listen(%s) failed: %m\n", path);
		close(fd);
		return -1;
	}
	return fd;
}

int main(int argc, char **argv)
{
	const char *models_path = "/etc/npu-mt6895/models.conf";
	const char *sock_path = NULL;
	int sock_gid = -1;
	unsigned int idle_timeout_s = 30;

	setbuf(stdout, NULL);
	setbuf(stderr, NULL);
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--models") && i + 1 < argc) {
			models_path = argv[++i];
		} else if (!strcmp(argv[i], "--socket") && i + 1 < argc) {
			sock_path = argv[++i];
		} else if (!strcmp(argv[i], "--group") && i + 1 < argc) {
			sock_gid = atoi(argv[++i]);
		} else if (!strcmp(argv[i], "--idle-timeout") && i + 1 < argc) {
			idle_timeout_s = (unsigned int)strtoul(argv[++i], NULL, 10);
		} else if (!strcmp(argv[i], "--dma-heap") && i + 1 < argc) {
			g_dma_heap = argv[++i];
		} else if (!strcmp(argv[i], "--runtime-lib") && i + 1 < argc) {
			g_runtime_lib = argv[++i];
		} else if (!strcmp(argv[i], "--adapter-lib") && i + 1 < argc) {
			g_adapter_lib = argv[++i];
		} else if (!strcmp(argv[i], "--mvpu-lib") && i + 1 < argc) {
			g_mvpu_lib = argv[++i];
		} else if (!strcmp(argv[i], "--disable-mvpu")) {
			g_enable_mvpu = false;
		} else if (!strcmp(argv[i], "--no-dmabuf-fd")) {
			g_force_copy = true;
			g_dmabuf_mode = 0;
		} else {
			fprintf(stderr,
				"Usage: %s [--models file] [--socket path] [--group gid] "
				"[--idle-timeout sec] [--dma-heap path] [--runtime-lib lib] "
				"[--adapter-lib lib] [--mvpu-lib lib] [--disable-mvpu] [--no-dmabuf-fd]\n", argv[0]);
			return 2;
		}
	}

	if (load_manifest(models_path) != 0)
		return 1;

	int listen_fd = -1;
	const char *lfds = getenv("LISTEN_FDS");
	const char *lpid = getenv("LISTEN_PID");
	if (lfds && lpid && atoi(lfds) == 1 && (pid_t)atol(lpid) == getpid()) {
		listen_fd = 3;
		fcntl(listen_fd, F_SETFD, FD_CLOEXEC);
		fprintf(stderr, "npud: using systemd socket fd 3 (idle_timeout=%us)\n", idle_timeout_s);
	} else {
		const char *p = sock_path ? sock_path : NPU_DEFAULT_SOCK;
		listen_fd = listen_standalone(p, sock_gid);
		if (listen_fd < 0)
			return 1;
		fprintf(stderr, "npud: listening on %s (idle_timeout=%us)\n", p, idle_timeout_s);
	}

	struct sigaction sa = { .sa_handler = on_signal };
	sigaction(SIGTERM, &sa, NULL);
	sigaction(SIGINT, &sa, NULL);

	struct client_entry clients[MAX_CLIENTS];
	for (int i = 0; i < MAX_CLIENTS; i++)
		clients[i].fd = -1;

	uint64_t last_active = now_us();

	while (!g_stop) {
		struct pollfd pfds[1 + MAX_CLIENTS];
		int pmap[1 + MAX_CLIENTS];
		nfds_t npfds = 0;

		pfds[npfds].fd = listen_fd;
		pfds[npfds].events = POLLIN;
		pfds[npfds].revents = 0;
		pmap[npfds++] = -1;

		int active_clients = 0;
		for (int i = 0; i < MAX_CLIENTS; i++) {
			if (clients[i].fd < 0)
				continue;
			active_clients++;
			pfds[npfds].fd = clients[i].fd;
			pfds[npfds].events = POLLIN;
			pfds[npfds].revents = 0;
			pmap[npfds++] = i;
		}

		int prc = poll(pfds, npfds, 1000);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			perror("poll");
			break;
		}
		if (prc == 0) {
			if (active_clients == 0 && idle_timeout_s > 0 &&
			    (now_us() - last_active) >= (uint64_t)idle_timeout_s * 1000000ULL) {
				fprintf(stderr, "npud: idle timeout reached (%us), exiting\n", idle_timeout_s);
				break;
			}
			continue;
		}

		if (pfds[0].revents & POLLIN) {
			int cfd = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
			if (cfd >= 0) {
				int slot = -1;
				for (int i = 0; i < MAX_CLIENTS; i++) {
					if (clients[i].fd < 0) {
						slot = i;
						break;
					}
				}
				if (slot >= 0) {
					clients[slot].fd = cfd;
					last_active = now_us();
				} else {
					close(cfd);
				}
			}
		}

		for (nfds_t i = 1; i < npfds; i++) {
			if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR)))
				continue;
			int cidx = pmap[i];
			int cfd = clients[cidx].fd;
			struct npu_req req;
			int fds[NPU_MAX_IO * 2];
			size_t nfds_rx = 0;
			int r = recv_req(cfd, &req, fds, &nfds_rx);
			if (r == 1) {
				handle_request(cidx, cfd, &req, fds, nfds_rx);
				last_active = now_us();
			} else if (r == -2) {
				struct npu_resp resp;
				init_resp(&resp, NPU_ERR_PROTO);
				send_resp(cfd, &resp, NULL, 0);
				last_active = now_us();
			} else {
				close_client_sessions(cidx);
				close(cfd);
				clients[cidx].fd = -1;
				last_active = now_us();
			}
		}
	}

	for (int i = 0; i < MAX_CLIENTS; i++) {
		if (clients[i].fd >= 0) {
			close_client_sessions(i);
			close(clients[i].fd);
		}
	}
	release_all_models();
	if (g_heap_fd >= 0)
		close(g_heap_fd);
	close(listen_fd);
	if (sock_path && !lfds)
		unlink(sock_path);
	return 0;
}
