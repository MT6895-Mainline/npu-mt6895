// SPDX-License-Identifier: MIT
/*
 * MVPU OpenCL 1.2 backend via libmvpu_runtime.so (non-secure mode).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npud_internal.h"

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
typedef struct _cl_batch_mtk *cl_batch_mtk;
typedef struct _cl_batch_event_mtk *cl_batch_event_mtk;

enum {
	CL_OK = 0,
	CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004,
	CL_BOOL_TRUE = 1,
	CL_DEV_TYPE_ALL = 0xFFFFFFFFULL,
	CL_IMPORT_DMA_BUF_MTK = 1ULL << 16,
	CL_MEM_RW = 1ULL << 0,
	CL_MEM_WO = 1ULL << 1,
	CL_MEM_RO = 1ULL << 2,
	CL_PROG_BUILD_LOG = 0x1183,
};

struct cl_api {
	bool import_fd;
	void *so;
	cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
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
	/* Optional MTK OpenCL Batch extension (libmvpu_runtime.so) */
	cl_batch_mtk (*CreateBatchMTK)(cl_context, cl_device_id, const char *, const void *, cl_int *);
	cl_int (*BatchNDRangeKernelMTK)(cl_batch_mtk, cl_kernel, cl_uint, const size_t *, const size_t *,
					const size_t *, cl_uint, const cl_event *, cl_event *, void *);
	cl_int (*FinalizeBatchMTK)(cl_batch_mtk);
	cl_int (*EnqueueBatchMTK)(cl_command_queue, cl_batch_mtk, cl_uint, const cl_batch_event_mtk *,
				  cl_batch_event_mtk *);
	cl_int (*ReleaseBatchMTK)(cl_batch_mtk);
	cl_device_id dev;
	cl_context ctx;
	cl_command_queue q;
};

static struct cl_api g_cl;

static int discover_mvpu(void)
{
	if (!g_cfg.enable_mvpu)
		return NPU_ERR_BACKEND;
	void *so = dlopen(g_cfg.mvpu_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.mvpu_lib, dlerror());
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
	g_cl.GetDeviceInfo          = dlsym(so, "clGetDeviceInfo");
	g_cl.CreateBatchMTK         = dlsym(so, "clCreateBatchMTK");
	g_cl.BatchNDRangeKernelMTK  = dlsym(so, "clBatchNDRangeKernelMTK");
	g_cl.FinalizeBatchMTK       = dlsym(so, "clFinalizeBatchMTK");
	g_cl.EnqueueBatchMTK        = dlsym(so, "clEnqueueBatchMTK");
	g_cl.ReleaseBatchMTK        = dlsym(so, "clReleaseBatchMTK");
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
	if (g_cl.GetPlatformIDs(1, &plat, &np) != CL_OK || !np ||
	    g_cl.GetDeviceIDs(plat, CL_DEV_TYPE_ALL, 1, &dev, &nd) != CL_OK || !nd) {
		fprintf(stderr, "npud: MVPU OpenCL discovery failed\n");
		return NPU_ERR_BACKEND;
	}
	static const uint8_t build[] = {
		0xd6, 0x4e, 0x04, 0x92, 0x0b, 0xa2, 0x0d, 0xb3,
		0x0a, 0xde, 0x99, 0x39, 0xf2, 0x2a, 0xb6, 0x2d,
	};
	g_cl.import_fd = !g_cfg.force_copy && vendor_build(g_cl.CreateBuffer, build);
	g_cl.dev = dev;
	return NPU_OK;
}

static void load_mvpu(void)
{
	(void)discover_mvpu();
}

static bool has_batch(void)
{
	return g_cl.CreateBatchMTK && g_cl.BatchNDRangeKernelMTK &&
	       g_cl.FinalizeBatchMTK && g_cl.EnqueueBatchMTK && g_cl.ReleaseBatchMTK;
}

struct npu_backend_caps mvpu_caps(uint32_t *max_wg_size)
{
	static pthread_once_t once = PTHREAD_ONCE_INIT;
	pthread_once(&once, load_mvpu);
	struct npu_backend_caps caps = {0};
	if (!g_cl.dev)
		return caps;
	caps.flags = NPU_CAP_PROFILE | (has_batch() ? NPU_CAP_MVPU_BATCH : 0);
	if (g_cl.import_fd)
		caps.flags |= NPU_CAP_DMABUF_DIRECT;
	size_t size = 0;
	if (max_wg_size && g_cl.GetDeviceInfo &&
	    g_cl.GetDeviceInfo(g_cl.dev, CL_DEVICE_MAX_WORK_GROUP_SIZE,
			       sizeof(size), &size, NULL) == CL_OK && size <= UINT32_MAX)
		*max_wg_size = (uint32_t)size;
	return caps;
}

static int ensure_mvpu_loaded(void)
{
	if (g_cl.ctx)
		return NPU_OK;
	if (!mvpu_caps(NULL).flags)
		return NPU_ERR_BACKEND;
	cl_device_id dev = g_cl.dev;
	cl_int err = 0;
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
	g_cl.ctx = ctx;
	g_cl.q = q;
	fprintf(stderr, "npud: loaded %s (MVPU OpenCL 1.2)\n", g_cfg.mvpu_lib);
	return NPU_OK;
}

void mvpu_handle_cl_build(int cidx, int cfd, const struct npu_req *req,
			  int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = NULL;
	if (!g_cfg.enable_mvpu) {
		init_resp(&resp, NPU_ERR_BACKEND);
		goto reply;
	}
	if (nfds != 1) {
		init_resp(&resp, NPU_ERR_FDS);
		goto reply;
	}
	if (!req->alloc_bytes || req->alloc_bytes > NPU_CL_MAX_SRC ||
	    !memchr(req->model_id, '\0', sizeof(req->model_id)) || !req->model_id[0]) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto reply;
	}
	s = alloc_session_slot(cidx);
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
	char *src = map_source(fds[0], src_len);
	if (!src) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto reply;
	}
	const char *csrc = src;
	cl_int err = 0;
	cl_program prog = g_cl.CreateProgramWithSource(g_cl.ctx, 1, &csrc, &src_len, &err);
	munmap(src, src_len + 1);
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

	s->is_cl = true;
	s->cl_prog = prog;
	s->cl_kern = kern;
	init_resp(&resp, NPU_OK);
	resp.info.session_id = s->id;
	resp.info.num_inputs = resp.info.num_outputs = 0;

reply:
	if (s && resp.status != NPU_OK)
		free_session_slot(s);
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, req->type, &resp, NULL, 0);
}

static cl_int launch_kernel(cl_kernel kern, uint32_t dim, const size_t *gsz,
			    uint32_t repeat, struct npu_profile *profile)
{
	cl_int err = CL_OK;
	cl_batch_mtk batch = NULL;
	if (repeat > 1) {
		batch = g_cl.CreateBatchMTK(g_cl.ctx, g_cl.dev, "npu_batch", NULL, &err);
		if (!batch || err != CL_OK)
			return -1;
		for (uint32_t i = 0; i < repeat && err == CL_OK; i++)
			err = g_cl.BatchNDRangeKernelMTK(batch, kern, dim, NULL, gsz, NULL,
							0, NULL, NULL, NULL);
		if (err == CL_OK)
			err = g_cl.FinalizeBatchMTK(batch);
	}
	uint64_t start = now_us();
	if (err == CL_OK) {
		err = batch ? g_cl.EnqueueBatchMTK(g_cl.q, batch, 0, NULL, NULL)
			    : g_cl.EnqueueNDRangeKernel(g_cl.q, kern, dim, NULL, gsz,
						       NULL, 0, NULL, NULL);
	}
	if (err == CL_OK)
		err = g_cl.Finish(g_cl.q);
	profile->exec_us = now_us() - start;
	if (batch)
		g_cl.ReleaseBatchMTK(batch);
	return err;
}

void mvpu_handle_cl_run(int cidx, int cfd, const struct npu_req *req,
			int *fds, size_t nfds, uint64_t queue_us)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || !s->is_cl || !s->cl_kern) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto reply;
	}
	uint32_t repeat = req->cl.repeat;
	if (!repeat || repeat > 255) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto reply;
	}
	if (repeat > 1 && !has_batch()) {
		init_resp(&resp, NPU_ERR_UNSUPPORTED);
		goto reply;
	}
	struct npu_profile profile = {
		.queue_us = queue_us,
		.flags = NPU_PROFILE_QUEUE | NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER,
	};
	uint32_t dim = req->flags;
	uint32_t nbuf = req->num_inputs;
	uint32_t nsc = req->num_outputs;
	if (nfds != nbuf) {
		init_resp(&resp, NPU_ERR_FDS);
		goto reply;
	}
	if (dim < 1 || dim > 3 || nbuf > NPU_MAX_IO || nsc > NPU_CL_MAX_SCALARS) {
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
	uint8_t *mapped[NPU_MAX_IO] = {0};
	size_t deltas[NPU_MAX_IO] = {0};
	uint32_t imported = 0;
	size_t sizes[NPU_MAX_IO] = {0};
	uint32_t modes[NPU_MAX_IO] = {0};
	cl_kernel kern = s->cl_kern;
	cl_int err = 0;

	for (uint32_t i = 0; i < nbuf; i++) {
		modes[i] = (req->cl.buf_modes >> (2 * i)) & 3u;
		if (!modes[i]) {
			init_resp(&resp, NPU_ERR_PROTO);
			goto cleanup;
		}
		off_t sz = lseek(fds[i], 0, SEEK_END);
		uint64_t offset = req->cl.ranges[i].offset, bytes = req->cl.ranges[i].bytes;
		if (sz <= 0 || !bytes || bytes > NPU_MAX_TENSOR_BYTES ||
		    offset > (uint64_t)sz || bytes > (uint64_t)sz - offset) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto cleanup;
		}
		sizes[i] = bytes;
		cl_mem_flags flags = (modes[i] == NPU_CL_BUF_READ) ? CL_MEM_RO :
				     (modes[i] == NPU_CL_BUF_WRITE) ? CL_MEM_WO : CL_MEM_RW;
		/* MTK import takes a pointer to an FD. It cannot represent a slice. */
		if (g_cl.import_fd && bytes == (uint64_t)sz && is_dmabuf(fds[i])) {
			mems[i] = g_cl.CreateBuffer(g_cl.ctx, flags | CL_IMPORT_DMA_BUF_MTK,
						    bytes, &fds[i], &err);
			if (mems[i] && err == CL_OK)
				imported++;
			else if (mems[i]) {
				g_cl.ReleaseMemObject(mems[i]);
				mems[i] = NULL;
			}
		}
		if (!mems[i]) {
			deltas[i] = offset % (size_t)getpagesize();
			void *p = mmap(NULL, deltas[i] + bytes, PROT_READ | PROT_WRITE,
				       MAP_SHARED, fds[i], (off_t)(offset - deltas[i]));
			if (p == MAP_FAILED) {
				init_resp(&resp, NPU_ERR_IO);
				goto cleanup;
			}
			mapped[i] = p;
			mems[i] = g_cl.CreateBuffer(g_cl.ctx, flags, sizes[i], NULL, &err);
		}
		if (err != CL_OK || !mems[i]) {
			fprintf(stderr, "npud: clCreateBuffer[%u] failed (%d)\n", i, err);
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
		if (mapped[i] && (modes[i] & NPU_CL_BUF_READ)) {
			uint64_t start = now_us();
			sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
			err = g_cl.EnqueueWriteBuffer(g_cl.q, mems[i], CL_BOOL_TRUE, 0, sizes[i],
						      mapped[i] + deltas[i], 0, NULL, NULL);
			sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
			profile.transfer_us += now_us() - start;
			if (err != CL_OK) {
				fprintf(stderr, "npud: clEnqueueWriteBuffer[%u] failed (%d)\n", i, err);
				init_resp(&resp, NPU_ERR_BACKEND);
				goto cleanup;
			}
		}
		err = g_cl.SetKernelArg(kern, i, sizeof(cl_mem), &mems[i]);
		if (err != CL_OK) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
	}
	for (uint32_t i = 0; i < nsc; i++) {
		uint32_t val = req->cl.scalars[i];
		err = g_cl.SetKernelArg(kern, nbuf + i, sizeof(val), &val);
		if (err != CL_OK) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
	}

	err = launch_kernel(kern, dim, gsz, repeat, &profile);
	if (err != CL_OK) {
		fprintf(stderr, "npud: MVPU kernel launch failed (%d)\n", err);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto cleanup;
	}

	for (uint32_t i = 0; i < nbuf; i++) {
		if (!mapped[i] || !(modes[i] & NPU_CL_BUF_WRITE))
			continue;
		uint64_t start = now_us();
		sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		err = g_cl.EnqueueReadBuffer(g_cl.q, mems[i], CL_BOOL_TRUE, 0, sizes[i],
					     mapped[i] + deltas[i], 0, NULL, NULL);
		sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		profile.transfer_us += now_us() - start;
		if (err != CL_OK) {
			fprintf(stderr, "npud: clEnqueueReadBuffer[%u] failed (%d)\n", i, err);
			init_resp(&resp, NPU_ERR_BACKEND);
			goto cleanup;
		}
	}
	init_resp(&resp, NPU_OK);
	if (nbuf && nbuf == imported)
		profile.flags |= NPU_PROFILE_DIRECT;
	resp.profile = profile;

cleanup:
	for (uint32_t i = 0; i < nbuf; i++) {
		if (mems[i])
			g_cl.ReleaseMemObject(mems[i]);
		if (mapped[i])
			munmap(mapped[i], sizes[i] + deltas[i]);
	}
reply:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, req->type, &resp, NULL, 0);
}

void mvpu_release_session(struct session_entry *s)
{
	if (s->cl_kern && g_cl.ReleaseKernel)
		g_cl.ReleaseKernel(s->cl_kern);
	if (s->cl_prog && g_cl.ReleaseProgram)
		g_cl.ReleaseProgram(s->cl_prog);
}

void mvpu_release_all(void)
{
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
