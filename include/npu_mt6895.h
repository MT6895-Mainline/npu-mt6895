/* SPDX-License-Identifier: MIT */
#ifndef NPU_MT6895_H
#define NPU_MT6895_H

#include <stddef.h>
#include <stdint.h>

#include "npu_proto.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct npu_ctx npu_ctx;
typedef struct npu_session npu_session;

struct npu_model_info {
	uint32_t num_inputs;
	uint32_t num_outputs;
	uint32_t dmabuf_direct;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

/* Connect to the npu-mt6895 socket (pass NULL for NPU_DEFAULT_SOCK). */
npu_ctx *npu_connect(const char *sock_path);
void npu_disconnect(npu_ctx *ctx);

/* Query daemon capabilities, enabled backends, and hardware limits. */
int npu_get_caps(npu_ctx *ctx, struct npu_caps *out);

/* Open/close a session from a local model file path or caller-supplied fd.
 * npu_open() opens path on the client side and forwards the fd to npud.
 * Pass opts == NULL for backend defaults. */
npu_session *npu_open(npu_ctx *ctx, const char *model_path,
		      const struct npu_open_opts *opts);
npu_session *npu_open_fd(npu_ctx *ctx, int model_fd, uint32_t format,
			 const struct npu_open_opts *opts);
/* Neuron JSON graphs also support get_info, run, submit and wait.
 * Nonzero enable_cache shares matching live graph instances. */
npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
				 int enable_cache);
int          npu_graph_run(npu_session *sess, const int *in_fds, size_t num_in,
			   const int *out_fds, size_t num_out, uint64_t *out_exec_us);
void npu_close(npu_session *sess);

/* Retrieve input/output tensor descriptors for an open session. */
int npu_get_info(const npu_session *sess, struct npu_model_info *info);

/* Ask the server to allocate a fresh DMA-BUF fd sized for tensor I/O. */
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);

/* Execute inference synchronously using caller-owned DMA-BUF fds. */
int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, uint64_t *out_exec_us);

/* Submit inference asynchronously through the daemon priority scheduler. */
int npu_submit(npu_session *sess, const int *in_fds, size_t num_in,
	       const int *out_fds, size_t num_out, uint64_t *out_job_id);

/* Wait for an asynchronously submitted job (timeout_ms < 0 waits indefinitely). */
int npu_wait(npu_session *sess, uint64_t job_id, int timeout_ms,
	     uint64_t *out_exec_us);

/* Compile an OpenCL 1.2 kernel for MVPU and return a session handle. */
npu_session *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source);

/* Launch an MVPU OpenCL kernel session.
 * Buffer arguments (0..num_bufs-1) come first as DMA-BUF fds; buf_modes holds
 * 2-bit direction flags (NPU_CL_BUF_READ / WRITE / RW) per buffer.
 * Optional trailing 32-bit scalar args (int32/uint32/float) follow. */
int npu_cl_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
	       const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
	       const uint32_t *scalars, size_t num_scalars, uint64_t *out_exec_us);

/* Launch an MVPU OpenCL kernel batch (repeat launches via clCreateBatchMTK). */
int npu_cl_batch_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
		     const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
		     const uint32_t *scalars, size_t num_scalars,
		     uint32_t repeat, uint64_t *out_exec_us);

/* Execute a hardware EDMA operation (libapusys_edma.so). */
int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
		 const struct npu_edma_desc *desc, uint64_t *out_exec_us);

/* Last enum npu_status returned on this context (useful after NULL returns). */
int npu_last_error(const npu_ctx *ctx);

/* Human-readable error message for enum npu_status codes. */
const char *npu_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* NPU_MT6895_H */
