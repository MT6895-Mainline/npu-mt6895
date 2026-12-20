/* SPDX-License-Identifier: MIT */
#ifndef NPU_MT6895_H
#define NPU_MT6895_H

#include <stddef.h>
#include <stdint.h>

#include "npu_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Connect to the npu-mt6895 socket (pass NULL for NPU_DEFAULT_SOCK).
 * Returns NULL and sets errno on failure, including EBUSY at the client limit. */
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
 * Matching live graphs are shared unless NPU_OPT_NO_CACHE is set. */
npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
				 const struct npu_open_opts *opts);
void npu_close(npu_session *sess);

/* Query current tensor descriptors and DMA-BUF path from the daemon.
 * Only inputs[0..num_inputs) and outputs[0..num_outputs) are populated.
 * DLA and TFLite can report NPU_DMABUF_UNKNOWN before the first run. */
int npu_get_info(const npu_session *sess, struct npu_model_info *info);

/* Ask the server to allocate a fresh DMA-BUF fd sized for tensor I/O. */
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);

/* Execute inference synchronously using caller-owned DMA-BUF fds. */
int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, struct npu_profile *profile);

/* After a synchronous timeout, collect this job with npu_wait before
 * touching the buffers or calling npu_run on this session again. */
uint64_t npu_pending_job(const npu_session *sess);

/* Optional out_event_fd receives a caller-owned, nonblocking eventfd.
 * Poll/epoll for readiness, collect once with npu_wait, then close the fd. */
int npu_submit(npu_session *sess, const int *in_fds, size_t num_in,
	       const int *out_fds, size_t num_out, uint64_t *out_job_id,
	       int *out_event_fd);

/* Wait for an asynchronously submitted job (timeout_ms < 0 uses the daemon limit). */
int npu_wait(npu_session *sess, uint64_t job_id, int timeout_ms,
	     struct npu_profile *profile);

/* Cancel a queued job. Collect NPU_ERR_CANCELED via npu_wait.
 * A running job returns NPU_ERR_BUSY and a finished job NPU_ERR_ALREADY_DONE. */
int npu_cancel(npu_session *sess, uint64_t job_id);

/* Compile an OpenCL 1.2 kernel for MVPU (transparently routed to mvpud). */
npu_session *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source);

/* Each buffer argument needs a nonzero byte length and a byte offset.
 * Buffer arguments precede trailing 32-bit scalar arguments. */
int npu_cl_run(npu_session *sess, const struct npu_cl_launch_desc *desc,
	       struct npu_profile *profile);

/* Execute a hardware EDMA operation (libapusys_edma.so.3). */
int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
		 const struct npu_edma_desc *desc, struct npu_profile *profile);

/* Last operation status on this context, including open and close.
 * Success resets it to NPU_OK. Reading it does not change the status. */
int npu_last_error(const npu_ctx *ctx);

/* Human-readable error message for enum npu_status codes. */
const char *npu_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* NPU_MT6895_H */
