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
 * MVPU and inference may run concurrently on the same context. Serialize
 * access to each individual handle. Disconnect only after all calls finish.
 * Returns NULL and sets errno on failure, including EBUSY at the client limit. */
npu_ctx *npu_connect(const char *sock_path);
void npu_disconnect(npu_ctx *ctx);

/* Query daemon capabilities, enabled backends, and hardware limits. */
int npu_get_caps(npu_ctx *ctx, struct npu_caps *out);

/* The model owns its inference view. Borrow it until the matching close.
 * Pass NULL for default options. The caller retains the DLA fd. */
npu_dla_model *npu_dla_open(npu_ctx *ctx, const char *path, const struct npu_open_opts *opts);
npu_dla_model *npu_dla_open_fd(npu_ctx *ctx, int fd, const struct npu_open_opts *opts);
npu_inference *npu_dla_inference(npu_dla_model *model);
void npu_dla_close(npu_dla_model *model);

/* Compile one JSON graph. The source is copied during the call. */
npu_graph_model *npu_graph_compile_json(npu_ctx *ctx, const char *json, size_t len,
					const struct npu_open_opts *opts);
npu_inference *npu_graph_inference(npu_graph_model *model);
void npu_graph_close(npu_graph_model *model);

/* Query current tensor descriptors and DMA-BUF path from the daemon.
 * Only inputs[0..num_inputs) and outputs[0..num_outputs) are populated.
 * DLA can report NPU_DMABUF_UNKNOWN before the first run. */
int npu_get_info(const npu_inference *infer, struct npu_model_info *info);

/* Ask the server to allocate a fresh DMA-BUF fd sized for tensor I/O. */
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);

/* Execute inference synchronously using caller-owned DMA-BUF fds. */
int npu_run(npu_inference *infer, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, struct npu_profile *profile);

/* After a synchronous timeout, collect this job with npu_wait before
 * touching the buffers or calling npu_run on this session again. */
uint64_t npu_pending_job(const npu_inference *infer);

/* Optional out_event_fd receives a caller-owned, nonblocking eventfd.
 * Poll/epoll for readiness, collect once with npu_wait, then close the fd. */
int npu_submit(npu_inference *infer, const int *in_fds, size_t num_in,
	       const int *out_fds, size_t num_out, uint64_t *out_job_id,
	       int *out_event_fd);

/* Wait for an asynchronously submitted job (timeout_ms < 0 uses the daemon limit). */
int npu_wait(npu_inference *infer, uint64_t job_id, int timeout_ms,
	     struct npu_profile *profile);

/* Cancel a queued job. Collect NPU_ERR_CANCELED via npu_wait.
 * Dispatch starts the busy interval, including time in the vendor queue.
 * Active jobs return NPU_ERR_BUSY and finished jobs NPU_ERR_ALREADY_DONE. */
int npu_cancel(npu_inference *infer, uint64_t job_id);

/* Build reconnects to mvpud after a restart. Release and rebuild any
 * kernels from the previous connection. Launches are never replayed. */
npu_cl_kernel *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source);

/* Each buffer argument needs a nonzero byte length and a byte offset.
 * Buffer arguments precede trailing 32-bit scalar arguments. */
int npu_cl_run(npu_cl_kernel *kernel, const struct npu_cl_launch_desc *desc,
	       struct npu_profile *profile);

void npu_cl_release(npu_cl_kernel *kernel);

/* Execute a hardware EDMA operation (libapusys_edma.so.3). */
int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
		 const struct npu_edma_desc *desc, struct npu_profile *profile);

/* Last operation status on this context, including open and close.
 * Concurrent calls may overwrite it. Success resets it to NPU_OK.
 * Reading the status leaves it unchanged. */
int npu_last_error(const npu_ctx *ctx);

/* Human-readable error message for enum npu_status codes. */
const char *npu_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* NPU_MT6895_H */
