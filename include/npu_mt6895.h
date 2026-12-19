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

/* List trusted model IDs registered on the server. */
int npu_list_models(npu_ctx *ctx, char names[][NPU_MAX_NAME],
		    size_t max_models, size_t *out_count);

/* Open/close a session for a registered model ID. */
npu_session *npu_open(npu_ctx *ctx, const char *model_id);
void npu_close(npu_session *sess);

/* Retrieve input/output tensor descriptors for an open session. */
int npu_get_info(const npu_session *sess, struct npu_model_info *info);

/* Ask the server to allocate a fresh DMA-BUF fd sized for tensor I/O. */
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);

/* Execute inference synchronously using caller-owned DMA-BUF fds. */
int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, uint64_t *out_exec_us);

/* Human-readable error message for enum npu_status codes. */
const char *npu_strerror(int err);

#ifdef __cplusplus
}
#endif

#endif /* NPU_MT6895_H */
