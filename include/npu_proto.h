/* SPDX-License-Identifier: MIT */
#ifndef NPU_MT6895_PROTO_H
#define NPU_MT6895_PROTO_H

#include <stdint.h>

#define NPU_PROTO_MAGIC      0x524e5055u /* "RNPU" */
#define NPU_PROTO_VERSION    1u
#define NPU_DEFAULT_SOCK     "/run/npu-mt6895/npu.sock"
#define NPU_MAX_NAME         64u
#define NPU_MAX_IO           16u
#define NPU_MAX_MODELS       32u
#define NPU_MAX_DIMS         8u
#define NPU_MAX_TENSOR_BYTES (256u * 1024u * 1024u)

enum npu_msg_type {
	NPU_MSG_LIST  = 1,
	NPU_MSG_OPEN  = 2,
	NPU_MSG_INFO  = 3,
	NPU_MSG_ALLOC = 4,
	NPU_MSG_RUN   = 5,
	NPU_MSG_CLOSE = 6,
};

enum npu_status {
	NPU_OK                  = 0,
	NPU_ERR_PROTO           = -1,
	NPU_ERR_UNKNOWN_MODEL   = -2,
	NPU_ERR_INVALID_SESSION = -3,
	NPU_ERR_SIZE            = -4,
	NPU_ERR_FDS             = -5,
	NPU_ERR_NOMEM           = -6,
	NPU_ERR_BUSY            = -7,
	NPU_ERR_BACKEND         = -8,
	NPU_ERR_LIMIT           = -9,
	NPU_ERR_IO              = -10,
};

enum npu_dtype {
	NPU_DTYPE_UNKNOWN = 0,
	NPU_DTYPE_UINT8   = 1,
	NPU_DTYPE_INT8    = 2,
	NPU_DTYPE_INT16   = 3,
	NPU_DTYPE_INT32   = 4,
	NPU_DTYPE_FP16    = 5,
	NPU_DTYPE_FP32    = 6,
};

enum npu_layout {
	NPU_LAYOUT_UNKNOWN = 0,
	NPU_LAYOUT_NHWC    = 1,
	NPU_LAYOUT_NCHW    = 2,
	NPU_LAYOUT_FLAT    = 3,
};

struct npu_tensor_desc {
	uint64_t bytes;
	uint32_t rank;
	uint32_t dims[NPU_MAX_DIMS];
	uint32_t dtype;      /* enum npu_dtype */
	uint32_t layout;     /* enum npu_layout */
	float    scale;
	int32_t  zero_point;
	uint32_t flags;
	uint32_t reserved;
};

struct npu_req {
	uint32_t magic;
	uint32_t version;
	uint32_t type;       /* enum npu_msg_type */
	uint32_t flags;
	uint64_t session_id;
	uint64_t alloc_bytes;
	uint32_t num_inputs;
	uint32_t num_outputs;
	char     model_id[NPU_MAX_NAME];
};

struct npu_resp_list {
	uint32_t count;
	char     names[NPU_MAX_MODELS][NPU_MAX_NAME];
};

struct npu_resp_info {
	uint64_t session_id;
	uint32_t num_inputs;
	uint32_t num_outputs;
	uint32_t dmabuf_direct; /* 1 if runtime accepts DMA-BUF fd directly */
	uint32_t reserved;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

struct npu_resp {
	uint32_t magic;
	uint32_t version;
	int32_t  status;     /* enum npu_status */
	uint32_t flags;
	uint64_t exec_us;
	union {
		struct npu_resp_list list;
		struct npu_resp_info info;
	} payload;
};

#endif /* NPU_MT6895_PROTO_H */
