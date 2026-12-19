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
#define NPU_CL_MAX_SRC       (64u * 1024u)
#define NPU_CL_MAX_SCALARS   8u
#define NPU_STREAM_RUBENS_NR "rubens-preview-nr"

/* Buffer direction bits in npu_cl_launch.buf_modes (2 bits per buffer). */
#define NPU_CL_BUF_READ      1u
#define NPU_CL_BUF_WRITE     2u
#define NPU_CL_BUF_RW        3u

/* Fixed Rubens camera preview denoising geometry (NV12 Y + deinterleaved UV). */
#define NPU_NR_PITCH         1664u
#define NPU_NR_HEIGHT        1200u
#define NPU_NR_ROWS          (NPU_NR_HEIGHT + NPU_NR_HEIGHT / 2u + 4u)
#define NPU_NR_BYTES         (NPU_NR_PITCH * NPU_NR_ROWS)

enum npu_msg_type {
	NPU_MSG_LIST        = 1,
	NPU_MSG_OPEN        = 2,
	NPU_MSG_INFO        = 3,
	NPU_MSG_ALLOC       = 4,
	NPU_MSG_RUN         = 5,
	NPU_MSG_CLOSE       = 6,
	NPU_MSG_STREAM_OPEN = 7, /* Returns session_id + 2 persistent DMA-BUF fds (in, out) */
	NPU_MSG_STREAM_RUN  = 8, /* Runs bound stream session without passing fds */
	NPU_MSG_CL_BUILD    = 9, /* Compiles OpenCL C source fd into MVPU kernel session */
	NPU_MSG_CL_RUN      = 10,/* Launches MVPU OpenCL kernel session with DMA-BUF args */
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

struct npu_cl_launch {
	uint32_t gsz[3];                      /* Global work size (1D/2D/3D) */
	uint32_t scalars[NPU_CL_MAX_SCALARS]; /* Trailing 32-bit scalar kernel args */
	uint32_t buf_modes;                   /* 2 bits per buffer fd (NPU_CL_BUF_*) */
	uint32_t reserved[3];
};

struct npu_req {
	uint32_t magic;
	uint32_t version;
	uint32_t type;       /* enum npu_msg_type */
	uint32_t flags;      /* For CL_RUN: work_dim (1..3) */
	uint64_t session_id;
	uint64_t alloc_bytes;/* For CL_BUILD: source length; for CL_RUN: arg order ignored */
	uint32_t num_inputs; /* For CL_RUN: buffer arg count */
	uint32_t num_outputs;/* For CL_RUN: 32-bit scalar arg count */
	union {
		char model_id[NPU_MAX_NAME];
		struct npu_cl_launch cl;
	};
};

_Static_assert(sizeof(struct npu_cl_launch) <= NPU_MAX_NAME,
	       "npu_cl_launch must fit inside model_id slot");
_Static_assert(sizeof(struct npu_req) == 104,
	       "npu_req wire size must stay ABI-compatible");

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
