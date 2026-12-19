/* SPDX-License-Identifier: MIT */
#ifndef NPU_MT6895_PROTO_H
#define NPU_MT6895_PROTO_H

#include <stdint.h>

#define NPU_PROTO_MAGIC      0x524e5055u /* "RNPU" */
#define NPU_PROTO_VERSION    2u
#define NPU_DEFAULT_SOCK     "/run/npu-mt6895/npu.sock"
#define NPU_MAX_NAME         64u
#define NPU_MAX_IO           16u
#define NPU_MAX_MODELS       32u
#define NPU_MAX_DIMS         8u
#define NPU_MAX_TENSOR_BYTES (256u * 1024u * 1024u)
#define NPU_CL_MAX_SRC       (64u * 1024u)
#define NPU_CL_MAX_SCALARS   8u

/* Buffer direction bits in npu_cl_launch.buf_modes (2 bits per buffer). */
#define NPU_CL_BUF_READ      1u
#define NPU_CL_BUF_WRITE     2u
#define NPU_CL_BUF_RW        3u

enum npu_msg_type {
	NPU_MSG_INFO         = 1,
	NPU_MSG_ALLOC        = 2,
	NPU_MSG_RUN          = 3,
	NPU_MSG_CLOSE        = 4,
	NPU_MSG_CL_BUILD     = 5, /* Compiles OpenCL C source fd into MVPU kernel session */
	NPU_MSG_CL_RUN       = 6, /* Launches MVPU OpenCL kernel session with DMA-BUF args */
	NPU_MSG_CAPS         = 7, /* Returns struct npu_caps */
	NPU_MSG_OPEN_FD      = 8, /* Opens model from fd (and optional opts memfd) */
	NPU_MSG_SUBMIT       = 9, /* Async enqueue of inference job; returns job_id */
	NPU_MSG_WAIT         = 10,/* Waits for async job_id with optional timeout_ms */
	NPU_MSG_GRAPH_OPEN   = 11,/* Opens ANeuroPilotGraph from JSON memfd */
	NPU_MSG_GRAPH_RUN    = 12,/* Executes ANeuroPilotGraph with DMA-BUF fds */
	NPU_MSG_EDMA_RUN     = 13,/* Executes hardware EDMA op (struct npu_edma_desc memfd) */
	NPU_MSG_CL_BATCH_RUN = 14,/* Executes batched MVPU OpenCL kernel launches */
};

enum npu_status {
	NPU_OK                  = 0,
	NPU_ERR_PROTO           = -1,
	NPU_ERR_INVALID_SESSION = -2,
	NPU_ERR_SIZE            = -3,
	NPU_ERR_FDS             = -4,
	NPU_ERR_NOMEM           = -5,
	NPU_ERR_BUSY            = -6,
	NPU_ERR_BACKEND         = -7,
	NPU_ERR_LIMIT           = -8,
	NPU_ERR_IO              = -9,
	NPU_ERR_TIMEOUT         = -10,
};

enum npu_dtype {
	NPU_DTYPE_UNKNOWN = 0,
	NPU_DTYPE_UINT8   = 1,
	NPU_DTYPE_INT8    = 2,
	NPU_DTYPE_INT16   = 3,
	NPU_DTYPE_INT32   = 4,
	NPU_DTYPE_FP16    = 5,
	NPU_DTYPE_FP32    = 6,
	NPU_DTYPE_UINT16  = 7,
	NPU_DTYPE_BOOL8   = 8,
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

/* Capability bits reported by struct npu_caps.backends */
#define NPU_BACKEND_DLA            (1u << 0)
#define NPU_BACKEND_TFLITE         (1u << 1)
#define NPU_BACKEND_MVPU_CL        (1u << 2)
#define NPU_BACKEND_GRAPH          (1u << 3)
#define NPU_BACKEND_EDMA           (1u << 4)

/* Capability feature bits reported by struct npu_caps.flags */
#define NPU_CAP_DMABUF_DIRECT      (1u << 0)
#define NPU_CAP_ASYNC_SCHED        (1u << 1)
#define NPU_CAP_OPEN_FD            (1u << 2)
#define NPU_CAP_MULTI_OPTS_CACHE   (1u << 3)
#define NPU_CAP_MVPU_BATCH         (1u << 4)

enum npu_model_format {
	NPU_FORMAT_AUTO   = 0,
	NPU_FORMAT_DLA    = 1,
	NPU_FORMAT_TFLITE = 2,
};

struct npu_caps {
	uint32_t proto_version;
	uint32_t backends;          /* NPU_BACKEND_* bitmask */
	uint32_t flags;             /* NPU_CAP_* bitmask */
	uint32_t mdla_cores;
	uint32_t mvpu_cores;
	uint32_t max_wg_size;
	uint32_t max_io;
	uint32_t max_models;
};

/* Flags for struct npu_open_opts.flags */
#define NPU_OPT_DEEP_FUSION        (1u << 0)
#define NPU_OPT_LOW_LATENCY        (1u << 1)
#define NPU_OPT_DISALLOW_CPU       (1u << 2)
#define NPU_OPT_DISABLE_FP16       (1u << 3) /* FP16 for FP32 models is enabled by default */

enum npu_execution_priority {
	NPU_PRIO_DEFAULT = 0,
	NPU_PRIO_LOW     = 1,
	NPU_PRIO_MEDIUM  = 2,
	NPU_PRIO_HIGH    = 3,
};

enum npu_accel_mode {
	NPU_ACCEL_AUTO   = 0,
	NPU_ACCEL_NEURON = 1,
	NPU_ACCEL_CPU    = 2,
};

enum npu_edma_op {
	NPU_EDMA_COPY          = 0,
	NPU_EDMA_PAD           = 1,
	NPU_EDMA_ROTATE        = 2,
	NPU_EDMA_BAYER_TO_RGGB = 3,
};

struct npu_edma_desc {
	uint32_t op;         /* enum npu_edma_op */
	uint32_t width;
	uint32_t height;
	uint32_t src_stride; /* byte pitch, 0 selects the minimum */
	uint32_t dst_stride; /* byte pitch, 0 selects the minimum */
	uint32_t bpp;        /* bytes per pixel, or 10/12 input bits for Bayer */
	uint32_t rotation;   /* 0, 90, 180, 270 */
	uint32_t pad[4];     /* top, bottom, left, right */
};

struct npu_open_opts {
	uint32_t flags;             /* NPU_OPT_* bitmask */
	uint32_t accel_mode;        /* enum npu_accel_mode */
	uint32_t priority;          /* enum npu_execution_priority */
	uint32_t boost_hint;        /* 0 = default (100), 1..100 */
	uint32_t boost_duration_ms; /* 0 = unset */
	uint32_t warmup_runs;       /* 0 = unset */
	uint32_t exec_timeout_ms;   /* 0 = unset */
	uint32_t compile_timeout_ms;/* 0 = unset */
	uint32_t max_partitions;    /* 0 = unset */
	char     cache_dir[128];    /* optional absolute dir for TFLite compile cache */
	char     compile_opts[128]; /* optional compiler option string */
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
		uint64_t job_id; /* WAIT: session_id identifies the submitting session. */
	};
};

#ifdef __cplusplus
static_assert(sizeof(struct npu_cl_launch) <= NPU_MAX_NAME,
	      "npu_cl_launch must fit inside model_id slot");
static_assert(sizeof(struct npu_req) == 104,
	      "npu_req wire size must stay ABI-compatible");
#else
_Static_assert(sizeof(struct npu_cl_launch) <= NPU_MAX_NAME,
	       "npu_cl_launch must fit inside model_id slot");
_Static_assert(sizeof(struct npu_req) == 104,
	       "npu_req wire size must stay ABI-compatible");
#endif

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
	union {
		uint64_t exec_us;
		uint64_t job_id; /* SUBMIT */
	};
	union {
		struct npu_resp_info info;
		struct npu_caps      caps;
	} payload;
};

#endif /* NPU_MT6895_PROTO_H */
