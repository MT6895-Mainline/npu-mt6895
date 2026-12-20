/* SPDX-License-Identifier: MIT */
#ifndef NPU_MT6895_TYPES_H
#define NPU_MT6895_TYPES_H

#include <stdint.h>

#define NPU_DEFAULT_SOCK     "/run/npu-mt6895/npu.sock"
#define NPU_DEFAULT_MVPU_SOCK "/run/npu-mt6895/mvpu.sock"
#define NPU_MAX_NAME         64u
#define NPU_MAX_IO           16u
#define NPU_MAX_DIMS         8u
#define NPU_MAX_TENSOR_BYTES (256u * 1024u * 1024u)
#define NPU_MAX_MODEL_BYTES  (256u * 1024u * 1024u)
#define NPU_MAX_WARMUP_RUNS  32u
#define NPU_MAX_BOOST_MS     60000u
#define NPU_MAX_EXEC_MS      60000u
#define NPU_MAX_COMPILE_MS   300000u
#define NPU_MAX_PARTITIONS   1024u
#define NPU_CACHE_DIR        "/tmp/npu-mt6895"
#define NPU_CL_MAX_SRC       (64u * 1024u)
#define NPU_CL_MAX_SCALARS   8u

/* Buffer direction bits in buf_modes (2 bits per buffer). */
#define NPU_CL_BUF_READ      1u
#define NPU_CL_BUF_WRITE     2u
#define NPU_CL_BUF_RW        3u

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
	NPU_ERR_UNSUPPORTED     = -11,
	NPU_ERR_CANCELED        = -12,
	NPU_ERR_ALREADY_DONE    = -13,
	NPU_ERR_EXPIRED         = -14,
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

/* Fields without a validity bit must not be inferred from zero values. */
#define NPU_TENSOR_SHAPE         (1u << 0)
#define NPU_TENSOR_DTYPE         (1u << 1)
#define NPU_TENSOR_LAYOUT        (1u << 2)
#define NPU_TENSOR_QUANTIZATION  (1u << 3)
#define NPU_TENSOR_PADDED_BYTES  (1u << 4)
#define NPU_TENSOR_PADDED_SHAPE  (1u << 5)
#define NPU_TENSOR_RANK          (1u << 6)

struct npu_tensor_desc {
	uint64_t bytes;        /* logical I/O size, always available */
	uint64_t padded_bytes; /* backend storage, independent of logical I/O */
	uint32_t padded_dims[NPU_MAX_DIMS];
	uint32_t rank;
	uint32_t dims[NPU_MAX_DIMS];
	uint32_t dtype;      /* enum npu_dtype */
	uint32_t layout;     /* enum npu_layout */
	float    scale;
	int32_t  zero_point;
	uint32_t flags;      /* NPU_TENSOR_* */
	uint32_t reserved;
};

/* Required capacity of the fd. The logical payload remains desc->bytes. */
static inline uint64_t npu_tensor_storage_bytes(const struct npu_tensor_desc *desc)
{
	return (desc->flags & NPU_TENSOR_PADDED_BYTES) && desc->padded_bytes > desc->bytes
	       ? desc->padded_bytes : desc->bytes;
}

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

#define NPU_CAP_PROFILE            (1u << 5)
#define NPU_CAP_EVENTFD            (1u << 6)
#define NPU_CAP_CANCEL             (1u << 7)
#define NPU_CAP_CPU                (1u << 8)
#define NPU_CAP_NEURON             (1u << 9)

struct npu_backend_caps {
	uint32_t flags;     /* NPU_CAP_* */
	uint32_t options;   /* supported NPU_OPT_* settings */
	uint32_t metadata;  /* potentially available NPU_TENSOR_* fields */
};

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
	uint32_t max_models;        /* live model instances */
	uint32_t max_sessions;      /* open handles across all connections */
	uint32_t max_jobs;          /* queued, running and uncollected jobs */
	uint32_t max_workers;       /* simultaneous scheduled inferences */
	struct npu_backend_caps dla, tflite, graph, mvpu, edma;
};

/* Flags for struct npu_open_opts.flags */
#define NPU_OPT_DEEP_FUSION        (1u << 0)
#define NPU_OPT_LOW_LATENCY        (1u << 1)
#define NPU_OPT_DISALLOW_CPU       (1u << 2)
#define NPU_OPT_DISABLE_FP16       (1u << 3) /* FP16 for FP32 models is enabled by default */

#define NPU_OPT_NO_CACHE           (1u << 4) /* private live instance */

/* Additional bits for capabilities, required settings and option status.
 * The associated npu_open_opts field requests each setting. */
#define NPU_OPT_ACCEL_MODE         (1u << 5)
#define NPU_OPT_PRIORITY           (1u << 6)
#define NPU_OPT_BOOST_HINT         (1u << 7)
#define NPU_OPT_BOOST_DURATION     (1u << 8)
#define NPU_OPT_WARMUP_RUNS        (1u << 9)
#define NPU_OPT_EXEC_TIMEOUT       (1u << 10)
#define NPU_OPT_COMPILE_TIMEOUT    (1u << 11)
#define NPU_OPT_MAX_PARTITIONS     (1u << 12)
#define NPU_OPT_CACHE_DIR          (1u << 13)
#define NPU_OPT_COMPILE_OPTS       (1u << 14)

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
	uint32_t flags;             /* boolean NPU_OPT_* settings */
	uint32_t required;          /* requested settings that must succeed */
	uint32_t accel_mode;        /* enum npu_accel_mode */
	uint32_t priority;          /* enum npu_execution_priority */
	uint32_t boost_hint;        /* 0 = default (100), 1..100 */
	uint32_t boost_duration_ms; /* 0 = unset */
	uint32_t warmup_runs;       /* 0 = unset */
	uint32_t exec_timeout_ms;   /* 0 = unset */
	uint32_t compile_timeout_ms;/* 0 = unset */
	uint32_t max_partitions;    /* 0 = unset */
	char     cache_dir[128];    /* empty or NPU_CACHE_DIR */
	char     compile_opts[128]; /* optional compiler option string */
};

typedef struct npu_ctx npu_ctx;
typedef struct npu_session npu_session;

enum npu_dmabuf_mode {
	NPU_DMABUF_UNKNOWN = 0, /* DLA has not probed DMA-BUF support yet */
	NPU_DMABUF_DIRECT  = 1, /* runtime accepts DMA-BUF fds */
	NPU_DMABUF_COPY    = 2, /* CPU-mapped buffers */
};

struct npu_option_status {
	uint32_t requested;   /* NPU_OPT_* */
	uint32_t applied;     /* scheduler or vendor accepted the setting */
	uint32_t ignored;     /* optional settings not applied */
	uint32_t vendor_priority; /* accepted vendor QoS value, zero if unconfirmed */
	struct npu_open_opts effective; /* accepted settings and resolved runtime defaults */
};

#define NPU_PROFILE_QUEUE     (1u << 0)
#define NPU_PROFILE_TRANSFER  (1u << 1)
#define NPU_PROFILE_EXEC      (1u << 2)
#define NPU_PROFILE_DIRECT    (1u << 3) /* all I/O passed to the backend by FD */

struct npu_profile {
	uint64_t queue_us;
	uint64_t transfer_us;
	uint64_t exec_us;
	uint32_t flags;       /* measured NPU_PROFILE_* intervals */
	uint32_t reserved;
};

struct npu_cl_buffer_arg {
	int fd;
	uint32_t mode;        /* NPU_CL_BUF_READ, WRITE or RW */
	uint64_t offset;      /* first byte visible to the kernel */
	uint64_t bytes;       /* required, nonzero logical length */
};

struct npu_cl_launch_desc {
	uint32_t work_dim;
	uint32_t gsz[3];
	uint32_t num_buffers;
	struct npu_cl_buffer_arg buffers[NPU_MAX_IO];
	uint32_t num_scalars;
	uint32_t scalars[NPU_CL_MAX_SCALARS];
	uint32_t repeat;      /* 0 or 1 for one launch, 2..255 for native Batch */
};

struct npu_model_info {
	uint32_t num_inputs;
	uint32_t num_outputs;
	uint32_t dmabuf_mode; /* enum npu_dmabuf_mode */
	uint32_t backend;     /* one NPU_BACKEND_* bit */
	struct npu_option_status options;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

#endif /* NPU_MT6895_TYPES_H */
