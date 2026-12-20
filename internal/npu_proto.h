/* SPDX-License-Identifier: MIT */
#ifndef NPU_MT6895_PROTO_H
#define NPU_MT6895_PROTO_H

#include <stddef.h>
#include <string.h>
#include "npu_types.h"

#define NPU_PROTO_MAGIC      0x524e5055u /* "RNPU" */
#define NPU_PROTO_VERSION    7u
#define NPU_MAX_GRAPH_JSON_BYTES (2u * 1024u * 1024u)
#define NPU_IMMUTABLE_SEALS  (F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK)

/* The server sends admission status before the client sends its first RPC. */
struct npu_greeting {
	uint32_t magic;
	uint32_t version;
	int32_t status;
};

enum npu_msg_type {
	NPU_MSG_INFO          = 1,
	NPU_MSG_ALLOC         = 2,
	NPU_MSG_RUN           = 3,
	NPU_MSG_CLOSE         = 4,
	NPU_MSG_CL_BUILD      = 5, /* Compiles OpenCL C source fd into MVPU kernel session */
	NPU_MSG_CL_RUN        = 6, /* Launches MVPU OpenCL kernel session with DMA-BUF args */
	NPU_MSG_CAPS          = 7, /* Returns struct npu_caps */
	NPU_MSG_DLA_OPEN      = 8, /* One DLA fd and optional inline options */
	NPU_MSG_SUBMIT        = 9, /* Async enqueue of inference job returning job_id */
	NPU_MSG_WAIT          = 10,/* Waits for async job_id with optional timeout_ms */
	NPU_MSG_GRAPH_COMPILE = 11,/* Compiles a graph from JSON memfd */
	NPU_MSG_EDMA_RUN      = 12,/* Inline descriptor and two DMA-BUF fds */
	NPU_MSG_CANCEL        = 13,
};

/* DLA_OPEN and GRAPH_COMPILE carry the same fixed-width options.
 * flags is zero for defaults or sizeof(struct npu_open_opts). */
static inline uint32_t npu_requested_opts(const struct npu_open_opts *o)
{
	return o->flags |
	       (o->priority ? NPU_OPT_PRIORITY : 0) |
	       (o->boost_hint ? NPU_OPT_BOOST_HINT : 0) |
	       (o->compile_opts[0] ? NPU_OPT_COMPILE_OPTS : 0);
}

static inline int npu_validate_opts(const struct npu_open_opts *opts)
{
	const uint32_t flags = NPU_OPT_NO_CACHE | NPU_OPT_LOW_LATENCY;
	if ((opts->flags & ~flags) || (opts->required & ~npu_requested_opts(opts)) ||
	    opts->priority > NPU_PRIO_HIGH || opts->boost_hint > 100 ||
	    !memchr(opts->compile_opts, 0, sizeof(opts->compile_opts)))
		return NPU_ERR_PROTO;
	return NPU_OK;
}

struct npu_cl_launch {
	uint32_t gsz[3];                      /* Global work size (1D/2D/3D) */
	uint32_t scalars[NPU_CL_MAX_SCALARS]; /* Trailing 32-bit scalar kernel args */
	uint32_t buf_modes;                   /* 2 bits per buffer fd (NPU_CL_BUF_*) */
	uint32_t repeat;
	struct {
		uint64_t offset, bytes;
	} ranges[NPU_MAX_IO];
};

struct npu_req {
	uint32_t magic;
	uint32_t version;
	uint32_t type;       /* enum npu_msg_type */
	uint32_t flags;      /* options length, work_dim, eventfd request or infinite wait */
	uint64_t session_id;
	uint64_t alloc_bytes;/* payload length, allocation size or WAIT timeout */
	union {
		struct { uint32_t num_inputs, num_outputs; };
		struct { uint32_t num_buffers, num_scalars; };
	};
	union {
		char kernel_name[NPU_MAX_NAME];
		struct npu_cl_launch cl;
		struct npu_open_opts opts;
		struct npu_edma_desc edma;
		uint64_t job_id; /* WAIT: session_id identifies the submitting session. */
	};
};

struct npu_resp_info {
	uint64_t session_id;
	uint32_t num_inputs;
	uint32_t num_outputs;
	uint32_t dmabuf_mode;
	uint32_t backend;
	uint32_t requested;
	uint32_t applied;
	uint32_t ignored;
	uint32_t vendor_priority;
	struct npu_open_opts effective;
	struct npu_tensor_desc tensors[NPU_MAX_IO * 2]; /* inputs followed by outputs */
};

struct npu_resp {
	uint32_t magic;
	uint32_t version;
	int32_t  status;     /* enum npu_status */
	uint32_t type;
	union {
		struct npu_profile   profile;
		uint64_t             kernel_id;
		uint64_t             job_id;
		struct npu_resp_info info;
		struct npu_caps      caps;
	};
};

/* SOCK_SEQPACKET frames the payload. Validate its exact length on both ends
 * before reading any optional fields. The structs are receive capacities. */
#define NPU_REQ_HEADER  offsetof(struct npu_req, kernel_name)
#define NPU_RESP_HEADER offsetof(struct npu_resp, profile)
#define NPU_OPEN_RESULT offsetof(struct npu_resp_info, dmabuf_mode)
#define NPU_INFO_BASE   offsetof(struct npu_resp_info, tensors)

static inline size_t npu_req_bytes(const struct npu_req *r)
{
	size_t len = NPU_REQ_HEADER;
	switch (r->type) {
	case NPU_MSG_DLA_OPEN:
	case NPU_MSG_GRAPH_COMPILE: return len + (r->flags ? sizeof(r->opts) : 0);
	case NPU_MSG_CL_BUILD:   return len + sizeof(r->kernel_name);
	case NPU_MSG_CL_RUN:
		if (r->num_buffers > NPU_MAX_IO)
			return 0;
		return len + offsetof(struct npu_cl_launch, ranges) +
		       r->num_buffers * sizeof(r->cl.ranges[0]);
	case NPU_MSG_EDMA_RUN:   return len + sizeof(r->edma);
	case NPU_MSG_WAIT:
	case NPU_MSG_CANCEL:     return len + sizeof(r->job_id);
	default:                 return len;
	}
}

static inline size_t npu_resp_bytes(const struct npu_resp *r, size_t available)
{
	if (available < NPU_RESP_HEADER)
		return 0;
	size_t len = NPU_RESP_HEADER;
	if (r->status != NPU_OK) {
		if (r->type == NPU_MSG_RUN && r->status == NPU_ERR_TIMEOUT)
			len += sizeof(r->job_id);
		return len;
	}
	switch (r->type) {
	case NPU_MSG_INFO:
		if (available < len + NPU_INFO_BASE || r->info.num_inputs > NPU_MAX_IO ||
		    r->info.num_outputs > NPU_MAX_IO)
			return 0;
		return len + NPU_INFO_BASE +
		       (r->info.num_inputs + r->info.num_outputs) * sizeof(r->info.tensors[0]);
	case NPU_MSG_DLA_OPEN:
	case NPU_MSG_GRAPH_COMPILE: return len + NPU_OPEN_RESULT;
	case NPU_MSG_CL_BUILD:   return len + sizeof(r->kernel_id);
	case NPU_MSG_CAPS:       return len + sizeof(r->caps);
	case NPU_MSG_SUBMIT:     return len + sizeof(r->job_id);
	case NPU_MSG_RUN:
	case NPU_MSG_WAIT:
	case NPU_MSG_CL_RUN:
	case NPU_MSG_EDMA_RUN:   return len + sizeof(r->profile);
	default:                 return len;
	}
}

/* Client, npud and mvpud must agree on these layouts. */
_Static_assert(sizeof(struct npu_req) == 352, "request");
_Static_assert(sizeof(struct npu_resp) == 3784, "response");
_Static_assert(sizeof(struct npu_caps) == 92, "capabilities");
_Static_assert(sizeof(struct npu_tensor_desc) == 112, "tensor descriptor");
_Static_assert(sizeof(struct npu_edma_desc) == 44, "EDMA descriptor");
_Static_assert(sizeof(struct npu_open_opts) == 144, "open options");
_Static_assert(offsetof(struct npu_open_opts, compile_opts) == 16, "compiler options");

#endif /* NPU_MT6895_PROTO_H */
