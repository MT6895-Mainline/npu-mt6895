/* SPDX-License-Identifier: MIT */
#ifndef NPUD_INTERNAL_H
#define NPUD_INTERNAL_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include <sys/types.h>

#include "common.h"
#include "scheduler.h"

#define MAX_MODEL_INSTANCES NPU_SCHED_RESOURCES
#define DEFAULT_WORKERS     2
#define DEFAULT_JOB_TIMEOUT_MS 60000u
#define MAX_JOB_TIMEOUT_MS 300000u
#define MAX_JOBS            64
/* EDMA descriptors encode the whole span in a 32-bit address space. */
static inline bool edma_iova32(uint64_t addr, uint64_t bytes, uint32_t *out)
{
	if (!addr || !bytes || addr > UINT32_MAX || bytes > (1ULL << 32) - addr)
		return false;
	*out = (uint32_t)addr;
	return true;
}

/* Only vendor QoS APIs use this scale. The scheduler uses NPU_PRIO_*. */
static inline uint8_t vendor_priority(uint32_t priority)
{
	switch (priority) {
	case NPU_PRIO_LOW:  return 90;
	case NPU_PRIO_HIGH: return 110;
	default:            return 100;
	}
}

struct model_instance;

struct model_ops {
	uint32_t backend;
	int (*run)(struct model_instance *model, const int *fds, size_t nfds,
		   struct npu_profile *profile);
	void (*destroy)(struct model_instance *model);
};

/* First member of each backend's private instance. The registry, sessions
 * and jobs only need this common interface. */
struct model_instance {
	const struct model_ops *ops;
	size_t slot;
	_Atomic uint32_t dmabuf_mode;
	struct npu_option_status options;
	uint32_t num_inputs;
	uint32_t num_outputs;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

struct inference_session {
	struct session owner;
	struct model_instance *model;
};

/* Immutable while visible in the registry. A pinned mapping allows exact
 * content comparison. Only sealed files may supply an inode shortcut. */
struct model_key {
	uint64_t bytes, hash;
	const void *content;
	dev_t device;
	ino_t inode;
	struct npu_open_opts opts;
};

struct npud_config {
	const char  *dma_heap;
	const char  *runtime_lib;
	const char  *graph_lib;
	const char  *edma_lib;
	unsigned int workers;
	uint32_t job_timeout_ms;
	bool         force_copy;
};

extern struct npud_config g_cfg;
extern struct npu_scheduler *g_sched;

#define INFERENCE_FEATURES (NPU_CAP_ASYNC_SCHED | NPU_CAP_MULTI_OPTS_CACHE | \
			    NPU_CAP_EVENTFD | NPU_CAP_CANCEL | NPU_CAP_PROFILE)
#define INFERENCE_OPTIONS (NPU_OPT_NO_CACHE | NPU_OPT_PRIORITY)

struct npu_backend_caps neuron_caps(void);
struct npu_backend_caps graph_caps(void);
struct npu_backend_caps edma_caps(void);

/* Inference helpers (inference.c) */
int begin_options(struct npu_option_status *status, const struct npu_open_opts *opts,
		  struct npu_backend_caps caps);
int finish_options(struct npu_option_status *status, const struct npu_open_opts *opts);

int alloc_dmabuf(size_t bytes);
void close_dmabuf_heap(void);
int map_dmabuf_tensors(const struct model_instance *m, const int *fds, size_t nfds,
		       void **mapped, size_t *map_len);
void unmap_dmabuf_tensors(size_t nfds, void **mapped, const size_t *map_len);
void fill_info(struct npu_resp_info *out, const struct inference_session *s);

struct inference_session *find_session(int cidx, uint64_t sid);
struct inference_session *alloc_session_slot(int cidx);
void release_session(struct inference_session *s);
void close_client_sessions(int cidx);

static inline uint64_t npu_hash_init(void)
{
	return 14695981039346656037ULL;
}

static inline uint64_t npu_hash_update(uint64_t h, const void *data, size_t len)
{
	const uint8_t *p = (const uint8_t *)data;
	for (size_t i = 0; i < len; i++) {
		h ^= (uint64_t)p[i];
		h *= 1099511628211ULL;
	}
	return h;
}

static inline uint64_t npu_hash_bytes(const void *data, size_t len)
{
	return npu_hash_update(npu_hash_init(), data, len);
}

struct model_slot;
enum file_match { FILE_MISS, FILE_CANDIDATE, FILE_SHARED };
enum file_match probe_file_model(struct inference_session *s, const struct model_ops *ops,
				 const struct model_key *key);
/* On a miss the loader must publish the new instance or NULL on failure. */
int reserve_model(struct inference_session *s, const struct model_ops *ops,
		  const struct model_key *key, struct model_slot **pending);
void publish_model(struct inference_session *s, struct model_slot *slot, struct model_instance *m);
void retain_model(struct model_instance *m);
void put_model(struct model_instance *m);

int dla_open(struct inference_session *s, int fd, const struct npu_open_opts *opts);
int graph_compile_json(struct inference_session *s, int fd, size_t len,
		       const struct npu_open_opts *opts);
void graph_release_all(void);

/* Backend: Hardware EDMA (libapusys_edma.so) */
struct edma_job {
	struct npu_edma_desc desc;
	int src, dst;
};

int edma_run(void *arg, struct npu_profile *profile);
void edma_release_all(void);

#endif /* NPUD_INTERNAL_H */
