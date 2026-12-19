/* SPDX-License-Identifier: MIT */
#ifndef NPUD_INTERNAL_H
#define NPUD_INTERNAL_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

#include "npu_proto.h"
#include "scheduler.h"

#define MAX_CLIENTS         32
#define MAX_SESSIONS        64
#define DEFAULT_WORKERS     2
#define DEFAULT_JOB_TIMEOUT_MS 60000u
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

struct model_entry {
	char     id[NPU_MAX_NAME];
	char     path[256];
	bool     is_tflite;
	bool     is_graph;
	bool     loading; /* protected by g_models_mu until the instance is published */
	bool     retiring;
	int      model_fd; /* immutable model retained for the instance lifetime */
	dev_t    source_dev;
	ino_t    source_ino;
	_Atomic int dmabuf_mode;
	char    *graph_json;
	uint32_t active_sessions;
	uint32_t active_jobs;
	uint64_t content_hash;
	uint64_t content_bytes;
	struct npu_open_opts opts;
	struct npu_option_status options;
	void    *rt;
	void    *tfl_delegate; /* only for a fully delegated static graph */
	uint32_t num_inputs;
	uint32_t num_outputs;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

struct session_entry {
	bool     in_use;
	bool     is_cl;
	int      client_idx;
	uint64_t id;
	size_t   model_idx;
	/* MVPU OpenCL resources (is_cl == true) */
	void    *cl_prog;
	void    *cl_kern;
};

struct npud_config {
	const char  *dma_heap;
	const char  *runtime_lib;
	const char  *tflite_lib;
	const char  *mvpu_lib;
	const char  *graph_lib;
	const char  *edma_lib;
	unsigned int workers;
	uint32_t job_timeout_ms;
	bool         enable_mvpu;
	bool         force_copy;
};

extern struct npud_config g_cfg;
extern pthread_mutex_t g_models_mu;
extern struct npu_scheduler *g_sched;
extern struct model_entry g_models[MAX_MODEL_INSTANCES];

/* The vendor OpenCL API has shared process-wide state. */
extern pthread_mutex_t g_mvpu_mu;

#define INFERENCE_FEATURES (NPU_CAP_ASYNC_SCHED | NPU_CAP_MULTI_OPTS_CACHE | \
			    NPU_CAP_EVENTFD | NPU_CAP_CANCEL | NPU_CAP_PROFILE)
#define INFERENCE_OPTIONS (NPU_OPT_NO_CACHE | NPU_OPT_PRIORITY | NPU_OPT_ACCEL_MODE)

struct npu_backend_caps neuron_caps(void);
struct npu_backend_caps tflite_caps(void);
struct npu_backend_caps graph_caps(void);
struct npu_backend_caps mvpu_caps(uint32_t *max_wg_size);
struct npu_backend_caps edma_caps(void);

/* Common helpers (ipc.c) */
int begin_options(struct npu_option_status *status, const struct npu_open_opts *opts,
		  struct npu_backend_caps caps);
int finish_options(struct npu_option_status *status, const struct npu_open_opts *opts);

void *must_sym(void *so, const char *name);
char *map_source(int fd, size_t len);
bool is_dmabuf(int fd);
bool vendor_build(const void *symbol, const uint8_t build_id[16]);
int alloc_dmabuf(size_t bytes);
void close_dmabuf_heap(void);
void sync_buf(int fd, uint64_t flags);
int map_dmabuf_tensors(const struct model_entry *m, const int *fds, size_t nfds,
		       void **mapped, size_t *map_len);
void unmap_dmabuf_tensors(size_t nfds, void **mapped, const size_t *map_len);

void init_resp(struct npu_resp *resp, int32_t status);
int send_resp(int cfd, uint32_t type, struct npu_resp *resp, const int *fds, size_t nfds);
int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds);
void fill_info(struct npu_resp_info *out, const struct session_entry *s,
	       const struct model_entry *m);

struct session_entry *find_session(int cidx, uint64_t sid);
struct session_entry *alloc_session_slot(int cidx);
void free_session_slot(struct session_entry *s);
enum file_match { FILE_MISS, FILE_CANDIDATE, FILE_SHARED };
enum file_match probe_file_model(struct session_entry *s, const struct stat *st,
				 bool immutable, bool tflite, const struct npu_open_opts *opts);
/* On a miss the caller owns *pending until publish_model(). */
int reserve_model(struct session_entry *s, bool tflite, char *json, uint64_t bytes,
		  uint64_t hash, const struct npu_open_opts *opts, struct model_entry **pending);
void publish_model(struct session_entry *s, struct model_entry *m, int status);
void put_model(size_t midx, bool job);
void release_session(struct session_entry *s);
void close_client_sessions(int cidx);
void release_all_models(void);

/* Backend: Neuron Runtime V2 (.dla) */
int neuron_load_model(struct model_entry *m, const struct npu_open_opts *opts);
int neuron_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out,
		     struct npu_profile *profile);
void neuron_release_model(struct model_entry *m);

/* Backend: Neuron TFLite (.tflite) */
bool tflite_init_import(void *so);
void *tflite_find_delegate(const struct model_entry *m);
bool tflite_invoke_imported(struct model_entry *m, const int *fds, size_t nfds,
			    int (*invoke)(void *), struct npu_profile *profile, int *rc);
void tflite_read_quantization(struct model_entry *m, uint32_t ni, uint32_t no);
bool tflite_has_suffix(const char *path);
bool tflite_has_adapter(void);
int tflite_load_model(struct model_entry *m, const struct npu_open_opts *opts);
int tflite_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out,
		     struct npu_profile *profile);
void tflite_release_model(struct model_entry *m);

/* Backend: MVPU OpenCL 1.2 + Batch */
void mvpu_handle_cl_build(int cidx, int cfd, const struct npu_req *req,
			  int *fds, size_t nfds);
void mvpu_handle_cl_run(int cidx, int cfd, const struct npu_req *req,
			int *fds, size_t nfds, uint64_t queue_us);
void mvpu_release_session(struct session_entry *s);
void mvpu_release_all(void);

/* Backend: Dynamic JSON Graph (Neuron C API) */
void graph_handle_open(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds);
int graph_run_model(struct model_entry *m, const int *fds, size_t nfds,
		    struct npu_profile *profile);
void graph_release_model(struct model_entry *m);
void graph_release_all(void);

/* Backend: Hardware EDMA (libapusys_edma.so) */
void edma_handle_run(int cfd, const struct npu_req *req, int *fds, size_t nfds, uint64_t queue_us);
void edma_release_all(void);

#endif /* NPUD_INTERNAL_H */
