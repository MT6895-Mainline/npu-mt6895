/* SPDX-License-Identifier: MIT */
#ifndef NPUD_INTERNAL_H
#define NPUD_INTERNAL_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "npu_proto.h"
#include "scheduler.h"

#define MAX_CLIENTS         32
#define MAX_SESSIONS        64
#define MAX_MODEL_INSTANCES 64
#define MAX_JOBS            64
#define MAX_OPEN_FD_BYTES   (128u * 1024u * 1024u)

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
	pthread_mutex_t mu;
	char     id[NPU_MAX_NAME];
	char     path[256];
	bool     is_tflite;
	bool     is_graph;
	bool     loading; /* protected by g_models_mu until the instance is published */
	bool     is_ephemeral; /* created from npu_open_fd; unlink path on release */
	bool     has_opts;
	uint32_t active_sessions;
	uint32_t active_jobs;
	uint64_t content_hash;
	uint64_t content_bytes;
	uint64_t opts_hash;
	struct npu_open_opts opts;
	void    *rt;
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
	bool         enable_mvpu;
	bool         force_copy;
};

extern struct npud_config g_cfg;
extern pthread_mutex_t g_models_mu;
extern struct npu_scheduler *g_sched;
extern struct model_entry g_models[MAX_MODEL_INSTANCES];
extern _Atomic int g_dmabuf_mode;

/* The vendor OpenCL and graph APIs have shared process-wide state. */
extern pthread_mutex_t g_mvpu_mu;
extern pthread_mutex_t g_graph_mu;

/* Common helpers (ipc.c) */
uint64_t now_us(void);
void *must_sym(void *so, const char *name);
int alloc_dmabuf(size_t bytes);
void close_dmabuf_heap(void);
void sync_buf(int fd, uint64_t flags);
int map_dmabuf_tensors(const struct model_entry *m, const int *fds, size_t nfds,
		       void **mapped, size_t *map_len);
void unmap_dmabuf_tensors(size_t nfds, void **mapped, const size_t *map_len);

void init_resp(struct npu_resp *resp, int32_t status);
int send_resp(int cfd, const struct npu_resp *resp, const int *fds, size_t nfds);
int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds);
void fill_info(struct npu_resp_info *out, const struct session_entry *s,
	       const struct model_entry *m);

struct session_entry *find_session(int cidx, uint64_t sid);
struct session_entry *alloc_session_slot(int cidx);
void free_session_slot(struct session_entry *s);
void release_model_if_unused_locked(size_t midx);
void release_session(struct session_entry *s);
void close_client_sessions(int cidx);
void release_all_models(void);

/* Backend: Neuron Runtime V2 (.dla) */
int neuron_load_model(struct model_entry *m, const struct npu_open_opts *opts);
int neuron_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out);
void neuron_release_model(struct model_entry *m);

/* Backend: Neuron TFLite (.tflite) */
bool tflite_has_suffix(const char *path);
bool tflite_has_adapter(void);
int tflite_load_model(struct model_entry *m, const struct npu_open_opts *opts);
int tflite_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out);
void tflite_release_model(struct model_entry *m);

/* Backend: MVPU OpenCL 1.2 + Batch */
void mvpu_handle_cl_build(int cidx, int cfd, const struct npu_req *req,
			  int *fds, size_t nfds);
void mvpu_handle_cl_run(int cidx, int cfd, const struct npu_req *req,
			int *fds, size_t nfds);
void mvpu_handle_cl_batch_run(int cidx, int cfd, const struct npu_req *req,
			      int *fds, size_t nfds);
void mvpu_release_session(struct session_entry *s);
void mvpu_release_all(void);

/* Backend: Dynamic JSON Graph (Neuron C API) */
void graph_handle_open(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds);
int graph_run_model(struct model_entry *m, const int *fds, size_t nfds);
void graph_release_model(struct model_entry *m);
void graph_release_all(void);

/* Backend: Hardware EDMA (libapusys_edma.so) */
void edma_handle_run(int cfd, const struct npu_req *req, int *fds, size_t nfds);
void edma_release_all(void);

#endif /* NPUD_INTERNAL_H */
