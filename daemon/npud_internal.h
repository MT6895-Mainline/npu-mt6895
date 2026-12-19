/* SPDX-License-Identifier: MIT */
#ifndef NPUD_INTERNAL_H
#define NPUD_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "npu_proto.h"

#define MAX_CLIENTS  32
#define MAX_SESSIONS 64

struct model_entry {
	char     id[NPU_MAX_NAME];
	char     path[256];
	bool     is_tflite;
	void    *rt;
	uint32_t num_inputs;
	uint32_t num_outputs;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

struct session_entry {
	bool     in_use;
	bool     is_stream;
	bool     is_cl;
	int      client_idx;
	uint64_t id;
	size_t   model_idx;
	/* Persistent stream resources (is_stream == true) */
	int      stream_fd[2];
	void    *stream_mem[2];
	void    *stream_exec;
	/* MVPU OpenCL resources (is_cl == true) */
	void    *cl_prog;
	void    *cl_kern;
};

struct npud_config {
	const char  *dma_heap;
	const char  *runtime_lib;
	const char  *tflite_lib;
	const char  *adapter_lib;
	const char  *mvpu_lib;
	bool         enable_mvpu;
	bool         force_copy;
};

extern struct npud_config g_cfg;
extern struct model_entry g_models[NPU_MAX_MODELS];
extern size_t g_num_models;
extern struct session_entry g_sessions[MAX_SESSIONS];
extern uint64_t g_next_session;
extern int g_dmabuf_mode;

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

int load_manifest(const char *path);
struct session_entry *find_session(int cidx, uint64_t sid);
struct session_entry *alloc_session_slot(void);
void release_session(struct session_entry *s);
void close_client_sessions(int cidx);
void release_all_models(void);

/* Backend: Neuron Runtime V2 (.dla) */
int neuron_load_model(struct model_entry *m);
int neuron_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out);
void neuron_release_model(struct model_entry *m);

/* Backend: Neuron TFLite (.tflite) */
bool tflite_has_suffix(const char *path);
int tflite_load_model(struct model_entry *m);
int tflite_run_model(struct model_entry *m, const int *fds, size_t nfds,
		     void **mapped, size_t *map_len, int *status_out);
void tflite_release_model(struct model_entry *m);

/* Backend: Neuron Adapter (rubens-preview-nr persistent stream) */
void adapter_handle_stream_open(int cidx, int cfd, const struct npu_req *req);
void adapter_handle_stream_run(int cidx, int cfd, const struct npu_req *req);
void adapter_release_session(struct session_entry *s);
void adapter_release_all(void);

/* Backend: MVPU OpenCL 1.2 */
void mvpu_handle_cl_build(int cidx, int cfd, const struct npu_req *req,
			  int *fds, size_t nfds);
void mvpu_handle_cl_run(int cidx, int cfd, const struct npu_req *req,
			int *fds, size_t nfds);
void mvpu_release_session(struct session_entry *s);
void mvpu_release_all(void);

#endif /* NPUD_INTERNAL_H */
