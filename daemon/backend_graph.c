// SPDX-License-Identifier: MIT
/*
 * Dynamic graph backend via libneuron_graph_delegate.mtk.so (ANeuroPilotGraph_* C API).
 * Loads JSON-described computation graphs without ncc-tflite or TFLite FlatBuffers.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "npud_internal.h"

#define MAX_GRAPH_JSON_BYTES (2u * 1024u * 1024u)

struct graph_mem_fd {
	int      fd;
	uint32_t size;
};

struct graph_api {
	void *so;
	int  (*create_from_json)(void **graph, const char *json);
	int  (*set_input_datas)(void *graph, uint32_t count, const struct graph_mem_fd *datas);
	int  (*set_output_datas)(void *graph, uint32_t count, const struct graph_mem_fd *datas);
	int  (*invoke)(void *graph);
	void (*free_graph)(void *graph);
	void (*cache_graph)(bool enable);
};

static struct graph_api g_graph;

static int ensure_graph_loaded(void)
{
	if (g_graph.so)
		return NPU_OK;
	void *so = dlopen(g_cfg.graph_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.graph_lib, dlerror());
		return NPU_ERR_BACKEND;
	}
	g_graph.create_from_json = must_sym(so, "ANeuroPilotGraph_createFromJson");
	g_graph.set_input_datas  = must_sym(so, "ANeuroPilotGraph_setInputDatas");
	g_graph.set_output_datas = must_sym(so, "ANeuroPilotGraph_setOutputDatas");
	g_graph.invoke           = must_sym(so, "ANeuroPilotGraph_invoke");
	g_graph.free_graph       = must_sym(so, "ANeuroPilotGraph_free");
	g_graph.cache_graph      = dlsym(so, "ANeuroPilotGraph_cacheGraph");
	if (!g_graph.create_from_json || !g_graph.set_input_datas ||
	    !g_graph.set_output_datas || !g_graph.invoke || !g_graph.free_graph) {
		dlclose(so);
		memset(&g_graph, 0, sizeof(g_graph));
		return NPU_ERR_BACKEND;
	}
	g_graph.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_cfg.graph_lib);
	return NPU_OK;
}

void graph_handle_open(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = NULL;
	char *json = NULL;

	if (nfds != 1 || req->alloc_bytes == 0 || req->alloc_bytes > MAX_GRAPH_JSON_BYTES) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}
	int rc = ensure_graph_loaded();
	if (rc != NPU_OK) {
		init_resp(&resp, rc);
		goto done;
	}
	s = alloc_session_slot(cidx);
	if (!s) {
		init_resp(&resp, NPU_ERR_LIMIT);
		goto done;
	}
	size_t len = (size_t)req->alloc_bytes;
	json = malloc(len + 1);
	if (!json) {
		init_resp(&resp, NPU_ERR_NOMEM);
		goto done;
	}
	if (lseek(fds[0], 0, SEEK_SET) < 0) {
		init_resp(&resp, NPU_ERR_IO);
		goto done;
	}
	size_t off = 0;
	while (off < len) {
		ssize_t n = read(fds[0], json + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			init_resp(&resp, NPU_ERR_IO);
			goto done;
		}
		off += (size_t)n;
	}
	json[len] = '\0';

	if (g_graph.cache_graph)
		g_graph.cache_graph((req->flags & 1u) != 0);

	void *handle = NULL;
	int grc = g_graph.create_from_json(&handle, json);
	if (grc != 0 || !handle) {
		fprintf(stderr, "npud: ANeuroPilotGraph_createFromJson failed (%d)\n", grc);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto done;
	}

	s->is_graph = true;
	s->graph_handle = handle;
	init_resp(&resp, NPU_OK);
	resp.payload.info.session_id = s->id;
	resp.payload.info.dmabuf_direct = 1;

done:
	if (s && resp.status != NPU_OK)
		free_session_slot(s);
	free(json);
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

void graph_handle_run(int cidx, int cfd, const struct npu_req *req,
		      int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || !s->is_graph || !s->graph_handle) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto done;
	}
	uint32_t nin = req->num_inputs;
	uint32_t nout = req->num_outputs;
	if (!nin || !nout || nin > NPU_MAX_IO || nout > NPU_MAX_IO ||
	    nfds != (size_t)(nin + nout)) {
		init_resp(&resp, NPU_ERR_FDS);
		goto done;
	}

	struct graph_mem_fd in_d[NPU_MAX_IO] = {0};
	struct graph_mem_fd out_d[NPU_MAX_IO] = {0};
	for (uint32_t i = 0; i < nin; i++) {
		off_t sz = lseek(fds[i], 0, SEEK_END);
		if (sz <= 0 || (uint64_t)sz > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto done;
		}
		in_d[i].fd = fds[i];
		in_d[i].size = (uint32_t)sz;
	}
	for (uint32_t i = 0; i < nout; i++) {
		off_t sz = lseek(fds[nin + i], 0, SEEK_END);
		if (sz <= 0 || (uint64_t)sz > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto done;
		}
		out_d[i].fd = fds[nin + i];
		out_d[i].size = (uint32_t)sz;
	}

	uint64_t t0 = now_us();
	int rc = g_graph.set_input_datas(s->graph_handle, nin, in_d);
	if (rc == 0)
		rc = g_graph.set_output_datas(s->graph_handle, nout, out_d);
	if (rc == 0)
		rc = g_graph.invoke(s->graph_handle);
	uint64_t elapsed = now_us() - t0;

	if (rc != 0) {
		fprintf(stderr, "npud: ANeuroPilotGraph run failed (%d)\n", rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}

done:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

void graph_release_session(struct session_entry *s)
{
	if (s->graph_handle && g_graph.free_graph) {
		g_graph.free_graph(s->graph_handle);
		s->graph_handle = NULL;
	}
}

void graph_release_all(void)
{
	if (g_graph.so) {
		dlclose(g_graph.so);
		memset(&g_graph, 0, sizeof(g_graph));
	}
}
