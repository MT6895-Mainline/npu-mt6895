// SPDX-License-Identifier: MIT
/*
 * Common IPC, DMA-BUF, manifest, and session helpers for npud.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "npud_internal.h"

struct model_entry g_models[NPU_MAX_MODELS];
size_t g_num_models;
struct session_entry g_sessions[MAX_SESSIONS];
uint64_t g_next_session = 1;
static int g_heap_fd = -1;

uint64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

void *must_sym(void *so, const char *name)
{
	void *fn = dlsym(so, name);
	if (!fn)
		fprintf(stderr, "npud: missing %s (%s)\n", name, dlerror());
	return fn;
}

int alloc_dmabuf(size_t bytes)
{
	if (g_heap_fd < 0) {
		g_heap_fd = open(g_cfg.dma_heap, O_RDONLY | O_CLOEXEC);
		if (g_heap_fd < 0) {
			fprintf(stderr, "npud: open %s failed: %m\n", g_cfg.dma_heap);
			return -1;
		}
	}
	struct dma_heap_allocation_data data = {
		.len = bytes,
		.fd_flags = O_RDWR | O_CLOEXEC,
	};
	if (ioctl(g_heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) != 0) {
		fprintf(stderr, "npud: DMA_HEAP_IOCTL_ALLOC(%zu) failed: %m\n", bytes);
		return -1;
	}
	return (int)data.fd;
}

void close_dmabuf_heap(void)
{
	if (g_heap_fd >= 0) {
		close(g_heap_fd);
		g_heap_fd = -1;
	}
}

void sync_buf(int fd, uint64_t flags)
{
	struct dma_buf_sync sync = { .flags = flags };
	while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) != 0 && errno == EINTR)
		;
}

int map_dmabuf_tensors(const struct model_entry *m, const int *fds, size_t nfds,
		       void **mapped, size_t *map_len)
{
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i])
			continue;
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		size_t expected = (size_t)(is_in ? m->inputs[idx].bytes : m->outputs[idx].bytes);
		void *p = mmap(NULL, expected, PROT_READ | PROT_WRITE, MAP_SHARED, fds[i], 0);
		if (p == MAP_FAILED)
			return -1;
		mapped[i] = p;
		map_len[i] = expected;
	}
	return 0;
}

void unmap_dmabuf_tensors(size_t nfds, void **mapped, const size_t *map_len)
{
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i]) {
			munmap(mapped[i], map_len[i]);
			mapped[i] = NULL;
		}
	}
}

void init_resp(struct npu_resp *resp, int32_t status)
{
	memset(resp, 0, sizeof(*resp));
	resp->magic = NPU_PROTO_MAGIC;
	resp->version = NPU_PROTO_VERSION;
	resp->status = status;
}

int send_resp(int cfd, const struct npu_resp *resp, const int *fds, size_t nfds)
{
	struct iovec iov = { .iov_base = (void *)resp, .iov_len = sizeof(*resp) };
	struct msghdr msg = { .msg_iov = &iov, .msg_iovlen = 1 };
	char cbuf[CMSG_SPACE(sizeof(int) * 4)];

	if (nfds > 0) {
		if (nfds > 4)
			return -1;
		memset(cbuf, 0, sizeof(cbuf));
		msg.msg_control = cbuf;
		msg.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
		struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
		cmsg->cmsg_level = SOL_SOCKET;
		cmsg->cmsg_type = SCM_RIGHTS;
		cmsg->cmsg_len = CMSG_LEN(sizeof(int) * nfds);
		memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * nfds);
	}
	ssize_t n;
	do {
		n = sendmsg(cfd, &msg, MSG_NOSIGNAL);
	} while (n < 0 && errno == EINTR);
	return n == (ssize_t)sizeof(*resp) ? 0 : -1;
}

int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds)
{
	struct iovec iov = { .iov_base = req, .iov_len = sizeof(*req) };
	char cbuf[CMSG_SPACE(sizeof(int) * (NPU_MAX_IO * 2))];
	struct msghdr msg = {
		.msg_iov = &iov,
		.msg_iovlen = 1,
		.msg_control = cbuf,
		.msg_controllen = sizeof(cbuf),
	};
	*nfds = 0;

	ssize_t n;
	do {
		n = recvmsg(cfd, &msg, MSG_CMSG_CLOEXEC);
	} while (n < 0 && errno == EINTR);
	if (n <= 0)
		return n == 0 ? 0 : -1;

	size_t got_fds = 0;
	for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
		if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
			size_t cnt = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
			const int *in = (const int *)CMSG_DATA(cmsg);
			for (size_t i = 0; i < cnt; i++) {
				if (got_fds < NPU_MAX_IO * 2)
					fds[got_fds++] = in[i];
				else
					close(in[i]);
			}
		}
	}
	*nfds = got_fds;

	if ((msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) || n != (ssize_t)sizeof(*req)) {
		for (size_t i = 0; i < got_fds; i++)
			close(fds[i]);
		*nfds = 0;
		return -2;
	}
	return 1;
}

void fill_info(struct npu_resp_info *out, const struct session_entry *s,
	       const struct model_entry *m)
{
	memset(out, 0, sizeof(*out));
	out->session_id = s->id;
	if (s->is_stream) {
		out->num_inputs = 1;
		out->num_outputs = 1;
		out->dmabuf_direct = 1;
		out->inputs[0].bytes = NPU_NR_BYTES;
		out->outputs[0].bytes = NPU_NR_BYTES;
		return;
	}
	out->num_inputs = m->num_inputs;
	out->num_outputs = m->num_outputs;
	out->dmabuf_direct = m->is_tflite ? 0u : ((g_dmabuf_mode >= 1) ? 1u : 0u);
	for (uint32_t i = 0; i < m->num_inputs; i++)
		out->inputs[i] = m->inputs[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out->outputs[i] = m->outputs[i];
}

int load_manifest(const char *path)
{
	FILE *fp = fopen(path, "r");
	if (!fp) {
		fprintf(stderr, "npud: cannot open models manifest %s: %m\n", path);
		return -1;
	}
	char line[512];
	unsigned int lineno = 0;
	while (fgets(line, sizeof(line), fp)) {
		lineno++;
		char *p = line;
		while (*p == ' ' || *p == '\t')
			p++;
		if (*p == '\0' || *p == '\n' || *p == '#')
			continue;
		char id[NPU_MAX_NAME], mpath[256];
		if (sscanf(p, "%63s %255s", id, mpath) != 2) {
			fprintf(stderr, "npud: %s:%u: invalid entry\n", path, lineno);
			fclose(fp);
			return -1;
		}
		if (mpath[0] != '/' || strstr(mpath, "..")) {
			fprintf(stderr, "npud: %s:%u: unsafe model path %s\n", path, lineno, mpath);
			fclose(fp);
			return -1;
		}
		if (g_num_models >= NPU_MAX_MODELS) {
			fprintf(stderr, "npud: too many models (max %u)\n", NPU_MAX_MODELS);
			fclose(fp);
			return -1;
		}
		for (size_t i = 0; i < g_num_models; i++) {
			if (!strcmp(g_models[i].id, id)) {
				fprintf(stderr, "npud: duplicate model id %s\n", id);
				fclose(fp);
				return -1;
			}
		}
		struct model_entry *m = &g_models[g_num_models++];
		memset(m, 0, sizeof(*m));
		strncpy(m->id, id, sizeof(m->id) - 1);
		strncpy(m->path, mpath, sizeof(m->path) - 1);
		m->is_tflite = tflite_has_suffix(m->path);
	}
	fclose(fp);
	fprintf(stderr, "npud: registered %zu model(s) from %s\n", g_num_models, path);
	return 0;
}

struct session_entry *find_session(int cidx, uint64_t sid)
{
	if (!sid)
		return NULL;
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (g_sessions[i].in_use &&
		    g_sessions[i].client_idx == cidx &&
		    g_sessions[i].id == sid)
			return &g_sessions[i];
	}
	return NULL;
}

struct session_entry *alloc_session_slot(void)
{
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (!g_sessions[i].in_use) {
			memset(&g_sessions[i], 0, sizeof(g_sessions[i]));
			g_sessions[i].stream_fd[0] = g_sessions[i].stream_fd[1] = -1;
			return &g_sessions[i];
		}
	}
	return NULL;
}

void release_session(struct session_entry *s)
{
	if (!s->in_use)
		return;
	if (s->is_stream)
		adapter_release_session(s);
	if (s->is_cl)
		mvpu_release_session(s);
	memset(s, 0, sizeof(*s));
	s->stream_fd[0] = s->stream_fd[1] = -1;
}

void close_client_sessions(int cidx)
{
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (g_sessions[i].in_use && g_sessions[i].client_idx == cidx)
			release_session(&g_sessions[i]);
	}
}

void release_all_models(void)
{
	for (size_t i = 0; i < g_num_models; i++) {
		if (!g_models[i].rt)
			continue;
		if (g_models[i].is_tflite)
			tflite_release_model(&g_models[i]);
		else
			neuron_release_model(&g_models[i]);
	}
	adapter_release_all();
	mvpu_release_all();
}
