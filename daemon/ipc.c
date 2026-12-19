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

pthread_mutex_t g_models_mu = PTHREAD_MUTEX_INITIALIZER;
struct model_entry g_models[MAX_MODEL_INSTANCES];
pthread_mutex_t g_mvpu_mu = PTHREAD_MUTEX_INITIALIZER;
pthread_mutex_t g_graph_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t sessions_mu = PTHREAD_MUTEX_INITIALIZER;
static struct session_entry sessions[MAX_SESSIONS];
static uint64_t next_session = 1;
static pthread_mutex_t heap_mu = PTHREAD_MUTEX_INITIALIZER;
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
	pthread_mutex_lock(&heap_mu);
	if (g_heap_fd < 0)
		g_heap_fd = open(g_cfg.dma_heap, O_RDONLY | O_CLOEXEC);
	int heap_fd = g_heap_fd;
	pthread_mutex_unlock(&heap_mu);
	if (heap_fd < 0) {
		fprintf(stderr, "npud: open %s failed: %m\n", g_cfg.dma_heap);
		return -1;
	}
	struct dma_heap_allocation_data data = {
		.len = bytes,
		.fd_flags = O_RDWR | O_CLOEXEC,
	};
	if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) != 0) {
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
		n = sendmsg(cfd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
	} while (n < 0 && errno == EINTR);
	if (n == (ssize_t)sizeof(*resp))
		return 0;
	/* A lost reply would desynchronize the connection. Never block a backend
	 * on a client that stopped reading its replies. */
	shutdown(cfd, SHUT_RDWR);
	return -1;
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
	out->num_inputs = m->num_inputs;
	out->num_outputs = m->num_outputs;
	out->dmabuf_direct = m->is_tflite ? 0u : ((g_dmabuf_mode >= 1) ? 1u : 0u);
	for (uint32_t i = 0; i < m->num_inputs; i++)
		out->inputs[i] = m->inputs[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out->outputs[i] = m->outputs[i];
}

/* Only the owning connection thread ever uses or releases a session. The lock
 * protects slot membership, client_idx and id. Jobs hold model references. */
static struct session_entry *find_owned(int cidx, uint64_t sid)
{
	struct session_entry *found = NULL;
	pthread_mutex_lock(&sessions_mu);
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		struct session_entry *s = &sessions[i];
		if (s->in_use && s->client_idx == cidx && (!sid || s->id == sid)) {
			found = s;
			break;
		}
	}
	pthread_mutex_unlock(&sessions_mu);
	return found;
}

struct session_entry *find_session(int cidx, uint64_t sid)
{
	return sid ? find_owned(cidx, sid) : NULL;
}

struct session_entry *alloc_session_slot(int cidx)
{
	struct session_entry *s = NULL;
	pthread_mutex_lock(&sessions_mu);
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (sessions[i].in_use)
			continue;
		s = &sessions[i];
		*s = (struct session_entry) {
			.in_use = true, .client_idx = cidx, .id = next_session++,
			.model_idx = MAX_MODEL_INSTANCES,
		};
		break;
	}
	pthread_mutex_unlock(&sessions_mu);
	return s;
}

void free_session_slot(struct session_entry *s)
{
	pthread_mutex_lock(&sessions_mu);
	s->in_use = false;
	pthread_mutex_unlock(&sessions_mu);
}

void release_model_if_unused_locked(size_t midx)
{
	if (midx >= MAX_MODEL_INSTANCES)
		return;
	struct model_entry *m = &g_models[midx];
	if (!m->rt || m->active_sessions > 0 || m->active_jobs > 0)
		return;
	if (m->is_tflite)
		tflite_release_model(m);
	else
		neuron_release_model(m);
	if (m->is_ephemeral && m->path[0])
		unlink(m->path);
	m->path[0] = '\0';
	m->is_ephemeral = false;
	m->has_opts = false;
	m->content_hash = 0;
	m->content_bytes = 0;
	m->opts_hash = 0;
	memset(&m->opts, 0, sizeof(m->opts));
}

void release_session(struct session_entry *s)
{
	if (!s->in_use)
		return;
	size_t midx = s->model_idx;
	if (s->is_cl) {
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_release_session(s);
		pthread_mutex_unlock(&g_mvpu_mu);
	} else if (s->is_graph) {
		pthread_mutex_lock(&g_graph_mu);
		graph_release_session(s);
		pthread_mutex_unlock(&g_graph_mu);
	} else if (midx < MAX_MODEL_INSTANCES) {
		npu_sched_detach_session(g_sched, s->client_idx, s->id);
		pthread_mutex_lock(&g_models_mu);
		if (g_models[midx].active_sessions > 0)
			g_models[midx].active_sessions--;
		release_model_if_unused_locked(midx);
		pthread_mutex_unlock(&g_models_mu);
	}
	free_session_slot(s);
}

void close_client_sessions(int cidx)
{
	npu_sched_detach_client(g_sched, cidx);
	struct session_entry *s;
	while ((s = find_owned(cidx, 0)) != NULL)
		release_session(s);
}

void release_all_models(void)
{
	for (size_t i = 0; i < MAX_MODEL_INSTANCES; i++) {
		if (!g_models[i].rt)
			continue;
		if (g_models[i].is_tflite)
			tflite_release_model(&g_models[i]);
		else
			neuron_release_model(&g_models[i]);
		if (g_models[i].is_ephemeral && g_models[i].path[0])
			unlink(g_models[i].path);
	}
	mvpu_release_all();
	graph_release_all();
	edma_release_all();
}
