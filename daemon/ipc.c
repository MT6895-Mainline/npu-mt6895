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
static pthread_cond_t models_changed = PTHREAD_COND_INITIALIZER;
static pthread_mutex_t sessions_mu = PTHREAD_MUTEX_INITIALIZER;
static struct session_entry sessions[MAX_SESSIONS];
static uint64_t next_session = 1;
static pthread_mutex_t heap_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_heap_fd = -1;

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
		const struct npu_tensor_desc *desc = is_in ? &m->inputs[idx] : &m->outputs[idx];
		size_t expected = (size_t)npu_tensor_storage_bytes(desc);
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

static uint32_t required_settings(const struct npu_open_opts *opts)
{
	return opts ? opts->required | NPU_OPT_ACCEL_MODE | NPU_OPT_DISALLOW_CPU |
		      NPU_OPT_DISABLE_FP16 | NPU_OPT_EXEC_TIMEOUT | NPU_OPT_COMPILE_TIMEOUT : 0;
}

int begin_options(struct npu_option_status *status, const struct npu_open_opts *opts,
		  struct npu_backend_caps caps)
{
	if (!caps.flags)
		return NPU_ERR_BACKEND;
	uint32_t requested = npu_requested_opts(opts);
	uint32_t accel = opts && opts->accel_mode ? opts->accel_mode : NPU_ACCEL_NEURON;
	if (!(caps.flags & (accel == NPU_ACCEL_CPU ? NPU_CAP_CPU : NPU_CAP_NEURON)) ||
	    (requested & required_settings(opts) & ~caps.options))
		return NPU_ERR_UNSUPPORTED;

	*status = (struct npu_option_status) {
		.requested = requested,
		.applied = requested & caps.options & (INFERENCE_OPTIONS | NPU_OPT_DISALLOW_CPU),
		.effective.priority = opts && opts->priority ? opts->priority : NPU_PRIO_MEDIUM,
		.effective.accel_mode = accel,
	};
	return NPU_OK;
}

int finish_options(struct npu_option_status *status, const struct npu_open_opts *opts)
{
	status->applied &= status->requested;
	status->ignored = status->requested & ~status->applied;
	if (status->ignored & required_settings(opts))
		return NPU_ERR_UNSUPPORTED;
	if (!opts)
		return NPU_OK;
	uint32_t applied = status->applied;
	struct npu_open_opts *e = &status->effective;
	e->flags = opts->flags & applied;
	if (applied & NPU_OPT_BOOST_HINT) e->boost_hint = opts->boost_hint;
	if (applied & NPU_OPT_BOOST_DURATION) e->boost_duration_ms = opts->boost_duration_ms;
	if (applied & NPU_OPT_WARMUP_RUNS) e->warmup_runs = opts->warmup_runs;
	if (applied & NPU_OPT_EXEC_TIMEOUT) e->exec_timeout_ms = opts->exec_timeout_ms;
	if (applied & NPU_OPT_COMPILE_TIMEOUT) e->compile_timeout_ms = opts->compile_timeout_ms;
	if (applied & NPU_OPT_MAX_PARTITIONS) e->max_partitions = opts->max_partitions;
	if (applied & NPU_OPT_CACHE_DIR)
		memcpy(e->cache_dir, opts->cache_dir, sizeof(e->cache_dir));
	if (applied & NPU_OPT_COMPILE_OPTS)
		memcpy(e->compile_opts, opts->compile_opts, sizeof(e->compile_opts));
	return NPU_OK;
}

void fill_info(struct npu_resp_info *out, const struct session_entry *s,
	       const struct model_entry *m)
{
	memset(out, 0, sizeof(*out));
	out->session_id = s->id;
	out->num_inputs = m->num_inputs;
	out->num_outputs = m->num_outputs;
	out->backend = m->is_graph ? NPU_BACKEND_GRAPH :
		       m->is_tflite ? NPU_BACKEND_TFLITE : NPU_BACKEND_DLA;
	out->requested = m->options.requested;
	out->applied = m->options.applied;
	out->ignored = m->options.ignored;
	out->vendor_priority = m->options.vendor_priority;
	npu_encode_opts(&out->effective, &m->options.effective);
	if (m->is_graph) {
		out->dmabuf_mode = NPU_DMABUF_DIRECT;
	} else if (m->is_tflite) {
		out->dmabuf_mode = NPU_DMABUF_COPY;
	} else {
		int mode = m->dmabuf_mode;
		out->dmabuf_mode = mode < 0 ? NPU_DMABUF_UNKNOWN :
				   mode == 0 ? NPU_DMABUF_COPY : NPU_DMABUF_DIRECT;
	}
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

/* Only the immutable key is visible while a loader builds the instance.
 * Waiters for that key retry after publication. Unrelated loads run in parallel. */
int reserve_model(struct session_entry *s, bool tflite, char *json, uint64_t bytes,
		  uint64_t hash, const struct npu_open_opts *opts, struct model_entry **pending)
{
	const struct npu_open_opts defaults = {0};
	if (!opts)
		opts = &defaults;
	*pending = NULL;
	pthread_mutex_lock(&g_models_mu);
	for (;;) {
		struct model_entry *slot = NULL;
		bool wait = false;
		for (size_t i = 0; i < MAX_MODEL_INSTANCES; i++) {
			struct model_entry *m = &g_models[i];
			if (m->retiring)
				continue;
			if (!m->loading && !m->rt) {
				if (!slot)
					slot = m;
				continue;
			}
			if ((opts->flags & NPU_OPT_NO_CACHE) || m->is_tflite != tflite ||
			    m->is_graph != (json != NULL) || m->content_bytes != bytes ||
			    m->content_hash != hash || memcmp(&m->opts, opts, sizeof(*opts)) ||
			    (json && memcmp(m->graph_json, json, bytes)))
				continue;
			if (m->loading) {
				wait = true;
				break;
			}
			m->active_sessions++;
			s->model_idx = i;
			pthread_mutex_unlock(&g_models_mu);
			return NPU_OK;
		}
		if (wait) {
			pthread_cond_wait(&models_changed, &g_models_mu);
			continue;
		}
		if (!slot) {
			pthread_mutex_unlock(&g_models_mu);
			return NPU_ERR_LIMIT;
		}
		*slot = (struct model_entry) {
			.loading = true, .model_fd = -1, .is_tflite = tflite,
			.is_graph = json != NULL, .graph_json = json, .content_bytes = bytes,
			.content_hash = hash, .opts = *opts,
		};
		*pending = slot;
		pthread_mutex_unlock(&g_models_mu);
		return NPU_OK;
	}
}

void publish_model(struct session_entry *s, struct model_entry *m, int status)
{
	pthread_mutex_lock(&g_models_mu);
	if (status == NPU_OK) {
		m->active_sessions = 1;
		s->model_idx = (size_t)(m - g_models);
		m->loading = false;
	} else {
		if (m->model_fd >= 0)
			close(m->model_fd);
		memset(m, 0, sizeof(*m));
	}
	pthread_cond_broadcast(&models_changed);
	pthread_mutex_unlock(&g_models_mu);
}

/* Unpublish under the registry lock. Vendor destruction may block, so keep
 * only this slot reserved while releasing its resources. */
void put_model(size_t midx, bool job)
{
	if (midx >= MAX_MODEL_INSTANCES)
		return;
	struct model_entry *m = &g_models[midx];
	pthread_mutex_lock(&g_models_mu);
	if (job)
		m->active_jobs--;
	else
		m->active_sessions--;
	if (m->active_sessions || m->active_jobs) {
		pthread_mutex_unlock(&g_models_mu);
		return;
	}
	m->retiring = true;
	pthread_mutex_unlock(&g_models_mu);

	if (m->is_graph)
		graph_release_model(m);
	else if (m->is_tflite)
		tflite_release_model(m);
	else
		neuron_release_model(m);
	if (m->model_fd >= 0)
		close(m->model_fd);
	free(m->graph_json);

	pthread_mutex_lock(&g_models_mu);
	memset(m, 0, sizeof(*m));
	pthread_mutex_unlock(&g_models_mu);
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
	} else if (midx < MAX_MODEL_INSTANCES) {
		npu_sched_detach_session(g_sched, s->client_idx, s->id);
		put_model(midx, false);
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
	/* All connection workers and the scheduler have already been joined. */
	mvpu_release_all();
	graph_release_all();
	edma_release_all();
}
