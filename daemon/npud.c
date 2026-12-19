// SPDX-License-Identifier: MIT
/*
 * npud - Unified MT6895 NPU daemon.
 *
 * Exposes a SOCK_SEQPACKET socket for Debian glibc clients and lazily loads:
 *   - backend_neuron.c  (.dla via libneuron_runtime.5.so)
 *   - backend_tflite.c  (.tflite via libtflite_mtk.so)
 *   - backend_mvpu.c    (MVPU OpenCL 1.2 + Batch via libmvpu_runtime.so)
 *   - backend_graph.c   (JSON dynamic graph via libneuron_adapter_mgvi.so)
 *   - backend_edma.c    (hardware EDMA via libapusys_edma.so)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "npud_internal.h"
#include "scheduler.h"

struct npu_scheduler *g_sched;

struct npud_config g_cfg = {
	.dma_heap    = "/dev/dma_heap/system",
	.runtime_lib = "libneuron_runtime.5.so",
	.tflite_lib  = "libtflite_mtk.so",
	.mvpu_lib    = "libmvpu_runtime.so",
	.graph_lib   = "libneuron_adapter_mgvi.so",
	.edma_lib    = "libapusys_edma.so",
	.enable_mvpu = true,
	.force_copy  = false,
};

static volatile sig_atomic_t g_stop;

static void on_signal(int sig)
{
	(void)sig;
	g_stop = 1;
}

static uint64_t hash_opts(const struct npu_open_opts *opts)
{
	return opts ? npu_hash_bytes(opts, sizeof(*opts)) : 0ULL;
}

static int load_model_slot(size_t midx, const struct npu_open_opts *opts, uint64_t h)
{
	struct model_entry *m = &g_models[midx];
	int rc = m->is_tflite ? tflite_load_model(m, opts) : neuron_load_model(m, opts);
	if (rc == NPU_OK) {
		if (opts) {
			m->has_opts = true;
			m->opts_hash = h;
			m->opts = *opts;
		} else {
			m->has_opts = false;
			m->opts_hash = 0;
			memset(&m->opts, 0, sizeof(m->opts));
		}
	}
	return rc;
}

static int read_opts_fd(int fd, uint64_t expected_len, struct npu_open_opts *opts)
{
	if (expected_len != sizeof(*opts))
		return NPU_ERR_PROTO;
	if (lseek(fd, 0, SEEK_SET) < 0)
		return NPU_ERR_IO;
	uint8_t *p = (uint8_t *)opts;
	size_t left = sizeof(*opts);
	while (left > 0) {
		ssize_t n = read(fd, p, left);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return NPU_ERR_IO;
		p += n;
		left -= (size_t)n;
	}
	return NPU_OK;
}

/* Serialize cache misses per vendor library, keeping the registry lock out
 * of compilation. Other clients may keep running already-published models. */
static int acquire_model(struct session_entry *s, const char *path, bool is_tflite,
			 uint64_t bytes, uint64_t hash, const struct npu_open_opts *opts)
{
	static pthread_mutex_t dla_load = PTHREAD_MUTEX_INITIALIZER;
	static pthread_mutex_t tfl_load = PTHREAD_MUTEX_INITIALIZER;
	pthread_mutex_t *load_mu = is_tflite ? &tfl_load : &dla_load;
	uint64_t oh = hash_opts(opts);
	size_t slot = MAX_MODEL_INSTANCES;

	pthread_mutex_lock(load_mu);
	pthread_mutex_lock(&g_models_mu);
	for (size_t i = 0; i < MAX_MODEL_INSTANCES; i++) {
		struct model_entry *m = &g_models[i];
		if (m->loading)
			continue;
		if (!m->rt) {
			if (slot == MAX_MODEL_INSTANCES)
				slot = i;
			continue;
		}
		if (m->is_graph || m->is_tflite != is_tflite || m->content_bytes != bytes ||
		    m->content_hash != hash || m->has_opts != (opts != NULL) ||
		    m->opts_hash != oh || (opts && memcmp(&m->opts, opts, sizeof(*opts))))
			continue;
		m->active_sessions++;
		s->model_idx = i;
		pthread_mutex_unlock(&g_models_mu);
		pthread_mutex_unlock(load_mu);
		unlink(path);
		return NPU_OK;
	}
	if (slot == MAX_MODEL_INSTANCES) {
		pthread_mutex_unlock(&g_models_mu);
		pthread_mutex_unlock(load_mu);
		return NPU_ERR_LIMIT;
	}
	struct model_entry *m = &g_models[slot];
	m->loading = true;
	pthread_mutex_unlock(&g_models_mu);

	snprintf(m->id, sizeof(m->id), "fd-%zu", slot);
	snprintf(m->path, sizeof(m->path), "%s", path);
	m->is_tflite = is_tflite;
	m->is_graph = false;
	m->is_ephemeral = true;
	m->content_hash = hash;
	m->content_bytes = bytes;
	int rc = load_model_slot(slot, opts, oh);

	pthread_mutex_lock(&g_models_mu);
	m->loading = false;
	if (rc == NPU_OK) {
		m->active_sessions = 1;
		s->model_idx = slot;
	} else {
		m->path[0] = '\0';
		m->is_ephemeral = false;
	}
	pthread_mutex_unlock(&g_models_mu);
	pthread_mutex_unlock(load_mu);
	return rc;
}

static void handle_open_fd(int cidx, int cfd, const struct npu_req *req,
			   int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct npu_open_opts opts;
	struct session_entry *s = NULL;
	struct stat st;
	uint8_t hdr[8];
	char tmpl[64];
	int tfd = -1;
	int rc = NPU_ERR_PROTO;

	if (nfds < 1 || nfds > 2 || req->flags > NPU_FORMAT_TFLITE)
		goto done;
	if (nfds == 2) {
		rc = read_opts_fd(fds[1], req->alloc_bytes, &opts);
		if (rc != NPU_OK)
			goto done;
	}

	/* SCM_RIGHTS shares the caller's file offset, even across connections. */
	rc = NPU_ERR_SIZE;
	if (fstat(fds[0], &st) < 0 || st.st_size <= (off_t)sizeof(hdr) ||
	    (uint64_t)st.st_size > MAX_OPEN_FD_BYTES)
		goto done;
	rc = NPU_ERR_IO;
	if (pread(fds[0], hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr))
		goto done;
	bool is_tflite = req->flags == NPU_FORMAT_TFLITE ||
			 (req->flags == NPU_FORMAT_AUTO && !memcmp(hdr + 4, "TFL3", 4));
	s = alloc_session_slot(cidx);
	if (!s) {
		rc = NPU_ERR_LIMIT;
		goto done;
	}
	snprintf(tmpl, sizeof(tmpl), "/tmp/.npu-fd-XXXXXX%s", is_tflite ? ".tflite" : ".dla");
	tfd = mkstemps(tmpl, is_tflite ? 7 : 4);
	if (tfd < 0)
		goto done;
	uint64_t hash = npu_hash_init();
	uint8_t buf[65536];
	for (off_t off = 0; off < st.st_size;) {
		size_t chunk = (size_t)(st.st_size - off);
		if (chunk > sizeof(buf))
			chunk = sizeof(buf);
		ssize_t r = pread(fds[0], buf, chunk, off);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			goto done;
		hash = npu_hash_update(hash, buf, (size_t)r);
		off += r;
		for (ssize_t pos = 0; pos < r;) {
			ssize_t w = write(tfd, buf + pos, (size_t)(r - pos));
			if (w < 0 && errno == EINTR)
				continue;
			if (w <= 0)
				goto done;
			pos += w;
		}
	}
	rc = acquire_model(s, tmpl, is_tflite, (uint64_t)st.st_size, hash,
			   nfds == 2 ? &opts : NULL);
done:
	if (tfd >= 0) {
		close(tfd);
		if (rc != NPU_OK)
			unlink(tmpl);
	}
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	init_resp(&resp, rc);
	if (rc == NPU_OK)
		fill_info(&resp.payload.info, s, &g_models[s->model_idx]);
	else if (s)
		free_session_slot(s);
	send_resp(cfd, &resp, NULL, 0);
}

struct async_run_ctx {
	size_t model_idx;
	size_t nfds;
	int    fds[NPU_MAX_IO * 2];
};

static int run_job_fn(void *arg, int *status_out, uint64_t *exec_us_out)
{
	struct async_run_ctx *j = (struct async_run_ctx *)arg;
	struct model_entry *m = &g_models[j->model_idx];
	void *mapped[NPU_MAX_IO * 2] = {0};
	size_t map_len[NPU_MAX_IO * 2] = {0};
	int status = NPU_OK;

	uint64_t t0 = now_us();
	pthread_mutex_lock(&m->mu);
	int rc;
	if (m->is_graph) {
		status = graph_run_model(m, j->fds, j->nfds);
		rc = status;
	} else if (m->is_tflite) {
		rc = tflite_run_model(m, j->fds, j->nfds, mapped, map_len, &status);
	} else {
		rc = neuron_run_model(m, j->fds, j->nfds, mapped, map_len, &status);
	}
	pthread_mutex_unlock(&m->mu);
	uint64_t elapsed = now_us() - t0;
	unmap_dmabuf_tensors(j->nfds, mapped, map_len);

	if (status != NPU_OK)
		*status_out = status;
	else if (rc != 0)
		*status_out = NPU_ERR_BACKEND;
	else
		*status_out = NPU_OK;
	*exec_us_out = elapsed;
	return rc;
}

static void run_job_cleanup(void *arg)
{
	struct async_run_ctx *j = (struct async_run_ctx *)arg;
	if (!j)
		return;
	pthread_mutex_lock(&g_models_mu);
	if (j->model_idx < MAX_MODEL_INSTANCES) {
		if (g_models[j->model_idx].active_jobs > 0)
			g_models[j->model_idx].active_jobs--;
		release_model_if_unused_locked(j->model_idx);
	}
	pthread_mutex_unlock(&g_models_mu);
	for (size_t i = 0; i < j->nfds; i++)
		close(j->fds[i]);
	free(j);
}

static void reply_wait(int cidx, int cfd, uint64_t sid, uint64_t job_id, int timeout_ms)
{
	struct npu_resp resp;
	int status = NPU_OK;
	uint64_t exec_us = 0;
	int rc = npu_sched_wait(g_sched, cidx, sid, job_id, timeout_ms, &status, &exec_us);
	if (rc == -2)
		status = NPU_ERR_TIMEOUT;
	else if (rc != 0)
		status = NPU_ERR_INVALID_SESSION;
	init_resp(&resp, status);
	resp.exec_us = exec_us;
	send_resp(cfd, &resp, NULL, 0);
}

static void handle_submit(int cidx, int cfd, const struct npu_req *req,
			  int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || s->is_cl) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto fail;
	}
	struct model_entry *m = &g_models[s->model_idx];
	if (req->type == NPU_MSG_GRAPH_RUN && !m->is_graph) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto fail;
	}
	if (req->num_inputs != m->num_inputs || req->num_outputs != m->num_outputs ||
	    nfds != (size_t)(m->num_inputs + m->num_outputs)) {
		init_resp(&resp, NPU_ERR_FDS);
		goto fail;
	}
	for (size_t i = 0; i < nfds; i++) {
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		size_t expected = (size_t)(is_in ? m->inputs[idx].bytes : m->outputs[idx].bytes);
		off_t actual = lseek(fds[i], 0, SEEK_END);
		if (actual < 0 || (uint64_t)actual < expected) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto fail;
		}
	}
	struct async_run_ctx *j = calloc(1, sizeof(*j));
	if (!j) {
		init_resp(&resp, NPU_ERR_NOMEM);
		goto fail;
	}
	j->model_idx = s->model_idx;
	j->nfds = nfds;
	for (size_t i = 0; i < nfds; i++)
		j->fds[i] = fds[i];

	int prio = m->has_opts && m->opts.priority != NPU_PRIO_DEFAULT
		   ? (int)m->opts.priority : (int)NPU_PRIO_MEDIUM;
	uint64_t job_id = 0;
	pthread_mutex_lock(&g_models_mu);
	m->active_jobs++;
	pthread_mutex_unlock(&g_models_mu);
	if (!g_sched || npu_sched_submit(g_sched, cidx, s->id, prio,
					 run_job_fn, run_job_cleanup, j, &job_id) != 0) {
		run_job_cleanup(j);
		init_resp(&resp, NPU_ERR_LIMIT);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	if (req->type != NPU_MSG_SUBMIT) {
		reply_wait(cidx, cfd, s->id, job_id, -1);
		return;
	}
	init_resp(&resp, NPU_OK);
	resp.job_id = job_id;
	send_resp(cfd, &resp, NULL, 0);
	return;

fail:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

/* Query the launcher's mounted libraries without loading vendor code on CAPS. */
static bool probe_lib_exists(const char *name)
{
	if (strchr(name, '/'))
		return access(name, R_OK) == 0;
	char path[PATH_MAX];
	int n = snprintf(path, sizeof(path), "/vendor/lib64/%s", name);
	return n > 0 && (size_t)n < sizeof(path) && access(path, R_OK) == 0;
}

static void handle_request(int cidx, int cfd, const struct npu_req *req,
			   int *fds, size_t nfds)
{
	struct npu_resp resp;

	if (req->magic != NPU_PROTO_MAGIC || req->version != NPU_PROTO_VERSION) {
		for (size_t i = 0; i < nfds; i++)
			close(fds[i]);
		init_resp(&resp, NPU_ERR_PROTO);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	if (req->type == NPU_MSG_CL_BUILD) {
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_handle_cl_build(cidx, cfd, req, fds, nfds);
		pthread_mutex_unlock(&g_mvpu_mu);
		return;
	}
	if (req->type == NPU_MSG_CL_RUN) {
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_handle_cl_run(cidx, cfd, req, fds, nfds);
		pthread_mutex_unlock(&g_mvpu_mu);
		return;
	}
	if (req->type == NPU_MSG_CL_BATCH_RUN) {
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_handle_cl_batch_run(cidx, cfd, req, fds, nfds);
		pthread_mutex_unlock(&g_mvpu_mu);
		return;
	}
	if (req->type == NPU_MSG_GRAPH_OPEN) {
		pthread_mutex_lock(&g_graph_mu);
		graph_handle_open(cidx, cfd, req, fds, nfds);
		pthread_mutex_unlock(&g_graph_mu);
		return;
	}
	if (req->type == NPU_MSG_EDMA_RUN) {
		static pthread_mutex_t edma_mu = PTHREAD_MUTEX_INITIALIZER;
		pthread_mutex_lock(&edma_mu);
		edma_handle_run(cfd, req, fds, nfds);
		pthread_mutex_unlock(&edma_mu);
		return;
	}
	if (req->type == NPU_MSG_OPEN_FD) {
		handle_open_fd(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_SUBMIT || req->type == NPU_MSG_RUN ||
	    req->type == NPU_MSG_GRAPH_RUN) {
		handle_submit(cidx, cfd, req, fds, nfds);
		return;
	}

	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);

	switch (req->type) {
	case NPU_MSG_CAPS: {
		init_resp(&resp, NPU_OK);
		struct npu_caps *c = &resp.payload.caps;
		bool has_apu = (access("/dev/apusys", R_OK | W_OK) == 0);
		c->proto_version = NPU_PROTO_VERSION;
		c->backends = 0;
		if (has_apu) {
			if (probe_lib_exists(g_cfg.runtime_lib))
				c->backends |= NPU_BACKEND_DLA;
			if (probe_lib_exists(g_cfg.tflite_lib) && tflite_has_adapter())
				c->backends |= NPU_BACKEND_TFLITE;
			if (g_cfg.enable_mvpu && probe_lib_exists(g_cfg.mvpu_lib))
				c->backends |= NPU_BACKEND_MVPU_CL;
			if (probe_lib_exists(g_cfg.graph_lib))
				c->backends |= NPU_BACKEND_GRAPH;
			if (probe_lib_exists(g_cfg.edma_lib) && probe_lib_exists("libapu_mdw.so"))
				c->backends |= NPU_BACKEND_EDMA;
		}
		c->flags = NPU_CAP_ASYNC_SCHED | NPU_CAP_OPEN_FD | NPU_CAP_MULTI_OPTS_CACHE;
		if (!g_cfg.force_copy && g_dmabuf_mode != 0)
			c->flags |= NPU_CAP_DMABUF_DIRECT;
		if (c->backends & NPU_BACKEND_MVPU_CL)
			c->flags |= NPU_CAP_MVPU_BATCH;
		c->mdla_cores = has_apu ? 2u : 0u;
		c->mvpu_cores = (c->backends & NPU_BACKEND_MVPU_CL) ? 1u : 0u;
		c->max_wg_size = 64;
		c->max_io = NPU_MAX_IO;
		c->max_models = MAX_MODEL_INSTANCES;
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
	case NPU_MSG_WAIT:
		if (req->flags > 1 || req->alloc_bytes > INT_MAX) {
			init_resp(&resp, NPU_ERR_PROTO);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		reply_wait(cidx, cfd, req->session_id, req->job_id,
			   req->flags ? -1 : (int)req->alloc_bytes);
		break;
	case NPU_MSG_INFO: {
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s || s->is_cl) {
			init_resp(&resp, NPU_ERR_INVALID_SESSION);
		} else {
			init_resp(&resp, NPU_OK);
			fill_info(&resp.payload.info, s, &g_models[s->model_idx]);
		}
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
	case NPU_MSG_ALLOC: {
		if (!req->alloc_bytes || req->alloc_bytes > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		int fd = alloc_dmabuf((size_t)req->alloc_bytes);
		if (fd < 0) {
			init_resp(&resp, NPU_ERR_NOMEM);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		init_resp(&resp, NPU_OK);
		send_resp(cfd, &resp, &fd, 1);
		close(fd);
		break;
	}
	case NPU_MSG_CLOSE: {
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s) {
			init_resp(&resp, NPU_ERR_INVALID_SESSION);
		} else {
			release_session(s);
			init_resp(&resp, NPU_OK);
		}
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
	default:
		init_resp(&resp, NPU_ERR_PROTO);
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
}

static int listen_standalone(const char *path, int gid)
{
	int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
	if (fd < 0) {
		perror("socket");
		return -1;
	}
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	if (strlen(path) >= sizeof(addr.sun_path)) {
		fprintf(stderr, "npud: socket path too long: %s\n", path);
		close(fd);
		return -1;
	}
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	unlink(path);
	if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		fprintf(stderr, "npud: bind(%s) failed: %m\n", path);
		close(fd);
		return -1;
	}
	if (gid >= 0 && chown(path, 0, (gid_t)gid) != 0)
		fprintf(stderr, "npud: chown(%s, 0:%d) failed: %m\n", path, gid);
	chmod(path, 0660);
	if (listen(fd, 8) != 0) {
		fprintf(stderr, "npud: listen(%s) failed: %m\n", path);
		close(fd);
		return -1;
	}
	return fd;
}

/* A connection has one ordered request/reply stream. Its worker may block on
 * compilation or WAIT without stopping accept or another client's requests.
 * Only the listener owns the descriptor lifetime and reuses a slot after join. */
struct client {
	int idx;
	int fd;
	int done_fd;
	pthread_t thread;
};

static void *serve_client(void *arg)
{
	struct client *client = arg;
	for (;;) {
		struct npu_req req;
		int fds[NPU_MAX_IO * 2];
		size_t nfds = 0;
		int r = recv_req(client->fd, &req, fds, &nfds);
		if (r == 1) {
			handle_request(client->idx, client->fd, &req, fds, nfds);
		} else if (r == -2) {
			struct npu_resp resp;
			init_resp(&resp, NPU_ERR_PROTO);
			if (send_resp(client->fd, &resp, NULL, 0) != 0)
				break;
		} else {
			break;
		}
	}
	close_client_sessions(client->idx);
	/* At most MAX_CLIENTS single-byte notifications can be outstanding. */
	unsigned char idx = (unsigned char)client->idx;
	ssize_t n;
	do {
		n = write(client->done_fd, &idx, sizeof(idx));
	} while (n < 0 && errno == EINTR);
	return NULL;
}

static void reap_client(struct client *client)
{
	pthread_join(client->thread, NULL);
	close(client->fd);
	client->fd = -1;
}

static int serve(int listen_fd, unsigned int idle_timeout_s)
{
	struct client clients[MAX_CLIENTS];
	int done[2];
	if (pipe2(done, O_CLOEXEC) != 0) {
		perror("pipe2");
		return 1;
	}
	for (int i = 0; i < MAX_CLIENTS; i++)
		clients[i] = (struct client){ .idx = i, .fd = -1, .done_fd = done[1] };

	int active = 0;
	uint64_t idle_since = now_us();
	struct pollfd pfds[] = {
		{ .fd = listen_fd, .events = POLLIN },
		{ .fd = done[0], .events = POLLIN },
	};
	int status = 0;
	while (!g_stop) {
		int rc = poll(pfds, 2, 1000);
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc < 0) {
			perror("poll");
			status = 1;
			break;
		}
		if (!rc && !active && idle_timeout_s &&
		    now_us() - idle_since >= (uint64_t)idle_timeout_s * 1000000ULL) {
			fprintf(stderr, "npud: idle timeout reached (%us), exiting\n", idle_timeout_s);
			break;
		}
		if (pfds[1].revents & POLLIN) {
			unsigned char finished[MAX_CLIENTS];
			ssize_t n = read(done[0], finished, sizeof(finished));
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0) {
				status = 1;
				break;
			}
			for (ssize_t i = 0; i < n; i++) {
				reap_client(&clients[finished[i]]);
				active--;
			}
			if (!active)
				idle_since = now_us();
		}
		if (!(pfds[0].revents & POLLIN))
			continue;
		int fd = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
		if (fd < 0)
			continue;
		int i = 0;
		while (i < MAX_CLIENTS && clients[i].fd >= 0)
			i++;
		if (i == MAX_CLIENTS) {
			close(fd);
			continue;
		}
		clients[i].fd = fd;
		rc = pthread_create(&clients[i].thread, NULL, serve_client, &clients[i]);
		if (rc != 0) {
			fprintf(stderr, "npud: starting client worker: %s\n", strerror(rc));
			close(fd);
			clients[i].fd = -1;
			continue;
		}
		active++;
	}

	for (int i = 0; i < MAX_CLIENTS; i++) {
		if (clients[i].fd < 0)
			continue;
		shutdown(clients[i].fd, SHUT_RDWR);
		npu_sched_detach_client(g_sched, i);
	}
	for (int i = 0; i < MAX_CLIENTS; i++)
		if (clients[i].fd >= 0)
			reap_client(&clients[i]);
	close(done[0]);
	close(done[1]);
	return status;
}

int main(int argc, char **argv)
{
	const char *sock_path = NULL;
	int sock_gid = -1;
	unsigned int idle_timeout_s = 30;

	setbuf(stdout, NULL);
	setbuf(stderr, NULL);
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--socket") && i + 1 < argc) {
			sock_path = argv[++i];
		} else if (!strcmp(argv[i], "--group") && i + 1 < argc) {
			sock_gid = atoi(argv[++i]);
		} else if (!strcmp(argv[i], "--idle-timeout") && i + 1 < argc) {
			idle_timeout_s = (unsigned int)strtoul(argv[++i], NULL, 10);
		} else if (!strcmp(argv[i], "--dma-heap") && i + 1 < argc) {
			g_cfg.dma_heap = argv[++i];
		} else if (!strcmp(argv[i], "--runtime-lib") && i + 1 < argc) {
			g_cfg.runtime_lib = argv[++i];
		} else if (!strcmp(argv[i], "--tflite-lib") && i + 1 < argc) {
			g_cfg.tflite_lib = argv[++i];
		} else if (!strcmp(argv[i], "--mvpu-lib") && i + 1 < argc) {
			g_cfg.mvpu_lib = argv[++i];
		} else if (!strcmp(argv[i], "--graph-lib") && i + 1 < argc) {
			g_cfg.graph_lib = argv[++i];
		} else if (!strcmp(argv[i], "--edma-lib") && i + 1 < argc) {
			g_cfg.edma_lib = argv[++i];
		} else if (!strcmp(argv[i], "--disable-mvpu")) {
			g_cfg.enable_mvpu = false;
		} else if (!strcmp(argv[i], "--no-dmabuf-fd")) {
			g_cfg.force_copy = true;
			g_dmabuf_mode = 0;
		} else {
			fprintf(stderr,
				"Usage: %s [--socket path] [--group gid] "
				"[--idle-timeout sec] [--dma-heap path] [--runtime-lib lib] "
				"[--tflite-lib lib] [--mvpu-lib lib] "
				"[--graph-lib lib] [--edma-lib lib] "
				"[--disable-mvpu] [--no-dmabuf-fd]\n", argv[0]);
			return 2;
		}
	}

	for (size_t i = 0; i < MAX_MODEL_INSTANCES; i++)
		pthread_mutex_init(&g_models[i].mu, NULL);

	g_sched = npu_sched_create(64);
	if (!g_sched) {
		fprintf(stderr, "npud: failed to start async scheduler\n");
		return 1;
	}

	int listen_fd = -1;
	const char *lfds = getenv("LISTEN_FDS");
	const char *lpid = getenv("LISTEN_PID");
	if (lfds && lpid && atoi(lfds) == 1 && (pid_t)atol(lpid) == getpid()) {
		listen_fd = 3;
		fcntl(listen_fd, F_SETFD, FD_CLOEXEC);
		fprintf(stderr, "npud: using systemd socket fd 3 (idle_timeout=%us)\n", idle_timeout_s);
	} else {
		const char *p = sock_path ? sock_path : NPU_DEFAULT_SOCK;
		listen_fd = listen_standalone(p, sock_gid);
		if (listen_fd < 0)
			return 1;
		fprintf(stderr, "npud: listening on %s (idle_timeout=%us)\n", p, idle_timeout_s);
	}

	struct sigaction sa = { .sa_handler = on_signal };
	sigaction(SIGTERM, &sa, NULL);
	sigaction(SIGINT, &sa, NULL);

	int status = serve(listen_fd, idle_timeout_s);
	npu_sched_destroy(g_sched);
	g_sched = NULL;
	release_all_models();
	close_dmabuf_heap();
	close(listen_fd);
	if (sock_path && !lfds)
		unlink(sock_path);
	return status;
}
