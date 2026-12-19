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
#include <sys/mman.h>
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
	.workers     = DEFAULT_WORKERS,
	.job_timeout_ms = DEFAULT_JOB_TIMEOUT_MS,
	.enable_mvpu = true,
};

static volatile sig_atomic_t g_stop;

static void on_signal(int sig)
{
	(void)sig;
	g_stop = 1;
	/* A vendor call may never return. Never cancel the worker or free
	 * its DMA buffers in place. Bound process shutdown instead. */
	alarm(5);
}

/* Hash without writing on cache hits. On misses, verify that the bytes
 * copied into our sealed snapshot still match the lookup key. */
static int read_model(int fd, off_t size, int copy_fd, uint64_t *hash)
{
	uint8_t buf[65536];
	*hash = npu_hash_init();
	for (off_t off = 0; off < size;) {
		size_t chunk = (size_t)(size - off);
		if (chunk > sizeof(buf))
			chunk = sizeof(buf);
		ssize_t n = pread(fd, buf, chunk, off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return NPU_ERR_IO;
		*hash = npu_hash_update(*hash, buf, (size_t)n);
		off += n;
		if (copy_fd < 0)
			continue;
		for (ssize_t pos = 0; pos < n;) {
			ssize_t w = write(copy_fd, buf + pos, (size_t)(n - pos));
			if (w < 0 && errno == EINTR)
				continue;
			if (w <= 0)
				return NPU_ERR_IO;
			pos += w;
		}
	}
	return NPU_OK;
}

static int load_snapshot(struct model_entry *m, int fd, const struct npu_open_opts *opts)
{
	uint64_t hash;
	m->model_fd = memfd_create(m->is_tflite ? "model.tflite" : "model.dla",
				   MFD_CLOEXEC | MFD_ALLOW_SEALING);
	if (m->model_fd < 0 || read_model(fd, m->content_bytes, m->model_fd, &hash) ||
	    hash != m->content_hash ||
	    fcntl(m->model_fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL))
		return NPU_ERR_IO;
	snprintf(m->id, sizeof(m->id), "fd-%zu", (size_t)(m - g_models));
	snprintf(m->path, sizeof(m->path), "/proc/self/fd/%d", m->model_fd);
	return m->is_tflite ? tflite_load_model(m, opts) : neuron_load_model(m, opts);
}

static void handle_open_fd(int cidx, int cfd, const struct npu_req *req,
			   int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct npu_open_opts opts;
	struct session_entry *s = NULL;
	struct stat st;
	uint8_t hdr[8];
	int rc = NPU_ERR_PROTO;

	if (nfds != 1) {
		rc = NPU_ERR_FDS;
		goto done;
	}
	if (req->flags > NPU_FORMAT_TFLITE)
		goto done;
	if (req->alloc_bytes) {
		if (req->alloc_bytes != sizeof(req->opts))
			goto done;
		npu_decode_opts(&opts, &req->opts);
		if (npu_validate_opts(&opts) != NPU_OK)
			goto done;
	}

	/* SCM_RIGHTS shares the caller's file offset, even across connections. */
	rc = NPU_ERR_SIZE;
	if (fstat(fds[0], &st) < 0 || st.st_size <= (off_t)sizeof(hdr) ||
	    (uint64_t)st.st_size > NPU_MAX_MODEL_BYTES)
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
	uint64_t hash;
	rc = read_model(fds[0], st.st_size, -1, &hash);
	if (rc != NPU_OK)
		goto done;
	const struct npu_open_opts *options = req->alloc_bytes && npu_requested_opts(&opts) ? &opts : NULL;
	struct model_entry *m;
	rc = reserve_model(s, is_tflite, NULL, st.st_size, hash, options, &m);
	if (rc == NPU_OK && m) {
		rc = load_snapshot(m, fds[0], options);
		publish_model(s, m, rc);
	}
done:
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

static int run_job_fn(void *arg, int *status_out, struct npu_profile *profile)
{
	struct async_run_ctx *j = (struct async_run_ctx *)arg;
	struct model_entry *m = &g_models[j->model_idx];
	void *mapped[NPU_MAX_IO * 2] = {0};
	size_t map_len[NPU_MAX_IO * 2] = {0};
	int status = NPU_OK;

	int rc;
	if (m->is_graph) {
		status = graph_run_model(m, j->fds, j->nfds, profile);
		rc = status;
	} else if (m->is_tflite) {
		rc = tflite_run_model(m, j->fds, j->nfds, mapped, map_len, &status, profile);
	} else {
		rc = neuron_run_model(m, j->fds, j->nfds, mapped, map_len, &status, profile);
	}
	unmap_dmabuf_tensors(j->nfds, mapped, map_len);

	if (status != NPU_OK)
		*status_out = status;
	else if (rc != 0)
		*status_out = NPU_ERR_BACKEND;
	else
		*status_out = NPU_OK;
	return rc;
}

static void run_job_cleanup(void *arg)
{
	struct async_run_ctx *j = (struct async_run_ctx *)arg;
	if (!j)
		return;
	put_model(j->model_idx, true);
	for (size_t i = 0; i < j->nfds; i++)
		close(j->fds[i]);
	free(j);
}

static void reply_wait(int cidx, int cfd, uint64_t sid, uint64_t job_id, int timeout_ms)
{
	struct npu_resp resp;
	int status = NPU_OK;
	struct npu_profile profile = {0};
	int rc = npu_sched_wait(g_sched, cidx, sid, job_id, timeout_ms, &status, &profile);
	if (rc == -2)
		status = NPU_ERR_TIMEOUT;
	else if (rc != 0)
		status = NPU_ERR_INVALID_SESSION;
	init_resp(&resp, status);
	if (status == NPU_ERR_TIMEOUT)
		resp.job_id = job_id;
	else
		resp.profile = profile;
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
	if (req->flags > (req->type == NPU_MSG_SUBMIT ? 1u : 0u)) {
		init_resp(&resp, NPU_ERR_PROTO);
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
		const struct npu_tensor_desc *desc = is_in ? &m->inputs[idx] : &m->outputs[idx];
		size_t expected = (size_t)npu_tensor_storage_bytes(desc);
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

	int prio = m->options.effective.priority;
	int event_fd = -1;
	uint64_t job_id = 0;
	pthread_mutex_lock(&g_models_mu);
	m->active_jobs++;
	pthread_mutex_unlock(&g_models_mu);
	int rc = npu_sched_submit(g_sched, cidx, s->id, j->model_idx, prio, run_job_fn,
				  run_job_cleanup, j, &job_id, req->flags ? &event_fd : NULL);
	if (rc != NPU_OK) {
		run_job_cleanup(j);
		init_resp(&resp, rc);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	if (req->type != NPU_MSG_SUBMIT) {
		reply_wait(cidx, cfd, s->id, job_id, (int)g_cfg.job_timeout_ms);
		return;
	}
	init_resp(&resp, NPU_OK);
	resp.job_id = job_id;
	send_resp(cfd, &resp, &event_fd, event_fd >= 0 ? 1 : 0);
	if (event_fd >= 0)
		close(event_fd);
	return;

fail:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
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
		uint64_t start = now_us();
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_handle_cl_run(cidx, cfd, req, fds, nfds, now_us() - start);
		pthread_mutex_unlock(&g_mvpu_mu);
		return;
	}
	if (req->type == NPU_MSG_GRAPH_OPEN) {
		graph_handle_open(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_EDMA_RUN) {
		static pthread_mutex_t edma_mu = PTHREAD_MUTEX_INITIALIZER;
		uint64_t start = now_us();
		pthread_mutex_lock(&edma_mu);
		edma_handle_run(cfd, req, fds, nfds, now_us() - start);
		pthread_mutex_unlock(&edma_mu);
		return;
	}
	if (req->type == NPU_MSG_OPEN_FD) {
		handle_open_fd(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_SUBMIT || req->type == NPU_MSG_RUN) {
		handle_submit(cidx, cfd, req, fds, nfds);
		return;
	}

	if (nfds) {
		for (size_t i = 0; i < nfds; i++)
			close(fds[i]);
		init_resp(&resp, NPU_ERR_FDS);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}

	switch (req->type) {
	case NPU_MSG_CAPS: {
		init_resp(&resp, NPU_OK);
		struct npu_caps *c = &resp.payload.caps;
		bool has_apu = (access("/dev/apusys", R_OK | W_OK) == 0);
		c->proto_version = NPU_PROTO_VERSION;
		/* Resolve required entry points once. Explicit runtime paths also
		 * allow software runtimes and Linux test doubles without APUSYS. */
		if (has_apu || g_cfg.runtime_lib[0] == '/')
			c->dla = neuron_caps();
		if (has_apu || g_cfg.tflite_lib[0] == '/')
			c->tflite = tflite_caps();
		if (has_apu || g_cfg.graph_lib[0] == '/')
			c->graph = graph_caps();
		if (g_cfg.enable_mvpu && (has_apu || g_cfg.mvpu_lib[0] == '/'))
			c->mvpu = mvpu_caps(&c->max_wg_size);
		if (has_apu)
			c->edma = edma_caps();
		if (c->dla.flags) c->backends |= NPU_BACKEND_DLA;
		if (c->tflite.flags) c->backends |= NPU_BACKEND_TFLITE;
		if (c->graph.flags) c->backends |= NPU_BACKEND_GRAPH;
		if (c->mvpu.flags) c->backends |= NPU_BACKEND_MVPU_CL;
		if (c->edma.flags) c->backends |= NPU_BACKEND_EDMA;
		c->flags = c->dla.flags | c->tflite.flags | c->graph.flags |
			   c->mvpu.flags | c->edma.flags;
		c->mdla_cores = has_apu ? 2u : 0u;
		c->mvpu_cores = c->mvpu.flags ? 1u : 0u;
		c->max_workers = g_cfg.workers;
		c->max_io = NPU_MAX_IO;
		c->max_models = MAX_MODEL_INSTANCES;
		c->max_sessions = MAX_SESSIONS;
		c->max_jobs = MAX_JOBS;
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
	case NPU_MSG_CANCEL:
		init_resp(&resp, npu_sched_cancel(g_sched, cidx, req->session_id, req->job_id));
		send_resp(cfd, &resp, NULL, 0);
		break;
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

static bool send_greeting(int fd, int status)
{
	struct npu_greeting hello = { NPU_PROTO_MAGIC, NPU_PROTO_VERSION, status };
	ssize_t n;
	do {
		n = send(fd, &hello, sizeof(hello), MSG_NOSIGNAL | MSG_DONTWAIT);
	} while (n < 0 && errno == EINTR);
	return n == sizeof(hello);
}

static void *serve_client(void *arg)
{
	struct client *client = arg;
	if (!send_greeting(client->fd, NPU_OK))
		goto done;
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
done:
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
	int tick_ms = g_cfg.job_timeout_ms < 1000 ? (int)g_cfg.job_timeout_ms : 1000;
	while (!g_stop) {
		int rc = poll(pfds, 2, tick_ms);
		if (rc < 0 && errno == EINTR)
			continue;
		if (rc < 0) {
			perror("poll");
			status = 1;
			break;
		}
		if (!npu_sched_maintain(g_sched, now_us())) {
			/* No safe vendor abort is available. Let socket activation
			 * start a fresh daemon rather than reusing a live DMA slot. */
			fprintf(stderr, "npud: inference watchdog expired, terminating daemon\n");
			_exit(EXIT_FAILURE);
		}
		if (!rc && !active && !npu_sched_used(g_sched) && idle_timeout_s &&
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
			send_greeting(fd, NPU_ERR_BUSY);
			close(fd);
			continue;
		}
		clients[i].fd = fd;
		rc = pthread_create(&clients[i].thread, NULL, serve_client, &clients[i]);
		if (rc != 0) {
			fprintf(stderr, "npud: starting client worker: %s\n", strerror(rc));
			send_greeting(fd, NPU_ERR_BUSY);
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
		} else if (!strcmp(argv[i], "--job-timeout-ms") && i + 1 < argc) {
			char *end;
			const char *arg = argv[++i];
			unsigned long n = strtoul(arg, &end, 10);
			if (*arg < '0' || *arg > '9' || *end || !n || n > NPU_MAX_COMPILE_MS)
				return 2;
			g_cfg.job_timeout_ms = (uint32_t)n;
		} else if (!strcmp(argv[i], "--workers") && i + 1 < argc) {
			char *end;
			const char *arg = argv[++i];
			unsigned long n = strtoul(arg, &end, 10);
			if (*arg < '0' || *arg > '9' || *end || !n ||
			    n > MAX_JOBS || n > MAX_MODEL_INSTANCES) {
				fprintf(stderr, "npud: invalid worker count '%s'\n", arg);
				return 2;
			}
			g_cfg.workers = (unsigned int)n;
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
		} else {
			fprintf(stderr,
				"Usage: %s [--socket path] [--group gid] "
				"[--workers N] [--job-timeout-ms N] [--idle-timeout sec] [--dma-heap path] [--runtime-lib lib] "
				"[--tflite-lib lib] [--mvpu-lib lib] "
				"[--graph-lib lib] [--edma-lib lib] "
				"[--disable-mvpu] [--no-dmabuf-fd]\n", argv[0]);
			return 2;
		}
	}

	g_sched = npu_sched_create(MAX_JOBS, g_cfg.workers, g_cfg.job_timeout_ms);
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
