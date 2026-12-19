// SPDX-License-Identifier: MIT
/*
 * npud - Unified MT6895 NPU daemon.
 *
 * Exposes a SOCK_SEQPACKET socket for Debian glibc clients and lazily loads:
 *   - backend_neuron.c  (.dla via libneuron_runtime.5.so)
 *   - backend_tflite.c  (.tflite via libtflite_mtk.so)
 *   - backend_adapter.c (rubens-preview-nr via libneuron_adapter_mgvi.so)
 *   - backend_mvpu.c    (MVPU OpenCL 1.2 via libmvpu_runtime.so)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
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

struct npud_config g_cfg = {
	.dma_heap    = "/dev/dma_heap/system",
	.runtime_lib = "libneuron_runtime.5.so",
	.tflite_lib  = "libtflite_mtk.so",
	.adapter_lib = "libneuron_adapter_mgvi.so",
	.mvpu_lib    = "libmvpu_runtime.so",
	.enable_mvpu = true,
	.force_copy  = false,
};

static volatile sig_atomic_t g_stop;

static void on_signal(int sig)
{
	(void)sig;
	g_stop = 1;
}

static int ensure_model_loaded(struct model_entry *m)
{
	if (m->rt)
		return NPU_OK;
	return m->is_tflite ? tflite_load_model(m) : neuron_load_model(m);
}

static void handle_run(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || s->is_stream || s->is_cl) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto reply;
	}
	struct model_entry *m = &g_models[s->model_idx];
	if (req->num_inputs != m->num_inputs || req->num_outputs != m->num_outputs ||
	    nfds != (size_t)(m->num_inputs + m->num_outputs)) {
		init_resp(&resp, NPU_ERR_FDS);
		goto reply;
	}

	void *mapped[NPU_MAX_IO * 2] = {0};
	size_t map_len[NPU_MAX_IO * 2] = {0};

	for (size_t i = 0; i < nfds; i++) {
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		size_t expected = (size_t)(is_in ? m->inputs[idx].bytes : m->outputs[idx].bytes);
		off_t actual = lseek(fds[i], 0, SEEK_END);
		if (actual < 0 || (uint64_t)actual < expected) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto reply;
		}
	}

	int status = NPU_OK;
	uint64_t t0 = now_us();
	int rc = m->is_tflite ? tflite_run_model(m, fds, nfds, mapped, map_len, &status)
			      : neuron_run_model(m, fds, nfds, mapped, map_len, &status);
	uint64_t elapsed = now_us() - t0;

	unmap_dmabuf_tensors(nfds, mapped, map_len);
	if (status != NPU_OK) {
		init_resp(&resp, status);
	} else if (rc != 0) {
		fprintf(stderr, "npud: run('%s') failed (%d)\n", m->id, rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}

reply:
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
	if (req->type == NPU_MSG_RUN) {
		handle_run(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_CL_BUILD) {
		mvpu_handle_cl_build(cidx, cfd, req, fds, nfds);
		return;
	}
	if (req->type == NPU_MSG_CL_RUN) {
		mvpu_handle_cl_run(cidx, cfd, req, fds, nfds);
		return;
	}

	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);

	switch (req->type) {
	case NPU_MSG_LIST: {
		init_resp(&resp, NPU_OK);
		size_t n = 0;
		for (size_t i = 0; i < g_num_models && n < NPU_MAX_MODELS; i++)
			strncpy(resp.payload.list.names[n++], g_models[i].id, NPU_MAX_NAME - 1);
		if (n < NPU_MAX_MODELS)
			strncpy(resp.payload.list.names[n++], NPU_STREAM_RUBENS_NR, NPU_MAX_NAME - 1);
		resp.payload.list.count = (uint32_t)n;
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
	case NPU_MSG_OPEN: {
		if (!memchr(req->model_id, '\0', sizeof(req->model_id))) {
			init_resp(&resp, NPU_ERR_PROTO);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		size_t midx = g_num_models;
		for (size_t i = 0; i < g_num_models; i++) {
			if (!strcmp(g_models[i].id, req->model_id)) {
				midx = i;
				break;
			}
		}
		if (midx == g_num_models) {
			init_resp(&resp, NPU_ERR_UNKNOWN_MODEL);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		struct session_entry *s = alloc_session_slot();
		if (!s) {
			init_resp(&resp, NPU_ERR_LIMIT);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		int rc = ensure_model_loaded(&g_models[midx]);
		if (rc != NPU_OK) {
			init_resp(&resp, rc);
			send_resp(cfd, &resp, NULL, 0);
			break;
		}
		s->in_use = true;
		s->client_idx = cidx;
		s->id = g_next_session++;
		s->model_idx = midx;
		init_resp(&resp, NPU_OK);
		fill_info(&resp.payload.info, s, &g_models[midx]);
		send_resp(cfd, &resp, NULL, 0);
		break;
	}
	case NPU_MSG_STREAM_OPEN:
		adapter_handle_stream_open(cidx, cfd, req);
		break;
	case NPU_MSG_STREAM_RUN:
		adapter_handle_stream_run(cidx, cfd, req);
		break;
	case NPU_MSG_INFO: {
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s) {
			init_resp(&resp, NPU_ERR_INVALID_SESSION);
		} else {
			init_resp(&resp, NPU_OK);
			fill_info(&resp.payload.info, s, s->is_stream ? NULL : &g_models[s->model_idx]);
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

int main(int argc, char **argv)
{
	const char *models_path = "/etc/npu-mt6895/models.conf";
	const char *sock_path = NULL;
	int sock_gid = -1;
	unsigned int idle_timeout_s = 30;

	setbuf(stdout, NULL);
	setbuf(stderr, NULL);
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--models") && i + 1 < argc) {
			models_path = argv[++i];
		} else if (!strcmp(argv[i], "--socket") && i + 1 < argc) {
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
		} else if (!strcmp(argv[i], "--adapter-lib") && i + 1 < argc) {
			g_cfg.adapter_lib = argv[++i];
		} else if (!strcmp(argv[i], "--mvpu-lib") && i + 1 < argc) {
			g_cfg.mvpu_lib = argv[++i];
		} else if (!strcmp(argv[i], "--disable-mvpu")) {
			g_cfg.enable_mvpu = false;
		} else if (!strcmp(argv[i], "--no-dmabuf-fd")) {
			g_cfg.force_copy = true;
			g_dmabuf_mode = 0;
		} else {
			fprintf(stderr,
				"Usage: %s [--models file] [--socket path] [--group gid] "
				"[--idle-timeout sec] [--dma-heap path] [--runtime-lib lib] "
				"[--tflite-lib lib] [--adapter-lib lib] [--mvpu-lib lib] "
				"[--disable-mvpu] [--no-dmabuf-fd]\n", argv[0]);
			return 2;
		}
	}

	if (load_manifest(models_path) != 0)
		return 1;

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

	int clients[MAX_CLIENTS];
	for (int i = 0; i < MAX_CLIENTS; i++)
		clients[i] = -1;
	uint64_t last_active = now_us();

	while (!g_stop) {
		struct pollfd pfds[1 + MAX_CLIENTS];
		int pmap[1 + MAX_CLIENTS];
		nfds_t npfds = 0;

		pfds[npfds] = (struct pollfd){ .fd = listen_fd, .events = POLLIN };
		pmap[npfds++] = -1;

		int active_clients = 0;
		for (int i = 0; i < MAX_CLIENTS; i++) {
			if (clients[i] < 0)
				continue;
			active_clients++;
			pfds[npfds] = (struct pollfd){ .fd = clients[i], .events = POLLIN };
			pmap[npfds++] = i;
		}

		int prc = poll(pfds, npfds, 1000);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			perror("poll");
			break;
		}
		if (prc == 0) {
			if (active_clients == 0 && idle_timeout_s > 0 &&
			    (now_us() - last_active) >= (uint64_t)idle_timeout_s * 1000000ULL) {
				fprintf(stderr, "npud: idle timeout reached (%us), exiting\n", idle_timeout_s);
				break;
			}
			continue;
		}

		if (pfds[0].revents & POLLIN) {
			int cfd = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
			if (cfd >= 0) {
				int slot = -1;
				for (int i = 0; i < MAX_CLIENTS; i++) {
					if (clients[i] < 0) {
						slot = i;
						break;
					}
				}
				if (slot >= 0) {
					clients[slot] = cfd;
					last_active = now_us();
				} else {
					close(cfd);
				}
			}
		}

		for (nfds_t i = 1; i < npfds; i++) {
			if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR)))
				continue;
			int cidx = pmap[i];
			int cfd = clients[cidx];
			struct npu_req req;
			int fds[NPU_MAX_IO * 2];
			size_t nfds_rx = 0;
			int r = recv_req(cfd, &req, fds, &nfds_rx);
			if (r == 1) {
				handle_request(cidx, cfd, &req, fds, nfds_rx);
				last_active = now_us();
			} else if (r == -2) {
				struct npu_resp resp;
				init_resp(&resp, NPU_ERR_PROTO);
				send_resp(cfd, &resp, NULL, 0);
				last_active = now_us();
			} else {
				close_client_sessions(cidx);
				close(cfd);
				clients[cidx] = -1;
				last_active = now_us();
			}
		}
	}

	for (int i = 0; i < MAX_CLIENTS; i++) {
		if (clients[i] >= 0) {
			close_client_sessions(i);
			close(clients[i]);
		}
	}
	release_all_models();
	close_dmabuf_heap();
	close(listen_fd);
	if (sock_path && !lfds)
		unlink(sock_path);
	return 0;
}
