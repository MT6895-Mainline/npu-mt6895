// SPDX-License-Identifier: MIT
/*
 * mvpud - Standalone on-demand MT6895 MVPU OpenCL 1.2 daemon (Android bionic).
 *
 * Isolates the proprietary stock libmvpu_runtime.so stack behind its own
 * systemd-activated SOCK_SEQPACKET socket (/run/npu-mt6895/mvpu.sock) while
 * npud remains pure native glibc (NeuroPilot 6). Clients talk to both
 * transparently through libnpu-mt6895.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include "mvpud_internal.h"

struct mvpu_config g_cfg = {
	.mvpu_lib    = "libmvpu_runtime.so",
};

static volatile sig_atomic_t g_stop;
static pthread_mutex_t g_mvpu_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned int g_idle_sec = 30;
static _Atomic int g_active_clients;

struct client_arg {
	int fd;
	int idx;
};

static void on_sig(int sig)
{
	(void)sig;
	g_stop = 1;
}

static void handle_req(int cidx, int cfd, const struct npu_req *req, int *fds, size_t nfds)
{
	struct npu_resp resp;
	init_resp(&resp, NPU_OK);
	switch (req->type) {
	case NPU_MSG_CAPS: {
		struct npu_caps *c = &resp.caps;
		memset(c, 0, sizeof(*c));
		c->proto_version = NPU_PROTO_VERSION;
		pthread_mutex_lock(&g_mvpu_mu);
		c->mvpu = mvpu_caps(&c->max_wg_size);
		pthread_mutex_unlock(&g_mvpu_mu);
		if (c->mvpu.flags) {
			c->backends = NPU_BACKEND_MVPU_CL;
			c->flags = c->mvpu.flags;
			c->mvpu_cores = 1u;
		}
		c->max_io = NPU_MAX_IO;
		c->max_sessions = MAX_SESSIONS;
		break;
	}
	case NPU_MSG_CL_BUILD:
		pthread_mutex_lock(&g_mvpu_mu);
		resp.status = nfds == 1 ? mvpu_build(cidx, req->kernel_name, fds[0],
						      req->alloc_bytes, &resp.kernel_id) : NPU_ERR_FDS;
		pthread_mutex_unlock(&g_mvpu_mu);
		break;
	case NPU_MSG_CL_RUN: {
		struct mvpu_job launch = {
			.owner = { cidx, req->session_id },
			.launch = &req->cl, .work_dim = req->flags,
			.num_buffers = req->num_buffers, .num_scalars = req->num_scalars,
			.fds = fds, .nfds = nfds,
		};
		struct npu_job job = { .run = mvpu_run, .arg = &launch };
		resp.status = npu_job_serial(&g_mvpu_mu, job, &resp.profile);
		break;
	}
	case NPU_MSG_CLOSE:
		pthread_mutex_lock(&g_mvpu_mu);
		resp.status = nfds ? NPU_ERR_FDS : mvpu_close_kernel(cidx, req->session_id);
		pthread_mutex_unlock(&g_mvpu_mu);
		break;
	default:
		resp.status = NPU_ERR_UNSUPPORTED;
		break;
	}
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, req->type, &resp, NULL, 0);
}

static void *client_thread(void *arg)
{
	struct client_arg *ca = arg;
	int cfd = ca->fd, cidx = ca->idx;
	free(ca);

	struct npu_greeting hello = {
		.magic = NPU_PROTO_MAGIC,
		.version = NPU_PROTO_VERSION,
		.status = NPU_OK,
	};
	(void)send(cfd, &hello, sizeof(hello), MSG_NOSIGNAL);

	while (!g_stop) {
		struct npu_req req;
		int fds[NPU_MAX_IO * 2];
		size_t nfds = 0;
		int rc = recv_req(cfd, &req, fds, &nfds);
		if (rc == 0)
			break;
		if (rc == -2) {
			struct npu_resp resp;
			init_resp(&resp, NPU_ERR_PROTO);
			send_resp(cfd, 0, &resp, NULL, 0);
			continue;
		}
		if (rc < 0)
			break;
		handle_req(cidx, cfd, &req, fds, nfds);
	}
	pthread_mutex_lock(&g_mvpu_mu);
	mvpu_close_client(cidx);
	pthread_mutex_unlock(&g_mvpu_mu);
	close(cfd);
	g_active_clients--;
	return NULL;
}

static int get_systemd_socket(void)
{
	const char *pid_s = getenv("LISTEN_PID");
	const char *fds_s = getenv("LISTEN_FDS");
	if (!pid_s || !fds_s)
		return -1;
	if ((pid_t)strtol(pid_s, NULL, 10) != getpid() || atoi(fds_s) < 1)
		return -1;
	return 3; /* SD_LISTEN_FDS_START */
}

static int bind_socket(const char *path, gid_t gid)
{
	if (strlen(path) >= sizeof(((struct sockaddr_un *)0)->sun_path))
		return -1;
	unlink(path);
	int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
	    listen(fd, 8) != 0) {
		close(fd);
		return -1;
	}
	if (gid != (gid_t)-1)
		(void)chown(path, -1, gid);
	(void)chmod(path, 0660);
	return fd;
}

int main(int argc, char **argv)
{
	const char *sock_path = NPU_DEFAULT_MVPU_SOCK;
	gid_t gid = (gid_t)-1;
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--socket") && i + 1 < argc) {
			sock_path = argv[++i];
		} else if (!strcmp(argv[i], "--group") && i + 1 < argc) {
			gid = (gid_t)strtoul(argv[++i], NULL, 10);
		} else if (!strcmp(argv[i], "--idle-timeout") && i + 1 < argc) {
			g_idle_sec = (unsigned int)strtoul(argv[++i], NULL, 10);
		} else if (!strcmp(argv[i], "--mvpu-lib") && i + 1 < argc) {
			g_cfg.mvpu_lib = argv[++i];
		} else if (!strcmp(argv[i], "--no-dmabuf-fd")) {
			g_cfg.force_copy = true;
		} else {
			fprintf(stderr,
				"Usage: %s [--socket path] [--group gid] "
				"[--idle-timeout sec] [--mvpu-lib lib] [--no-dmabuf-fd]\n",
				argv[0]);
			return 2;
		}
	}

	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);
	signal(SIGPIPE, SIG_IGN);

	int lfd = get_systemd_socket();
	bool owned_sock = false;
	if (lfd < 0) {
		lfd = bind_socket(sock_path, gid);
		if (lfd < 0) {
			perror("mvpud: socket");
			return 1;
		}
		owned_sock = true;
		fprintf(stderr, "mvpud: listening on %s (idle_timeout=%us)\n",
			sock_path, g_idle_sec);
	}

	int next_cidx = 1;
	while (!g_stop) {
		struct pollfd pfd = { .fd = lfd, .events = POLLIN };
		int timeout = (g_idle_sec > 0 && g_active_clients == 0) ? (int)(g_idle_sec * 1000u) : 1000;
		int rc = poll(&pfd, 1, timeout);
		if (rc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (rc == 0) {
			if (g_idle_sec > 0 && g_active_clients == 0) {
				fprintf(stderr, "mvpud: idle timeout, exiting\n");
				break;
			}
			continue;
		}
		int cfd = accept4(lfd, NULL, NULL, SOCK_CLOEXEC);
		if (cfd < 0)
			continue;
		if (g_active_clients >= MAX_CLIENTS) {
			struct npu_greeting busy = {
				.magic = NPU_PROTO_MAGIC,
				.version = NPU_PROTO_VERSION,
				.status = NPU_ERR_BUSY,
			};
			(void)send(cfd, &busy, sizeof(busy), MSG_NOSIGNAL);
			close(cfd);
			continue;
		}
		struct client_arg *ca = malloc(sizeof(*ca));
		if (!ca) {
			close(cfd);
			continue;
		}
		ca->fd = cfd;
		ca->idx = next_cidx++;
		g_active_clients++;
		pthread_t tid;
		if (pthread_create(&tid, NULL, client_thread, ca) != 0) {
			g_active_clients--;
			free(ca);
			close(cfd);
			continue;
		}
		pthread_detach(tid);
	}

	pthread_mutex_lock(&g_mvpu_mu);
	mvpu_release_all();
	pthread_mutex_unlock(&g_mvpu_mu);
	close(lfd);
	if (owned_sock)
		unlink(sock_path);
	return 0;
}
