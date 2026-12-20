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
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <linux/dma-buf.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/vfs.h>
#include <time.h>
#include <unistd.h>

#include "npud_internal.h"

struct npud_config g_cfg = {
	.dma_heap    = "/dev/dma_heap/system",
	.mvpu_lib    = "libmvpu_runtime.so",
	.enable_mvpu = true,
};

static volatile sig_atomic_t g_stop;
static pthread_mutex_t g_mvpu_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sess_mu = PTHREAD_MUTEX_INITIALIZER;
static struct session_entry g_sessions[MAX_SESSIONS];
static uint64_t g_next_sid = 1;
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

/* ---- Minimal helpers required by backend_mvpu.c ---- */

uint64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

void *must_sym(void *so, const char *name)
{
	void *p = dlsym(so, name);
	if (!p)
		fprintf(stderr, "mvpud: missing symbol %s\n", name);
	return p;
}

char *map_source(int fd, size_t len)
{
	struct stat st;
	int seals = fcntl(fd, F_GET_SEALS);
	if (seals < 0 || (seals & NPU_IMMUTABLE_SEALS) != NPU_IMMUTABLE_SEALS ||
	    fstat(fd, &st) || st.st_size < (off_t)len)
		return NULL;
	void *p = mmap(NULL, len + 1, PROT_READ, MAP_SHARED, fd, 0);
	if (p == MAP_FAILED)
		return NULL;
	return p;
}

bool is_dmabuf(int fd)
{
	struct statfs fs;
	/* DMA_BUF_MAGIC from linux/magic.h is missing in older NDKs. */
	return fstatfs(fd, &fs) == 0 && fs.f_type == 0x444d4142;
}

struct build_probe {
	const void *symbol;
	const uint8_t *want;
	bool matched;
};

static int match_build(struct dl_phdr_info *info, size_t size, void *data)
{
	(void)size;
	struct build_probe *probe = data;
	Dl_info sym;
	if (!dladdr(probe->symbol, &sym) || !sym.dli_fbase ||
	    (uintptr_t)sym.dli_fbase != (uintptr_t)info->dlpi_addr)
		return 0;
	for (ElfW(Half) i = 0; i < info->dlpi_phnum; i++) {
		const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
		if (ph->p_type != PT_NOTE || ph->p_filesz < sizeof(ElfW(Nhdr)))
			continue;
		const uint8_t *p = (const uint8_t *)(info->dlpi_addr + ph->p_vaddr);
		const uint8_t *end = p + ph->p_filesz;
		while (p + sizeof(ElfW(Nhdr)) <= end) {
			const ElfW(Nhdr) *nh = (const ElfW(Nhdr) *)p;
			size_t namesz = (nh->n_namesz + 3u) & ~3u;
			size_t descsz = (nh->n_descsz + 3u) & ~3u;
			p += sizeof(*nh);
			if (p + namesz + descsz > end)
				break;
			if (nh->n_type == NT_GNU_BUILD_ID && nh->n_namesz == 4 &&
			    nh->n_descsz == 16 && !memcmp(p, "GNU", 4) &&
			    !memcmp(p + namesz, probe->want, 16)) {
				probe->matched = true;
				return 1;
			}
			p += namesz + descsz;
		}
	}
	return 1;
}

bool vendor_build(const void *symbol, const uint8_t build_id[16])
{
	struct build_probe probe = { .symbol = symbol, .want = build_id };
	dl_iterate_phdr(match_build, &probe);
	return probe.matched;
}

void sync_buf(int fd, uint64_t flags)
{
	struct dma_buf_sync s = { .flags = flags };
	(void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

void init_resp(struct npu_resp *resp, int32_t status)
{
	memset(resp, 0, sizeof(*resp));
	resp->magic = NPU_PROTO_MAGIC;
	resp->version = NPU_PROTO_VERSION;
	resp->status = status;
}

int send_resp(int cfd, uint32_t type, struct npu_resp *resp, const int *fds, size_t nfds)
{
	resp->type = type;
	size_t len = npu_resp_bytes(resp, sizeof(*resp));
	if (!len)
		return -1;
	struct iovec iov = { .iov_base = resp, .iov_len = len };
	struct msghdr msg = { .msg_iov = &iov, .msg_iovlen = 1 };
	char cbuf[CMSG_SPACE(sizeof(int) * 4)];
	if (nfds > 0 && fds) {
		memset(cbuf, 0, CMSG_SPACE(sizeof(int) * nfds));
		msg.msg_control = cbuf;
		msg.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
		struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
		cm->cmsg_level = SOL_SOCKET;
		cm->cmsg_type = SCM_RIGHTS;
		cm->cmsg_len = CMSG_LEN(sizeof(int) * nfds);
		memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);
	}
	ssize_t n;
	do {
		n = sendmsg(cfd, &msg, MSG_NOSIGNAL);
	} while (n < 0 && errno == EINTR);
	return n == (ssize_t)len ? 0 : -1;
}

int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds)
{
	*nfds = 0;
	struct iovec iov = { .iov_base = req, .iov_len = sizeof(*req) };
	char cbuf[CMSG_SPACE(sizeof(int) * (NPU_MAX_IO * 2))];
	struct msghdr msg = {
		.msg_iov = &iov,
		.msg_iovlen = 1,
		.msg_control = cbuf,
		.msg_controllen = sizeof(cbuf),
	};
	ssize_t n;
	do {
		n = recvmsg(cfd, &msg, MSG_CMSG_CLOEXEC);
	} while (n < 0 && errno == EINTR);
	if (n == 0)
		return 1; /* peer closed */
	if (n < 0)
		return -1;
	size_t got = 0;
	for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
		if (cm->cmsg_level != SOL_SOCKET || cm->cmsg_type != SCM_RIGHTS)
			continue;
		size_t cnt = (cm->cmsg_len - CMSG_LEN(0)) / sizeof(int);
		const int *in = (const int *)CMSG_DATA(cm);
		for (size_t i = 0; i < cnt; i++) {
			if (got < NPU_MAX_IO * 2)
				fds[got++] = in[i];
			else
				close(in[i]);
		}
	}
	*nfds = got;
	if ((msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) || (size_t)n < NPU_REQ_HEADER ||
	    req->magic != NPU_PROTO_MAGIC || req->version != NPU_PROTO_VERSION ||
	    (size_t)n != npu_req_bytes(req)) {
		for (size_t i = 0; i < got; i++)
			close(fds[i]);
		*nfds = 0;
		return -2;
	}
	return 0;
}

struct session_entry *alloc_session_slot(int cidx)
{
	pthread_mutex_lock(&g_sess_mu);
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (!g_sessions[i].in_use) {
			memset(&g_sessions[i], 0, sizeof(g_sessions[i]));
			g_sessions[i].in_use = true;
			g_sessions[i].is_cl = true;
			g_sessions[i].client_idx = cidx;
			g_sessions[i].id = g_next_sid++;
			pthread_mutex_unlock(&g_sess_mu);
			return &g_sessions[i];
		}
	}
	pthread_mutex_unlock(&g_sess_mu);
	return NULL;
}

struct session_entry *find_session(int cidx, uint64_t sid)
{
	pthread_mutex_lock(&g_sess_mu);
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (g_sessions[i].in_use && g_sessions[i].client_idx == cidx &&
		    g_sessions[i].id == sid) {
			pthread_mutex_unlock(&g_sess_mu);
			return &g_sessions[i];
		}
	}
	pthread_mutex_unlock(&g_sess_mu);
	return NULL;
}

void free_session_slot(struct session_entry *s)
{
	pthread_mutex_lock(&g_sess_mu);
	memset(s, 0, sizeof(*s));
	pthread_mutex_unlock(&g_sess_mu);
}

void close_client_sessions(int cidx)
{
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		pthread_mutex_lock(&g_sess_mu);
		bool mine = g_sessions[i].in_use && g_sessions[i].client_idx == cidx;
		pthread_mutex_unlock(&g_sess_mu);
		if (!mine)
			continue;
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_release_session(&g_sessions[i]);
		pthread_mutex_unlock(&g_mvpu_mu);
		free_session_slot(&g_sessions[i]);
	}
}

static void handle_req(int cidx, int cfd, const struct npu_req *req, int *fds, size_t nfds)
{
	struct npu_resp resp;
	if (req->type == NPU_MSG_CAPS) {
		for (size_t i = 0; i < nfds; i++)
			close(fds[i]);
		init_resp(&resp, NPU_OK);
		struct npu_caps *c = &resp.caps;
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
		send_resp(cfd, req->type, &resp, NULL, 0);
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
	if (req->type == NPU_MSG_CLOSE) {
		for (size_t i = 0; i < nfds; i++)
			close(fds[i]);
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s) {
			init_resp(&resp, NPU_ERR_INVALID_SESSION);
			send_resp(cfd, req->type, &resp, NULL, 0);
			return;
		}
		pthread_mutex_lock(&g_mvpu_mu);
		mvpu_release_session(s);
		pthread_mutex_unlock(&g_mvpu_mu);
		free_session_slot(s);
		init_resp(&resp, NPU_OK);
		send_resp(cfd, req->type, &resp, NULL, 0);
		return;
	}
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	init_resp(&resp, NPU_ERR_UNSUPPORTED);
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
		if (rc == 1)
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
	close_client_sessions(cidx);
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
