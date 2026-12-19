// SPDX-License-Identifier: MIT
/*
 * npud - MT6895 Neuron Runtime V2 bionic daemon.
 *
 * Runs inside a private bionic mount namespace launched by rubens-bionic-run.
 * Keeps /dev/apusys confined to this process and exposes a SOCK_SEQPACKET
 * socket for ordinary Debian glibc clients. Exits automatically after an
 * idle period with no connected clients so memory and APU backing pages drop
 * back to zero.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "npu_proto.h"

#define MAX_CLIENTS  32
#define MAX_SESSIONS 64

/* Vendor Neuron Runtime v5 (V2 API) ABI on MT6895. */
struct nr_tensor {
	void  *buffer;
	size_t length;
	int    fd;
};

struct nr_request {
	struct nr_tensor *inputs;
	struct nr_tensor *outputs;
};

typedef int (*nr_size_fn)(void *, uint64_t, size_t *);
_Static_assert(sizeof(struct nr_tensor) == 24 && sizeof(struct nr_request) == 16,
	       "ARM64 Neuron Runtime V2 ABI required");

struct nr_api {
	void *so;
	int  (*create)(const char *, size_t, void **, size_t);
	void (*release)(void *);
	int  (*get_inputs)(void *, size_t *);
	int  (*get_outputs)(void *, size_t *);
	nr_size_fn input_size;
	nr_size_fn output_size;
	int  (*run)(void *, struct nr_request);
};

struct model_entry {
	char     id[NPU_MAX_NAME];
	char     path[256];
	void    *rt;
	uint32_t num_inputs;
	uint32_t num_outputs;
	struct npu_tensor_desc inputs[NPU_MAX_IO];
	struct npu_tensor_desc outputs[NPU_MAX_IO];
};

struct session_entry {
	bool     in_use;
	int      client_idx;
	uint64_t id;
	size_t   model_idx;
};

struct client_entry {
	int fd;
};

static volatile sig_atomic_t g_stop;
static struct nr_api g_nr;
static struct model_entry g_models[NPU_MAX_MODELS];
static size_t g_num_models;
static struct session_entry g_sessions[MAX_SESSIONS];
static uint64_t g_next_session = 1;
static int g_heap_fd = -1;
/* -1 = untested, 0 = use mmap/fd=-1 copy path, 1 = direct DMA-BUF fd works */
static int g_dmabuf_direct = -1;
static bool g_force_copy;

static void on_signal(int sig)
{
	(void)sig;
	g_stop = 1;
}

static uint64_t now_us(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void *must_sym(void *so, const char *name)
{
	void *fn = dlsym(so, name);
	if (!fn) {
		fprintf(stderr, "npud: missing %s (%s)\n", name, dlerror());
		return NULL;
	}
	return fn;
}

static int ensure_neuron_loaded(void)
{
	if (g_nr.so)
		return 0;
	void *so = dlopen("libneuron_runtime.5.so", RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen libneuron_runtime.5.so failed: %s\n", dlerror());
		return -1;
	}
	g_nr.create      = must_sym(so, "NeuronRuntimeV2_create");
	g_nr.release     = must_sym(so, "NeuronRuntimeV2_release");
	g_nr.get_inputs  = must_sym(so, "NeuronRuntimeV2_getInputNumber");
	g_nr.get_outputs = must_sym(so, "NeuronRuntimeV2_getOutputNumber");
	g_nr.input_size  = must_sym(so, "NeuronRuntimeV2_getInputSize");
	g_nr.output_size = must_sym(so, "NeuronRuntimeV2_getOutputSize");
	g_nr.run         = must_sym(so, "NeuronRuntimeV2_run");
	if (!g_nr.create || !g_nr.release || !g_nr.get_inputs ||
	    !g_nr.get_outputs || !g_nr.input_size || !g_nr.output_size || !g_nr.run) {
		dlclose(so);
		memset(&g_nr, 0, sizeof(g_nr));
		return -1;
	}
	g_nr.so = so;
	fprintf(stderr, "npud: loaded libneuron_runtime.5.so\n");
	return 0;
}

static int load_manifest(const char *path)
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
	}
	fclose(fp);
	fprintf(stderr, "npud: registered %zu model(s) from %s\n", g_num_models, path);
	return 0;
}

static int ensure_model_loaded(struct model_entry *m)
{
	if (m->rt)
		return 0;
	if (ensure_neuron_loaded() != 0)
		return NPU_ERR_BACKEND;

	void *rt = NULL;
	int rc = g_nr.create(m->path, 1, &rt, 2);
	if (rc != 0 || !rt) {
		fprintf(stderr, "npud: NeuronRuntimeV2_create(%s) failed (%d)\n", m->path, rc);
		return NPU_ERR_BACKEND;
	}

	size_t ni = 0, no = 0;
	if (g_nr.get_inputs(rt, &ni) != 0 || g_nr.get_outputs(rt, &no) != 0 ||
	    !ni || !no || ni > NPU_MAX_IO || no > NPU_MAX_IO) {
		fprintf(stderr, "npud: invalid I/O counts for %s (%zu/%zu)\n", m->id, ni, no);
		g_nr.release(rt);
		return NPU_ERR_BACKEND;
	}

	for (size_t i = 0; i < ni; i++) {
		size_t sz = 0;
		if (g_nr.input_size(rt, i, &sz) != 0 || !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid input[%zu] size for %s\n", i, m->id);
			g_nr.release(rt);
			return NPU_ERR_BACKEND;
		}
		memset(&m->inputs[i], 0, sizeof(m->inputs[i]));
		m->inputs[i].bytes = sz;
	}
	for (size_t i = 0; i < no; i++) {
		size_t sz = 0;
		if (g_nr.output_size(rt, i, &sz) != 0 || !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid output[%zu] size for %s\n", i, m->id);
			g_nr.release(rt);
			return NPU_ERR_BACKEND;
		}
		memset(&m->outputs[i], 0, sizeof(m->outputs[i]));
		m->outputs[i].bytes = sz;
	}

	m->num_inputs = (uint32_t)ni;
	m->num_outputs = (uint32_t)no;
	m->rt = rt;
	fprintf(stderr, "npud: loaded model '%s' (%u in, %u out)\n",
		m->id, m->num_inputs, m->num_outputs);
	return NPU_OK;
}

static void release_all_models(void)
{
	if (!g_nr.release)
		return;
	for (size_t i = 0; i < g_num_models; i++) {
		if (g_models[i].rt) {
			g_nr.release(g_models[i].rt);
			g_models[i].rt = NULL;
			fprintf(stderr, "npud: released model '%s'\n", g_models[i].id);
		}
	}
}

static int send_resp(int cfd, const struct npu_resp *resp, const int *fds, size_t nfds)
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

static int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds)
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

static int alloc_dmabuf(size_t bytes)
{
	if (g_heap_fd < 0) {
		g_heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
		if (g_heap_fd < 0) {
			fprintf(stderr, "npud: open /dev/dma_heap/system failed: %m\n");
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

static void sync_buf(int fd, uint64_t flags)
{
	struct dma_buf_sync sync = { .flags = flags };
	while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) != 0 && errno == EINTR)
		;
}

static void fill_info(struct npu_resp_info *out, const struct session_entry *s,
		      const struct model_entry *m)
{
	memset(out, 0, sizeof(*out));
	out->session_id = s->id;
	out->num_inputs = m->num_inputs;
	out->num_outputs = m->num_outputs;
	out->dmabuf_direct = (g_dmabuf_direct == 1) ? 1u : 0u;
	for (uint32_t i = 0; i < m->num_inputs; i++)
		out->inputs[i] = m->inputs[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out->outputs[i] = m->outputs[i];
}

static struct session_entry *find_session(int cidx, uint64_t sid)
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

static void close_client_sessions(int cidx)
{
	for (size_t i = 0; i < MAX_SESSIONS; i++) {
		if (g_sessions[i].in_use && g_sessions[i].client_idx == cidx)
			g_sessions[i].in_use = false;
	}
}

static void init_resp(struct npu_resp *resp, int32_t status)
{
	memset(resp, 0, sizeof(*resp));
	resp->magic = NPU_PROTO_MAGIC;
	resp->version = NPU_PROTO_VERSION;
	resp->status = status;
}

static void handle_run(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto reply;
	}
	struct model_entry *m = &g_models[s->model_idx];
	if (req->num_inputs != m->num_inputs || req->num_outputs != m->num_outputs ||
	    nfds != (size_t)(m->num_inputs + m->num_outputs)) {
		init_resp(&resp, NPU_ERR_FDS);
		goto reply;
	}

	struct nr_tensor in_t[NPU_MAX_IO] = {0};
	struct nr_tensor out_t[NPU_MAX_IO] = {0};
	size_t map_len[NPU_MAX_IO * 2] = {0};
	void *mapped[NPU_MAX_IO * 2] = {0};

	for (size_t i = 0; i < nfds; i++) {
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		size_t expected = (size_t)(is_in ? m->inputs[idx].bytes : m->outputs[idx].bytes);
		off_t actual = lseek(fds[i], 0, SEEK_END);
		if (actual < 0 || (uint64_t)actual < expected) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto unmap;
		}
		void *p = mmap(NULL, expected, PROT_READ | PROT_WRITE, MAP_SHARED, fds[i], 0);
		if (p == MAP_FAILED) {
			init_resp(&resp, NPU_ERR_IO);
			goto unmap;
		}
		mapped[i] = p;
		map_len[i] = expected;
		struct nr_tensor *t = is_in ? &in_t[idx] : &out_t[idx];
		t->buffer = p;
		t->length = expected;
		t->fd = -1;
	}

	for (uint32_t i = 0; i < m->num_inputs; i++)
		sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
	for (uint32_t i = 0; i < m->num_outputs; i++) {
		/* Ensure stale output bytes never survive and flush zeros before DMA. */
		sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		memset(out_t[i].buffer, 0, out_t[i].length);
		sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
	}

	uint64_t t0 = now_us();
	int rc = -1;
	bool try_direct = !g_force_copy && g_dmabuf_direct != 0;
	if (try_direct) {
		for (uint32_t i = 0; i < m->num_inputs; i++)
			in_t[i].fd = fds[i];
		for (uint32_t i = 0; i < m->num_outputs; i++)
			out_t[i].fd = fds[m->num_inputs + i];
		struct nr_request nreq = { in_t, out_t };
		rc = g_nr.run(m->rt, nreq);
		if (g_dmabuf_direct == -1) {
			if (rc == 0) {
				g_dmabuf_direct = 1;
				fprintf(stderr, "npud: NeuronRuntimeV2 direct DMA-BUF fd works\n");
			} else {
				g_dmabuf_direct = 0;
				fprintf(stderr, "npud: NeuronRuntimeV2 rejected DMA-BUF fd (%d), falling back to mmap copy\n", rc);
			}
		}
	}
	if (rc != 0 && g_dmabuf_direct == 0) {
		for (uint32_t i = 0; i < m->num_outputs; i++)
			sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		for (uint32_t i = 0; i < m->num_inputs; i++)
			in_t[i].fd = -1;
		for (uint32_t i = 0; i < m->num_outputs; i++)
			out_t[i].fd = -1;
		struct nr_request nreq = { in_t, out_t };
		rc = g_nr.run(m->rt, nreq);
		for (uint32_t i = 0; i < m->num_outputs; i++)
			sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
	}
	uint64_t elapsed = now_us() - t0;

	for (uint32_t i = 0; i < m->num_inputs; i++)
		sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);

	if (rc != 0) {
		fprintf(stderr, "npud: NeuronRuntimeV2_run('%s') failed (%d)\n", m->id, rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}

unmap:
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i])
			munmap(mapped[i], map_len[i]);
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

	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);

	switch (req->type) {
	case NPU_MSG_LIST:
		init_resp(&resp, NPU_OK);
		resp.payload.list.count = (uint32_t)g_num_models;
		for (size_t i = 0; i < g_num_models; i++)
			strncpy(resp.payload.list.names[i], g_models[i].id, NPU_MAX_NAME - 1);
		send_resp(cfd, &resp, NULL, 0);
		break;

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
		size_t sidx = MAX_SESSIONS;
		for (size_t i = 0; i < MAX_SESSIONS; i++) {
			if (!g_sessions[i].in_use) {
				sidx = i;
				break;
			}
		}
		if (sidx == MAX_SESSIONS) {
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
		struct session_entry *s = &g_sessions[sidx];
		s->in_use = true;
		s->client_idx = cidx;
		s->id = g_next_session++;
		s->model_idx = midx;
		init_resp(&resp, NPU_OK);
		fill_info(&resp.payload.info, s, &g_models[midx]);
		send_resp(cfd, &resp, NULL, 0);
		break;
	}

	case NPU_MSG_INFO: {
		struct session_entry *s = find_session(cidx, req->session_id);
		if (!s) {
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
			s->in_use = false;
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
		fprintf(stderr, "npud: listen failed: %m\n");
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
		} else if (!strcmp(argv[i], "--no-dmabuf-fd")) {
			g_force_copy = true;
			g_dmabuf_direct = 0;
		} else {
			fprintf(stderr, "Usage: %s [--models file] [--socket path] [--group gid] [--idle-timeout sec] [--no-dmabuf-fd]\n", argv[0]);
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

	struct client_entry clients[MAX_CLIENTS];
	for (int i = 0; i < MAX_CLIENTS; i++)
		clients[i].fd = -1;

	uint64_t last_active = now_us();

	while (!g_stop) {
		struct pollfd pfds[1 + MAX_CLIENTS];
		int pmap[1 + MAX_CLIENTS];
		nfds_t npfds = 0;

		pfds[npfds].fd = listen_fd;
		pfds[npfds].events = POLLIN;
		pfds[npfds].revents = 0;
		pmap[npfds++] = -1;

		int active_clients = 0;
		for (int i = 0; i < MAX_CLIENTS; i++) {
			if (clients[i].fd < 0)
				continue;
			active_clients++;
			pfds[npfds].fd = clients[i].fd;
			pfds[npfds].events = POLLIN;
			pfds[npfds].revents = 0;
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
					if (clients[i].fd < 0) {
						slot = i;
						break;
					}
				}
				if (slot >= 0) {
					clients[slot].fd = cfd;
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
			int cfd = clients[cidx].fd;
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
				clients[cidx].fd = -1;
				last_active = now_us();
			}
		}
	}

	for (int i = 0; i < MAX_CLIENTS; i++) {
		if (clients[i].fd >= 0) {
			close_client_sessions(i);
			close(clients[i].fd);
		}
	}
	release_all_models();
	if (g_heap_fd >= 0)
		close(g_heap_fd);
	close(listen_fd);
	if (sock_path && !lfds)
		unlink(sock_path);
	return 0;
}
