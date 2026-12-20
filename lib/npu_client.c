// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "npu_mt6895.h"
#include "npu_proto.h"

/* Each socket has its own ordered RPC stream. A blocking inference WAIT
 * must never hold up a launch on the independent MVPU device. */
struct channel {
	int fd;
	pthread_mutex_t mu;
};

struct npu_ctx {
	struct channel npu, mvpu;
	uint64_t mvpu_generation; /* protected by mvpu.mu */
	char mvpu_sock[sizeof(((struct sockaddr_un *)0)->sun_path)];
	_Atomic int last_err;
};

static int set_err(npu_ctx *ctx, int err)
{
	if (ctx)
		ctx->last_err = err;
	return err;
}

int npu_last_error(const npu_ctx *ctx)
{
	return ctx ? ctx->last_err : NPU_ERR_PROTO;
}

struct session {
	npu_ctx *ctx;
	uint64_t id;
};

struct npu_inference {
	struct session session;
	uint64_t pending;
	uint32_t num_inputs;
	uint32_t num_outputs;
};

struct npu_dla_model {
	npu_inference inference;
};

struct npu_graph_model {
	npu_inference inference;
};

struct npu_cl_kernel {
	struct session session;
	uint64_t generation;
};

/* Caller owns channel->mu. A peer disconnect invalidates the stream.
 * A server-side NPU_ERR_IO or a bad local buffer FD does not. */
static int exchange(struct channel *channel, const struct npu_req *req,
		    const int *tx_fds, size_t tx_nfds, struct npu_resp *resp, int *out_fd)
{
	int sfd = channel->fd;
	if (sfd < 0)
		return NPU_ERR_IO;
	size_t len = npu_req_bytes(req);
	if (!len)
		return NPU_ERR_PROTO;
	struct iovec tx_iov = { .iov_base = (void *)req, .iov_len = len };
	struct msghdr tx_msg = { .msg_iov = &tx_iov, .msg_iovlen = 1 };
	char tx_cbuf[CMSG_SPACE(sizeof(int) * (NPU_MAX_IO * 2))];

	if (tx_nfds > 0) {
		if (tx_nfds > NPU_MAX_IO * 2 || !tx_fds)
			return NPU_ERR_FDS;
		memset(tx_cbuf, 0, CMSG_SPACE(sizeof(int) * tx_nfds));
		tx_msg.msg_control = tx_cbuf;
		tx_msg.msg_controllen = CMSG_SPACE(sizeof(int) * tx_nfds);
		struct cmsghdr *cmsg = CMSG_FIRSTHDR(&tx_msg);
		cmsg->cmsg_level = SOL_SOCKET;
		cmsg->cmsg_type = SCM_RIGHTS;
		cmsg->cmsg_len = CMSG_LEN(sizeof(int) * tx_nfds);
		memcpy(CMSG_DATA(cmsg), tx_fds, sizeof(int) * tx_nfds);
	}

	ssize_t n;
	do {
		n = sendmsg(sfd, &tx_msg, MSG_NOSIGNAL);
	} while (n < 0 && errno == EINTR);
	if (n != (ssize_t)len) {
		if (n < 0 && (errno == EPIPE || errno == ECONNRESET || errno == ENOTCONN))
			goto disconnected;
		return NPU_ERR_IO;
	}

	struct iovec rx_iov = { .iov_base = resp, .iov_len = sizeof(*resp) };
	char rx_cbuf[CMSG_SPACE(sizeof(int) * 4)];
	struct msghdr rx_msg = {
		.msg_iov = &rx_iov,
		.msg_iovlen = 1,
		.msg_control = rx_cbuf,
		.msg_controllen = sizeof(rx_cbuf),
	};
	do {
		n = recvmsg(sfd, &rx_msg, MSG_CMSG_CLOEXEC);
	} while (n < 0 && errno == EINTR);
	if (n <= 0)
		goto disconnected;

	/* ALLOC and SUBMIT may return one descriptor. Drain SCM_RIGHTS even
	 * on a truncated or malformed packet so no descriptors leak. */
	int fd = -1;
	size_t got = 0;
	for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&rx_msg); cmsg; cmsg = CMSG_NXTHDR(&rx_msg, cmsg)) {
		if (cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS)
			continue;
		size_t cnt = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
		const int *fds = (const int *)CMSG_DATA(cmsg);
		for (size_t i = 0; i < cnt; i++) {
			if (got++ == 0)
				fd = fds[i];
			else
				close(fds[i]);
		}
	}

	int rc;
	if ((size_t)n != npu_resp_bytes(resp, (size_t)n) || (rx_msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) ||
	    resp->magic != NPU_PROTO_MAGIC || resp->version != NPU_PROTO_VERSION ||
	    resp->type != req->type)
		rc = NPU_ERR_PROTO;
	else if (resp->status == NPU_OK && got != (out_fd ? 1u : 0u))
		rc = NPU_ERR_FDS;
	else
		rc = resp->status;
	if (rc == NPU_OK && out_fd)
		*out_fd = fd;
	else if (fd >= 0)
		close(fd);
	return rc;

disconnected:
	close(sfd);
	channel->fd = -1;
	return NPU_ERR_IO;
}

static int xfer(struct channel *channel, const struct npu_req *req, const int *fds,
		size_t nfds, struct npu_resp *resp, int *out_fd)
{
	pthread_mutex_lock(&channel->mu);
	int rc = exchange(channel, req, fds, nfds, resp, out_fd);
	pthread_mutex_unlock(&channel->mu);
	return rc;
}

static void init_req(struct npu_req *req, uint32_t type)
{
	memset(req, 0, NPU_REQ_HEADER);
	if (type == NPU_MSG_CL_RUN)
		memset(&req->cl, 0, offsetof(struct npu_cl_launch, ranges));
	if (type == NPU_MSG_CL_BUILD)
		memset(req->kernel_name, 0, sizeof(req->kernel_name));
	req->magic = NPU_PROTO_MAGIC;
	req->version = NPU_PROTO_VERSION;
	req->type = type;
}

static int connect_sock(const char *path)
{
	if (strlen(path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
		errno = ENAMETOOLONG;
		return -1;
	}
	int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return -1;
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		int saved = errno;
		close(fd);
		errno = saved;
		return -1;
	}
	struct pollfd ready = { .fd = fd, .events = POLLIN };
	int rc;
	do {
		rc = poll(&ready, 1, 5000);
	} while (rc < 0 && errno == EINTR);
	if (rc <= 0) {
		int saved = rc == 0 ? ETIMEDOUT : errno;
		close(fd);
		errno = saved;
		return -1;
	}
	struct npu_greeting hello;
	ssize_t n;
	do {
		n = recv(fd, &hello, sizeof(hello), MSG_TRUNC | MSG_DONTWAIT);
	} while (n < 0 && errno == EINTR);
	if (n != sizeof(hello) || hello.magic != NPU_PROTO_MAGIC ||
	    hello.version != NPU_PROTO_VERSION || hello.status != NPU_OK) {
		int busy = n == sizeof(hello) && hello.magic == NPU_PROTO_MAGIC &&
			   hello.version == NPU_PROTO_VERSION && hello.status == NPU_ERR_BUSY;
		close(fd);
		errno = busy ? EBUSY : EPROTO;
		return -1;
	}
	return fd;
}

static void derive_mvpu_sock(char *dst, size_t dst_sz, const char *npu_sock)
{
	const char *env = getenv("NPU_MVPU_SOCK");
	if (env && env[0]) {
		snprintf(dst, dst_sz, "%s", env);
		return;
	}
	const char *slash = strrchr(npu_sock, '/');
	if (!slash) {
		snprintf(dst, dst_sz, "%s", NPU_DEFAULT_MVPU_SOCK);
		return;
	}
	size_t dir_len = (size_t)(slash - npu_sock);
	if (dir_len == 0)
		snprintf(dst, dst_sz, "/mvpu.sock");
	else
		snprintf(dst, dst_sz, "%.*s/mvpu.sock", (int)dir_len, npu_sock);
}

/* Only discovery and compilation can start a new MVPU session. Never
 * replay a launch or send an old kernel ID over a replacement connection. */
static int mvpu_xfer(npu_ctx *ctx, npu_cl_kernel *kernel, const struct npu_req *req,
		     const int *fds, size_t nfds, struct npu_resp *resp)
{
	struct channel *ch = &ctx->mvpu;
	bool bound = req->type == NPU_MSG_CL_RUN || req->type == NPU_MSG_CLOSE;
	pthread_mutex_lock(&ch->mu);
	int rc = NPU_ERR_INVALID_SESSION;
	if (bound && (ch->fd < 0 || kernel->generation != ctx->mvpu_generation))
		goto done;

	/* Retry once if mvpud exited since the last successful RPC. */
	bool retry = !bound && ch->fd >= 0;
	for (;;) {
		if (ch->fd < 0) {
			ch->fd = connect_sock(ctx->mvpu_sock);
			if (ch->fd < 0) {
				switch (errno) {
				case EBUSY: rc = NPU_ERR_BUSY; break;
				case ENOENT: case ECONNREFUSED: rc = NPU_ERR_UNSUPPORTED; break;
				case EPROTO: rc = NPU_ERR_PROTO; break;
				default: rc = NPU_ERR_IO; break;
				}
				break;
			}
			ctx->mvpu_generation++;
		}
		rc = exchange(ch, req, fds, nfds, resp, NULL);
		if (!retry || ch->fd >= 0)
			break;
		retry = false;
	}
	if (rc == NPU_OK && req->type == NPU_MSG_CL_BUILD) {
		kernel->generation = ctx->mvpu_generation;
		kernel->session = (struct session){ ctx, resp->kernel_id };
	}
done:
	pthread_mutex_unlock(&ch->mu);
	return rc;
}

npu_ctx *npu_connect(const char *sock_path)
{
	const char *path = sock_path ? sock_path : NPU_DEFAULT_SOCK;
	int fd = connect_sock(path);
	if (fd < 0)
		return NULL;
	npu_ctx *ctx = calloc(1, sizeof(*ctx));
	if (!ctx) {
		close(fd);
		errno = ENOMEM;
		return NULL;
	}
	int rc = pthread_mutex_init(&ctx->npu.mu, NULL);
	if (!rc) {
		rc = pthread_mutex_init(&ctx->mvpu.mu, NULL);
		if (rc)
			pthread_mutex_destroy(&ctx->npu.mu);
	}
	if (rc) {
		close(fd);
		free(ctx);
		errno = rc;
		return NULL;
	}
	atomic_init(&ctx->last_err, NPU_OK);
	ctx->npu.fd = fd;
	ctx->mvpu.fd = -1;
	derive_mvpu_sock(ctx->mvpu_sock, sizeof(ctx->mvpu_sock), path);
	return ctx;
}

void npu_disconnect(npu_ctx *ctx)
{
	if (!ctx)
		return;
	if (ctx->mvpu.fd >= 0)
		close(ctx->mvpu.fd);
	if (ctx->npu.fd >= 0)
		close(ctx->npu.fd);
	pthread_mutex_destroy(&ctx->mvpu.mu);
	pthread_mutex_destroy(&ctx->npu.mu);
	free(ctx);
}

int npu_get_caps(npu_ctx *ctx, struct npu_caps *out)
{
	if (!ctx || !out)
		return set_err(ctx, NPU_ERR_PROTO);
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CAPS);
	int rc = xfer(&ctx->npu, &req, NULL, 0, &resp, NULL);
	if (rc != NPU_OK)
		return set_err(ctx, rc);
	*out = resp.caps;
	if (mvpu_xfer(ctx, NULL, &req, NULL, 0, &resp) == NPU_OK &&
	    (resp.caps.backends & NPU_BACKEND_MVPU_CL)) {
		out->backends |= NPU_BACKEND_MVPU_CL;
		out->flags |= resp.caps.mvpu.flags;
		out->mvpu_cores = resp.caps.mvpu_cores;
		out->max_wg_size = resp.caps.max_wg_size;
		out->mvpu = resp.caps.mvpu;
	}
	return set_err(ctx, NPU_OK);
}

static int open_inference(npu_ctx *ctx, npu_inference *infer, const struct npu_req *req, int fd)
{
	struct npu_resp resp;
	int rc = xfer(&ctx->npu, req, &fd, 1, &resp, NULL);
	if (rc)
		return set_err(ctx, rc);
	const struct npu_resp_info *info = &resp.info;
	if (!info->session_id || !info->num_inputs || info->num_inputs > NPU_MAX_IO ||
	    !info->num_outputs || info->num_outputs > NPU_MAX_IO)
		return set_err(ctx, NPU_ERR_PROTO);
	*infer = (npu_inference) {
		.session = { ctx, info->session_id },
		.num_inputs = info->num_inputs,
		.num_outputs = info->num_outputs,
	};
	return set_err(ctx, NPU_OK);
}

npu_dla_model *npu_dla_open(npu_ctx *ctx, const char *model_path,
			    const struct npu_open_opts *opts)
{
	if (!ctx || !model_path || !model_path[0]) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	int fd = open(model_path, O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		set_err(ctx, NPU_ERR_IO);
		return NULL;
	}
	npu_dla_model *model = npu_dla_open_fd(ctx, fd, opts);
	int saved = errno;
	close(fd);
	errno = saved;
	return model;
}

npu_dla_model *npu_dla_open_fd(npu_ctx *ctx, int model_fd, const struct npu_open_opts *opts)
{
	if (!ctx || model_fd < 0 || (opts && npu_validate_opts(opts))) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	npu_dla_model *model = malloc(sizeof(*model));
	if (!model) {
		set_err(ctx, NPU_ERR_NOMEM);
		return NULL;
	}
	struct npu_req req;
	init_req(&req, NPU_MSG_DLA_OPEN);
	if (opts) {
		req.flags = sizeof(req.opts);
		req.opts = *opts;
	}
	if (open_inference(ctx, &model->inference, &req, model_fd)) {
		free(model);
		return NULL;
	}
	return model;
}

npu_inference *npu_dla_inference(npu_dla_model *model)
{
	return model ? &model->inference : NULL;
}

/* A trailing zero keeps bounded parsers using strtod safe at page
 * boundaries. The daemon maps this immutable source in place. */
static int source_fd(const char *name, const char *data, size_t len)
{
	int fd = memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
	if (fd < 0)
		return -1;
	for (size_t off = 0; off < len;) {
		ssize_t n = write(fd, data + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			goto fail;
		off += (size_t)n;
	}
	if (ftruncate(fd, (off_t)len + 1) ||
	    fcntl(fd, F_ADD_SEALS, NPU_IMMUTABLE_SEALS | F_SEAL_SEAL))
		goto fail;
	return fd;
fail:
	close(fd);
	return -1;
}

npu_graph_model *npu_graph_compile_json(npu_ctx *ctx, const char *json, size_t len,
					const struct npu_open_opts *opts)
{
	if (!ctx || !json || !len || (opts && npu_validate_opts(opts))) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	if (len > NPU_MAX_GRAPH_JSON_BYTES) {
		set_err(ctx, NPU_ERR_SIZE);
		return NULL;
	}
	int mfd = source_fd("npu-graph-json", json, len);
	if (mfd < 0) {
		set_err(ctx, NPU_ERR_IO);
		return NULL;
	}
	struct npu_req req;
	init_req(&req, NPU_MSG_GRAPH_COMPILE);
	if (opts) {
		req.flags = sizeof(req.opts);
		req.opts = *opts;
	}
	req.alloc_bytes = len;
	npu_graph_model *model = malloc(sizeof(*model));
	if (!model) {
		set_err(ctx, NPU_ERR_NOMEM);
	} else if (open_inference(ctx, &model->inference, &req, mfd)) {
		free(model);
		model = NULL;
	}
	close(mfd);
	return model;
}

npu_inference *npu_graph_inference(npu_graph_model *model)
{
	return model ? &model->inference : NULL;
}

int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
		 const struct npu_edma_desc *desc, struct npu_profile *profile)
{
	if (!ctx || src_fd < 0 || dst_fd < 0 || !desc)
		return set_err(ctx, NPU_ERR_PROTO);
	int fds[2] = { src_fd, dst_fd };
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_EDMA_RUN);
	req.edma = *desc;
	int rc = xfer(&ctx->npu, &req, fds, 2, &resp, NULL);
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(ctx, rc);
}

static void close_session(struct session *s)
{
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CLOSE);
	req.session_id = s->id;
	set_err(s->ctx, xfer(&s->ctx->npu, &req, NULL, 0, &resp, NULL));
}

void npu_dla_close(npu_dla_model *model)
{
	if (model) {
		close_session(&model->inference.session);
		free(model);
	}
}

void npu_graph_close(npu_graph_model *model)
{
	if (model) {
		close_session(&model->inference.session);
		free(model);
	}
}

void npu_cl_release(npu_cl_kernel *kernel)
{
	if (kernel) {
		npu_ctx *ctx = kernel->session.ctx;
		struct npu_req req;
		struct npu_resp resp;
		init_req(&req, NPU_MSG_CLOSE);
		req.session_id = kernel->session.id;
		set_err(ctx, mvpu_xfer(ctx, kernel, &req, NULL, 0, &resp));
		free(kernel);
	}
}

int npu_get_info(const npu_inference *infer, struct npu_model_info *info)
{
	if (!infer || !info)
		return infer ? set_err(infer->session.ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_INFO);
	req.session_id = infer->session.id;
	int rc = xfer(&infer->session.ctx->npu, &req, NULL, 0, &resp, NULL);
	if (rc != NPU_OK)
		return set_err(infer->session.ctx, rc);
	const struct npu_resp_info *src = &resp.info;
	if (src->session_id != infer->session.id || src->num_inputs != infer->num_inputs ||
	    src->num_outputs != infer->num_outputs)
		return set_err(infer->session.ctx, NPU_ERR_PROTO);

	info->num_inputs = src->num_inputs;
	info->num_outputs = src->num_outputs;
	info->dmabuf_mode = src->dmabuf_mode;
	info->backend = src->backend;
	info->options.requested = src->requested;
	info->options.applied = src->applied;
	info->options.ignored = src->ignored;
	info->options.vendor_priority = src->vendor_priority;
	info->options.effective = src->effective;
	memcpy(info->inputs, src->tensors, src->num_inputs * sizeof(*src->tensors));
	memcpy(info->outputs, src->tensors + src->num_inputs, src->num_outputs * sizeof(*src->tensors));
	return set_err(infer->session.ctx, NPU_OK);
}

int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd)
{
	if (!ctx || !out_fd)
		return set_err(ctx, NPU_ERR_PROTO);
	*out_fd = -1;
	if (!bytes || bytes > NPU_MAX_TENSOR_BYTES)
		return set_err(ctx, NPU_ERR_SIZE);
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_ALLOC);
	req.alloc_bytes = bytes;
	return set_err(ctx, xfer(&ctx->npu, &req, NULL, 0, &resp, out_fd));
}

npu_cl_kernel *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source)
{
	if (!ctx || !kernel_name || !kernel_name[0] || strlen(kernel_name) >= NPU_MAX_NAME ||
	    !source || !source[0]) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	size_t len = strlen(source);
	if (len > NPU_CL_MAX_SRC) {
		set_err(ctx, NPU_ERR_SIZE);
		errno = E2BIG;
		return NULL;
	}
	int mfd = source_fd("npu-cl-src", source, len);
	if (mfd < 0) {
		set_err(ctx, NPU_ERR_IO);
		return NULL;
	}
	struct npu_req req;
	init_req(&req, NPU_MSG_CL_BUILD);
	req.alloc_bytes = len;
	strncpy(req.kernel_name, kernel_name, sizeof(req.kernel_name) - 1);
	npu_cl_kernel *kernel = malloc(sizeof(*kernel));
	struct npu_resp resp;
	int rc = kernel ? mvpu_xfer(ctx, kernel, &req, &mfd, 1, &resp) : NPU_ERR_NOMEM;
	close(mfd);
	if (!rc && !resp.kernel_id)
		rc = NPU_ERR_PROTO;
	set_err(ctx, rc);
	if (rc) {
		free(kernel);
		return NULL;
	}
	return kernel;
}

int npu_cl_run(npu_cl_kernel *kernel, const struct npu_cl_launch_desc *desc,
	       struct npu_profile *profile)
{
	if (!kernel || !desc || !desc->work_dim || desc->work_dim > 3 ||
	    desc->num_buffers > NPU_MAX_IO || desc->num_scalars > NPU_CL_MAX_SCALARS ||
	    desc->repeat > 255)
		return kernel ? set_err(kernel->session.ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	int fds[NPU_MAX_IO];
	init_req(&req, NPU_MSG_CL_RUN);
	req.session_id = kernel->session.id;
	req.flags = desc->work_dim;
	req.num_buffers = desc->num_buffers;
	req.num_scalars = desc->num_scalars;
	req.cl.repeat = desc->repeat ? desc->repeat : 1;
	for (uint32_t i = 0; i < desc->work_dim; i++) {
		if (!desc->gsz[i])
			return set_err(kernel->session.ctx, NPU_ERR_PROTO);
		req.cl.gsz[i] = desc->gsz[i];
	}
	for (uint32_t i = 0; i < desc->num_buffers; i++) {
		const struct npu_cl_buffer_arg *b = &desc->buffers[i];
		if (b->fd < 0 || b->mode < NPU_CL_BUF_READ || b->mode > NPU_CL_BUF_RW)
			return set_err(kernel->session.ctx, NPU_ERR_PROTO);
		if (!b->bytes || b->bytes > NPU_MAX_TENSOR_BYTES || b->offset > INT64_MAX - b->bytes)
			return set_err(kernel->session.ctx, NPU_ERR_SIZE);
		req.cl.ranges[i].offset = b->offset;
		req.cl.ranges[i].bytes = b->bytes;
		fds[i] = b->fd;
		req.cl.buf_modes |= b->mode << (2 * i);
	}
	memcpy(req.cl.scalars, desc->scalars, sizeof(uint32_t) * desc->num_scalars);
	int rc = mvpu_xfer(kernel->session.ctx, kernel, &req, fds, desc->num_buffers, &resp);
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(kernel->session.ctx, rc);
}

static int inference(npu_inference *infer, uint32_t type, const int *in_fds, size_t num_in,
		     const int *out_fds, size_t num_out, struct npu_profile *profile,
		     uint64_t *job_id, int *event_fd)
{
	if (event_fd)
		*event_fd = -1;
	if (!infer || !in_fds || !out_fds || (type == NPU_MSG_SUBMIT && !job_id))
		return infer ? set_err(infer->session.ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (type == NPU_MSG_RUN && infer->pending)
		return set_err(infer->session.ctx, NPU_ERR_BUSY);
	if (num_in != infer->num_inputs || num_out != infer->num_outputs)
		return set_err(infer->session.ctx, NPU_ERR_FDS);

	int fds[NPU_MAX_IO * 2];
	for (size_t i = 0; i < num_in; i++)
		fds[i] = in_fds[i];
	for (size_t i = 0; i < num_out; i++)
		fds[num_in + i] = out_fds[i];

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, type);
	req.session_id = infer->session.id;
	req.num_inputs = (uint32_t)num_in;
	req.num_outputs = (uint32_t)num_out;
	req.flags = event_fd != NULL;
	int rc = xfer(&infer->session.ctx->npu, &req, fds, num_in + num_out, &resp, event_fd);
	if (rc == NPU_ERR_TIMEOUT && type == NPU_MSG_RUN)
		infer->pending = resp.job_id;
	if (rc == NPU_OK && job_id)
		*job_id = resp.job_id;
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(infer->session.ctx, rc);
}

int npu_run(npu_inference *infer, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, struct npu_profile *profile)
{
	return inference(infer, NPU_MSG_RUN, in_fds, num_in, out_fds, num_out, profile, NULL, NULL);
}

uint64_t npu_pending_job(const npu_inference *infer)
{
	return infer ? infer->pending : 0;
}

int npu_submit(npu_inference *infer, const int *in_fds, size_t num_in,
	       const int *out_fds, size_t num_out, uint64_t *out_job_id,
	       int *out_event_fd)
{
	return inference(infer, NPU_MSG_SUBMIT, in_fds, num_in, out_fds, num_out, NULL, out_job_id, out_event_fd);
}

int npu_wait(npu_inference *infer, uint64_t job_id, int timeout_ms,
	     struct npu_profile *profile)
{
	if (!infer || !job_id)
		return infer ? set_err(infer->session.ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_WAIT);
	req.session_id = infer->session.id;
	req.job_id = job_id;
	req.flags = timeout_ms < 0 ? 1u : 0u;
	req.alloc_bytes = timeout_ms < 0 ? 0u : (uint64_t)(uint32_t)timeout_ms;
	int rc = xfer(&infer->session.ctx->npu, &req, NULL, 0, &resp, NULL);
	if (job_id == infer->pending && rc != NPU_ERR_TIMEOUT && rc != NPU_ERR_IO)
		infer->pending = 0;
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(infer->session.ctx, rc);
}

int npu_cancel(npu_inference *infer, uint64_t job_id)
{
	if (!infer || !job_id)
		return infer ? set_err(infer->session.ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CANCEL);
	req.session_id = infer->session.id;
	req.job_id = job_id;
	return set_err(infer->session.ctx, xfer(&infer->session.ctx->npu, &req, NULL, 0, &resp, NULL));
}

const char *npu_strerror(int err)
{
	switch (err) {
	case NPU_OK:                  return "ok";
	case NPU_ERR_PROTO:           return "protocol error";
	case NPU_ERR_INVALID_SESSION: return "invalid session";
	case NPU_ERR_SIZE:            return "invalid buffer size";
	case NPU_ERR_FDS:             return "invalid file descriptor count";
	case NPU_ERR_NOMEM:           return "out of memory";
	case NPU_ERR_BUSY:            return "device busy";
	case NPU_ERR_BACKEND:         return "backend runtime error";
	case NPU_ERR_LIMIT:           return "limit reached";
	case NPU_ERR_IO:              return "socket or memory I/O error";
	case NPU_ERR_TIMEOUT:         return "operation timed out";
	case NPU_ERR_UNSUPPORTED:     return "unsupported setting or operation";
	case NPU_ERR_CANCELED:        return "job canceled";
	case NPU_ERR_EXPIRED:         return "job expired before execution";
	case NPU_ERR_ALREADY_DONE:    return "job already completed";
	default:                      return "unknown error";
	}
}
