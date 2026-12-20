// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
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

struct npu_ctx {
	int fd;
	int mvpu_fd;
	char mvpu_sock[sizeof(((struct sockaddr_un *)0)->sun_path)];
	int last_err;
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

struct npu_session {
	npu_ctx *ctx;
	uint64_t id;
	uint64_t pending;
	uint32_t num_inputs;
	uint32_t num_outputs;
	bool is_mvpu;
};

static int xfer(int sfd, const struct npu_req *req, const int *tx_fds, size_t tx_nfds,
		struct npu_resp *resp, int *out_fd)
{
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
	if (n != (ssize_t)len)
		return NPU_ERR_IO;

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
		return NPU_ERR_IO;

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
}

static void init_req(struct npu_req *req, uint32_t type)
{
	memset(req, 0, NPU_REQ_HEADER);
	if (type == NPU_MSG_CL_RUN)
		memset(&req->cl, 0, offsetof(struct npu_cl_launch, ranges));
	if (type == NPU_MSG_CL_BUILD)
		memset(req->model_id, 0, sizeof(req->model_id));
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

static int ensure_mvpu(npu_ctx *ctx)
{
	if (!ctx)
		return -1;
	if (ctx->mvpu_fd >= 0)
		return ctx->mvpu_fd;
	if (!ctx->mvpu_sock[0] || access(ctx->mvpu_sock, F_OK) != 0)
		return -1;
	ctx->mvpu_fd = connect_sock(ctx->mvpu_sock);
	return ctx->mvpu_fd;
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
	ctx->fd = fd;
	ctx->mvpu_fd = -1;
	derive_mvpu_sock(ctx->mvpu_sock, sizeof(ctx->mvpu_sock), path);
	return ctx;
}

void npu_disconnect(npu_ctx *ctx)
{
	if (!ctx)
		return;
	if (ctx->mvpu_fd >= 0)
		close(ctx->mvpu_fd);
	if (ctx->fd >= 0)
		close(ctx->fd);
	free(ctx);
}

int npu_get_caps(npu_ctx *ctx, struct npu_caps *out)
{
	if (!ctx || !out)
		return set_err(ctx, NPU_ERR_PROTO);
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CAPS);
	int rc = xfer(ctx->fd, &req, NULL, 0, &resp, NULL);
	if (rc != NPU_OK)
		return set_err(ctx, rc);
	*out = resp.caps;
	int mfd = ensure_mvpu(ctx);
	if (mfd >= 0) {
		struct npu_req mreq;
		struct npu_resp mresp;
		init_req(&mreq, NPU_MSG_CAPS);
		if (xfer(mfd, &mreq, NULL, 0, &mresp, NULL) == NPU_OK &&
		    (mresp.caps.backends & NPU_BACKEND_MVPU_CL)) {
			out->backends |= NPU_BACKEND_MVPU_CL;
			out->flags |= mresp.caps.mvpu.flags;
			out->mvpu_cores = mresp.caps.mvpu_cores;
			out->max_wg_size = mresp.caps.max_wg_size;
			out->mvpu = mresp.caps.mvpu;
		}
	}
	return set_err(ctx, NPU_OK);
}

static npu_session *open_session_fd(npu_ctx *ctx, int sfd, bool is_mvpu,
				    const struct npu_req *req,
				    const int *fds, size_t nfds)
{
	/* Reserve the handle before asking the daemon to allocate a session. */
	npu_session *sess = malloc(sizeof(*sess));
	if (!sess) {
		set_err(ctx, NPU_ERR_NOMEM);
		return NULL;
	}
	struct npu_resp resp;
	int rc = xfer(sfd, req, fds, nfds, &resp, NULL);
	const struct npu_resp_info *info = &resp.info;
	if (rc == NPU_OK && (!info->session_id || info->num_inputs > NPU_MAX_IO ||
			     info->num_outputs > NPU_MAX_IO))
		rc = NPU_ERR_PROTO;
	set_err(ctx, rc);
	if (rc != NPU_OK) {
		free(sess);
		return NULL;
	}
	sess->ctx = ctx;
	sess->id = info->session_id;
	sess->pending = 0;
	sess->num_inputs = info->num_inputs;
	sess->num_outputs = info->num_outputs;
	sess->is_mvpu = is_mvpu;
	return sess;
}

static npu_session *open_session(npu_ctx *ctx, const struct npu_req *req,
				 const int *fds, size_t nfds)
{
	return open_session_fd(ctx, ctx->fd, false, req, fds, nfds);
}

npu_session *npu_open(npu_ctx *ctx, const char *model_path,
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
	npu_session *sess = npu_open_fd(ctx, fd, NPU_FORMAT_AUTO, opts);
	int saved = errno;
	close(fd);
	errno = saved;
	return sess;
}

npu_session *npu_open_fd(npu_ctx *ctx, int model_fd, uint32_t format,
			 const struct npu_open_opts *opts)
{
	if (!ctx || model_fd < 0 || format > NPU_FORMAT_TFLITE ||
	    (opts && npu_validate_opts(opts) != NPU_OK)) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	struct npu_req req;
	init_req(&req, NPU_MSG_OPEN_FD);
	req.flags = format;
	if (opts) {
		req.alloc_bytes = sizeof(req.opts);
		npu_encode_opts(&req.opts, opts);
	}
	return open_session(ctx, &req, &model_fd, 1);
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

npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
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
	init_req(&req, NPU_MSG_GRAPH_OPEN);
	if (opts) {
		req.flags = sizeof(req.opts);
		npu_encode_opts(&req.opts, opts);
	}
	req.alloc_bytes = len;
	npu_session *sess = open_session(ctx, &req, &mfd, 1);
	close(mfd);
	return sess;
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
	int rc = xfer(ctx->fd, &req, fds, 2, &resp, NULL);
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(ctx, rc);
}

void npu_close(npu_session *sess)
{
	if (!sess)
		return;
	int sfd = sess->is_mvpu ? sess->ctx->mvpu_fd : sess->ctx->fd;
	if (sfd >= 0) {
		struct npu_req req;
		struct npu_resp resp;
		init_req(&req, NPU_MSG_CLOSE);
		req.session_id = sess->id;
		set_err(sess->ctx, xfer(sfd, &req, NULL, 0, &resp, NULL));
	}
	free(sess);
}

int npu_get_info(const npu_session *sess, struct npu_model_info *info)
{
	if (!sess || !info)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (sess->is_mvpu)
		return set_err(sess->ctx, NPU_ERR_INVALID_SESSION);

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_INFO);
	req.session_id = sess->id;
	int rc = xfer(sess->ctx->fd, &req, NULL, 0, &resp, NULL);
	if (rc != NPU_OK)
		return set_err(sess->ctx, rc);
	const struct npu_resp_info *src = &resp.info;
	if (src->session_id != sess->id || src->num_inputs != sess->num_inputs ||
	    src->num_outputs != sess->num_outputs)
		return set_err(sess->ctx, NPU_ERR_PROTO);

	info->num_inputs = src->num_inputs;
	info->num_outputs = src->num_outputs;
	info->dmabuf_mode = src->dmabuf_mode;
	info->backend = src->backend;
	info->options.requested = src->requested;
	info->options.applied = src->applied;
	info->options.ignored = src->ignored;
	info->options.vendor_priority = src->vendor_priority;
	npu_decode_opts(&info->options.effective, &src->effective);
	memcpy(info->inputs, src->tensors, src->num_inputs * sizeof(*src->tensors));
	memcpy(info->outputs, src->tensors + src->num_inputs, src->num_outputs * sizeof(*src->tensors));
	return set_err(sess->ctx, NPU_OK);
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
	return set_err(ctx, xfer(ctx->fd, &req, NULL, 0, &resp, out_fd));
}

npu_session *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source)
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
	int sfd = ensure_mvpu(ctx);
	if (sfd < 0) {
		set_err(ctx, NPU_ERR_UNSUPPORTED);
		errno = ENOENT;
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
	strncpy(req.model_id, kernel_name, sizeof(req.model_id) - 1);
	npu_session *sess = open_session_fd(ctx, sfd, true, &req, &mfd, 1);
	close(mfd);
	return sess;
}

int npu_cl_run(npu_session *sess, const struct npu_cl_launch_desc *desc,
	       struct npu_profile *profile)
{
	if (!sess || !desc || !desc->work_dim || desc->work_dim > 3 ||
	    desc->num_buffers > NPU_MAX_IO || desc->num_scalars > NPU_CL_MAX_SCALARS ||
	    desc->repeat > 255)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (!sess->is_mvpu || sess->ctx->mvpu_fd < 0)
		return set_err(sess->ctx, NPU_ERR_INVALID_SESSION);
	struct npu_req req;
	struct npu_resp resp;
	int fds[NPU_MAX_IO];
	init_req(&req, NPU_MSG_CL_RUN);
	req.session_id = sess->id;
	req.flags = desc->work_dim;
	req.num_inputs = desc->num_buffers;
	req.num_outputs = desc->num_scalars;
	req.cl.repeat = desc->repeat ? desc->repeat : 1;
	for (uint32_t i = 0; i < desc->work_dim; i++) {
		if (!desc->gsz[i])
			return set_err(sess->ctx, NPU_ERR_PROTO);
		req.cl.gsz[i] = desc->gsz[i];
	}
	for (uint32_t i = 0; i < desc->num_buffers; i++) {
		const struct npu_cl_buffer_arg *b = &desc->buffers[i];
		if (b->fd < 0 || b->mode < NPU_CL_BUF_READ || b->mode > NPU_CL_BUF_RW)
			return set_err(sess->ctx, NPU_ERR_PROTO);
		if (!b->bytes || b->bytes > NPU_MAX_TENSOR_BYTES || b->offset > INT64_MAX - b->bytes)
			return set_err(sess->ctx, NPU_ERR_SIZE);
		req.cl.ranges[i].offset = b->offset;
		req.cl.ranges[i].bytes = b->bytes;
		fds[i] = b->fd;
		req.cl.buf_modes |= b->mode << (2 * i);
	}
	memcpy(req.cl.scalars, desc->scalars, sizeof(uint32_t) * desc->num_scalars);
	int rc = xfer(sess->ctx->mvpu_fd, &req, fds, desc->num_buffers, &resp, NULL);
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(sess->ctx, rc);
}

static int inference(npu_session *sess, uint32_t type, const int *in_fds, size_t num_in,
		     const int *out_fds, size_t num_out, struct npu_profile *profile,
		     uint64_t *job_id, int *event_fd)
{
	if (event_fd)
		*event_fd = -1;
	if (!sess || !in_fds || !out_fds || (type == NPU_MSG_SUBMIT && !job_id))
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (sess->is_mvpu)
		return set_err(sess->ctx, NPU_ERR_INVALID_SESSION);
	if (type == NPU_MSG_RUN && sess->pending)
		return set_err(sess->ctx, NPU_ERR_BUSY);
	if (num_in != sess->num_inputs || num_out != sess->num_outputs)
		return set_err(sess->ctx, NPU_ERR_FDS);

	int fds[NPU_MAX_IO * 2];
	for (size_t i = 0; i < num_in; i++)
		fds[i] = in_fds[i];
	for (size_t i = 0; i < num_out; i++)
		fds[num_in + i] = out_fds[i];

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, type);
	req.session_id = sess->id;
	req.num_inputs = (uint32_t)num_in;
	req.num_outputs = (uint32_t)num_out;
	req.flags = event_fd != NULL;
	int rc = xfer(sess->ctx->fd, &req, fds, num_in + num_out, &resp, event_fd);
	if (rc == NPU_ERR_TIMEOUT && type == NPU_MSG_RUN)
		sess->pending = resp.job_id;
	if (rc == NPU_OK && job_id)
		*job_id = resp.job_id;
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(sess->ctx, rc);
}

int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, struct npu_profile *profile)
{
	return inference(sess, NPU_MSG_RUN, in_fds, num_in, out_fds, num_out, profile, NULL, NULL);
}

uint64_t npu_pending_job(const npu_session *sess)
{
	return sess ? sess->pending : 0;
}

int npu_submit(npu_session *sess, const int *in_fds, size_t num_in,
	       const int *out_fds, size_t num_out, uint64_t *out_job_id,
	       int *out_event_fd)
{
	return inference(sess, NPU_MSG_SUBMIT, in_fds, num_in, out_fds, num_out, NULL, out_job_id, out_event_fd);
}

int npu_wait(npu_session *sess, uint64_t job_id, int timeout_ms,
	     struct npu_profile *profile)
{
	if (!sess || !job_id)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (sess->is_mvpu)
		return set_err(sess->ctx, NPU_ERR_INVALID_SESSION);
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_WAIT);
	req.session_id = sess->id;
	req.job_id = job_id;
	req.flags = timeout_ms < 0 ? 1u : 0u;
	req.alloc_bytes = timeout_ms < 0 ? 0u : (uint64_t)(uint32_t)timeout_ms;
	int rc = xfer(sess->ctx->fd, &req, NULL, 0, &resp, NULL);
	if (job_id == sess->pending && rc != NPU_ERR_TIMEOUT && rc != NPU_ERR_IO)
		sess->pending = 0;
	if (rc == NPU_OK && profile)
		*profile = resp.profile;
	return set_err(sess->ctx, rc);
}

int npu_cancel(npu_session *sess, uint64_t job_id)
{
	if (!sess || !job_id)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (sess->is_mvpu)
		return set_err(sess->ctx, NPU_ERR_INVALID_SESSION);
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CANCEL);
	req.session_id = sess->id;
	req.job_id = job_id;
	return set_err(sess->ctx, xfer(sess->ctx->fd, &req, NULL, 0, &resp, NULL));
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
