// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "npu_mt6895.h"

struct npu_ctx {
	int fd;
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
	struct npu_model_info info;
};

static int xfer(int sfd, const struct npu_req *req, const int *tx_fds, size_t tx_nfds,
		struct npu_resp *resp, int *rx_fds, size_t max_rx_fds, size_t *got_rx_fds)
{
	struct iovec tx_iov = { .iov_base = (void *)req, .iov_len = sizeof(*req) };
	struct msghdr tx_msg = { .msg_iov = &tx_iov, .msg_iovlen = 1 };
	char tx_cbuf[CMSG_SPACE(sizeof(int) * (NPU_MAX_IO * 2))];

	if (tx_nfds > 0) {
		if (tx_nfds > NPU_MAX_IO * 2 || !tx_fds)
			return NPU_ERR_FDS;
		memset(tx_cbuf, 0, sizeof(tx_cbuf));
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
	if (n != (ssize_t)sizeof(*req))
		return NPU_ERR_IO;

	struct iovec rx_iov = { .iov_base = resp, .iov_len = sizeof(*resp) };
	char rx_cbuf[CMSG_SPACE(sizeof(int) * 4)];
	struct msghdr rx_msg = {
		.msg_iov = &rx_iov,
		.msg_iovlen = 1,
		.msg_control = rx_cbuf,
		.msg_controllen = sizeof(rx_cbuf),
	};
	for (size_t i = 0; i < max_rx_fds; i++)
		rx_fds[i] = -1;
	if (got_rx_fds)
		*got_rx_fds = 0;

	do {
		n = recvmsg(sfd, &rx_msg, MSG_CMSG_CLOEXEC);
	} while (n < 0 && errno == EINTR);
	if (n != (ssize_t)sizeof(*resp) || (rx_msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)))
		return NPU_ERR_IO;

	size_t got = 0;
	for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&rx_msg); cmsg; cmsg = CMSG_NXTHDR(&rx_msg, cmsg)) {
		if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
			size_t cnt = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
			const int *fds = (const int *)CMSG_DATA(cmsg);
			for (size_t i = 0; i < cnt; i++) {
				if (rx_fds && got < max_rx_fds)
					rx_fds[got++] = fds[i];
				else
					close(fds[i]);
			}
		}
	}
	if (got_rx_fds)
		*got_rx_fds = got;

	if (resp->magic != NPU_PROTO_MAGIC || resp->version != NPU_PROTO_VERSION) {
		for (size_t i = 0; i < got; i++) {
			close(rx_fds[i]);
			rx_fds[i] = -1;
		}
		if (got_rx_fds)
			*got_rx_fds = 0;
		return NPU_ERR_PROTO;
	}
	return resp->status;
}

static void init_req(struct npu_req *req, uint32_t type)
{
	memset(req, 0, sizeof(*req));
	req->magic = NPU_PROTO_MAGIC;
	req->version = NPU_PROTO_VERSION;
	req->type = type;
}

npu_ctx *npu_connect(const char *sock_path)
{
	const char *path = sock_path ? sock_path : NPU_DEFAULT_SOCK;
	if (strlen(path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
		errno = ENAMETOOLONG;
		return NULL;
	}
	int fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
	if (fd < 0)
		return NULL;
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
	if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		int saved = errno;
		close(fd);
		errno = saved;
		return NULL;
	}
	npu_ctx *ctx = calloc(1, sizeof(*ctx));
	if (!ctx) {
		close(fd);
		errno = ENOMEM;
		return NULL;
	}
	ctx->fd = fd;
	return ctx;
}

void npu_disconnect(npu_ctx *ctx)
{
	if (!ctx)
		return;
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
	int rc = xfer(ctx->fd, &req, NULL, 0, &resp, NULL, 0, NULL);
	if (rc != NPU_OK)
		return set_err(ctx, rc);
	*out = resp.payload.caps;
	return set_err(ctx, NPU_OK);
}

static void copy_info(struct npu_model_info *dst, const struct npu_resp_info *src)
{
	memset(dst, 0, sizeof(*dst));
	dst->num_inputs = src->num_inputs;
	dst->num_outputs = src->num_outputs;
	dst->dmabuf_direct = src->dmabuf_direct;
	for (uint32_t i = 0; i < src->num_inputs && i < NPU_MAX_IO; i++)
		dst->inputs[i] = src->inputs[i];
	for (uint32_t i = 0; i < src->num_outputs && i < NPU_MAX_IO; i++)
		dst->outputs[i] = src->outputs[i];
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
	if (!ctx || model_fd < 0) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	int tx_fds[2] = { model_fd, -1 };
	size_t tx_n = 1;
	int opts_mfd = -1;
	if (opts) {
		opts_mfd = memfd_create("npu-open-fd-opts", MFD_CLOEXEC);
		if (opts_mfd < 0) {
			set_err(ctx, NPU_ERR_IO);
			return NULL;
		}
		const uint8_t *p = (const uint8_t *)opts;
		size_t left = sizeof(*opts);
		while (left > 0) {
			ssize_t n = write(opts_mfd, p, left);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0) {
				close(opts_mfd);
				set_err(ctx, NPU_ERR_IO);
				return NULL;
			}
			p += n;
			left -= (size_t)n;
		}
		tx_fds[1] = opts_mfd;
		tx_n = 2;
	}
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_OPEN_FD);
	req.flags = format;
	req.alloc_bytes = opts ? sizeof(*opts) : 0u;
	int rc = xfer(ctx->fd, &req, tx_fds, tx_n, &resp, NULL, 0, NULL);
	if (opts_mfd >= 0)
		close(opts_mfd);
	if (rc != NPU_OK) {
		set_err(ctx, rc);
		return NULL;
	}
	if (!resp.payload.info.session_id ||
	    resp.payload.info.num_inputs > NPU_MAX_IO ||
	    resp.payload.info.num_outputs > NPU_MAX_IO) {
		set_err(ctx, NPU_ERR_PROTO);
		return NULL;
	}
	npu_session *sess = calloc(1, sizeof(*sess));
	if (!sess) {
		set_err(ctx, NPU_ERR_NOMEM);
		return NULL;
	}
	sess->ctx = ctx;
	sess->id = resp.payload.info.session_id;
	copy_info(&sess->info, &resp.payload.info);
	set_err(ctx, NPU_OK);
	return sess;
}

npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
				 int enable_cache)
{
	if (!ctx || !json || !len) {
		set_err(ctx, NPU_ERR_PROTO);
		errno = EINVAL;
		return NULL;
	}
	int mfd = memfd_create("npu-graph-json", MFD_CLOEXEC);
	if (mfd < 0) {
		set_err(ctx, NPU_ERR_IO);
		return NULL;
	}
	size_t off = 0;
	while (off < len) {
		ssize_t n = write(mfd, json + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			close(mfd);
			set_err(ctx, NPU_ERR_IO);
			return NULL;
		}
		off += (size_t)n;
	}
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_GRAPH_OPEN);
	req.flags = enable_cache ? 1u : 0u;
	req.alloc_bytes = len;
	int rc = xfer(ctx->fd, &req, &mfd, 1, &resp, NULL, 0, NULL);
	close(mfd);
	if (rc != NPU_OK || !resp.payload.info.session_id) {
		set_err(ctx, rc != NPU_OK ? rc : NPU_ERR_PROTO);
		return NULL;
	}
	npu_session *sess = calloc(1, sizeof(*sess));
	if (!sess) {
		set_err(ctx, NPU_ERR_NOMEM);
		return NULL;
	}
	sess->ctx = ctx;
	sess->id = resp.payload.info.session_id;
	copy_info(&sess->info, &resp.payload.info);
	set_err(ctx, NPU_OK);
	return sess;
}

int npu_graph_run(npu_session *sess, const int *in_fds, size_t num_in,
		  const int *out_fds, size_t num_out, uint64_t *out_exec_us)
{
	if (!sess || !in_fds || !out_fds || !num_in || !num_out ||
	    num_in > NPU_MAX_IO || num_out > NPU_MAX_IO)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;

	int fds[NPU_MAX_IO * 2];
	for (size_t i = 0; i < num_in; i++)
		fds[i] = in_fds[i];
	for (size_t i = 0; i < num_out; i++)
		fds[num_in + i] = out_fds[i];

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_GRAPH_RUN);
	req.session_id = sess->id;
	req.num_inputs = (uint32_t)num_in;
	req.num_outputs = (uint32_t)num_out;
	int rc = xfer(sess->ctx->fd, &req, fds, num_in + num_out, &resp, NULL, 0, NULL);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return set_err(sess->ctx, rc);
}

int npu_cl_batch_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
		     const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
		     const uint32_t *scalars, size_t num_scalars,
		     uint32_t repeat, uint64_t *out_exec_us)
{
	if (!sess || !gsz || work_dim < 1 || work_dim > 3 || repeat > 255 ||
	    num_bufs > NPU_MAX_IO || (num_bufs && !buf_fds) ||
	    num_scalars > NPU_CL_MAX_SCALARS || (num_scalars && !scalars))
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CL_BATCH_RUN);
	req.session_id = sess->id;
	req.flags = work_dim | ((repeat ? repeat : 1u) << 8);
	req.num_inputs = (uint32_t)num_bufs;
	req.num_outputs = (uint32_t)num_scalars;
	for (uint32_t i = 0; i < work_dim; i++)
		req.cl.gsz[i] = gsz[i];
	req.cl.buf_modes = buf_modes;
	for (size_t i = 0; i < num_scalars; i++)
		req.cl.scalars[i] = scalars[i];
	int rc = xfer(sess->ctx->fd, &req, buf_fds, num_bufs, &resp, NULL, 0, NULL);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return set_err(sess->ctx, rc);
}

int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
		 const struct npu_edma_desc *desc, uint64_t *out_exec_us)
{
	if (!ctx || src_fd < 0 || dst_fd < 0 || !desc)
		return set_err(ctx, NPU_ERR_PROTO);
	int mfd = memfd_create("npu-edma-desc", MFD_CLOEXEC);
	if (mfd < 0)
		return set_err(ctx, NPU_ERR_IO);
	if (write(mfd, desc, sizeof(*desc)) != (ssize_t)sizeof(*desc)) {
		close(mfd);
		return set_err(ctx, NPU_ERR_IO);
	}
	int fds[3] = { src_fd, dst_fd, mfd };
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_EDMA_RUN);
	req.alloc_bytes = sizeof(*desc);
	int rc = xfer(ctx->fd, &req, fds, 3, &resp, NULL, 0, NULL);
	close(mfd);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return set_err(ctx, rc);
}

void npu_close(npu_session *sess)
{
	if (!sess)
		return;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CLOSE);
	req.session_id = sess->id;
	(void)xfer(sess->ctx->fd, &req, NULL, 0, &resp, NULL, 0, NULL);
	free(sess);
}

int npu_get_info(const npu_session *sess, struct npu_model_info *info)
{
	if (!sess || !info)
		return NPU_ERR_PROTO;
	*info = sess->info;
	return NPU_OK;
}

int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd)
{
	if (!ctx || !out_fd || !bytes || bytes > NPU_MAX_TENSOR_BYTES)
		return NPU_ERR_SIZE;
	struct npu_req req;
	struct npu_resp resp;
	int fd = -1;
	size_t got = 0;
	init_req(&req, NPU_MSG_ALLOC);
	req.alloc_bytes = bytes;
	int rc = xfer(ctx->fd, &req, NULL, 0, &resp, &fd, 1, &got);
	if (rc != NPU_OK) {
		if (fd >= 0)
			close(fd);
		return rc;
	}
	if (got != 1 || fd < 0)
		return NPU_ERR_FDS;
	*out_fd = fd;
	return NPU_OK;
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
	int mfd = memfd_create("npu-cl-src", MFD_CLOEXEC);
	if (mfd < 0) {
		set_err(ctx, NPU_ERR_IO);
		return NULL;
	}
	size_t off = 0;
	while (off < len) {
		ssize_t n = write(mfd, source + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			close(mfd);
			set_err(ctx, NPU_ERR_IO);
			return NULL;
		}
		off += (size_t)n;
	}
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CL_BUILD);
	req.alloc_bytes = len;
	strncpy(req.model_id, kernel_name, sizeof(req.model_id) - 1);
	int rc = xfer(ctx->fd, &req, &mfd, 1, &resp, NULL, 0, NULL);
	close(mfd);
	if (rc != NPU_OK || !resp.payload.info.session_id) {
		set_err(ctx, rc != NPU_OK ? rc : NPU_ERR_PROTO);
		return NULL;
	}
	npu_session *sess = calloc(1, sizeof(*sess));
	if (!sess) {
		set_err(ctx, NPU_ERR_NOMEM);
		return NULL;
	}
	sess->ctx = ctx;
	sess->id = resp.payload.info.session_id;
	set_err(ctx, NPU_OK);
	return sess;
}

int npu_cl_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
	       const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
	       const uint32_t *scalars, size_t num_scalars, uint64_t *out_exec_us)
{
	if (!sess || !gsz || work_dim < 1 || work_dim > 3 ||
	    num_bufs > NPU_MAX_IO || (num_bufs && !buf_fds) ||
	    num_scalars > NPU_CL_MAX_SCALARS || (num_scalars && !scalars))
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_CL_RUN);
	req.session_id = sess->id;
	req.flags = work_dim;
	req.num_inputs = (uint32_t)num_bufs;
	req.num_outputs = (uint32_t)num_scalars;
	for (uint32_t i = 0; i < work_dim; i++)
		req.cl.gsz[i] = gsz[i];
	req.cl.buf_modes = buf_modes;
	for (size_t i = 0; i < num_scalars; i++)
		req.cl.scalars[i] = scalars[i];
	int rc = xfer(sess->ctx->fd, &req, buf_fds, num_bufs, &resp, NULL, 0, NULL);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return set_err(sess->ctx, rc);
}

int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, uint64_t *out_exec_us)
{
	if (!sess || !in_fds || !out_fds)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (num_in != sess->info.num_inputs || num_out != sess->info.num_outputs)
		return set_err(sess->ctx, NPU_ERR_FDS);

	int fds[NPU_MAX_IO * 2];
	for (size_t i = 0; i < num_in; i++)
		fds[i] = in_fds[i];
	for (size_t i = 0; i < num_out; i++)
		fds[num_in + i] = out_fds[i];

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_RUN);
	req.session_id = sess->id;
	req.num_inputs = (uint32_t)num_in;
	req.num_outputs = (uint32_t)num_out;
	int rc = xfer(sess->ctx->fd, &req, fds, num_in + num_out, &resp, NULL, 0, NULL);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return set_err(sess->ctx, rc);
}

int npu_submit(npu_session *sess, const int *in_fds, size_t num_in,
	       const int *out_fds, size_t num_out, uint64_t *out_job_id)
{
	if (!sess || !in_fds || !out_fds || !out_job_id)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	if (num_in != sess->info.num_inputs || num_out != sess->info.num_outputs)
		return set_err(sess->ctx, NPU_ERR_FDS);

	int fds[NPU_MAX_IO * 2];
	for (size_t i = 0; i < num_in; i++)
		fds[i] = in_fds[i];
	for (size_t i = 0; i < num_out; i++)
		fds[num_in + i] = out_fds[i];

	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_SUBMIT);
	req.session_id = sess->id;
	req.num_inputs = (uint32_t)num_in;
	req.num_outputs = (uint32_t)num_out;
	int rc = xfer(sess->ctx->fd, &req, fds, num_in + num_out, &resp, NULL, 0, NULL);
	if (rc == NPU_OK)
		*out_job_id = resp.job_id;
	return set_err(sess->ctx, rc);
}

int npu_wait(npu_session *sess, uint64_t job_id, int timeout_ms,
	     uint64_t *out_exec_us)
{
	if (!sess || !job_id)
		return sess ? set_err(sess->ctx, NPU_ERR_PROTO) : NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_WAIT);
	req.session_id = sess->id;
	req.job_id = job_id;
	req.flags = timeout_ms < 0 ? 1u : 0u;
	req.alloc_bytes = timeout_ms < 0 ? 0u : (uint64_t)(uint32_t)timeout_ms;
	int rc = xfer(sess->ctx->fd, &req, NULL, 0, &resp, NULL, 0, NULL);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return set_err(sess->ctx, rc);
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
	default:                      return "unknown error";
	}
}
