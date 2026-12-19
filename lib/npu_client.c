// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "npu_mt6895.h"

struct npu_ctx {
	int fd;
};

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

int npu_list_models(npu_ctx *ctx, char names[][NPU_MAX_NAME],
		    size_t max_models, size_t *out_count)
{
	if (!ctx || !out_count)
		return NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_LIST);
	int rc = xfer(ctx->fd, &req, NULL, 0, &resp, NULL, 0, NULL);
	if (rc != NPU_OK)
		return rc;
	size_t n = resp.payload.list.count;
	if (n > NPU_MAX_MODELS)
		return NPU_ERR_PROTO;
	*out_count = n;
	if (names) {
		size_t copy = n < max_models ? n : max_models;
		for (size_t i = 0; i < copy; i++) {
			memcpy(names[i], resp.payload.list.names[i], NPU_MAX_NAME);
			names[i][NPU_MAX_NAME - 1] = '\0';
		}
	}
	return NPU_OK;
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

npu_session *npu_open(npu_ctx *ctx, const char *model_id)
{
	if (!ctx || !model_id || !model_id[0] || strlen(model_id) >= NPU_MAX_NAME) {
		errno = EINVAL;
		return NULL;
	}
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_OPEN);
	strncpy(req.model_id, model_id, sizeof(req.model_id) - 1);
	int rc = xfer(ctx->fd, &req, NULL, 0, &resp, NULL, 0, NULL);
	if (rc != NPU_OK)
		return NULL;
	if (!resp.payload.info.session_id ||
	    resp.payload.info.num_inputs > NPU_MAX_IO ||
	    resp.payload.info.num_outputs > NPU_MAX_IO)
		return NULL;
	npu_session *sess = calloc(1, sizeof(*sess));
	if (!sess)
		return NULL;
	sess->ctx = ctx;
	sess->id = resp.payload.info.session_id;
	copy_info(&sess->info, &resp.payload.info);
	return sess;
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

npu_session *npu_stream_open(npu_ctx *ctx, const char *model_id,
			     int *out_in_fd, int *out_out_fd)
{
	if (!ctx || !model_id || !model_id[0] || strlen(model_id) >= NPU_MAX_NAME ||
	    !out_in_fd || !out_out_fd) {
		errno = EINVAL;
		return NULL;
	}
	*out_in_fd = *out_out_fd = -1;
	struct npu_req req;
	struct npu_resp resp;
	int fds[2] = { -1, -1 };
	size_t got = 0;
	init_req(&req, NPU_MSG_STREAM_OPEN);
	strncpy(req.model_id, model_id, sizeof(req.model_id) - 1);
	int rc = xfer(ctx->fd, &req, NULL, 0, &resp, fds, 2, &got);
	if (rc != NPU_OK || got != 2 || fds[0] < 0 || fds[1] < 0 ||
	    !resp.payload.info.session_id) {
		for (size_t i = 0; i < 2; i++)
			if (fds[i] >= 0)
				close(fds[i]);
		return NULL;
	}
	npu_session *sess = calloc(1, sizeof(*sess));
	if (!sess) {
		close(fds[0]);
		close(fds[1]);
		return NULL;
	}
	sess->ctx = ctx;
	sess->id = resp.payload.info.session_id;
	copy_info(&sess->info, &resp.payload.info);
	*out_in_fd = fds[0];
	*out_out_fd = fds[1];
	return sess;
}

int npu_stream_run(npu_session *sess, uint64_t *out_exec_us)
{
	if (!sess)
		return NPU_ERR_PROTO;
	struct npu_req req;
	struct npu_resp resp;
	init_req(&req, NPU_MSG_STREAM_RUN);
	req.session_id = sess->id;
	int rc = xfer(sess->ctx->fd, &req, NULL, 0, &resp, NULL, 0, NULL);
	if (rc == NPU_OK && out_exec_us)
		*out_exec_us = resp.exec_us;
	return rc;
}

npu_session *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source)
{
	if (!ctx || !kernel_name || !kernel_name[0] || strlen(kernel_name) >= NPU_MAX_NAME ||
	    !source || !source[0]) {
		errno = EINVAL;
		return NULL;
	}
	size_t len = strlen(source);
	if (len > NPU_CL_MAX_SRC) {
		errno = E2BIG;
		return NULL;
	}
	int mfd = memfd_create("npu-cl-src", MFD_CLOEXEC);
	if (mfd < 0)
		return NULL;
	size_t off = 0;
	while (off < len) {
		ssize_t n = write(mfd, source + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			close(mfd);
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
	if (rc != NPU_OK || !resp.payload.info.session_id)
		return NULL;
	npu_session *sess = calloc(1, sizeof(*sess));
	if (!sess)
		return NULL;
	sess->ctx = ctx;
	sess->id = resp.payload.info.session_id;
	return sess;
}

int npu_cl_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
	       const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
	       const uint32_t *scalars, size_t num_scalars, uint64_t *out_exec_us)
{
	if (!sess || !gsz || work_dim < 1 || work_dim > 3 ||
	    num_bufs > NPU_MAX_IO || (num_bufs && !buf_fds) ||
	    num_scalars > NPU_CL_MAX_SCALARS || (num_scalars && !scalars))
		return NPU_ERR_PROTO;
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
	return rc;
}

int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
	    const int *out_fds, size_t num_out, uint64_t *out_exec_us)
{
	if (!sess || !in_fds || !out_fds)
		return NPU_ERR_PROTO;
	if (num_in != sess->info.num_inputs || num_out != sess->info.num_outputs)
		return NPU_ERR_FDS;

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
	return rc;
}

const char *npu_strerror(int err)
{
	switch (err) {
	case NPU_OK:                  return "ok";
	case NPU_ERR_PROTO:           return "protocol error";
	case NPU_ERR_UNKNOWN_MODEL:   return "unknown model id";
	case NPU_ERR_INVALID_SESSION: return "invalid session";
	case NPU_ERR_SIZE:            return "invalid buffer size";
	case NPU_ERR_FDS:             return "invalid file descriptor count";
	case NPU_ERR_NOMEM:           return "out of memory";
	case NPU_ERR_BUSY:            return "device busy";
	case NPU_ERR_BACKEND:         return "backend runtime error";
	case NPU_ERR_LIMIT:           return "limit reached";
	case NPU_ERR_IO:              return "socket or memory I/O error";
	default:                      return "unknown error";
	}
}
