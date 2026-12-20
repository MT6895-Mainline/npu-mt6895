// SPDX-License-Identifier: MIT
/* On-device numerical checks for the EDMA, MVPU and Graph backends. */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/dma-buf.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sys/epoll.h>

#include "npu_mt6895.h"

struct test_buf {
	int fd;
	size_t size;
	void *data;
};

static int alloc_buf(npu_ctx *ctx, struct test_buf *buf, size_t size)
{
	buf->size = size;
	if (npu_alloc_dmabuf(ctx, size, &buf->fd) != NPU_OK)
		return -1;
	buf->data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, buf->fd, 0);
	return buf->data == MAP_FAILED ? -1 : 0;
}

static void free_buf(struct test_buf *buf)
{
	if (buf->data && buf->data != MAP_FAILED)
		munmap(buf->data, buf->size);
	if (buf->fd >= 0)
		close(buf->fd);
}

static int sync_buf(int fd, uint64_t flags)
{
	struct dma_buf_sync sync = { .flags = flags };
	int rc;
	do {
		rc = ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
	} while (rc && errno == EINTR);
	return rc;
}

/* Exercise independent devices on one client context. A small model may
 * finish first, so completion order is diagnostic, not a timing assertion. */
int test_mvpu_overlap(npu_ctx *ctx, npu_inference *infer, const struct npu_model_info *info)
{
	struct npu_caps caps;
	if (npu_get_caps(ctx, &caps))
		return 1;
	if (!(caps.backends & NPU_BACKEND_MVPU_CL)) {
		puts("SKIP: optional MVPU unavailable");
		return 0;
	}
	struct test_buf src = { .fd = -1 }, dst = { .fd = -1 }, vec = { .fd = -1 };
	const char *source = "__kernel void inc(__global int *v) { v[get_global_id(0)] += 1; }";
	npu_cl_kernel *kernel = npu_cl_build(ctx, "inc", source);
	int failed = 1;
	if (!kernel || alloc_buf(ctx, &src, npu_tensor_storage_bytes(&info->inputs[0])) ||
	    alloc_buf(ctx, &dst, npu_tensor_storage_bytes(&info->outputs[0])) ||
	    alloc_buf(ctx, &vec, 1024 * sizeof(int32_t)))
		goto done;
	if (sync_buf(src.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
		goto done;
	memset(src.data, 0, src.size);
	if (sync_buf(src.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) ||
	    sync_buf(vec.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
		goto done;
	int32_t *values = vec.data;
	for (int i = 0; i < 1024; i++)
		values[i] = i;
	if (sync_buf(vec.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE))
		goto done;
	struct npu_cl_launch_desc desc = {
		.work_dim = 1, .gsz = { 1024 }, .num_buffers = 1,
		.buffers = { { .fd = vec.fd, .mode = NPU_CL_BUF_RW, .bytes = vec.size } },
	};
	struct npu_profile cl, dla;
	/* Warm the compiler and driver before comparing completion order. */
	if (npu_cl_run(kernel, &desc, NULL))
		goto done;
	uint64_t job;
	if (npu_submit(infer, &src.fd, 1, &dst.fd, 1, &job, NULL))
		goto done;
	int launch = npu_cl_run(kernel, &desc, &cl);
	int rc = npu_wait(infer, job, 0, &dla);
	int pending = rc == NPU_ERR_TIMEOUT;
	if (pending)
		rc = npu_wait(infer, job, -1, &dla);
	if (rc || launch || !(cl.flags & NPU_PROFILE_EXEC) || !(dla.flags & NPU_PROFILE_EXEC))
		goto done;
	if (sync_buf(vec.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ))
		goto done;
	unsigned errors = 0;
	for (int i = 0; i < 1024; i++)
		errors += values[i] != i + 2;
	if (sync_buf(vec.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ) || errors)
		goto done;
	printf("PASS: MVPU + DLA, 1024 values, DLA outstanding after CL launch=%d\n", pending);
	failed = 0;
done:
	if (failed)
		fprintf(stderr, "FAIL: concurrent MVPU and DLA execution (%s)\n",
			npu_strerror(npu_last_error(ctx)));
	npu_cl_release(kernel);
	free_buf(&vec);
	free_buf(&dst);
	free_buf(&src);
	return failed;
}

/* Verify the active rectangle, all pitch gaps and a guard beyond the final row. */
static int test_image(npu_ctx *ctx, struct npu_edma_desc d)
{
	const unsigned w = d.width, h = d.height, bpp = d.bpp;
	unsigned ow = w, oh = h;
	if (d.op == NPU_EDMA_PAD) {
		ow += d.pad[2] + d.pad[3];
		oh += d.pad[0] + d.pad[1];
	} else if (d.rotation == 90 || d.rotation == 270) {
		ow = h;
		oh = w;
	}
	const unsigned si = d.src_stride ? d.src_stride : w * bpp;
	const unsigned so = d.dst_stride ? d.dst_stride : ow * bpp;
	struct test_buf src = { .fd = -1 }, dst = { .fd = -1 };
	int rc = -1;
	if (alloc_buf(ctx, &src, si * h + 4096) || alloc_buf(ctx, &dst, so * oh + 4096))
		goto done;
	uint8_t *in = src.data, *out = dst.data;
	if (sync_buf(src.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
		goto done;
	memset(in, 0x5a, src.size);
	for (unsigned y = 0; y < h; y++)
		for (unsigned x = 0; x < w * bpp; x++)
			in[y * si + x] = 1 + (x + y * 7) % 251;
	if (sync_buf(src.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) ||
	    sync_buf(dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
		goto done;
	memset(out, 0xff, dst.size);
	if (sync_buf(dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE))
		goto done;
	struct npu_profile profile;
	int status = npu_edma_run(ctx, src.fd, dst.fd, &d, &profile);
	if (!status && profile.flags != (NPU_PROFILE_QUEUE | NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER | NPU_PROFILE_DIRECT))
		status = NPU_ERR_PROTO;
	if (status != NPU_OK) {
		fprintf(stderr, "EDMA returned %s\n", npu_strerror(status));
		goto done;
	}
	if (sync_buf(dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ))
		goto done;
	unsigned errors = 0, padding = 0;
	for (unsigned y = 0; y < oh; y++) {
		for (unsigned x = 0; x < ow; x++) {
			unsigned sx = x - d.pad[2], sy = y - d.pad[0];
			switch (d.rotation) {
			case 90:  sx = y; sy = h - 1 - x; break;
			case 180: sx = w - 1 - x; sy = h - 1 - y; break;
			case 270: sx = w - 1 - y; sy = x; break;
			}
			for (unsigned k = 0; k < bpp; k++) {
				unsigned ref = sx >= w || sy >= h ? 0 : 1 + (sx * bpp + k + sy * 7) % 251;
				errors += out[y * so + x * bpp + k] != ref;
			}
		}
		for (unsigned x = ow * bpp; x < so; x++)
			padding += out[y * so + x] != 0xff;
	}
	for (size_t i = so * oh; i < dst.size; i++)
		padding += out[i] != 0xff;
	if (sync_buf(dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ))
		goto done;
	if (!errors && !padding)
		rc = 0;
	else
		fprintf(stderr, "EDMA mismatches: active=%u padding=%u\n", errors, padding);
done:
	printf("%s: EDMA op=%u %ux%u bpp=%u strides=%u/%u rotation=%u\n",
	       rc ? "FAIL" : "PASS", d.op, w, h, bpp, si, so, d.rotation);
	free_buf(&src);
	free_buf(&dst);
	return rc;
}

/* RAW is a little-endian packed bitstream, one independently pitched line
 * at a time. Each output cell contains four uint16 values in spatial order. */
static int test_bayer(npu_ctx *ctx, unsigned bits, unsigned pitch_gap)
{
	enum { W = 64, H = 32, GUARD = 4096 };
	const unsigned si = W * bits / 8 + pitch_gap, so = W * 4 + pitch_gap;
	struct npu_edma_desc d = {
		.op = NPU_EDMA_BAYER_TO_RGGB, .width = W, .height = H, .bpp = bits,
		.src_stride = pitch_gap ? si : 0, .dst_stride = pitch_gap ? so : 0,
	};
	struct test_buf src = { .fd = -1 }, dst = { .fd = -1 };
	int rc = -1;
	if (alloc_buf(ctx, &src, si * H + GUARD) || alloc_buf(ctx, &dst, so * H / 2 + GUARD))
		goto done;
	uint8_t *in = src.data, *out = dst.data;
	if (sync_buf(src.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
		goto done;
	memset(in, 0, src.size);
	for (unsigned y = 0; y < H; y++) {
		for (unsigned x = 0; x < W; x++) {
			unsigned val = (x * 91 + y * 157) % (1u << bits);
			for (unsigned b = 0; b < bits; b++) {
				unsigned pos = x * bits + b;
				in[y * si + pos / 8] |= ((val >> b) & 1u) << (pos % 8);
			}
		}
	}
	if (sync_buf(src.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) ||
	    sync_buf(dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
		goto done;
	memset(out, 0xff, dst.size);
	if (sync_buf(dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE) ||
	    npu_edma_run(ctx, src.fd, dst.fd, &d, NULL) ||
	    sync_buf(dst.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ))
		goto done;
	unsigned errors = 0;
	for (unsigned y = 0; y < H; y++) {
		for (unsigned x = 0; x < W; x++) {
			unsigned offset = (y / 2) * so + (x / 2) * 8 + (y % 2) * 4 + (x % 2) * 2;
			unsigned value = out[offset] | (out[offset + 1] << 8);
			errors += value != (x * 91 + y * 157) % (1u << bits);
		}
	}
	for (size_t i = 0; i < dst.size; i++)
		if (i >= so * H / 2 || i % so >= W * 4)
			errors += out[i] != 0xff;
	if (sync_buf(dst.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ))
		goto done;
	if (!errors)
		rc = 0;
	else
		fprintf(stderr, "Bayer mismatches: %u\n", errors);
done:
	printf("%s: EDMA RAW%u strides=%u/%u\n", rc ? "FAIL" : "PASS", bits, si, so);
	free_buf(&src);
	free_buf(&dst);
	return rc;
}

static int check_tensor(const struct npu_tensor_desc *d, uint32_t side, int quantized,
			int logistic_output)
{
	uint32_t dims[] = { 1, side, side, 4 };
	if (d->rank != 4 || memcmp(d->dims, dims, sizeof(dims)) ||
	    d->bytes != side * side * 4 * (quantized ? 1 : sizeof(float)) ||
	    d->dtype != (quantized ? NPU_DTYPE_UINT8 : NPU_DTYPE_FP32))
		return -1;
	if (quantized && (d->scale != (logistic_output ? 1.0f / 256.0f : 0.125f) ||
			  d->zero_point != (logistic_output ? 0 : 128)))
		return -1;
	return 0;
}

static int test_graph(npu_ctx *ctx, const char *op, unsigned side, int quantized)
{
	char json[2048], input[160], output[160];
	int fused = !strcmp(op, "ADD_RELU");
	int logistic = !strcmp(op, "LOGISTIC");
	int n = quantized && !fused ? 1 : 2;
	unsigned count = side * side * 4;
	size_t bytes = count * (quantized ? 1 : sizeof(float));
	struct test_buf bufs[3] = { { .fd = -1 }, { .fd = -1 }, { .fd = -1 } };
	int fds[3];
	const char *ins = n == 2 ? "[0,1]" : "[0]";
	snprintf(input, sizeof(input), "{\"shape\":[1,%u,%u,4],\"layout\":\"NHWC\",%s}", side, side, quantized ?
		 "\"type\":\"uint8\",\"scale\":0.125,\"zero_point\":128" : "\"type\":\"float32\"");
	if (logistic)
		snprintf(output, sizeof(output), "{\"shape\":[1,%u,%u,4],\"type\":\"uint8\","
			 "\"scale\":0.00390625,\"zero_point\":0}", side, side);
	else
		strcpy(output, input);
	snprintf(json, sizeof(json),
		 "{\"operator_codes\":[{\"custom_code\":\"%s\"}%s],\"subgraphs\":[{"
		 "\"tensors\":[%s,%s%s%s%s%s],\"inputs\":%s,\"outputs\":[%d],"
		 "\"operators\":[{\"opcode_index\":0,\"inputs\":%s,\"outputs\":[%d]}%s]}]}",
		 fused ? "ADD" : op, fused ? ",{\"custom_code\":\"RELU\"}" : "",
		 input, n == 2 ? input : "", n == 2 ? "," : "",
		 fused ? input : "", fused ? "," : "", output, ins, n + fused, ins, n,
		 fused ? ",{\"opcode_index\":1,\"inputs\":[2],\"outputs\":[3]}" : "");
	struct npu_open_opts opts = { .priority = NPU_PRIO_HIGH, .flags = NPU_OPT_LOW_LATENCY };
	npu_graph_model *graph = npu_graph_compile_json(ctx, json, strlen(json), &opts);
	npu_inference *s = npu_graph_inference(graph);
	int rc = -1;
	if (!s) {
		fprintf(stderr, "Graph %s open failed (%d)\n", op, npu_last_error(ctx));
		goto done;
	}
	struct npu_model_info info;
	if (npu_get_info(s, &info) || info.num_inputs != (uint32_t)n ||
	    info.num_outputs != 1 || info.dmabuf_mode != NPU_DMABUF_DIRECT ||
	    info.backend != NPU_BACKEND_GRAPH || info.options.effective.priority != NPU_PRIO_HIGH ||
	    info.options.applied != NPU_OPT_PRIORITY || info.options.ignored != NPU_OPT_LOW_LATENCY ||
	    !(info.inputs[0].flags & NPU_TENSOR_LAYOUT) || info.inputs[0].layout != NPU_LAYOUT_NHWC ||
	    !(info.outputs[0].flags & NPU_TENSOR_SHAPE) ||
	    !!(info.outputs[0].flags & NPU_TENSOR_QUANTIZATION) != !!quantized ||
	    check_tensor(&info.outputs[0], side, quantized, logistic))
		goto done;
	for (int i = 0; i <= n; i++) {
		if (i < n && check_tensor(&info.inputs[i], side, quantized, 0))
			goto done;
		if (alloc_buf(ctx, &bufs[i], bytes))
			goto done;
		fds[i] = bufs[i].fd;
		if (sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE))
			goto done;
		if (i == n)
			memset(bufs[i].data, 0xaa, bytes);
		else if (quantized)
			for (unsigned j = 0; j < count; j++)
				((uint8_t *)bufs[i].data)[j] = i == 0 ? j % 256 : 130;
		else
			for (unsigned j = 0; j < count; j++)
				((float *)bufs[i].data)[j] = i == 0 ? (int)(j % 17) - 8 : (int)(j % 5) - 2;
		if (sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE))
			goto done;
	}
	struct npu_profile profile;
	int status;
	if (fused) {
		struct npu_open_opts strict = opts;
		strict.required = NPU_OPT_LOW_LATENCY;
		npu_graph_model *unsupported = npu_graph_compile_json(ctx, json, strlen(json), &strict);
		if (unsupported || npu_last_error(ctx) != NPU_ERR_UNSUPPORTED) {
			npu_graph_close(unsupported);
			goto done;
		}
		/* Reuse the live graph, then close one session while the other runs. */
		npu_graph_model *peer = npu_graph_compile_json(ctx, json, strlen(json), &opts);
		if (!peer)
			goto done;
		uint64_t job = 0;
		int event_fd = -1;
		status = npu_submit(s, fds, n, fds + n, 1, &job, &event_fd);
		npu_graph_close(peer);
		if (!status) {
			int ep = epoll_create1(EPOLL_CLOEXEC);
			struct epoll_event ev = { .events = EPOLLIN };
			if (ep < 0 || epoll_ctl(ep, EPOLL_CTL_ADD, event_fd, &ev) ||
			    epoll_wait(ep, &ev, 1, 5000) != 1)
				status = NPU_ERR_TIMEOUT;
			else
				status = npu_wait(s, job, 0, &profile);
			if (ep >= 0)
				close(ep);
			close(event_fd);
		}
	} else {
		status = npu_run(s, fds, n, fds + n, 1, &profile);
	}
	if (!status && profile.flags != (NPU_PROFILE_QUEUE | NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER | NPU_PROFILE_DIRECT))
		status = NPU_ERR_PROTO;
	if (status != NPU_OK) {
		fprintf(stderr, "Graph %s run failed (%d)\n", op, status);
		goto done;
	}
	if (sync_buf(fds[n], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ))
		goto done;
	unsigned errors = 0;
	int max_diff = 0;
	for (unsigned j = 0; j < count; j++) {
		if (quantized) {
			int code = (int)(j % 256);
			int ref = code + (fused ? 2 : 0);
			if (ref < 128) ref = 128;
			if (!strcmp(op, "RELU6") && ref > 176) ref = 176;
			if (logistic)
				ref = (int)(256.0 / (1.0 + exp(-(code - 128) / 8.0)) + 0.5);
			if (ref > 255) ref = 255;
			int diff = abs((int)((uint8_t *)bufs[n].data)[j] - ref);
			if (diff > max_diff) max_diff = diff;
			errors += diff > (logistic ? 1 : 0);
		} else {
			float a = (int)(j % 17) - 8, b = (int)(j % 5) - 2;
			float ref = !strcmp(op, "MUL") ? a * b : !strcmp(op, "SUB") ? a - b : a + b;
			errors += ((float *)bufs[n].data)[j] != ref;
		}
	}
	if (sync_buf(fds[n], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ))
		goto done;
	if (!errors)
		rc = 0;
	if (errors || max_diff)
		fprintf(stderr, "Graph %s: %u mismatches, max code difference %d\n", op, errors, max_diff);
done:
	for (int i = 0; i <= n; i++)
		free_buf(&bufs[i]);
	npu_graph_close(graph);
	printf("%s: Graph %s %s (%u elements)\n", rc ? "FAIL" : "PASS",
	       quantized ? "uint8" : "fp32", op, count);
	return rc;
}

int test_backends(npu_ctx *ctx)
{
	int fails = 0;
	const struct npu_edma_desc images[] = {
		/* op, width, height, src_stride, dst_stride, bpp, rotation, pad */
		{ NPU_EDMA_COPY, 64, 64, 0, 0, 1, 0, {0} },
		{ NPU_EDMA_COPY, 64, 64, 128, 128, 1, 0, {0} },
		{ NPU_EDMA_COPY, 61, 131, 96, 128, 1, 0, {0} },
		{ NPU_EDMA_COPY, 7, 5, 11, 13, 1, 0, {0} },
		{ NPU_EDMA_COPY, 4096, 33, 0, 0, 1, 0, {0} },
		{ NPU_EDMA_COPY, 23, 71, 64, 96, 2, 0, {0} },
		{ NPU_EDMA_ROTATE, 64, 64, 0, 0, 1, 0, {0} },
		{ NPU_EDMA_ROTATE, 64, 64, 0, 0, 1, 90, {0} },
		{ NPU_EDMA_ROTATE, 87, 73, 192, 176, 2, 90, {0} },
		{ NPU_EDMA_ROTATE, 87, 73, 384, 368, 4, 180, {0} },
		{ NPU_EDMA_ROTATE, 385, 333, 400, 352, 1, 270, {0} },
		{ NPU_EDMA_PAD, 64, 64, 0, 0, 1, 0, {8, 8, 8, 8} },
		{ NPU_EDMA_PAD, 61, 35, 128, 160, 2, 0, {2, 3, 4, 5} },
	};
	for (size_t i = 0; i < sizeof(images) / sizeof(images[0]); i++)
		fails += test_image(ctx, images[i]) != 0;
	fails += test_bayer(ctx, 10, 0) != 0;
	fails += test_bayer(ctx, 12, 16) != 0;
	fails += test_graph(ctx, "ADD", 16, 0) != 0;
	fails += test_graph(ctx, "ADD", 4, 0) != 0;
	fails += test_graph(ctx, "MUL", 16, 0) != 0;
	fails += test_graph(ctx, "SUB", 16, 0) != 0;
	fails += test_graph(ctx, "RELU", 16, 1) != 0;
	fails += test_graph(ctx, "RELU6", 16, 1) != 0;
	fails += test_graph(ctx, "LOGISTIC", 16, 1) != 0;
	fails += test_graph(ctx, "ADD_RELU", 16, 1) != 0;
	return fails;
}
