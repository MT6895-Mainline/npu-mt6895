// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npu_mt6895.h"

int test_backends(npu_ctx *ctx);
int test_mvpu_overlap(npu_ctx *ctx, npu_inference *infer, const struct npu_model_info *info);

static void dmabuf_sync(int fd, uint64_t flags)
{
	struct dma_buf_sync s = { .flags = flags };
	while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) != 0 && errno == EINTR)
		;
}

static uint64_t fnv1a(const uint8_t *data, size_t len)
{
	uint64_t h = 14695981039346656037ULL;
	for (size_t i = 0; i < len; i++) {
		h ^= data[i];
		h *= 1099511628211ULL;
	}
	return h;
}

static int fill_and_run(npu_ctx *ctx, npu_inference *infer, const struct npu_model_info *info,
			uint8_t fill_byte, uint64_t *out_hash, uint64_t *out_us)
{
	int in_fd = -1, out_fd = -1;
	size_t in_sz = (size_t)info->inputs[0].bytes;
	size_t out_sz = (size_t)info->outputs[0].bytes;
	if (npu_alloc_dmabuf(ctx, npu_tensor_storage_bytes(&info->inputs[0]), &in_fd) != NPU_OK ||
	    npu_alloc_dmabuf(ctx, npu_tensor_storage_bytes(&info->outputs[0]), &out_fd) != NPU_OK)
		return -1;
	void *pi = mmap(NULL, in_sz, PROT_READ | PROT_WRITE, MAP_SHARED, in_fd, 0);
	void *po = mmap(NULL, out_sz, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
	if (pi == MAP_FAILED || po == MAP_FAILED)
		return -1;
	dmabuf_sync(in_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	/* DLA often omits dtype. The fallback pattern 0x3f3f3f3f is finite
	 * and nonzero both as FP32 and as two FP16 values. */
	if (fill_byte && info->inputs[0].dtype == NPU_DTYPE_FP32) {
		for (size_t i = 0; i < in_sz / sizeof(float); i++)
			((float *)pi)[i] = (float)(i % 256) / 256.0f;
	} else if (fill_byte && info->inputs[0].dtype == NPU_DTYPE_UINT8) {
		for (size_t i = 0; i < in_sz; i++)
			((uint8_t *)pi)[i] = (uint8_t)i;
	} else {
		memset(pi, fill_byte, in_sz);
	}
	dmabuf_sync(in_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

	/* Poison output buffer to prove server clears/overwrites it completely. */
	dmabuf_sync(out_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	memset(po, 0xaa, out_sz);
	dmabuf_sync(out_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

	struct npu_profile profile = {0};
	int rc = npu_run(infer, &in_fd, 1, &out_fd, 1, &profile);
	if (!rc && (profile.flags & ~NPU_PROFILE_DIRECT) != (NPU_PROFILE_QUEUE | NPU_PROFILE_TRANSFER | NPU_PROFILE_EXEC))
		rc = NPU_ERR_PROTO;
	*out_us = profile.exec_us;
	if (rc == NPU_OK) {
		dmabuf_sync(out_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		*out_hash = fnv1a(po, out_sz);
		dmabuf_sync(out_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	}
	munmap(pi, in_sz);
	munmap(po, out_sz);
	close(in_fd);
	close(out_fd);
	return rc;
}

int main(int argc, char **argv)
{
	const char *sock = argc >= 2 ? argv[1] : NPU_DEFAULT_SOCK;
	const char *model_path = argc >= 3 ? argv[2] : "/opt/npu-models/unet_bayer_fast_npu.dla";
	int fails = 0;

	npu_ctx *c1 = npu_connect(sock);
	if (!c1) {
		fprintf(stderr, "FAIL: connect %s: %m\n", sock);
		return 1;
	}
	if (argc == 3 && !strcmp(model_path, "--backends")) {
		fails = test_backends(c1);
		npu_disconnect(c1);
		return fails ? 1 : 0;
	}
	int empty = memfd_create("empty-model", MFD_CLOEXEC);
	if (empty < 0 || npu_dla_open_fd(c1, empty, NULL) != NULL ||
	    npu_last_error(c1) != NPU_ERR_SIZE) {
		fprintf(stderr, "FAIL: expected NPU_ERR_SIZE for empty model\n");
		fails++;
	} else {
		printf("PASS: empty model rejected\n");
	}
	if (empty >= 0)
		close(empty);

	npu_dla_model *model1 = npu_dla_open(c1, model_path, NULL);
	npu_inference *s1 = npu_dla_inference(model1);
	if (!s1) {
		fprintf(stderr, "FAIL: open %s\n", model_path);
		npu_disconnect(c1);
		return 1;
	}
	struct npu_model_info info;
	if (npu_get_info(s1, &info) != NPU_OK || info.backend != NPU_BACKEND_DLA) {
		fprintf(stderr, "FAIL: get_info %s\n", npu_strerror(npu_last_error(c1)));
		npu_dla_close(model1);
		npu_disconnect(c1);
		return 1;
	}
	printf("PASS: open %s (in=%u out=%u in0=%" PRIu64 " out0=%" PRIu64 ")\n",
	       model_path, info.num_inputs, info.num_outputs,
	       info.inputs[0].bytes, info.outputs[0].bytes);

	/* Bad buffer size test */
	int tiny = -1, out_ok = -1;
	if (npu_alloc_dmabuf(c1, 4096, &tiny) == NPU_OK &&
	    npu_alloc_dmabuf(c1, npu_tensor_storage_bytes(&info.outputs[0]), &out_ok) == NPU_OK) {
		int rc = npu_run(s1, &tiny, 1, &out_ok, 1, NULL);
		if (rc != NPU_ERR_SIZE) {
			fprintf(stderr, "FAIL: expected NPU_ERR_SIZE, got %d (%s)\n", rc, npu_strerror(rc));
			fails++;
		} else {
			printf("PASS: undersized input rejected (%s)\n", npu_strerror(rc));
		}
		close(tiny);
		close(out_ok);
	}

	/* Determinism + input sensitivity + second client isolation */
	uint64_t h0_a = 0, h0_b = 0, h1 = 0, t0 = 0, t1 = 0, t2 = 0;
	if (fill_and_run(c1, s1, &info, 0x00, &h0_a, &t0) != NPU_OK) {
		fprintf(stderr, "FAIL: client1 zeros run\n");
		fails++;
	} else if (npu_get_info(s1, &info) != NPU_OK ||
		   info.dmabuf_mode == NPU_DMABUF_UNKNOWN) {
		fprintf(stderr, "FAIL: unknown DMA-BUF path after inference\n");
		fails++;
	} else {
		printf("PASS: DMA-BUF path after inference is %s\n",
		       info.dmabuf_mode == NPU_DMABUF_DIRECT ? "direct" : "copy");
	}
	npu_ctx *c2 = npu_connect(sock);
	npu_dla_model *model2 = c2 ? npu_dla_open(c2, model_path, NULL) : NULL;
	npu_inference *s2 = npu_dla_inference(model2);
	if (!s2) {
		fprintf(stderr, "FAIL: client2 open %s\n", model_path);
		fails++;
	} else {
		if (fill_and_run(c2, s2, &info, 0x00, &h0_b, &t1) != NPU_OK ||
		    fill_and_run(c2, s2, &info, 0x3f, &h1, &t2) != NPU_OK) {
			fprintf(stderr, "FAIL: client2 run\n");
			fails++;
		} else {
			printf("c1_zero=%#018" PRIx64 " (%" PRIu64 " us) c2_zero=%#018" PRIx64 " (%" PRIu64 " us) c2_pattern=%#018" PRIx64 " (%" PRIu64 " us)\n",
			       h0_a, t0, h0_b, t1, h1, t2);
			if (h0_a != h0_b) {
				fprintf(stderr, "FAIL: zero outputs differ between clients!\n");
				fails++;
			}
			if (h0_a == h1) {
				fprintf(stderr, "FAIL: different inputs gave identical output!\n");
				fails++;
			}
		}
	}
	npu_dla_close(model2);
	npu_disconnect(c2);

	/* Original client session must still work after peer disconnect. */
	uint64_t h0_c = 0, t3 = 0;
	if (fill_and_run(c1, s1, &info, 0x00, &h0_c, &t3) != NPU_OK || h0_c != h0_a) {
		fprintf(stderr, "FAIL: post-disconnect run\n");
		fails++;
	} else {
		printf("PASS: post-disconnect run matches (%" PRIu64 " us)\n", t3);
	}

	fails += test_mvpu_overlap(c1, s1, &info);
	npu_dla_close(model1);

	fails += test_backends(c1);
	npu_disconnect(c1);
	printf("TEST %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
