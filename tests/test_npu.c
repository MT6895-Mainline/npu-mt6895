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
int test_mvpu_overlap(npu_ctx *ctx, npu_inference *infer, const int *inputs, size_t ni,
		      const int *outputs, size_t no);

static void dmabuf_sync(int fd, uint64_t flags)
{
	struct dma_buf_sync s = { .flags = flags };
	while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) != 0 && errno == EINTR)
		;
}

static uint64_t fnv1a(uint64_t h, const uint8_t *data, size_t len)
{
	for (size_t i = 0; i < len; i++) {
		h ^= data[i];
		h *= 1099511628211ULL;
	}
	return h;
}

struct tensor_io {
	int fds[2 * NPU_MAX_IO];
	void *data[2 * NPU_MAX_IO];
	size_t capacity[2 * NPU_MAX_IO];
	size_t count;
};

static void release_io(struct tensor_io *io)
{
	for (size_t i = 0; i < io->count; i++) {
		munmap(io->data[i], io->capacity[i]);
		close(io->fds[i]);
	}
}

static int alloc_io(npu_ctx *ctx, const struct npu_model_info *info, struct tensor_io *io)
{
	for (uint32_t i = 0; i < info->num_inputs + info->num_outputs; i++) {
		const struct npu_tensor_desc *t = i < info->num_inputs ?
			&info->inputs[i] : &info->outputs[i - info->num_inputs];
		io->capacity[i] = npu_tensor_storage_bytes(t);
		if (npu_alloc_dmabuf(ctx, io->capacity[i], &io->fds[i]))
			return -1;
		io->data[i] = mmap(NULL, io->capacity[i], PROT_READ | PROT_WRITE, MAP_SHARED, io->fds[i], 0);
		if (io->data[i] == MAP_FAILED) {
			close(io->fds[i]);
			return -1;
		}
		io->count++;
	}
	return 0;
}

static int fill_and_run(struct tensor_io *io, npu_inference *infer, const struct npu_model_info *info,
			uint8_t fill_byte, uint64_t *out_hash, uint64_t *out_us)
{
	uint32_t ni = info->num_inputs;
	for (size_t i = 0; i < io->count; i++) {
		dmabuf_sync(io->fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		memset(io->data[i], i < ni ? 0 : 0xaa, io->capacity[i]);
		if (i < ni && fill_byte) {
			/* Distinct input ramps make swapped or skipped operands visible. */
			const struct npu_tensor_desc *t = &info->inputs[i];
			if (t->dtype == NPU_DTYPE_FP32) {
				for (size_t j = 0; j < t->bytes / sizeof(float); j++)
					((float *)io->data[i])[j] = (float)((j + 17 * i) % 256) / 256.0f;
			} else if (t->dtype == NPU_DTYPE_UINT8) {
				for (size_t j = 0; j < t->bytes; j++)
					((uint8_t *)io->data[i])[j] = (uint8_t)(j + 17 * i);
			} else {
				memset(io->data[i], fill_byte, t->bytes);
			}
		}
		dmabuf_sync(io->fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
	}

	struct npu_profile profile;
	int rc = npu_run(infer, io->fds, ni, io->fds + ni, info->num_outputs, &profile);
	/* These same buffers will be reused by the other client. */
	while (rc == NPU_ERR_TIMEOUT)
		rc = npu_wait(infer, npu_pending_job(infer), -1, &profile);
	if (rc)
		return rc;
	if ((profile.flags & ~NPU_PROFILE_DIRECT) != (NPU_PROFILE_QUEUE | NPU_PROFILE_TRANSFER | NPU_PROFILE_EXEC))
		return NPU_ERR_PROTO;
	*out_us = profile.exec_us;
	uint64_t hash = 14695981039346656037ULL;
	for (size_t i = ni; i < io->count; i++) {
		dmabuf_sync(io->fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		hash = fnv1a(hash, io->data[i], info->outputs[i - ni].bytes);
		dmabuf_sync(io->fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	}
	*out_hash = hash;
	return NPU_OK;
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

	struct tensor_io io = {0};
	if (alloc_io(c1, &info, &io)) {
		fprintf(stderr, "FAIL: allocate model buffers\n");
		release_io(&io);
		npu_dla_close(model1);
		npu_disconnect(c1);
		return 1;
	}
	/* An empty FD is undersized even for a sub-page tensor. Keep every
	 * other tensor in the request so that size validation is reached. */
	int tiny = memfd_create("empty-input", MFD_CLOEXEC);
	int original = io.fds[0];
	io.fds[0] = tiny;
	if (tiny < 0 || npu_run(s1, io.fds, info.num_inputs, io.fds + info.num_inputs,
				info.num_outputs, NULL) != NPU_ERR_SIZE) {
		fprintf(stderr, "FAIL: expected NPU_ERR_SIZE for undersized input\n");
		fails++;
	} else {
		printf("PASS: undersized input rejected\n");
	}
	io.fds[0] = original;
	if (tiny >= 0)
		close(tiny);

	/* Determinism + input sensitivity + second client isolation */
	uint64_t h0_a = 0, h0_b = 0, h1 = 0, t0 = 0, t1 = 0, t2 = 0;
	if (fill_and_run(&io, s1, &info, 0x00, &h0_a, &t0) != NPU_OK) {
		fprintf(stderr, "FAIL: client1 zeros run\n");
		fails++;
		goto done;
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
		if (fill_and_run(&io, s2, &info, 0x00, &h0_b, &t1) != NPU_OK ||
		    fill_and_run(&io, s2, &info, 0x3f, &h1, &t2) != NPU_OK) {
			fprintf(stderr, "FAIL: client2 run\n");
			fails++;
			npu_dla_close(model2);
			npu_disconnect(c2);
			goto done;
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
	if (fill_and_run(&io, s1, &info, 0x00, &h0_c, &t3) != NPU_OK || h0_c != h0_a) {
		fprintf(stderr, "FAIL: post-disconnect run\n");
		fails++;
		goto done;
	} else {
		printf("PASS: post-disconnect run matches (%" PRIu64 " us)\n", t3);
	}

	fails += test_mvpu_overlap(c1, s1, io.fds, info.num_inputs,
				   io.fds + info.num_inputs, info.num_outputs);
done:
	release_io(&io);
	npu_dla_close(model1);

	fails += test_backends(c1);
	npu_disconnect(c1);
	printf("TEST %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
