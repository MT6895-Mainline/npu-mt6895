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

static int fill_and_run(npu_ctx *ctx, npu_session *sess, const struct npu_model_info *info,
			uint8_t fill_byte, uint64_t *out_hash, uint64_t *out_us)
{
	int in_fd = -1, out_fd = -1;
	size_t in_sz = (size_t)info->inputs[0].bytes;
	size_t out_sz = (size_t)info->outputs[0].bytes;
	if (npu_alloc_dmabuf(ctx, in_sz, &in_fd) != NPU_OK ||
	    npu_alloc_dmabuf(ctx, out_sz, &out_fd) != NPU_OK)
		return -1;
	void *pi = mmap(NULL, in_sz, PROT_READ | PROT_WRITE, MAP_SHARED, in_fd, 0);
	void *po = mmap(NULL, out_sz, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
	if (pi == MAP_FAILED || po == MAP_FAILED)
		return -1;
	dmabuf_sync(in_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	memset(pi, fill_byte, in_sz);
	dmabuf_sync(in_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

	/* Poison output buffer to prove server clears/overwrites it completely. */
	dmabuf_sync(out_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	memset(po, 0xaa, out_sz);
	dmabuf_sync(out_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

	int rc = npu_run(sess, &in_fd, 1, &out_fd, 1, out_us);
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
	const char *model_id = argc >= 3 ? argv[2] : "camera-sample";
	int fails = 0;

	npu_ctx *c1 = npu_connect(sock);
	if (!c1) {
		fprintf(stderr, "FAIL: connect %s: %m\n", sock);
		return 1;
	}
	char names[NPU_MAX_MODELS][NPU_MAX_NAME];
	size_t count = 0;
	if (npu_list_models(c1, names, NPU_MAX_MODELS, &count) != NPU_OK || count == 0) {
		fprintf(stderr, "FAIL: list models\n");
		return 1;
	}
	printf("PASS: list (%zu models, first=%s)\n", count, names[0]);

	if (npu_open(c1, "../../etc/passwd") != NULL) {
		fprintf(stderr, "FAIL: untrusted model id accepted\n");
		fails++;
	} else {
		printf("PASS: unknown/unsafe model id rejected\n");
	}

	npu_session *s1 = npu_open(c1, model_id);
	if (!s1) {
		fprintf(stderr, "FAIL: open %s\n", model_id);
		return 1;
	}
	struct npu_model_info info;
	npu_get_info(s1, &info);
	printf("PASS: open %s (in=%u out=%u in0=%" PRIu64 " out0=%" PRIu64 ")\n",
	       model_id, info.num_inputs, info.num_outputs,
	       info.inputs[0].bytes, info.outputs[0].bytes);

	/* Bad buffer size test */
	int tiny = -1, out_ok = -1;
	if (npu_alloc_dmabuf(c1, 4096, &tiny) == NPU_OK &&
	    npu_alloc_dmabuf(c1, (size_t)info.outputs[0].bytes, &out_ok) == NPU_OK) {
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
	}
	npu_ctx *c2 = npu_connect(sock);
	npu_session *s2 = c2 ? npu_open(c2, model_id) : NULL;
	if (!s2) {
		fprintf(stderr, "FAIL: client2 open %s\n", model_id);
		fails++;
	} else {
		if (fill_and_run(c2, s2, &info, 0x00, &h0_b, &t1) != NPU_OK ||
		    fill_and_run(c2, s2, &info, 0x33, &h1, &t2) != NPU_OK) {
			fprintf(stderr, "FAIL: client2 run\n");
			fails++;
		} else {
			printf("PASS: c1_zero=%#018" PRIx64 " (%" PRIu64 " us) c2_zero=%#018" PRIx64 " (%" PRIu64 " us) c2_0x33=%#018" PRIx64 " (%" PRIu64 " us)\n",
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
		/* Abrupt disconnect without npu_close() to verify server cleanup. */
		free(s2);
		npu_disconnect(c2);
	}

	/* Original client session must still work after peer disconnect. */
	uint64_t h0_c = 0, t3 = 0;
	if (fill_and_run(c1, s1, &info, 0x00, &h0_c, &t3) != NPU_OK || h0_c != h0_a) {
		fprintf(stderr, "FAIL: post-disconnect run\n");
		fails++;
	} else {
		printf("PASS: post-disconnect run matches (%" PRIu64 " us)\n", t3);
	}

	npu_close(s1);
	npu_disconnect(c1);
	printf("TEST %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
