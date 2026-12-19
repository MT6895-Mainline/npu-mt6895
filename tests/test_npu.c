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

	/* Unified stream backend check ("rubens-preview-nr" via Neuron Adapter). */
	int nr_in = -1, nr_out = -1;
	npu_session *nr = npu_stream_open(c1, NPU_STREAM_RUBENS_NR, &nr_in, &nr_out);
	if (!nr || nr_in < 0 || nr_out < 0) {
		fprintf(stderr, "FAIL: stream_open %s\n", NPU_STREAM_RUBENS_NR);
		fails++;
	} else {
		uint8_t *pi = mmap(NULL, NPU_NR_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, nr_in, 0);
		uint8_t *po = mmap(NULL, NPU_NR_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, nr_out, 0);
		if (pi == MAP_FAILED || po == MAP_FAILED) {
			fprintf(stderr, "FAIL: mmap stream buffers\n");
			fails++;
		} else {
			dmabuf_sync(nr_in, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
			memset(pi, 100, NPU_NR_BYTES);
			dmabuf_sync(nr_in, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
			uint64_t nr_us = 0, last_us = 0;
			int stream_ok = 1;
			for (int i = 0; i < 6; i++) {
				if (npu_stream_run(nr, &last_us) != NPU_OK) {
					fprintf(stderr, "FAIL: stream_run iter %d\n", i);
					stream_ok = 0;
					break;
				}
				nr_us = last_us;
			}
			if (stream_ok) {
				dmabuf_sync(nr_out, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
				int center = po[100 * NPU_NR_PITCH + 100];
				dmabuf_sync(nr_out, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
				if (center < 99 || center > 101) {
					fprintf(stderr, "FAIL: stream DC gain mismatch: got %d expected ~100\n", center);
					fails++;
				} else {
					printf("PASS: stream %s DC=%d last=%" PRIu64 " us\n",
					       NPU_STREAM_RUBENS_NR, center, nr_us);
				}
			} else {
				fails++;
			}
			munmap(pi, NPU_NR_BYTES);
			munmap(po, NPU_NR_BYTES);
		}
		close(nr_in);
		close(nr_out);
		npu_close(nr);
	}

	/* MVPU OpenCL 1.2 backend check via unified npud. */
	const char *cl_src =
		"__kernel void vec_mix(__global const int *a, __global const int *b,\n"
		"                      __global int *out, int bias, int n) {\n"
		"    int i = get_global_id(0);\n"
		"    if (i < n) {\n"
		"        int av = a[i];\n"
		"        int bv = b[i];\n"
		"        out[i] = av * 7 + bv - (av ^ (bv << 1)) + bias;\n"
		"    }\n"
		"}\n";
	npu_session *cl = npu_cl_build(c1, "vec_mix", cl_src);
	if (!cl) {
		fprintf(stderr, "FAIL: npu_cl_build vec_mix\n");
		fails++;
	} else {
		const int n = 16384, bias = 137;
		size_t bytes = (size_t)n * sizeof(int32_t);
		int fds[3] = { -1, -1, -1 };
		if (npu_alloc_dmabuf(c1, bytes, &fds[0]) != NPU_OK ||
		    npu_alloc_dmabuf(c1, bytes, &fds[1]) != NPU_OK ||
		    npu_alloc_dmabuf(c1, bytes, &fds[2]) != NPU_OK) {
			fprintf(stderr, "FAIL: alloc CL buffers\n");
			fails++;
		} else {
			int32_t *a = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fds[0], 0);
			int32_t *b = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fds[1], 0);
			int32_t *o = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fds[2], 0);
			dmabuf_sync(fds[0], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
			dmabuf_sync(fds[1], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
			for (int i = 0; i < n; i++) {
				a[i] = (int32_t)((i * 2654435761u) & 0x7fff);
				b[i] = (int32_t)(((i * 1597334677u) ^ 0x5a5a) & 0x7fff);
			}
			dmabuf_sync(fds[0], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
			dmabuf_sync(fds[1], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
			uint32_t gsz[3] = { (uint32_t)n, 1, 1 };
			uint32_t scalars[2] = { (uint32_t)bias, (uint32_t)n };
			uint32_t modes = (NPU_CL_BUF_READ << 0) | (NPU_CL_BUF_READ << 2) | (NPU_CL_BUF_WRITE << 4);
			uint64_t cl_us = 0;
			int rc = npu_cl_run(cl, 1, gsz, fds, 3, modes, scalars, 2, &cl_us);
			if (rc != NPU_OK) {
				fprintf(stderr, "FAIL: npu_cl_run: %s\n", npu_strerror(rc));
				fails++;
			} else {
				int mm = 0;
				dmabuf_sync(fds[2], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
				for (int i = 0; i < n; i++) {
					int32_t av = (int32_t)((i * 2654435761u) & 0x7fff);
					int32_t bv = (int32_t)(((i * 1597334677u) ^ 0x5a5a) & 0x7fff);
					int32_t exp = av * 7 + bv - (av ^ (bv << 1)) + bias;
					if (o[i] != exp)
						mm++;
				}
				dmabuf_sync(fds[2], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
				if (mm) {
					fprintf(stderr, "FAIL: MVPU vec_mix mismatches=%d\n", mm);
					fails++;
				} else {
					printf("PASS: MVPU OpenCL vec_mix n=%d exec=%" PRIu64 " us (0 mismatches)\n",
					       n, cl_us);
				}
			}
			munmap(a, bytes);
			munmap(b, bytes);
			munmap(o, bytes);
		}
		for (int i = 0; i < 3; i++)
			if (fds[i] >= 0)
				close(fds[i]);
		npu_close(cl);
	}

	npu_disconnect(c1);
	printf("TEST %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
