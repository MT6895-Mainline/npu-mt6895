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
	if (npu_alloc_dmabuf(ctx, npu_tensor_storage_bytes(&info->inputs[0]), &in_fd) != NPU_OK ||
	    npu_alloc_dmabuf(ctx, npu_tensor_storage_bytes(&info->outputs[0]), &out_fd) != NPU_OK)
		return -1;
	void *pi = mmap(NULL, in_sz, PROT_READ | PROT_WRITE, MAP_SHARED, in_fd, 0);
	void *po = mmap(NULL, out_sz, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
	if (pi == MAP_FAILED || po == MAP_FAILED)
		return -1;
	dmabuf_sync(in_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
	/* Repeating 0x33 gives an FP32 value near zero. Use a ramp that
	 * survives the vendor's FP16 relaxation on floating-point models. */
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
	int rc = npu_run(sess, &in_fd, 1, &out_fd, 1, &profile);
	if (!rc && (profile.flags & ~NPU_PROFILE_DIRECT) != (NPU_PROFILE_QUEUE | NPU_PROFILE_TRANSFER | NPU_PROFILE_EXEC))
		rc = NPU_ERR_PROTO;
	if (!rc && info->backend == NPU_BACKEND_TFLITE)
		printf("TFLite direct=%d transfer=%" PRIu64 " us\n",
		       !!(profile.flags & NPU_PROFILE_DIRECT), profile.transfer_us);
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

/* Mix two normal inputs with a slice of a larger output. Check both
 * guards byte-for-byte, including a non-page-aligned start. */
static int check_cl_slices(npu_ctx *ctx, npu_session *cl, struct npu_cl_launch_desc desc,
			   const int32_t *expected)
{
	const size_t capacity = 1024 * 1024;
	int fd;
	if (npu_alloc_dmabuf(ctx, capacity, &fd))
		return 1;
	uint8_t *out = mmap(NULL, capacity, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (out == MAP_FAILED) {
		close(fd);
		return 1;
	}
	struct npu_cl_buffer_arg *arg = &desc.buffers[2];
	size_t bytes = arg->bytes;
	arg->fd = fd;
	desc.repeat = 1;
	int fail = 0;
	const size_t offsets[] = { 0, 8196 };
	for (unsigned j = 0; j < 2; ++j) {
		size_t off = offsets[j];
		arg->offset = off;
		dmabuf_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		memset(out, 0xa5, capacity);
		dmabuf_sync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		struct npu_profile profile;
		if (npu_cl_run(cl, &desc, &profile) || (profile.flags & NPU_PROFILE_DIRECT)) {
			fail = 1;
			break;
		}
		dmabuf_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		for (size_t i = 0; i < capacity; ++i) {
			uint8_t want = i >= off && i < off + bytes ? ((const uint8_t *)expected)[i - off] : 0xa5;
			if (out[i] != want) {
				fail = 1;
				break;
			}
		}
		dmabuf_sync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
	}
	arg->offset = capacity - bytes + 1;
	fail |= npu_cl_run(cl, &desc, NULL) != NPU_ERR_SIZE;
	arg->offset = UINT64_MAX;
	fail |= npu_cl_run(cl, &desc, NULL) != NPU_ERR_SIZE;
	arg->offset = arg->bytes = 0;
	fail |= npu_cl_run(cl, &desc, NULL) != NPU_ERR_SIZE;
	printf("%s: MVPU 64 KiB slices in 1 MiB output, guards and bounds\n", fail ? "FAIL" : "PASS");
	munmap(out, capacity);
	close(fd);
	return fail;
}

int main(int argc, char **argv)
{
	const char *sock = argc >= 2 ? argv[1] : NPU_DEFAULT_SOCK;
	const char *model_path = argc >= 3 ? argv[2] : "/opt/npu-models/unet_bayer_fast_npu.tflite";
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
	if (empty < 0 || npu_open_fd(c1, empty, NPU_FORMAT_AUTO, NULL) != NULL ||
	    npu_last_error(c1) != NPU_ERR_SIZE) {
		fprintf(stderr, "FAIL: expected NPU_ERR_SIZE for empty model\n");
		fails++;
	} else {
		printf("PASS: empty model rejected\n");
	}
	if (empty >= 0)
		close(empty);

	npu_session *s1 = npu_open(c1, model_path, NULL);
	if (!s1) {
		fprintf(stderr, "FAIL: open %s\n", model_path);
		return 1;
	}
	struct npu_model_info info;
	if (npu_get_info(s1, &info) != NPU_OK) {
		fprintf(stderr, "FAIL: get_info %s\n", npu_strerror(npu_last_error(c1)));
		npu_close(s1);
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
	npu_session *s2 = c2 ? npu_open(c2, model_path, NULL) : NULL;
	if (!s2) {
		fprintf(stderr, "FAIL: client2 open %s\n", model_path);
		fails++;
	} else {
		if (fill_and_run(c2, s2, &info, 0x00, &h0_b, &t1) != NPU_OK ||
		    fill_and_run(c2, s2, &info, 0x33, &h1, &t2) != NPU_OK) {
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
			struct npu_cl_launch_desc desc = {
				.work_dim = 1, .gsz = { (uint32_t)n }, .num_buffers = 3,
				.buffers = { {fds[0], NPU_CL_BUF_READ, 0, bytes}, {fds[1], NPU_CL_BUF_READ, 0, bytes},
					     {fds[2], NPU_CL_BUF_WRITE, 0, bytes} },
				.num_scalars = 2, .scalars = { (uint32_t)bias, (uint32_t)n },
			};
			struct npu_caps caps;
			unsigned launches = 1;
			if (npu_get_caps(c1, &caps) == NPU_OK && (caps.mvpu.flags & NPU_CAP_MVPU_BATCH))
				launches = 2;
			for (desc.repeat = 1; desc.repeat <= launches; desc.repeat++) {
				struct npu_profile profile;
				int rc = npu_cl_run(cl, &desc, &profile);
				if (!rc && ((profile.flags & ~NPU_PROFILE_DIRECT) !=
					    (NPU_PROFILE_QUEUE | NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER) ||
					    ((profile.flags & NPU_PROFILE_DIRECT) && profile.transfer_us)))
					rc = NPU_ERR_PROTO;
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
						printf("PASS: MVPU OpenCL vec_mix n=%d repeat=%u direct=%d transfer=%" PRIu64 " us exec=%" PRIu64 " us (0 mismatches)\n",
						       n, desc.repeat, !!(profile.flags & NPU_PROFILE_DIRECT),
						       profile.transfer_us, profile.exec_us);
					}
				}
			}
			dmabuf_sync(fds[2], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
			fails += check_cl_slices(c1, cl, desc, o);
			dmabuf_sync(fds[2], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
			munmap(a, bytes);
			munmap(b, bytes);
			munmap(o, bytes);
		}
		for (int i = 0; i < 3; i++)
			if (fds[i] >= 0)
				close(fds[i]);
		npu_close(cl);
	}

	fails += test_backends(c1);
	npu_disconnect(c1);
	printf("TEST %s (fails=%d)\n", fails ? "FAIL" : "PASS", fails);
	return fails ? 1 : 0;
}
