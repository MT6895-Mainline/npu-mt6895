// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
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

static int read_exact(const char *path, void *buf, size_t len)
{
	FILE *fp = fopen(path, "rb");
	if (!fp) {
		perror(path);
		return -1;
	}
	size_t n = fread(buf, 1, len, fp);
	int ok = n == len && fgetc(fp) == EOF && !ferror(fp);
	fclose(fp);
	if (!ok)
		fprintf(stderr, "%s must contain exactly %zu bytes\n", path, len);
	return ok ? 0 : -1;
}

static int write_exact(const char *path, const void *buf, size_t len)
{
	FILE *fp = fopen(path, "wb");
	if (!fp) {
		perror(path);
		return -1;
	}
	size_t n = fwrite(buf, 1, len, fp);
	int ok = fclose(fp) == 0 && n == len;
	if (!ok)
		fprintf(stderr, "failed to write %s\n", path);
	return ok ? 0 : -1;
}

static void usage(const char *prog)
{
	fprintf(stderr,
		"Usage: %s [--sock PATH] caps\n"
		"       %s [--sock PATH] info <model_path>\n"
		"       %s [--sock PATH] run <model_path> [options] --zeros | <in0.bin> [in1.bin ...]\n"
		"Options for run:\n"
		"  --deep-fusion          Enable TFLite deep operator fusion\n"
		"  --low-latency          Enable TFLite low-latency mode\n"
		"  --no-fp16              Disable FP16 relaxation for FP32 models\n"
		"  --disallow-cpu         Disallow CPU fallback partition\n"
		"  --priority low|medium|high\n"
		"  --boost <1..100>       Set boost hint\n"
		"  --warmup <N>           Warmup runs during compilation\n"
		"  --cache-dir <PATH>     Absolute directory for TFLite compile cache\n"
		"  --async                Submit via priority scheduler (npu_submit/npu_wait)\n",
		prog, prog, prog);
}

int main(int argc, char **argv)
{
	const char *sock = NULL;
	int idx = 1;
	if (idx + 1 < argc && !strcmp(argv[idx], "--sock")) {
		sock = argv[idx + 1];
		idx += 2;
	}
	if (idx >= argc) {
		usage(argv[0]);
		return 2;
	}

	const char *cmd = argv[idx++];
	npu_ctx *ctx = npu_connect(sock);
	if (!ctx) {
		fprintf(stderr, "npu_connect(%s): %m\n", sock ? sock : NPU_DEFAULT_SOCK);
		return 1;
	}

	int rc = 1;
	if (!strcmp(cmd, "caps")) {
		struct npu_caps c;
		int err = npu_get_caps(ctx, &c);
		if (err != NPU_OK) {
			fprintf(stderr, "npu_get_caps: %s\n", npu_strerror(err));
			goto out;
		}
		printf("proto_version=%u\n"
		       "backends=0x%x (dla=%d tflite=%d mvpu_cl=%d graph=%d edma=%d)\n"
		       "flags=0x%x (dmabuf_direct=%d async_sched=%d open_fd=%d multi_opts=%d mvpu_batch=%d)\n"
		       "mdla_cores=%u mvpu_cores=%u max_wg_size=%u max_io=%u "
		       "max_models=%u max_sessions=%u max_jobs=%u\n",
		       c.proto_version,
		       c.backends,
		       !!(c.backends & NPU_BACKEND_DLA),
		       !!(c.backends & NPU_BACKEND_TFLITE),
		       !!(c.backends & NPU_BACKEND_MVPU_CL),
		       !!(c.backends & NPU_BACKEND_GRAPH),
		       !!(c.backends & NPU_BACKEND_EDMA),
		       c.flags,
		       !!(c.flags & NPU_CAP_DMABUF_DIRECT),
		       !!(c.flags & NPU_CAP_ASYNC_SCHED),
		       !!(c.flags & NPU_CAP_OPEN_FD),
		       !!(c.flags & NPU_CAP_MULTI_OPTS_CACHE),
		       !!(c.flags & NPU_CAP_MVPU_BATCH),
		       c.mdla_cores, c.mvpu_cores, c.max_wg_size, c.max_io,
		       c.max_models, c.max_sessions, c.max_jobs);
		rc = 0;
		goto out;
	}
	if (idx >= argc) {
		usage(argv[0]);
		rc = 2;
		goto out;
	}
	const char *model_path = argv[idx++];
	struct npu_open_opts opts;
	memset(&opts, 0, sizeof(opts));
	int use_opts = 0;
	int use_async = 0;
	int zeros = 0;

	if (!strcmp(cmd, "run")) {
		while (idx < argc && argv[idx][0] == '-') {
			if (!strcmp(argv[idx], "--zeros")) {
				zeros = 1;
				idx++;
				break;
			} else if (!strcmp(argv[idx], "--deep-fusion")) {
				opts.flags |= NPU_OPT_DEEP_FUSION;
				use_opts = 1;
				idx++;
			} else if (!strcmp(argv[idx], "--low-latency")) {
				opts.flags |= NPU_OPT_LOW_LATENCY;
				use_opts = 1;
				idx++;
			} else if (!strcmp(argv[idx], "--no-fp16")) {
				opts.flags |= NPU_OPT_DISABLE_FP16;
				use_opts = 1;
				idx++;
			} else if (!strcmp(argv[idx], "--disallow-cpu")) {
				opts.flags |= NPU_OPT_DISALLOW_CPU;
				use_opts = 1;
				idx++;
			} else if (!strcmp(argv[idx], "--priority") && idx + 1 < argc) {
				const char *p = argv[idx + 1];
				if (!strcmp(p, "low")) opts.priority = NPU_PRIO_LOW;
				else if (!strcmp(p, "medium")) opts.priority = NPU_PRIO_MEDIUM;
				else if (!strcmp(p, "high")) opts.priority = NPU_PRIO_HIGH;
				else { usage(argv[0]); rc = 2; goto out; }
				use_opts = 1;
				idx += 2;
			} else if (!strcmp(argv[idx], "--boost") && idx + 1 < argc) {
				opts.boost_hint = (uint32_t)strtoul(argv[idx + 1], NULL, 10);
				use_opts = 1;
				idx += 2;
			} else if (!strcmp(argv[idx], "--warmup") && idx + 1 < argc) {
				opts.warmup_runs = (uint32_t)strtoul(argv[idx + 1], NULL, 10);
				use_opts = 1;
				idx += 2;
			} else if (!strcmp(argv[idx], "--cache-dir") && idx + 1 < argc) {
				strncpy(opts.cache_dir, argv[idx + 1], sizeof(opts.cache_dir) - 1);
				use_opts = 1;
				idx += 2;
			} else if (!strcmp(argv[idx], "--async")) {
				use_async = 1;
				idx++;
			} else {
				fprintf(stderr, "Unknown option: %s\n", argv[idx]);
				usage(argv[0]);
				rc = 2;
				goto out;
			}
		}
	}

	npu_session *sess = npu_open(ctx, model_path, use_opts ? &opts : NULL);
	if (!sess) {
		fprintf(stderr, "npu_open(%s) failed: %s\n",
			model_path, npu_strerror(npu_last_error(ctx)));
		goto out;
	}
	struct npu_model_info info;
	if (npu_get_info(sess, &info) != NPU_OK) {
		fprintf(stderr, "npu_get_info failed: %s\n", npu_strerror(npu_last_error(ctx)));
		goto close_sess;
	}
	printf("Model %s: %u input(s), %u output(s)\n",
	       model_path, info.num_inputs, info.num_outputs);
	for (uint32_t i = 0; i < info.num_inputs; i++)
		printf("  input[%u]:  %" PRIu64 " bytes\n", i, info.inputs[i].bytes);
	for (uint32_t i = 0; i < info.num_outputs; i++)
		printf("  output[%u]: %" PRIu64 " bytes\n", i, info.outputs[i].bytes);

	if (!strcmp(cmd, "info")) {
		rc = 0;
		goto close_sess;
	}
	if (strcmp(cmd, "run") != 0) {
		usage(argv[0]);
		rc = 2;
		goto close_sess;
	}

	if (!zeros && (uint32_t)(argc - idx) != info.num_inputs) {
		fprintf(stderr, "Expected %u input file(s)\n", info.num_inputs);
		rc = 2;
		goto close_sess;
	}

	int in_fds[NPU_MAX_IO], out_fds[NPU_MAX_IO];
	for (size_t i = 0; i < NPU_MAX_IO; i++)
		in_fds[i] = out_fds[i] = -1;

	for (uint32_t i = 0; i < info.num_inputs; i++) {
		size_t sz = (size_t)info.inputs[i].bytes;
		int err = npu_alloc_dmabuf(ctx, sz, &in_fds[i]);
		if (err != NPU_OK) {
			fprintf(stderr, "alloc input[%u]: %s\n", i, npu_strerror(err));
			goto free_fds;
		}
		void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, in_fds[i], 0);
		if (p == MAP_FAILED) {
			perror("mmap input");
			goto free_fds;
		}
		dmabuf_sync(in_fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		if (zeros)
			memset(p, 0, sz);
		else if (read_exact(argv[idx + i], p, sz) != 0) {
			dmabuf_sync(in_fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
			munmap(p, sz);
			goto free_fds;
		}
		dmabuf_sync(in_fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		munmap(p, sz);
	}
	for (uint32_t i = 0; i < info.num_outputs; i++) {
		int err = npu_alloc_dmabuf(ctx, (size_t)info.outputs[i].bytes, &out_fds[i]);
		if (err != NPU_OK) {
			fprintf(stderr, "alloc output[%u]: %s\n", i, npu_strerror(err));
			goto free_fds;
		}
	}

	uint64_t exec_us = 0;
	int err;
	if (use_async) {
		uint64_t jid = 0;
		err = npu_submit(sess, in_fds, info.num_inputs, out_fds, info.num_outputs, &jid);
		if (err == NPU_OK)
			err = npu_wait(sess, jid, 30000, &exec_us);
	} else {
		err = npu_run(sess, in_fds, info.num_inputs, out_fds, info.num_outputs, &exec_us);
	}
	if (err != NPU_OK) {
		fprintf(stderr, "inference failed: %s\n", npu_strerror(err));
		goto free_fds;
	}
	printf("Inference completed in %.3f ms\n", (double)exec_us / 1000.0);

	for (uint32_t i = 0; i < info.num_outputs; i++) {
		size_t sz = (size_t)info.outputs[i].bytes;
		void *p = mmap(NULL, sz, PROT_READ, MAP_SHARED, out_fds[i], 0);
		if (p == MAP_FAILED) {
			perror("mmap output");
			goto free_fds;
		}
		char out_path[64];
		snprintf(out_path, sizeof(out_path), "output%u.bin", i);
		dmabuf_sync(out_fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		int wr = write_exact(out_path, p, sz);
		dmabuf_sync(out_fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
		munmap(p, sz);
		if (wr != 0)
			goto free_fds;
		printf("Wrote %s (%zu bytes)\n", out_path, sz);
	}
	rc = 0;

free_fds:
	for (size_t i = 0; i < NPU_MAX_IO; i++) {
		if (in_fds[i] >= 0) close(in_fds[i]);
		if (out_fds[i] >= 0) close(out_fds[i]);
	}
close_sess:
	npu_close(sess);
out:
	npu_disconnect(ctx);
	return rc;
}
