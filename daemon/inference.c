// SPDX-License-Identifier: MIT
/*
 * DMA-BUF and inference metadata helpers for npud.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npud_internal.h"

static pthread_mutex_t heap_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_heap_fd = -1;

int alloc_dmabuf(size_t bytes)
{
	pthread_mutex_lock(&heap_mu);
	if (g_heap_fd < 0)
		g_heap_fd = open(g_cfg.dma_heap, O_RDONLY | O_CLOEXEC);
	int heap_fd = g_heap_fd;
	pthread_mutex_unlock(&heap_mu);
	if (heap_fd < 0) {
		fprintf(stderr, "npud: open %s failed: %m\n", g_cfg.dma_heap);
		return -1;
	}
	struct dma_heap_allocation_data data = {
		.len = bytes,
		.fd_flags = O_RDWR | O_CLOEXEC,
	};
	if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &data) != 0) {
		fprintf(stderr, "npud: DMA_HEAP_IOCTL_ALLOC(%zu) failed: %m\n", bytes);
		return -1;
	}
	return (int)data.fd;
}

void close_dmabuf_heap(void)
{
	if (g_heap_fd >= 0) {
		close(g_heap_fd);
		g_heap_fd = -1;
	}
}

int map_dmabuf_tensors(const struct model_instance *m, const int *fds, size_t nfds,
		       void **mapped, size_t *map_len)
{
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i])
			continue;
		bool is_in = i < m->num_inputs;
		size_t idx = is_in ? i : i - m->num_inputs;
		const struct npu_tensor_desc *desc = is_in ? &m->inputs[idx] : &m->outputs[idx];
		size_t expected = (size_t)npu_tensor_storage_bytes(desc);
		void *p = mmap(NULL, expected, PROT_READ | PROT_WRITE, MAP_SHARED, fds[i], 0);
		if (p == MAP_FAILED)
			return -1;
		mapped[i] = p;
		map_len[i] = expected;
	}
	return 0;
}

void unmap_dmabuf_tensors(size_t nfds, void **mapped, const size_t *map_len)
{
	for (size_t i = 0; i < nfds; i++) {
		if (mapped[i]) {
			munmap(mapped[i], map_len[i]);
			mapped[i] = NULL;
		}
	}
}

int begin_options(struct npu_option_status *status, const struct npu_open_opts *opts,
		  struct npu_backend_caps caps)
{
	if (!caps.flags)
		return NPU_ERR_BACKEND;
	if (opts->required & ~caps.options)
		return NPU_ERR_UNSUPPORTED;
	uint32_t requested = npu_requested_opts(opts);
	*status = (struct npu_option_status) {
		.requested = requested,
		.applied = requested & INFERENCE_OPTIONS,
		.effective.priority = opts->priority ? opts->priority : NPU_PRIO_MEDIUM,
	};
	return NPU_OK;
}

int finish_options(struct npu_option_status *status, const struct npu_open_opts *opts)
{
	status->applied &= status->requested;
	status->ignored = status->requested & ~status->applied;
	if (status->ignored & opts->required)
		return NPU_ERR_UNSUPPORTED;
	status->effective.flags = opts->flags & status->applied;
	if (status->applied & NPU_OPT_COMPILE_OPTS)
		memcpy(status->effective.compile_opts, opts->compile_opts, sizeof(opts->compile_opts));
	return NPU_OK;
}

void fill_info(struct npu_resp_info *out, const struct inference_session *s)
{
	const struct model_instance *m = s->model;
	out->session_id = s->owner.id;
	out->num_inputs = m->num_inputs;
	out->num_outputs = m->num_outputs;
	out->backend = m->ops->backend;
	out->dmabuf_mode = m->dmabuf_mode;
	out->requested = m->options.requested;
	out->applied = m->options.applied;
	out->ignored = m->options.ignored;
	out->vendor_priority = m->options.vendor_priority;
	out->effective = m->options.effective;
	for (uint32_t i = 0; i < m->num_inputs; i++)
		out->tensors[i] = m->inputs[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out->tensors[m->num_inputs + i] = m->outputs[i];
}
