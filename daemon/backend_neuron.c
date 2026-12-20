// SPDX-License-Identifier: MIT
/*
 * Neuron Runtime V2 (.dla) backend via libneuronusdk_runtime.mtk.so.6.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
#include <inttypes.h>
#include <linux/dma-buf.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#include "neuron_abi.h"
#include "npud_internal.h"

typedef int (*nr_size_fn)(void *, uint64_t, size_t *);
typedef int (*nr_rank_fn)(void *, uint64_t, uint32_t *);
typedef int (*nr_dims_fn)(void *, uint64_t, uint32_t *);
typedef int (*nr_dtype_fn)(void *, uint64_t, uint32_t *);

struct nr_api {
	void *so;
	int  (*create)(const char *, size_t, void **, size_t);
	void (*release)(void *);
	int  (*get_inputs)(void *, size_t *);
	int  (*get_outputs)(void *, size_t *);
	nr_size_fn input_size;
	nr_size_fn output_size;
	nr_size_fn input_padded_size;
	nr_size_fn output_padded_size;
	nr_dtype_fn input_dtype;
	nr_dtype_fn output_dtype;
	nr_rank_fn input_rank;
	nr_rank_fn output_rank;
	nr_dims_fn input_padded_dims;
	nr_dims_fn output_padded_dims;
	int  (*set_qos)(void *, const struct nr_qos_options *);
	int  (*run)(void *, struct nr_request);
	int  (*enqueue)(void *, struct nr_async_request, uint64_t *);
};

static struct nr_api g_nr;

struct dla_instance {
	struct model_instance base;
	int fd;
	void *runtime;
	enum dla_mode { DLA_UNTESTED, DLA_DIRECT_FD, DLA_MAPPED_FD, DLA_CPU } mode;
};

/* RuntimeV2 borrows both IOBuffer arrays through callback completion. */
struct dla_job {
	struct inference_job base;
	struct npu_completion *done;
	struct npu_profile *profile;
	uint64_t started_at;
	struct nr_tensor tensors[];
};

static int ensure_neuron_loaded(void)
{
	if (g_nr.so)
		return 0;
	void *so = dlopen(g_cfg.runtime_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.runtime_lib, dlerror());
		return -1;
	}
	g_nr.create      = must_sym(so, "NeuronRuntimeV2_create");
	g_nr.release     = must_sym(so, "NeuronRuntimeV2_release");
	g_nr.get_inputs  = must_sym(so, "NeuronRuntimeV2_getInputNumber");
	g_nr.get_outputs = must_sym(so, "NeuronRuntimeV2_getOutputNumber");
	g_nr.input_size         = must_sym(so, "NeuronRuntimeV2_getInputSize");
	g_nr.output_size        = must_sym(so, "NeuronRuntimeV2_getOutputSize");
	g_nr.input_padded_size  = dlsym(so, "NeuronRuntimeV2_getInputPaddedSize");
	g_nr.output_padded_size = dlsym(so, "NeuronRuntimeV2_getOutputPaddedSize");
	g_nr.input_dtype        = dlsym(so, "NeuronRuntimeV2_getInputDataType");
	g_nr.output_dtype       = dlsym(so, "NeuronRuntimeV2_getOutputDataType");
	g_nr.input_rank         = dlsym(so, "NeuronRuntimeV2_getInputRank");
	g_nr.output_rank        = dlsym(so, "NeuronRuntimeV2_getOutputRank");
	g_nr.input_padded_dims  = dlsym(so, "NeuronRuntimeV2_getInputPaddedDimensions");
	g_nr.output_padded_dims = dlsym(so, "NeuronRuntimeV2_getOutputPaddedDimensions");
	g_nr.set_qos            = dlsym(so, "NeuronRuntimeV2_setQoSOption");
	g_nr.run                = must_sym(so, "NeuronRuntimeV2_run");
	g_nr.enqueue            = dlsym(so, "NeuronRuntimeV2_enqueue");
	if (!g_nr.create || !g_nr.release || !g_nr.get_inputs ||
	    !g_nr.get_outputs || !g_nr.input_size || !g_nr.output_size || !g_nr.run) {
		dlclose(so);
		memset(&g_nr, 0, sizeof(g_nr));
		return -1;
	}
	g_nr.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_cfg.runtime_lib);
	return 0;
}

static void load_neuron(void)
{
	(void)ensure_neuron_loaded();
}

struct npu_backend_caps neuron_caps(void)
{
	static pthread_once_t once = PTHREAD_ONCE_INIT;
	pthread_once(&once, load_neuron);
	struct npu_backend_caps caps = {0};
	if (!g_nr.so)
		return caps;
	caps.flags = INFERENCE_FEATURES | NPU_CAP_NEURON | NPU_CAP_OPEN_FD;
	if (!g_cfg.force_copy)
		caps.flags |= NPU_CAP_DMABUF_DIRECT;
	caps.options = INFERENCE_OPTIONS;
	if (g_nr.set_qos)
		caps.options |= NPU_OPT_BOOST_HINT | NPU_OPT_LOW_LATENCY;
	if (g_nr.input_padded_size || g_nr.output_padded_size)
		caps.metadata |= NPU_TENSOR_PADDED_BYTES;
	if (g_nr.input_dtype || g_nr.output_dtype)
		caps.metadata |= NPU_TENSOR_DTYPE;
	if (g_nr.input_rank || g_nr.output_rank)
		caps.metadata |= NPU_TENSOR_RANK;
	if ((g_nr.input_rank && g_nr.input_padded_dims) ||
	    (g_nr.output_rank && g_nr.output_padded_dims))
		caps.metadata |= NPU_TENSOR_PADDED_SHAPE;
	return caps;
}

static void apply_neuron_qos(void *rt, const struct npu_open_opts *opts,
			     struct npu_option_status *status)
{
	const uint32_t settings = NPU_OPT_PRIORITY | NPU_OPT_LOW_LATENCY | NPU_OPT_BOOST_HINT;
	if (!g_nr.set_qos || !(status->requested & settings))
		return;
	/* RuntimeV2 uses LOW/MED/HIGH = 0/1/2. The scheduler has resolved
	 * DEFAULT to MEDIUM. Preference 2 is the SDK turbo hint. */
	struct nr_qos_options qos = {
		.preference = (opts->flags & NPU_OPT_LOW_LATENCY) ? 2u : 0u,
		.priority = status->effective.priority - NPU_PRIO_LOW,
		.boost_value = opts->boost_hint ? (uint8_t)opts->boost_hint : 100u,
		.delayed_power_off_ms = -1,
	};
	int qrc = g_nr.set_qos(rt, &qos);
	if (qrc == 0) {
		status->applied |= NPU_OPT_BOOST_HINT | NPU_OPT_LOW_LATENCY;
		status->vendor_priority = qos.priority;
		status->effective.boost_hint = qos.boost_value;
	} else
		fprintf(stderr, "npud: NeuronRuntimeV2_setQoSOption returned %d\n", qrc);
}

/* Map only the RuntimeAPIDataType values representable by the public API. */
static uint32_t nr_dtype(uint32_t type)
{
	switch (type) {
	case 11: return NPU_DTYPE_INT8;
	case 13: return NPU_DTYPE_INT16;
	case 14: return NPU_DTYPE_INT32;
	case 21: return NPU_DTYPE_UINT8;
	case 23: return NPU_DTYPE_UINT16;
	case 30: return NPU_DTYPE_FP16;
	case 31: return NPU_DTYPE_FP32;
	default: return NPU_DTYPE_UNKNOWN;
	}
}

static void fill_nr_tensor_meta(void *rt, size_t idx, bool is_input,
				struct npu_tensor_desc *desc)
{
	nr_dtype_fn get_dtype = is_input ? g_nr.input_dtype : g_nr.output_dtype;
	uint32_t type = 0;
	if (get_dtype && get_dtype(rt, idx, &type) == 0) {
		desc->dtype = nr_dtype(type);
		if (desc->dtype != NPU_DTYPE_UNKNOWN)
			desc->flags |= NPU_TENSOR_DTYPE;
	}

	size_t padded = 0;
	nr_size_fn psize = is_input ? g_nr.input_padded_size : g_nr.output_padded_size;
	if (psize && psize(rt, idx, &padded) == 0 && padded >= desc->bytes) {
		desc->padded_bytes = padded;
		desc->flags |= NPU_TENSOR_PADDED_BYTES;
	}

	nr_rank_fn get_rank = is_input ? g_nr.input_rank : g_nr.output_rank;
	nr_dims_fn get_dims = is_input ? g_nr.input_padded_dims : g_nr.output_padded_dims;
	uint32_t rank = 0, dims[NPU_MAX_DIMS] = {0};
	if (!get_rank || get_rank(rt, idx, &rank) != 0 || !rank || rank > NPU_MAX_DIMS)
		return;
	desc->rank = rank;
	desc->flags |= NPU_TENSOR_RANK;
	if (!get_dims || get_dims(rt, idx, dims) != 0)
		return;
	for (uint32_t d = 0; d < rank; d++)
		if (!dims[d])
			return;
	memcpy(desc->padded_dims, dims, rank * sizeof(*dims));
	desc->flags |= NPU_TENSOR_PADDED_SHAPE;
}

static int load_dla(struct dla_instance *dla, const struct npu_open_opts *opts)
{
	struct model_instance *m = &dla->base;
	char path[64];
	snprintf(path, sizeof(path), "/proc/self/fd/%d", dla->fd);
	dla->mode = g_cfg.force_copy ? DLA_CPU : DLA_UNTESTED;
	atomic_init(&m->dmabuf_mode, g_cfg.force_copy ? NPU_DMABUF_COPY : NPU_DMABUF_UNKNOWN);
	int status = begin_options(&m->options, opts, neuron_caps());
	if (status)
		return status;

	void *rt = NULL;
	int rc = g_nr.create(path, 1, &rt, NPU_ASYNC_DEPTH);
	if (rc != 0 || !rt) {
		fprintf(stderr, "npud: NeuronRuntimeV2_create(%s) failed (%d)\n", path, rc);
		return NPU_ERR_BACKEND;
	}
	apply_neuron_qos(rt, opts, &m->options);
	status = finish_options(&m->options, opts);
	if (status) {
		g_nr.release(rt);
		return status;
	}

	size_t ni = 0, no = 0;
	if (g_nr.get_inputs(rt, &ni) != 0 || g_nr.get_outputs(rt, &no) != 0 ||
	    !ni || !no || ni > NPU_MAX_IO || no > NPU_MAX_IO) {
		fprintf(stderr, "npud: invalid I/O counts for %s (%zu/%zu)\n", path, ni, no);
		g_nr.release(rt);
		return NPU_ERR_BACKEND;
	}
	for (size_t i = 0; i < ni; i++) {
		size_t sz = 0;
		if (g_nr.input_size(rt, i, &sz) != 0 || !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid input[%zu] size for %s\n", i, path);
			g_nr.release(rt);
			return NPU_ERR_BACKEND;
		}
		memset(&m->inputs[i], 0, sizeof(m->inputs[i]));
		m->inputs[i].bytes = sz;
		fill_nr_tensor_meta(rt, i, true, &m->inputs[i]);
		if (npu_tensor_storage_bytes(&m->inputs[i]) > NPU_MAX_TENSOR_BYTES) {
			g_nr.release(rt);
			return NPU_ERR_SIZE;
		}
	}
	for (size_t i = 0; i < no; i++) {
		size_t sz = 0;
		if (g_nr.output_size(rt, i, &sz) != 0 || !sz || sz > NPU_MAX_TENSOR_BYTES) {
			fprintf(stderr, "npud: invalid output[%zu] size for %s\n", i, path);
			g_nr.release(rt);
			return NPU_ERR_BACKEND;
		}
		memset(&m->outputs[i], 0, sizeof(m->outputs[i]));
		m->outputs[i].bytes = sz;
		fill_nr_tensor_meta(rt, i, false, &m->outputs[i]);
		if (npu_tensor_storage_bytes(&m->outputs[i]) > NPU_MAX_TENSOR_BYTES) {
			g_nr.release(rt);
			return NPU_ERR_SIZE;
		}
	}

	m->num_inputs = (uint32_t)ni;
	m->num_outputs = (uint32_t)no;
	m->job_size = sizeof(struct dla_job) + (ni + no) * sizeof(struct nr_tensor);
	dla->runtime = rt;
	fprintf(stderr, "npud: loaded model '%s' (%u in, %u out)\n",
		path, m->num_inputs, m->num_outputs);
	return NPU_OK;
}

static void bind_mapped_ptrs(const struct model_instance *m, void **mapped,
			     struct nr_tensor *in_t, struct nr_tensor *out_t)
{
	for (uint32_t i = 0; i < m->num_inputs; i++)
		in_t[i].buffer = mapped[i];
	for (uint32_t i = 0; i < m->num_outputs; i++)
		out_t[i].buffer = mapped[m->num_inputs + i];
}

static int timed_run(void *rt, struct nr_request req, struct npu_profile *profile)
{
	uint64_t start = now_us();
	int rc = g_nr.run(rt, req);
	profile->exec_us += now_us() - start;
	return rc;
}

static void finish_dla(uint64_t id, void *opaque, int status)
{
	(void)id; /* Vendor IDs are local to the runtime and can start at zero. */
	struct dla_job *job = opaque;
	job->profile->exec_us = now_us() - job->started_at;
	if (!status)
		job->profile->flags |= NPU_PROFILE_DIRECT;
	npu_sched_complete(job->done, status ? NPU_ERR_BACKEND : NPU_OK);
}

static int start_dla(struct inference_job *base, struct npu_profile *profile,
		     struct npu_completion *done)
{
	struct dla_job *job = (struct dla_job *)base;
	struct model_instance *m = base->model;
	struct dla_instance *dla = (struct dla_instance *)m;
	const int *fds = base->fds;
	size_t nfds = base->nfds;
	struct nr_tensor *in_t = job->tensors;
	struct nr_tensor *out_t = in_t + m->num_inputs;

	for (uint32_t i = 0; i < m->num_inputs; i++) {
		in_t[i].length = (size_t)m->inputs[i].bytes;
		in_t[i].fd = fds[i];
	}
	for (uint32_t i = 0; i < m->num_outputs; i++) {
		out_t[i].length = (size_t)m->outputs[i].bytes;
		out_t[i].fd = fds[m->num_inputs + i];
	}

	profile->flags |= NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER;

	/* Probe once with run so an unsupported import can try mapped/CPU
	 * buffers. Never replay an asynchronous submission on failure. */
	enum dla_mode mode = dla->mode, used = mode;
	if (mode == DLA_DIRECT_FD && g_nr.enqueue) {
		struct nr_async_request req = { in_t, out_t, finish_dla, job };
		uint64_t id;
		job->done = done;
		job->profile = profile;
		job->started_at = now_us();
		return g_nr.enqueue(dla->runtime, req, &id) ? NPU_ERR_BACKEND : NPU_PENDING;
	}

	int rc = -1;
	void *mapped[NPU_MAX_IO * 2] = {0};
	size_t map_len[NPU_MAX_IO * 2] = {0};
	struct nr_request nreq = { in_t, out_t };
	if (mode == DLA_UNTESTED || mode == DLA_DIRECT_FD) {
		used = DLA_DIRECT_FD;
		rc = timed_run(dla->runtime, nreq, profile);
	}

	if (rc != 0 && mode != DLA_DIRECT_FD) {
		if (map_dmabuf_tensors(m, fds, nfds, mapped, map_len) != 0) {
			unmap_dmabuf_tensors(nfds, mapped, map_len);
			return NPU_ERR_IO;
		}
		bind_mapped_ptrs(m, mapped, in_t, out_t);
		if (mode != DLA_CPU) {
			used = DLA_MAPPED_FD;
			rc = timed_run(dla->runtime, nreq, profile);
		}
	}

	if (rc != 0 && (mode == DLA_UNTESTED || mode == DLA_CPU)) {
		used = DLA_CPU;
		uint64_t start = now_us();
		for (uint32_t i = 0; i < m->num_inputs; i++) {
			in_t[i].fd = -1;
			sync_buf(fds[i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
		}
		for (uint32_t i = 0; i < m->num_outputs; i++) {
			out_t[i].fd = -1;
			sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
		}
		profile->transfer_us += now_us() - start;
		rc = timed_run(dla->runtime, nreq, profile);
		start = now_us();
		for (uint32_t i = 0; i < m->num_inputs; i++)
			sync_buf(fds[i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
		for (uint32_t i = 0; i < m->num_outputs; i++)
			sync_buf(fds[m->num_inputs + i], DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
		profile->transfer_us += now_us() - start;
	}
	if (rc == 0 && used != DLA_CPU)
		profile->flags |= NPU_PROFILE_DIRECT;
	if (rc == 0 && mode == DLA_UNTESTED) {
		dla->mode = used;
		atomic_store(&m->dmabuf_mode, used == DLA_CPU ? NPU_DMABUF_COPY : NPU_DMABUF_DIRECT);
		fprintf(stderr, "npud: NeuronRuntimeV2 DMA-BUF path: %s (%s)\n",
			used == DLA_DIRECT_FD ? "direct fd" :
			used == DLA_MAPPED_FD ? "mapped fd" : "CPU mapping",
			used == DLA_DIRECT_FD && g_nr.enqueue ? "enqueue" : "run");
	}
	unmap_dmabuf_tensors(nfds, mapped, map_len);
	return rc ? NPU_ERR_BACKEND : NPU_OK;
}

static void destroy_dla(struct model_instance *m)
{
	struct dla_instance *dla = (struct dla_instance *)m;
	if (dla->runtime)
		g_nr.release(dla->runtime);
	if (dla->fd >= 0)
		close(dla->fd);
	free(dla);
}

static const struct model_ops dla_ops = {
	.backend = NPU_BACKEND_DLA,
	.start = start_dla,
	.destroy = destroy_dla,
};

/* On a cold open, read directly into the snapshot pages and hash the
 * same bytes. Only speculative cache lookups need the scratch buffer. */
static int read_model(int fd, off_t size, uint8_t *dst, uint64_t *hash)
{
	uint8_t buf[65536];
	if (hash)
		*hash = npu_hash_init();
	for (off_t off = 0; off < size;) {
		size_t chunk = (size_t)(size - off);
		if (chunk > sizeof(buf))
			chunk = sizeof(buf);
		uint8_t *p = dst ? dst + off : buf;
		ssize_t n = pread(fd, p, chunk, off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return NPU_ERR_IO;
		if (hash)
			*hash = npu_hash_update(*hash, p, (size_t)n);
		off += n;
	}
	return NPU_OK;
}

static int snapshot_model(int fd, off_t size, uint64_t *hash)
{
	int copy = memfd_create("model.dla", MFD_CLOEXEC | MFD_ALLOW_SEALING);
	if (copy < 0)
		return -1;
	if (ftruncate(copy, size))
		goto fail;
	void *data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, copy, 0);
	if (data == MAP_FAILED)
		goto fail;
	int rc = read_model(fd, size, data, hash);
	munmap(data, size);
	if (rc || fcntl(copy, F_ADD_SEALS, NPU_IMMUTABLE_SEALS | F_SEAL_SEAL))
		goto fail;
	return copy;
fail:
	close(copy);
	return -1;
}

int dla_open(struct inference_session *s, int fd, const struct npu_open_opts *opts)
{
	/* Query seals before size. FUTURE_WRITE still allows changes through
	 * existing mappings. Never change the offset shared with the caller. */
	int seals = fcntl(fd, F_GET_SEALS);
	struct stat st;
	uint8_t hdr[8];
	if (fstat(fd, &st) || st.st_size <= (off_t)sizeof(hdr) ||
	    (uint64_t)st.st_size > NPU_MAX_MODEL_BYTES)
		return NPU_ERR_SIZE;
	if (pread(fd, hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr))
		return NPU_ERR_IO;
	if (!memcmp(hdr + 4, "TFL3", 4))
		return NPU_ERR_UNSUPPORTED;

	struct model_key key = { .bytes = st.st_size, .opts = *opts };
	bool immutable = S_ISREG(st.st_mode) && seals >= 0 &&
			 (seals & NPU_IMMUTABLE_SEALS) == NPU_IMMUTABLE_SEALS;
	if (immutable) {
		key.device = st.st_dev;
		key.inode = st.st_ino;
	}
	enum file_match match = probe_file_model(s, &dla_ops, &key);
	if (match == FILE_SHARED)
		return NPU_OK;
	bool cache = !(opts->flags & NPU_OPT_NO_CACHE);
	int snapshot = -1;
	if (!immutable && match == FILE_MISS) {
		snapshot = snapshot_model(fd, st.st_size, cache ? &key.hash : NULL);
		if (snapshot < 0)
			return NPU_ERR_IO;
	} else if (cache) {
		void *data = immutable ? mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
		if (data != MAP_FAILED) {
			key.hash = npu_hash_bytes(data, st.st_size);
			munmap(data, st.st_size);
		} else if (read_model(fd, st.st_size, NULL, &key.hash)) {
			return NPU_ERR_IO;
		}
	}
	struct model_slot *slot;
	int rc = reserve_model(s, &dla_ops, &key, &slot);
	if (rc || !slot) {
		if (snapshot >= 0)
			close(snapshot);
		return rc;
	}
	struct dla_instance *dla = calloc(1, sizeof(*dla));
	if (!dla) {
		if (snapshot >= 0)
			close(snapshot);
		publish_model(s, slot, NULL);
		return NPU_ERR_NOMEM;
	}
	if (immutable) {
		dla->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
	} else if (snapshot >= 0) {
		dla->fd = snapshot;
	} else {
		/* A size candidate missed. The writable source may have changed
		 * since the speculative lookup. Only publish a matching snapshot. */
		uint64_t actual;
		dla->fd = snapshot_model(fd, st.st_size, &actual);
		if (dla->fd >= 0 && actual != key.hash)
			rc = NPU_ERR_IO;
	}
	if (dla->fd < 0)
		rc = NPU_ERR_IO;
	if (!rc)
		rc = load_dla(dla, opts);
	publish_model(s, slot, rc ? NULL : &dla->base);
	if (rc)
		destroy_dla(&dla->base);
	return rc;
}
