// SPDX-License-Identifier: MIT
/* ANeuroPilot exposes dimensions and dtype but no quantization getter.
 * Read only the first subgraph's per-tensor I/O parameters from the private
 * model copy. Field numbers follow tensorflow/compiler/mlir/lite/schema/schema.fbs.
 * Both supported targets are little endian. An absent or malformed field
 * leaves the corresponding validity bit clear. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "npud_internal.h"

struct flatbuffer {
	const uint8_t *data;
	size_t size;
};

static bool read_at(const struct flatbuffer *f, size_t off, void *out, size_t len)
{
	if (off > f->size || len > f->size - off)
		return false;
	memcpy(out, f->data + off, len);
	return true;
}

/* Offsets are 32-bit and the file is capped at NPU_MAX_MODEL_BYTES. Keep
 * arithmetic in 64-bit size_t. Offset zero is a failure sentinel. */
static size_t reference(const struct flatbuffer *f, size_t off)
{
	uint32_t delta;
	if (!read_at(f, off, &delta, 4) || !delta || delta >= f->size - off)
		return 0;
	return off + delta;
}

static size_t field(const struct flatbuffer *f, size_t table, unsigned index)
{
	int32_t displacement;
	uint16_t length, offset, object_size;
	if (!table || !read_at(f, table, &displacement, 4))
		return 0;
	int64_t vt = (int64_t)table - displacement;
	size_t slot = 4 + index * 2;
	if (vt < 0 || !read_at(f, vt, &length, 2) || length < slot + 2 ||
	    !read_at(f, vt + 2, &object_size, 2) ||
	    !read_at(f, vt + slot, &offset, 2) || offset < 4 || offset + 4 > object_size)
		return 0;
	return reference(f, table + offset);
}

static size_t element(const struct flatbuffer *f, size_t vec, uint32_t index)
{
	uint32_t count;
	if (!vec || !read_at(f, vec, &count, 4) || index >= count)
		return 0;
	return reference(f, vec + 4 + (size_t)index * 4);
}

static bool single(const struct flatbuffer *f, size_t vec, void *out, size_t bytes)
{
	uint32_t n;
	return vec && read_at(f, vec, &n, 4) && n == 1 && read_at(f, vec + 4, out, bytes);
}

static void read_io(const struct flatbuffer *f, size_t tensors, size_t indices,
		    struct npu_tensor_desc *desc, uint32_t count)
{
	uint32_t n;
	if (!indices || !read_at(f, indices, &n, 4) || n != count)
		return;
	for (uint32_t i = 0; i < count; i++) {
		uint32_t idx;
		float scale;
		int64_t zero;
		if (!read_at(f, indices + 4 + i * 4, &idx, 4))
			return;
		size_t q = field(f, element(f, tensors, idx), 4);
		if (!q || !single(f, field(f, q, 2), &scale, 4) ||
		    !single(f, field(f, q, 3), &zero, 8) || !isfinite(scale) || scale <= 0 ||
		    zero < INT32_MIN || zero > INT32_MAX)
			continue;
		desc[i].scale = scale;
		desc[i].zero_point = (int32_t)zero;
		desc[i].flags |= NPU_TENSOR_QUANTIZATION;
	}
}

void tflite_read_quantization(struct model_entry *m, uint32_t ni, uint32_t no)
{
	int fd = open(m->path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return;
	struct stat st;
	if (fstat(fd, &st) || st.st_size < 8 || st.st_size > NPU_MAX_MODEL_BYTES) {
		close(fd);
		return;
	}
	struct flatbuffer f = { .size = (size_t)st.st_size };
	f.data = mmap(NULL, f.size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if (f.data == MAP_FAILED)
		return;
	if (!memcmp(f.data + 4, "TFL3", 4)) {
		size_t graph = element(&f, field(&f, reference(&f, 0), 2), 0);
		size_t tensors = field(&f, graph, 0);
		read_io(&f, tensors, field(&f, graph, 1), m->inputs, ni);
		read_io(&f, tensors, field(&f, graph, 2), m->outputs, no);
	}
	munmap((void *)f.data, f.size);
}
