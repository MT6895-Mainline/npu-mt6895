// SPDX-License-Identifier: MIT
/* Host-only Neuron Runtime double. The parent controls compilation and the
 * first run through pipes so the RPC tests don't depend on timing. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

struct nr_tensor {
	void *data;
	size_t len;
	int fd;
};

struct nr_request {
	struct nr_tensor *inputs, *outputs;
};

struct mock_runtime {
	int runs;
	char tag;
};

static void checkpoint(char event)
{
	char ack;
	if (write(STDOUT_FILENO, &event, 1) != 1 ||
	    read(STDIN_FILENO, &ack, 1) != 1 || ack != event)
		abort();
}

int NeuronRuntimeV2_create(const char *path, size_t count, void **rt, size_t flags)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	struct mock_runtime *m = calloc(1, sizeof(*m));
	if (fd < 0 || !m || read(fd, &m->tag, 1) != 1)
		abort();
	/* The sealed fixture intentionally omits F_SEAL_SEAL so it can be
	 * distinguished from a fresh daemon snapshot. */
	int seals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK;
	if (fcntl(fd, F_GET_SEALS) != (m->tag == 'S' ? seals : seals | F_SEAL_SEAL))
		abort();
	close(fd);
	(void)count;
	(void)flags;
	checkpoint('C');
	*rt = m;
	return 0;
}

int NeuronRuntimeV2_getInputNumber(void *rt, size_t *n)
{
	(void)rt;
	*n = 1;
	return 0;
}

int NeuronRuntimeV2_getOutputNumber(void *rt, size_t *n)
{
	return NeuronRuntimeV2_getInputNumber(rt, n);
}

int NeuronRuntimeV2_getInputSize(void *rt, uint64_t idx, size_t *n)
{
	(void)rt;
	(void)idx;
	*n = 4096;
	return 0;
}

int NeuronRuntimeV2_getOutputSize(void *rt, uint64_t idx, size_t *n)
{
	return NeuronRuntimeV2_getInputSize(rt, idx, n);
}

int NeuronRuntimeV2_getInputPaddedSize(void *rt, uint64_t idx, size_t *bytes)
{
	(void)rt;
	(void)idx;
	*bytes = 8192;
	return 0;
}

int NeuronRuntimeV2_getOutputPaddedSize(void *rt, uint64_t idx, size_t *bytes)
{
	return NeuronRuntimeV2_getInputPaddedSize(rt, idx, bytes);
}

int NeuronRuntimeV2_getInputRank(void *rt, uint64_t idx, uint32_t *rank)
{
	(void)rt;
	(void)idx;
	*rank = 2;
	return 0;
}

int NeuronRuntimeV2_getInputPaddedDimensions(void *rt, uint64_t idx, uint32_t *dims)
{
	(void)rt;
	(void)idx;
	dims[0] = 64;
	dims[1] = 128;
	return 0;
}

int NeuronRuntimeV2_run(void *rt, struct nr_request req)
{
	struct mock_runtime *m = rt;
	if (!m->runs++)
		checkpoint('R');
	return m->tag == 'X' && req.inputs[0].fd >= 0 ? -1 : 0;
}

void NeuronRuntimeV2_release(void *rt)
{
	if (((struct mock_runtime *)rt)->tag == 'L')
		checkpoint('F');
	free(rt);
}
