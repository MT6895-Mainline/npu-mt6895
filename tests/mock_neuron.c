// SPDX-License-Identifier: MIT
/* Host-only Neuron Runtime double. The parent controls compilation and the
 * first run through pipes so the RPC tests don't depend on timing. */
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

struct nr_request {
	void *inputs, *outputs;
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
	(void)path;
	(void)count;
	(void)flags;
	checkpoint('C');
	*rt = calloc(1, sizeof(int));
	return *rt ? 0 : -1;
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

int NeuronRuntimeV2_run(void *rt, struct nr_request req)
{
	(void)req;
	if (!(*(int *)rt)++)
		checkpoint('R');
	return 0;
}

void NeuronRuntimeV2_release(void *rt)
{
	free(rt);
}
