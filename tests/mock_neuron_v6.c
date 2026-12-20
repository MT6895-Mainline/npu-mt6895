// SPDX-License-Identifier: MIT
/* A two-input/two-output RuntimeV2 double. Check the actual bytes consumed
 * by the SDK independently of the daemon's field names and array indexing. */
#define _GNU_SOURCE
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../daemon/neuron_abi.h"

struct runtime {
	int probed;
	size_t count;
	pthread_t threads[2];
	struct nr_async_request requests[2];
};

int NeuronRuntimeV2_create(const char *path, size_t threads, void **runtime, size_t backlog)
{
	if (!path || threads != 1 || backlog != 2)
		abort();
	*runtime = calloc(1, sizeof(struct runtime));
	return 0;
}

void NeuronRuntimeV2_release(void *runtime)
{
	struct runtime *rt = runtime;
	for (size_t i = 0; i < rt->count; i++)
		if (pthread_join(rt->threads[i], NULL))
			abort(); /* release from inside the callback would deadlock */
	free(rt);
}

int NeuronRuntimeV2_getInputNumber(void *runtime, size_t *n)
{
	(void)runtime;
	*n = 2;
	return 0;
}

int NeuronRuntimeV2_getOutputNumber(void *runtime, size_t *n)
{
	return NeuronRuntimeV2_getInputNumber(runtime, n);
}

int NeuronRuntimeV2_getInputSize(void *runtime, uint64_t i, size_t *n)
{
	(void)runtime;
	*n = (i + 1) * 1024;
	return 0;
}

int NeuronRuntimeV2_getOutputSize(void *runtime, uint64_t i, size_t *n)
{
	return NeuronRuntimeV2_getInputSize(runtime, i + 2, n);
}

int NeuronRuntimeV2_getInputDataType(void *runtime, uint64_t i, uint32_t *dtype)
{
	(void)runtime;
	*dtype = i ? 31 : 21; /* FP32, UINT8 */
	return 0;
}

int NeuronRuntimeV2_getOutputDataType(void *runtime, uint64_t i, uint32_t *dtype)
{
	(void)runtime;
	*dtype = i ? 33 : 30; /* unsupported BF16, FP16 */
	return 0;
}

int NeuronRuntimeV2_setQoSOption(void *runtime, const struct nr_qos_options *qos)
{
	(void)runtime;
	const uint8_t *bytes = (const uint8_t *)qos;
	uint32_t pref, priority;
	int32_t power_off;
	memcpy(&pref, bytes, 4);
	memcpy(&priority, bytes + 4, 4);
	memcpy(&power_off, bytes + 16, 4);
	if (power_off != -1 || priority > 2 || (pref != 0 && pref != 2) ||
	    qos->deadline || qos->abort_time || qos->profiled_qos_data)
		abort();
	uint8_t report[] = { pref, priority, bytes[8] };
	if (write(STDOUT_FILENO, report, sizeof(report)) != sizeof(report))
		abort();
	return report[2] == 13 ? -1 : 0;
}

static void check_tensor(struct nr_tensor *base, unsigned i, size_t size, unsigned char value, int output)
{
	/* RuntimeV2 advances each IOBuffer pointer by 48 bytes. */
	const uint8_t *b = (const uint8_t *)base + 48 * i;
	void *ptr;
	size_t len;
	int fd;
	memcpy(&ptr, b, 8);
	memcpy(&len, b + 8, 8);
	memcpy(&fd, b + 16, 4);
	if (len != size || memcmp(b + 20, (uint8_t[28]){0}, 28))
		abort();
	unsigned char actual = 0;
	if (fd >= 0) {
		if (ptr || (output ? pwrite(fd, &value, 1, 0) : pread(fd, &actual, 1, 0)) != 1)
			abort();
	} else {
		if (!ptr || fd != -1)
			abort();
		if (output)
			*(unsigned char *)ptr = value;
		else
			actual = *(unsigned char *)ptr;
	}
	if (!output && actual != value)
		abort();
}

static void execute(struct nr_request req)
{
	check_tensor(req.inputs, 0, 1024, 'A', 0);
	check_tensor(req.inputs, 1, 2048, 'B', 0);
	check_tensor(req.outputs, 0, 3072, 'C', 1);
	check_tensor(req.outputs, 1, 4096, 'D', 1);
}

int NeuronRuntimeV2_run(void *runtime, struct nr_request req)
{
	struct runtime *rt = runtime;
	if (req.inputs[0].fd >= 0 && rt->probed++)
		abort(); /* no synchronous replay of an enqueue failure */
	execute(req);
	return 0;
}

static void checkpoint(char marker)
{
	char ack;
	if (write(STDOUT_FILENO, &marker, 1) != 1 || read(STDIN_FILENO, &ack, 1) != 1)
		abort();
}

static void *delayed(void *arg)
{
	struct nr_async_request req = *(struct nr_async_request *)arg;
	checkpoint('Q');
	execute((struct nr_request){ req.inputs, req.outputs });
	req.finish(0, req.opaque, 0);
	return NULL;
}

int NeuronRuntimeV2_enqueue(void *runtime, struct nr_async_request req, uint64_t *id)
{
	struct runtime *rt = runtime;
	char mode;
	if (!rt->probed || pread(req.inputs[0].fd, &mode, 1, 1) != 1)
		abort();
	if (mode == 'R')
		return -1;
	*id = 0;
	if (mode == 'Q') {
		size_t i = rt->count++;
		if (i >= 2)
			abort();
		rt->requests[i] = req;
		if (pthread_create(&rt->threads[i], NULL, delayed, &rt->requests[i]))
			abort();
	} else {
		if (mode != 'E')
			execute((struct nr_request){ req.inputs, req.outputs });
		req.finish(*id, req.opaque, mode == 'E' ? 7 : 0);
		if (mode == 'I')
			checkpoint('I'); /* callback before enqueue returns */
	}
	return 0;
}
