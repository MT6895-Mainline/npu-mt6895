// SPDX-License-Identifier: MIT
/*
 * MT6895 Neuron delegate import. ANeuroPilotTFLite_setBufferHandle allocates
 * its own buffer. The delegate can instead consume an existing NeuronMemory
 * by tensor handle. Access to private layouts is confined to this build.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include "npud_internal.h"

/* Byte offsets in the arm64 libtflite_mtk build checked below. */
enum {
	NP_NEURON_ENABLED = 0xd4, NP_NEURON_DELEGATE = 0x118,
	INTERPRETER_GRAPHS = 0x68,
	GRAPH_COUNT = 0x28, GRAPH_TENSORS = 0x38,
	GRAPH_INPUTS = 0x100, GRAPH_OUTPUTS = 0x118,
	NODE_DELEGATE = 0x40, DELEGATE_MEMORIES = 0x78,
	TENSOR_STRIDE = 0x70, TENSOR_ALLOCATION = 0x20, TENSOR_BYTES = 0x28,
	TENSOR_HANDLE = 0x48, TENSOR_STALE = 0x4c, ARENA_RW = 2,
};

struct indices {
	int count;
	int index[];
};

static struct {
	int (*get_plan)(void *, struct indices **);
	int (*get_node)(void *, int, void **, void **);
	int (*register_memory)(void *, void *);
	int (*import)(size_t, int, int, size_t, void **);
	void (*release)(void *);
} api;

bool tflite_init_import(void *so)
{
	static const uint8_t build[] = {
		0xf7, 0x81, 0x18, 0x45, 0x81, 0x9e, 0x31, 0x58,
		0x6f, 0xe5, 0x83, 0xdb, 0xc5, 0xff, 0x50, 0x78,
	};
	api.register_memory = dlsym(so, "TfLiteNeuronDelegateRegisterNeuronMemory");
	if (!vendor_build(api.register_memory, build) ||
	    !vendor_build(dlsym(so, "ANeuroPilotTFLite_createAdv"), build))
		return false;
	api.get_plan = dlsym(so, "_ZN6tflite8Subgraph16GetExecutionPlanEPP14TfLiteIntArray");
	api.get_node = dlsym(so, "_ZN6tflite8Subgraph22GetNodeAndRegistrationEiPP10TfLiteNodePP18TfLiteRegistration");
	if (!api.get_plan || !api.get_node)
		return false;
	/* Match the delegate on the K50. A --graph-lib override may return
	 * NeuronMemory objects from another implementation. */
	void *adapter = dlopen("libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
	if (!adapter)
		return false;
	api.import = dlsym(adapter, "NeuronMemory_createFromFd");
	api.release = dlsym(adapter, "NeuronMemory_free");
	if (!api.import || !api.release) {
		dlclose(adapter);
		return false;
	}
	return true;
}

static void *pointer(const void *obj, size_t offset)
{
	void *p;
	memcpy(&p, (const uint8_t *)obj + offset, sizeof(p));
	return p;
}

static uint8_t *primary_graph(void *rt)
{
	void *interpreter = pointer(rt, 0);
	void *graphs = interpreter ? pointer(interpreter, INTERPRETER_GRAPHS) : NULL;
	return graphs ? pointer(graphs, 0) : NULL;
}

/* Check the actual execution plan. Selecting Neuron alone does not exclude
 * CPU partitions, which would need up-to-date interpreter-owned storage. */
void *tflite_find_delegate(const struct model_entry *m)
{
	uint8_t *graph = primary_graph(m->rt);
	void *delegate = pointer(m->rt, NP_NEURON_DELEGATE);
	struct indices *plan = NULL;
	void *node = NULL, *reg = NULL;
	if (!graph || !delegate || !((uint8_t *)m->rt)[NP_NEURON_ENABLED] ||
	    api.get_plan(graph, &plan) || !plan || plan->count != 1 ||
	    api.get_node(graph, plan->index[0], &node, &reg) || !node ||
	    pointer(node, NODE_DELEGATE) != delegate)
		return NULL;
	for (unsigned dir = 0; dir < 2; ++dir) {
		size_t offset = dir ? GRAPH_OUTPUTS : GRAPH_INPUTS;
		const int *begin = pointer(graph, offset);
		const int *end = pointer(graph, offset + 8);
		const struct indices *args = pointer(node, dir * 8);
		uint32_t count = dir ? m->num_outputs : m->num_inputs;
		if (!begin || end != begin + count || !args || args->count <= 0)
			return NULL;
		for (uint32_t i = 0; i < count; ++i) {
			const struct npu_tensor_desc *desc = dir ? &m->outputs[i] : &m->inputs[i];
			if (desc->dtype != NPU_DTYPE_FP32 && desc->dtype != NPU_DTYPE_UINT8)
				return NULL;
			int j = 0;
			while (j < args->count && args->index[j] != begin[i])
				j++;
			if (j == args->count)
				return NULL;
		}
	}
	return delegate;
}

/* The scheduler serializes a model, including cleanup. All tensor handles
 * are scoped to one synchronous invoke. No client memory survives a job. */
bool tflite_invoke_imported(struct model_entry *m, const int *fds, size_t nfds,
			    int (*invoke)(void *), struct npu_profile *profile, int *rc)
{
	uint8_t *graph = primary_graph(m->rt);
	if (!graph || nfds != m->num_inputs + m->num_outputs || nfds > 2 * NPU_MAX_IO)
		return false;
	uint8_t *tensors = pointer(graph, GRAPH_TENSORS);
	const int *inputs = pointer(graph, GRAPH_INPUTS), *outputs = pointer(graph, GRAPH_OUTPUTS);
	void *registry = pointer(m->tfl_delegate, 0);
	if (!tensors || !inputs || !outputs || !registry)
		return false;
	struct {
		uint8_t *tensor;
		void *mem;
		int handle;
		dev_t dev;
		ino_t ino;
	} args[2 * NPU_MAX_IO] = {0};
	size_t count;
	memcpy(&count, graph + GRAPH_COUNT, sizeof(count));
	bool invoked = false;
	size_t bound = 0;
	for (size_t i = 0; i < nfds; ++i) {
		bool in = i < m->num_inputs;
		size_t k = in ? i : i - m->num_inputs;
		int index = in ? inputs[k] : outputs[k];
		const struct npu_tensor_desc *desc = in ? &m->inputs[k] : &m->outputs[k];
		if (index < 0 || (size_t)index >= count)
			goto done;
		uint8_t *tensor = tensors + (size_t)index * TENSOR_STRIDE;
		struct stat st;
		int handle, allocation;
		size_t bytes;
		memcpy(&allocation, tensor + TENSOR_ALLOCATION, sizeof(allocation));
		memcpy(&handle, tensor + TENSOR_HANDLE, sizeof(handle));
		memcpy(&bytes, tensor + TENSOR_BYTES, sizeof(bytes));
		if (allocation != ARENA_RW || handle != -1 || tensor[TENSOR_STALE] ||
		    bytes != desc->bytes || !is_dmabuf(fds[i]) || fstat(fds[i], &st))
			goto done;
		for (size_t j = 0; j < i; j++) {
			if (tensor == args[j].tensor ||
			    (st.st_dev == args[j].dev && st.st_ino == args[j].ino))
				goto done;
		}
		args[i].dev = st.st_dev;
		args[i].ino = st.st_ino;
		args[i].tensor = tensor;
		if (api.import(bytes, PROT_READ | PROT_WRITE, fds[i], 0, &args[i].mem) || !args[i].mem)
			goto done;
	}
	for (size_t i = 0; i < nfds; ++i) {
		int handle = api.register_memory(m->tfl_delegate, args[i].mem);
		if (handle < 0)
			goto done;
		args[i].handle = handle;
		memcpy(args[i].tensor + TENSOR_HANDLE, &handle, sizeof(handle));
		bound++;
	}
	uint64_t start = now_us();
	*rc = invoke(m->rt);
	profile->exec_us = now_us() - start;
	profile->flags |= NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER | NPU_PROFILE_DIRECT;
	invoked = true;
done:
	/* RegisterNeuronMemory reuses null slots and may grow its vector.
	 * Read the current storage only after all registrations are finished. */
	for (size_t i = 0; i < bound; ++i) {
		void **slots = pointer(registry, DELEGATE_MEMORIES);
		int none = -1;
		memcpy(args[i].tensor + TENSOR_HANDLE, &none, sizeof(none));
		void **end = pointer(registry, DELEGATE_MEMORIES + sizeof(void *));
		if (slots && args[i].handle < end - slots && slots[args[i].handle] == args[i].mem)
			slots[args[i].handle] = NULL;
	}
	for (size_t i = 0; i < nfds; ++i)
		if (args[i].mem)
			api.release(args[i].mem);
	return invoked;
}
