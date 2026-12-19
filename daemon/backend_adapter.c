// SPDX-License-Identifier: MIT
/*
 * Neuron Adapter backend (libneuron_adapter_mgvi.so) for the built-in
 * "rubens-preview-nr" persistent DMA-BUF stream.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npud_internal.h"

struct na_operand {
	int32_t         type;
	uint32_t        rank;
	const uint32_t *shape;
	float           scale;
	int32_t         zero;
};

enum { NA_INT32 = 1, NA_TENSOR_INT32 = 4, NA_QUANT8 = 5, NA_CONV_2D = 3, NA_SUSTAINED = 2 };

struct na_api {
	void *so;
	int  (*getDeviceCount)(uint32_t *);
	int  (*getDevice)(uint32_t, void **);
	int  (*Device_getName)(void *, const char **);
	int  (*Model_create)(void **);
	int  (*Model_addOperand)(void *, const struct na_operand *);
	int  (*Model_setOperandValue)(void *, int32_t, const void *, size_t);
	int  (*Model_addOperation)(void *, int, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
	int  (*Model_identifyInputsAndOutputs)(void *, uint32_t, const uint32_t *, uint32_t, const uint32_t *);
	int  (*Model_finish)(void *);
	int  (*Compilation_createForDevices)(void *, void **, uint32_t, void **);
	int  (*Compilation_setPreference)(void *, int);
	int  (*Compilation_finish)(void *);
	int  (*Compilation_getInputPaddedSize)(void *, int32_t, size_t *);
	int  (*Compilation_getOutputPaddedSize)(void *, int32_t, size_t *);
	int  (*Memory_createFromFd)(size_t, int, int, size_t, void **);
	int  (*Execution_create)(void *, void **);
	int  (*Execution_setInputFromMemory)(void *, uint32_t, void *, void *, size_t, size_t);
	int  (*Execution_setOutputFromMemory)(void *, uint32_t, void *, void *, size_t, size_t);
	int  (*Execution_setBoostHint)(void *, uint8_t);
	int  (*Execution_compute)(void *);
	void (*Execution_free)(void *);
	void (*Memory_free)(void *);
	void (*Compilation_free)(void *);
	void (*Model_free)(void *);
	void *nr_model;
	void *nr_compilation;
};

static struct na_api g_na;

static void *na_sym(void *so, const char *name)
{
	char sym[128];
	snprintf(sym, sizeof(sym), "Neuron%s%s", name[0] == 'g' ? "_" : "", name);
	return must_sym(so, sym);
}

static int ensure_adapter_loaded(void)
{
	if (g_na.so)
		return 0;
	void *so = dlopen(g_cfg.adapter_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.adapter_lib, dlerror());
		return -1;
	}
#define LOAD_NA(field) g_na.field = na_sym(so, #field)
	LOAD_NA(getDeviceCount);
	LOAD_NA(getDevice);
	LOAD_NA(Device_getName);
	LOAD_NA(Model_create);
	LOAD_NA(Model_addOperand);
	LOAD_NA(Model_setOperandValue);
	LOAD_NA(Model_addOperation);
	LOAD_NA(Model_identifyInputsAndOutputs);
	LOAD_NA(Model_finish);
	LOAD_NA(Compilation_createForDevices);
	LOAD_NA(Compilation_setPreference);
	LOAD_NA(Compilation_finish);
	LOAD_NA(Compilation_getInputPaddedSize);
	LOAD_NA(Compilation_getOutputPaddedSize);
	LOAD_NA(Memory_createFromFd);
	LOAD_NA(Execution_create);
	LOAD_NA(Execution_setInputFromMemory);
	LOAD_NA(Execution_setOutputFromMemory);
	LOAD_NA(Execution_setBoostHint);
	LOAD_NA(Execution_compute);
	LOAD_NA(Execution_free);
	LOAD_NA(Memory_free);
	LOAD_NA(Compilation_free);
	LOAD_NA(Model_free);
#undef LOAD_NA
	if (!g_na.getDeviceCount || !g_na.getDevice || !g_na.Device_getName ||
	    !g_na.Model_create || !g_na.Model_addOperand || !g_na.Model_setOperandValue ||
	    !g_na.Model_addOperation || !g_na.Model_identifyInputsAndOutputs ||
	    !g_na.Model_finish || !g_na.Compilation_createForDevices ||
	    !g_na.Compilation_setPreference || !g_na.Compilation_finish ||
	    !g_na.Compilation_getInputPaddedSize || !g_na.Compilation_getOutputPaddedSize ||
	    !g_na.Memory_createFromFd || !g_na.Execution_create ||
	    !g_na.Execution_setInputFromMemory || !g_na.Execution_setOutputFromMemory ||
	    !g_na.Execution_setBoostHint || !g_na.Execution_compute ||
	    !g_na.Execution_free || !g_na.Memory_free ||
	    !g_na.Compilation_free || !g_na.Model_free) {
		dlclose(so);
		memset(&g_na, 0, sizeof(g_na));
		return -1;
	}
	g_na.so = so;
	fprintf(stderr, "npud: loaded %s\n", g_cfg.adapter_lib);
	return 0;
}

static int ensure_rubens_nr_compiled(void)
{
	if (g_na.nr_compilation)
		return NPU_OK;
	if (ensure_adapter_loaded() != 0)
		return NPU_ERR_BACKEND;

	uint32_t count = 0;
	void *mdla = NULL;
	if (g_na.getDeviceCount(&count) != 0)
		return NPU_ERR_BACKEND;
	for (uint32_t i = 0; i < count; i++) {
		void *d = NULL;
		const char *name = NULL;
		if (g_na.getDevice(i, &d) != 0 || g_na.Device_getName(d, &name) != 0)
			return NPU_ERR_BACKEND;
		if (name && !strcmp(name, "mtk-mdla")) {
			mdla = d;
			break;
		}
	}
	if (!mdla) {
		fprintf(stderr, "npud: mtk-mdla unavailable\n");
		return NPU_ERR_BACKEND;
	}

	/* Separable 3x3 binomial filter across 4 packed NHWC lanes. */
	enum { LANES = 4 };
	static const uint32_t shape[]    = { 1, NPU_NR_ROWS, NPU_NR_PITCH / LANES, LANES };
	static const uint32_t kernel[]   = { LANES, 3, 3, LANES };
	static const uint32_t channels[] = { LANES };
	static const int32_t  bias[LANES] = { 0 };
	static const int32_t  args[]     = { 1, 1, 1, 0 }; /* SAME, stride 1, no activation */
	static const uint8_t  binomial[] = { 1, 2, 1 };
	uint8_t weights[LANES][3][3][LANES];
	memset(weights, 128, sizeof(weights));
	for (int lane = 0; lane < LANES; lane++)
		for (int y = 0; y < 3; y++)
			for (int x = 0; x < 3; x++) {
				int col = LANES + lane + x - 1;
				weights[lane][y][col / LANES][col % LANES] +=
					(uint8_t)(8 * binomial[y] * binomial[x]);
			}

	const struct na_operand io      = { NA_QUANT8, 4, shape, 1.f, 128 };
	const struct na_operand filter  = { NA_QUANT8, 4, kernel, 1.f / 128.f, 128 };
	const struct na_operand offsets = { NA_TENSOR_INT32, 1, channels, 1.f / 128.f, 0 };
	const struct na_operand scalar  = { .type = NA_INT32 };
	void *model = NULL, *comp = NULL;

	if (g_na.Model_create(&model) != 0)
		goto fail;
	if (g_na.Model_addOperand(model, &io) != 0 ||
	    g_na.Model_addOperand(model, &filter) != 0 ||
	    g_na.Model_setOperandValue(model, 1, weights, sizeof(weights)) != 0 ||
	    g_na.Model_addOperand(model, &offsets) != 0 ||
	    g_na.Model_setOperandValue(model, 2, bias, sizeof(bias)) != 0)
		goto fail;
	for (int i = 0; i < 4; i++) {
		if (g_na.Model_addOperand(model, &scalar) != 0 ||
		    g_na.Model_setOperandValue(model, 3 + i, &args[i], sizeof(args[i])) != 0)
			goto fail;
	}
	const uint32_t inputs[] = { 0, 1, 2, 3, 4, 5, 6 }, output = 7;
	if (g_na.Model_addOperand(model, &io) != 0 ||
	    g_na.Model_addOperation(model, NA_CONV_2D, 7, inputs, 1, &output) != 0 ||
	    g_na.Model_identifyInputsAndOutputs(model, 1, inputs, 1, &output) != 0 ||
	    g_na.Model_finish(model) != 0)
		goto fail;
	if (g_na.Compilation_createForDevices(model, &mdla, 1, &comp) != 0 ||
	    g_na.Compilation_setPreference(comp, NA_SUSTAINED) != 0 ||
	    g_na.Compilation_finish(comp) != 0)
		goto fail;

	size_t in_sz = 0, out_sz = 0;
	if (g_na.Compilation_getInputPaddedSize(comp, 0, &in_sz) != 0 ||
	    g_na.Compilation_getOutputPaddedSize(comp, 0, &out_sz) != 0 ||
	    in_sz != NPU_NR_BYTES || out_sz != NPU_NR_BYTES) {
		fprintf(stderr, "npud: unexpected NR tensor sizes %zu/%zu\n", in_sz, out_sz);
		goto fail;
	}

	g_na.nr_model = model;
	g_na.nr_compilation = comp;
	fprintf(stderr, "npud: compiled '%s' on mtk-mdla (%u bytes/tensor)\n",
		NPU_STREAM_RUBENS_NR, NPU_NR_BYTES);
	return NPU_OK;

fail:
	if (comp)
		g_na.Compilation_free(comp);
	if (model)
		g_na.Model_free(model);
	return NPU_ERR_BACKEND;
}

void adapter_handle_stream_open(int cidx, int cfd, const struct npu_req *req)
{
	struct npu_resp resp;
	if (!memchr(req->model_id, '\0', sizeof(req->model_id))) {
		init_resp(&resp, NPU_ERR_PROTO);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	if (strcmp(req->model_id, NPU_STREAM_RUBENS_NR) != 0) {
		init_resp(&resp, NPU_ERR_UNKNOWN_MODEL);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	struct session_entry *s = alloc_session_slot();
	if (!s) {
		init_resp(&resp, NPU_ERR_LIMIT);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	int rc = ensure_rubens_nr_compiled();
	if (rc != NPU_OK) {
		init_resp(&resp, rc);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}

	s->in_use = true;
	s->is_stream = true;
	s->client_idx = cidx;
	s->id = g_next_session++;
	for (int i = 0; i < 2; i++) {
		int fd = alloc_dmabuf(NPU_NR_BYTES);
		if (fd < 0) {
			release_session(s);
			init_resp(&resp, NPU_ERR_NOMEM);
			send_resp(cfd, &resp, NULL, 0);
			return;
		}
		s->stream_fd[i] = fd;
		if (g_na.Memory_createFromFd(NPU_NR_BYTES, PROT_READ | PROT_WRITE, fd, 0,
					     &s->stream_mem[i]) != 0) {
			release_session(s);
			init_resp(&resp, NPU_ERR_BACKEND);
			send_resp(cfd, &resp, NULL, 0);
			return;
		}
	}
	if (g_na.Execution_create(g_na.nr_compilation, &s->stream_exec) != 0 ||
	    g_na.Execution_setInputFromMemory(s->stream_exec, 0, NULL, s->stream_mem[0], 0, NPU_NR_BYTES) != 0 ||
	    g_na.Execution_setOutputFromMemory(s->stream_exec, 0, NULL, s->stream_mem[1], 0, NPU_NR_BYTES) != 0 ||
	    g_na.Execution_setBoostHint(s->stream_exec, 100) != 0) {
		release_session(s);
		init_resp(&resp, NPU_ERR_BACKEND);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}

	init_resp(&resp, NPU_OK);
	fill_info(&resp.payload.info, s, NULL);
	if (send_resp(cfd, &resp, s->stream_fd, 2) != 0)
		release_session(s);
}

void adapter_handle_stream_run(int cidx, int cfd, const struct npu_req *req)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	if (!s || !s->is_stream || !s->stream_exec) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		send_resp(cfd, &resp, NULL, 0);
		return;
	}
	uint64_t t0 = now_us();
	int rc = g_na.Execution_compute(s->stream_exec);
	uint64_t elapsed = now_us() - t0;
	if (rc != 0) {
		fprintf(stderr, "npud: Execution_compute('%s') failed (%d)\n",
			NPU_STREAM_RUBENS_NR, rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}
	send_resp(cfd, &resp, NULL, 0);
}

void adapter_release_session(struct session_entry *s)
{
	if (s->stream_exec && g_na.Execution_free)
		g_na.Execution_free(s->stream_exec);
	for (int i = 0; i < 2; i++) {
		if (s->stream_mem[i] && g_na.Memory_free)
			g_na.Memory_free(s->stream_mem[i]);
		if (s->stream_fd[i] >= 0)
			close(s->stream_fd[i]);
	}
}

void adapter_release_all(void)
{
	if (g_na.nr_compilation) {
		g_na.Compilation_free(g_na.nr_compilation);
		g_na.nr_compilation = NULL;
		fprintf(stderr, "npud: released '%s'\n", NPU_STREAM_RUBENS_NR);
	}
	if (g_na.nr_model) {
		g_na.Model_free(g_na.nr_model);
		g_na.nr_model = NULL;
	}
}
