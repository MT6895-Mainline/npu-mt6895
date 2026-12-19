// SPDX-License-Identifier: MIT
/*
 * Dynamic graph backend via libneuron_adapter_mgvi.so standard Neuron C API.
 * Parses JSON computation graphs directly in C and builds/compiles/executes
 * NeuronModel objects with zero-copy DMA-BUF I/O (NeuronMemory_createFromFd),
 * avoiding libneuron_graph_delegate.mtk.so's broken CUSTOM/"mtk" extension path.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npud_internal.h"

#define MAX_GRAPH_JSON_BYTES (2u * 1024u * 1024u)
#define MAX_GRAPH_OPCODES    64u
#define MAX_GRAPH_TENSORS    256u
#define MAX_GRAPH_OPS        256u
#define MAX_GRAPH_RANK       8u
#define MAX_OP_IO            16u

/* Neuron / NNAPI operand & operation codes */
enum neuron_operand_code {
	NEURON_FLOAT32              = 0,
	NEURON_INT32                = 1,
	NEURON_TENSOR_FLOAT32       = 3,
	NEURON_TENSOR_INT32         = 4,
	NEURON_TENSOR_QUANT8_ASYMM  = 5,
	NEURON_TENSOR_QUANT16_SYMM  = 7,
	NEURON_TENSOR_FLOAT16       = 8,
	NEURON_TENSOR_BOOL8         = 9,
	NEURON_TENSOR_QUANT16_ASYMM = 12,
	NEURON_TENSOR_QUANT8_SYMM_SIGNED = 13,
};

enum neuron_op_code {
	NEURON_OP_ADD               = 0,
	NEURON_OP_AVERAGE_POOL_2D   = 1,
	NEURON_OP_CONV_2D           = 3,
	NEURON_OP_DEPTHWISE_CONV_2D = 4,
	NEURON_OP_LOGISTIC          = 14,
	NEURON_OP_MAX_POOL_2D       = 17,
	NEURON_OP_MUL               = 18,
	NEURON_OP_RELU              = 19,
	NEURON_OP_RELU1             = 20,
	NEURON_OP_RELU6             = 21,
	NEURON_OP_SOFTMAX           = 25,
	NEURON_OP_TANH              = 28,
	NEURON_OP_SUB               = 41,
};

struct neuron_operand_type {
	int32_t         type;
	uint32_t        dimension_count;
	const uint32_t *dimensions;
	float           scale;
	int32_t         zero_point;
};

struct neuron_adapter_api {
	void *so;
	int  (*model_create)(void **model);
	void (*model_free)(void *model);
	int  (*model_add_operand)(void *model, const struct neuron_operand_type *type);
	int  (*model_set_operand_value)(void *model, int32_t index, const void *buf, size_t len);
	int  (*model_add_op)(void *model, int32_t type, uint32_t in_cnt, const uint32_t *ins,
			     uint32_t out_cnt, const uint32_t *outs);
	int  (*model_identify_io)(void *model, uint32_t in_cnt, const uint32_t *ins,
				  uint32_t out_cnt, const uint32_t *outs);
	int  (*model_finish)(void *model);
	int  (*comp_create)(void *model, void **comp);
	void (*comp_free)(void *comp);
	int  (*comp_set_opt)(void *comp, const char *opt);
	int  (*comp_finish)(void *comp);
	int  (*mem_create_from_fd)(size_t size, int prot, int fd, size_t offset, void **mem);
	void (*mem_free)(void *mem);
	int  (*exec_create)(void *comp, void **exec);
	void (*exec_free)(void *exec);
	int  (*exec_set_in_mem)(void *exec, int32_t idx, const struct neuron_operand_type *type,
				const void *mem, size_t offset, size_t len);
	int  (*exec_set_out_mem)(void *exec, int32_t idx, const struct neuron_operand_type *type,
				 const void *mem, size_t offset, size_t len);
	int  (*exec_compute)(void *exec);
};

struct graph_ctx {
	void    *model;
	void    *comp;
	uint32_t num_inputs;
	uint32_t num_outputs;
};

static struct neuron_adapter_api g_na;

static int ensure_neuron_adapter_loaded(void)
{
	if (g_na.so)
		return NPU_OK;
	void *so = dlopen("libneuron_adapter_mgvi.so", RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen libneuron_adapter_mgvi.so failed: %s\n", dlerror());
		return NPU_ERR_BACKEND;
	}
	g_na.model_create            = must_sym(so, "NeuronModel_create");
	g_na.model_free              = must_sym(so, "NeuronModel_free");
	g_na.model_add_operand       = must_sym(so, "NeuronModel_addOperand");
	g_na.model_set_operand_value = must_sym(so, "NeuronModel_setOperandValue");
	g_na.model_add_op            = must_sym(so, "NeuronModel_addOperation");
	g_na.model_identify_io       = must_sym(so, "NeuronModel_identifyInputsAndOutputs");
	g_na.model_finish            = must_sym(so, "NeuronModel_finish");
	g_na.comp_create             = must_sym(so, "NeuronCompilation_create");
	g_na.comp_free               = must_sym(so, "NeuronCompilation_free");
	g_na.comp_set_opt            = dlsym(so, "NeuronCompilation_setOptimizationString");
	g_na.comp_finish             = must_sym(so, "NeuronCompilation_finish");
	g_na.mem_create_from_fd      = must_sym(so, "NeuronMemory_createFromFd");
	g_na.mem_free                = must_sym(so, "NeuronMemory_free");
	g_na.exec_create             = must_sym(so, "NeuronExecution_create");
	g_na.exec_free               = must_sym(so, "NeuronExecution_free");
	g_na.exec_set_in_mem         = must_sym(so, "NeuronExecution_setInputFromMemory");
	g_na.exec_set_out_mem        = must_sym(so, "NeuronExecution_setOutputFromMemory");
	g_na.exec_compute            = must_sym(so, "NeuronExecution_compute");
	if (!g_na.model_create || !g_na.model_free || !g_na.model_add_operand ||
	    !g_na.model_set_operand_value || !g_na.model_add_op ||
	    !g_na.model_identify_io || !g_na.model_finish ||
	    !g_na.comp_create || !g_na.comp_free || !g_na.comp_finish ||
	    !g_na.mem_create_from_fd || !g_na.mem_free ||
	    !g_na.exec_create || !g_na.exec_free ||
	    !g_na.exec_set_in_mem || !g_na.exec_set_out_mem || !g_na.exec_compute) {
		dlclose(so);
		memset(&g_na, 0, sizeof(g_na));
		return NPU_ERR_BACKEND;
	}
	g_na.so = so;
	fprintf(stderr, "npud: loaded libneuron_adapter_mgvi.so for graph backend\n");
	return NPU_OK;
}

/* ---- Minimal recursive-descent JSON parser for graph specs ---- */

struct jcur {
	const char *p;
	const char *end;
};

static void j_ws(struct jcur *c)
{
	while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r'))
		c->p++;
}

static int j_char(struct jcur *c, char ch)
{
	j_ws(c);
	if (c->p < c->end && *c->p == ch) {
		c->p++;
		return 0;
	}
	return -1;
}

static int j_string(struct jcur *c, char *out, size_t cap)
{
	j_ws(c);
	if (c->p >= c->end || *c->p != '"')
		return -1;
	c->p++;
	size_t n = 0;
	while (c->p < c->end && *c->p != '"') {
		char ch = *c->p++;
		if (ch == '\\' && c->p < c->end) {
			ch = *c->p++;
			if (ch == 'n') ch = '\n';
			else if (ch == 'r') ch = '\r';
			else if (ch == 't') ch = '\t';
		}
		if (out && n + 1 < cap)
			out[n++] = ch;
	}
	if (c->p >= c->end || *c->p != '"')
		return -1;
	c->p++;
	if (out && cap)
		out[n] = '\0';
	return 0;
}

static int j_number(struct jcur *c, double *out)
{
	j_ws(c);
	if (c->p >= c->end)
		return -1;
	char *endp = NULL;
	double v = strtod(c->p, &endp);
	if (endp == c->p || endp > c->end)
		return -1;
	c->p = endp;
	if (out)
		*out = v;
	return 0;
}

static int j_skip(struct jcur *c, int depth)
{
	if (depth > 32)
		return -1;
	j_ws(c);
	if (c->p >= c->end)
		return -1;
	char ch = *c->p;
	if (ch == '"')
		return j_string(c, NULL, 0);
	if (ch == '[') {
		c->p++;
		j_ws(c);
		if (c->p < c->end && *c->p == ']') { c->p++; return 0; }
		for (;;) {
			if (j_skip(c, depth + 1) != 0) return -1;
			j_ws(c);
			if (c->p < c->end && *c->p == ',') { c->p++; continue; }
			return j_char(c, ']');
		}
	}
	if (ch == '{') {
		c->p++;
		j_ws(c);
		if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
		for (;;) {
			if (j_string(c, NULL, 0) != 0) return -1;
			if (j_char(c, ':') != 0) return -1;
			if (j_skip(c, depth + 1) != 0) return -1;
			j_ws(c);
			if (c->p < c->end && *c->p == ',') { c->p++; continue; }
			return j_char(c, '}');
		}
	}
	if (ch == '-' || isdigit((unsigned char)ch))
		return j_number(c, NULL);
	if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; return 0; }
	if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return 0; }
	if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return 0; }
	return -1;
}

static int j_uint_array(struct jcur *c, uint32_t *out, uint32_t cap, uint32_t *count)
{
	*count = 0;
	if (j_char(c, '[') != 0)
		return -1;
	j_ws(c);
	if (c->p < c->end && *c->p == ']') { c->p++; return 0; }
	for (;;) {
		double v = 0;
		if (j_number(c, &v) != 0 || v < 0)
			return -1;
		if (*count >= cap)
			return -1;
		out[(*count)++] = (uint32_t)v;
		j_ws(c);
		if (c->p < c->end && *c->p == ',') { c->p++; continue; }
		return j_char(c, ']');
	}
}

static int parse_tensor_type(const char *name)
{
	if (!strcasecmp(name, "float32")) return NEURON_TENSOR_FLOAT32;
	if (!strcasecmp(name, "int32"))   return NEURON_TENSOR_INT32;
	if (!strcasecmp(name, "uint8"))   return NEURON_TENSOR_QUANT8_ASYMM;
	if (!strcasecmp(name, "int16"))   return NEURON_TENSOR_QUANT16_SYMM;
	if (!strcasecmp(name, "float16")) return NEURON_TENSOR_FLOAT16;
	if (!strcasecmp(name, "bool") || !strcasecmp(name, "bool8")) return NEURON_TENSOR_BOOL8;
	if (!strcasecmp(name, "uint16"))  return NEURON_TENSOR_QUANT16_ASYMM;
	if (!strcasecmp(name, "int8"))    return NEURON_TENSOR_QUANT8_SYMM_SIGNED;
	return -1;
}

static int parse_op_code(const char *name)
{
	if (!strcasecmp(name, "ADD"))               return NEURON_OP_ADD;
	if (!strcasecmp(name, "MUL"))               return NEURON_OP_MUL;
	if (!strcasecmp(name, "SUB"))               return NEURON_OP_SUB;
	if (!strcasecmp(name, "RELU"))              return NEURON_OP_RELU;
	if (!strcasecmp(name, "RELU1"))             return NEURON_OP_RELU1;
	if (!strcasecmp(name, "RELU6"))             return NEURON_OP_RELU6;
	if (!strcasecmp(name, "LOGISTIC") || !strcasecmp(name, "SIGMOID")) return NEURON_OP_LOGISTIC;
	if (!strcasecmp(name, "TANH"))              return NEURON_OP_TANH;
	if (!strcasecmp(name, "SOFTMAX"))           return NEURON_OP_SOFTMAX;
	if (!strcasecmp(name, "CONV_2D"))           return NEURON_OP_CONV_2D;
	if (!strcasecmp(name, "DEPTHWISE_CONV_2D")) return NEURON_OP_DEPTHWISE_CONV_2D;
	if (!strcasecmp(name, "AVERAGE_POOL_2D"))   return NEURON_OP_AVERAGE_POOL_2D;
	if (!strcasecmp(name, "MAX_POOL_2D"))       return NEURON_OP_MAX_POOL_2D;
	return -1;
}

struct g_opcode {
	int  builtin_code;
	char custom_code[64];
};

struct g_tensor {
	int      type;
	uint32_t rank;
	uint32_t dims[MAX_GRAPH_RANK];
	float    scale;
	int32_t  zero_point;
};

struct g_op {
	uint32_t opcode_index;
	uint32_t num_in;
	uint32_t num_out;
	uint32_t ins[MAX_OP_IO];
	uint32_t outs[MAX_OP_IO];
};

struct g_spec {
	uint32_t        num_opcodes;
	struct g_opcode opcodes[MAX_GRAPH_OPCODES];
	uint32_t        num_tensors;
	struct g_tensor tensors[MAX_GRAPH_TENSORS];
	uint32_t        num_ops;
	struct g_op     ops[MAX_GRAPH_OPS];
	uint32_t        num_in;
	uint32_t        ins[NPU_MAX_IO];
	uint32_t        num_out;
	uint32_t        outs[NPU_MAX_IO];
};

static int parse_opcode_obj(struct jcur *c, struct g_opcode *op)
{
	op->builtin_code = 32;
	op->custom_code[0] = '\0';
	if (j_char(c, '{') != 0) return -1;
	j_ws(c);
	if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
	for (;;) {
		char key[64];
		if (j_string(c, key, sizeof(key)) != 0 || j_char(c, ':') != 0) return -1;
		if (!strcmp(key, "builtin_code")) {
			j_ws(c);
			if (c->p < c->end && *c->p == '"') {
				if (j_string(c, NULL, 0) != 0) return -1;
				op->builtin_code = 32;
			} else {
				double v = 0;
				if (j_number(c, &v) != 0) return -1;
				op->builtin_code = (int)v;
			}
		} else if (!strcmp(key, "custom_code")) {
			if (j_string(c, op->custom_code, sizeof(op->custom_code)) != 0) return -1;
		} else {
			if (j_skip(c, 0) != 0) return -1;
		}
		j_ws(c);
		if (c->p < c->end && *c->p == ',') { c->p++; continue; }
		return j_char(c, '}');
	}
}

static int parse_tensor_obj(struct jcur *c, struct g_tensor *t)
{
	t->type = -1;
	t->rank = 0;
	t->scale = 0.0f;
	t->zero_point = 0;
	if (j_char(c, '{') != 0) return -1;
	j_ws(c);
	if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
	for (;;) {
		char key[64];
		if (j_string(c, key, sizeof(key)) != 0 || j_char(c, ':') != 0) return -1;
		if (!strcmp(key, "shape")) {
			if (j_uint_array(c, t->dims, MAX_GRAPH_RANK, &t->rank) != 0) return -1;
		} else if (!strcmp(key, "type")) {
			char tname[32];
			if (j_string(c, tname, sizeof(tname)) != 0) return -1;
			t->type = parse_tensor_type(tname);
		} else if (!strcmp(key, "scale")) {
			double v = 0;
			if (j_number(c, &v) != 0) return -1;
			t->scale = (float)v;
		} else if (!strcmp(key, "zero_point")) {
			double v = 0;
			if (j_number(c, &v) != 0) return -1;
			t->zero_point = (int32_t)v;
		} else {
			if (j_skip(c, 0) != 0) return -1;
		}
		j_ws(c);
		if (c->p < c->end && *c->p == ',') { c->p++; continue; }
		return j_char(c, '}');
	}
}

static int parse_op_obj(struct jcur *c, struct g_op *op)
{
	memset(op, 0, sizeof(*op));
	if (j_char(c, '{') != 0) return -1;
	j_ws(c);
	if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
	for (;;) {
		char key[64];
		if (j_string(c, key, sizeof(key)) != 0 || j_char(c, ':') != 0) return -1;
		if (!strcmp(key, "opcode_index")) {
			double v = 0;
			if (j_number(c, &v) != 0 || v < 0) return -1;
			op->opcode_index = (uint32_t)v;
		} else if (!strcmp(key, "inputs")) {
			if (j_uint_array(c, op->ins, MAX_OP_IO, &op->num_in) != 0) return -1;
		} else if (!strcmp(key, "outputs")) {
			if (j_uint_array(c, op->outs, MAX_OP_IO, &op->num_out) != 0) return -1;
		} else {
			if (j_skip(c, 0) != 0) return -1;
		}
		j_ws(c);
		if (c->p < c->end && *c->p == ',') { c->p++; continue; }
		return j_char(c, '}');
	}
}

static int parse_subgraph(struct jcur *c, struct g_spec *g)
{
	if (j_char(c, '{') != 0) return -1;
	j_ws(c);
	if (c->p < c->end && *c->p == '}') { c->p++; return 0; }
	for (;;) {
		char key[64];
		if (j_string(c, key, sizeof(key)) != 0 || j_char(c, ':') != 0) return -1;
		if (!strcmp(key, "tensors")) {
			if (j_char(c, '[') != 0) return -1;
			j_ws(c);
			if (c->p < c->end && *c->p == ']') { c->p++; }
			else for (;;) {
				if (g->num_tensors >= MAX_GRAPH_TENSORS) return -1;
				if (parse_tensor_obj(c, &g->tensors[g->num_tensors++]) != 0) return -1;
				j_ws(c);
				if (c->p < c->end && *c->p == ',') { c->p++; continue; }
				if (j_char(c, ']') != 0) return -1;
				break;
			}
		} else if (!strcmp(key, "operators")) {
			if (j_char(c, '[') != 0) return -1;
			j_ws(c);
			if (c->p < c->end && *c->p == ']') { c->p++; }
			else for (;;) {
				if (g->num_ops >= MAX_GRAPH_OPS) return -1;
				if (parse_op_obj(c, &g->ops[g->num_ops++]) != 0) return -1;
				j_ws(c);
				if (c->p < c->end && *c->p == ',') { c->p++; continue; }
				if (j_char(c, ']') != 0) return -1;
				break;
			}
		} else if (!strcmp(key, "inputs")) {
			if (j_uint_array(c, g->ins, NPU_MAX_IO, &g->num_in) != 0) return -1;
		} else if (!strcmp(key, "outputs")) {
			if (j_uint_array(c, g->outs, NPU_MAX_IO, &g->num_out) != 0) return -1;
		} else {
			if (j_skip(c, 0) != 0) return -1;
		}
		j_ws(c);
		if (c->p < c->end && *c->p == ',') { c->p++; continue; }
		return j_char(c, '}');
	}
}

static int parse_graph_json(const char *json, size_t len, struct g_spec *g)
{
	memset(g, 0, sizeof(*g));
	struct jcur cur = { .p = json, .end = json + len };
	if (j_char(&cur, '{') != 0) return -1;
	j_ws(&cur);
	if (cur.p < cur.end && *cur.p == '}') return -1;
	for (;;) {
		char key[64];
		if (j_string(&cur, key, sizeof(key)) != 0 || j_char(&cur, ':') != 0) return -1;
		if (!strcmp(key, "operator_codes")) {
			if (j_char(&cur, '[') != 0) return -1;
			j_ws(&cur);
			if (cur.p < cur.end && *cur.p == ']') { cur.p++; }
			else for (;;) {
				if (g->num_opcodes >= MAX_GRAPH_OPCODES) return -1;
				if (parse_opcode_obj(&cur, &g->opcodes[g->num_opcodes++]) != 0) return -1;
				j_ws(&cur);
				if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
				if (j_char(&cur, ']') != 0) return -1;
				break;
			}
		} else if (!strcmp(key, "subgraphs")) {
			if (j_char(&cur, '[') != 0) return -1;
			j_ws(&cur);
			if (cur.p < cur.end && *cur.p == ']') { cur.p++; }
			else {
				uint32_t sg_idx = 0;
				for (;;) {
					if (sg_idx == 0) {
						if (parse_subgraph(&cur, g) != 0) return -1;
					} else {
						if (j_skip(&cur, 0) != 0) return -1;
					}
					sg_idx++;
					j_ws(&cur);
					if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
					if (j_char(&cur, ']') != 0) return -1;
					break;
				}
			}
		} else {
			if (j_skip(&cur, 0) != 0) return -1;
		}
		j_ws(&cur);
		if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
		if (j_char(&cur, '}') != 0) return -1;
		break;
	}
	if (!g->num_opcodes || !g->num_tensors || !g->num_ops || !g->num_in || !g->num_out)
		return -1;
	return 0;
}

static int add_scalar_i32(void *model, int32_t *next_idx, int32_t val)
{
	struct neuron_operand_type t = { .type = NEURON_INT32 };
	if (g_na.model_add_operand(model, &t) != 0)
		return -1;
	int32_t idx = (*next_idx)++;
	if (g_na.model_set_operand_value(model, idx, &val, sizeof(val)) != 0)
		return -1;
	return idx;
}

static int add_scalar_f32(void *model, int32_t *next_idx, float val)
{
	struct neuron_operand_type t = { .type = NEURON_FLOAT32 };
	if (g_na.model_add_operand(model, &t) != 0)
		return -1;
	int32_t idx = (*next_idx)++;
	if (g_na.model_set_operand_value(model, idx, &val, sizeof(val)) != 0)
		return -1;
	return idx;
}

static struct graph_ctx *compile_graph(const struct g_spec *g)
{
	void *model = NULL, *comp = NULL;
	if (g_na.model_create(&model) != 0 || !model)
		return NULL;

	int32_t next_idx = 0;
	for (uint32_t i = 0; i < g->num_tensors; i++) {
		const struct g_tensor *t = &g->tensors[i];
		if (t->type < 0 || t->rank == 0)
			goto fail;
		struct neuron_operand_type nt = {
			.type            = t->type,
			.dimension_count = t->rank,
			.dimensions      = t->dims,
			.scale           = t->scale,
			.zero_point      = t->zero_point,
		};
		if (g_na.model_add_operand(model, &nt) != 0)
			goto fail;
		next_idx++;
	}

	for (uint32_t i = 0; i < g->num_ops; i++) {
		const struct g_op *op = &g->ops[i];
		if (op->opcode_index >= g->num_opcodes)
			goto fail;
		const struct g_opcode *oc = &g->opcodes[op->opcode_index];
		int ntype = oc->custom_code[0] ? parse_op_code(oc->custom_code) : oc->builtin_code;
		if (ntype < 0) {
			fprintf(stderr, "npud: graph unsupported op '%s' (%d)\n",
				oc->custom_code, oc->builtin_code);
			goto fail;
		}
		uint32_t ins[MAX_OP_IO + 2];
		uint32_t nin = op->num_in;
		for (uint32_t k = 0; k < nin; k++) {
			if (op->ins[k] >= g->num_tensors)
				goto fail;
			ins[k] = op->ins[k];
		}
		for (uint32_t k = 0; k < op->num_out; k++) {
			if (op->outs[k] >= g->num_tensors)
				goto fail;
		}
		/* Append implicit scalar args expected by standard Neuron ops. */
		if ((ntype == NEURON_OP_ADD || ntype == NEURON_OP_MUL || ntype == NEURON_OP_SUB) &&
		    nin == 2) {
			int act = add_scalar_i32(model, &next_idx, 0);
			if (act < 0) goto fail;
			ins[nin++] = (uint32_t)act;
		} else if (ntype == NEURON_OP_SOFTMAX && nin == 1) {
			int beta = add_scalar_f32(model, &next_idx, 1.0f);
			if (beta < 0) goto fail;
			ins[nin++] = (uint32_t)beta;
		}
		int arc = g_na.model_add_op(model, ntype, nin, ins, op->num_out, op->outs);
		if (arc != 0) {
			fprintf(stderr, "npud: NeuronModel_addOperation(%d) failed (%d)\n", ntype, arc);
			goto fail;
		}
	}

	if (g_na.model_identify_io(model, g->num_in, g->ins, g->num_out, g->outs) != 0)
		goto fail;
	if (g_na.model_finish(model) != 0)
		goto fail;
	if (g_na.comp_create(model, &comp) != 0 || !comp)
		goto fail;
	if (g_na.comp_set_opt)
		(void)g_na.comp_set_opt(comp, "");
	int crc = g_na.comp_finish(comp);
	if (crc != 0) {
		fprintf(stderr, "npud: NeuronCompilation_finish failed (%d)\n", crc);
		goto fail;
	}

	struct graph_ctx *ctx = calloc(1, sizeof(*ctx));
	if (!ctx)
		goto fail;
	ctx->model = model;
	ctx->comp = comp;
	ctx->num_inputs = g->num_in;
	ctx->num_outputs = g->num_out;
	return ctx;

fail:
	if (comp) g_na.comp_free(comp);
	if (model) g_na.model_free(model);
	return NULL;
}

void graph_handle_open(int cidx, int cfd, const struct npu_req *req,
		       int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = NULL;
	char *json = NULL;
	struct g_spec *spec = NULL;

	if (nfds != 1 || req->alloc_bytes == 0 || req->alloc_bytes > MAX_GRAPH_JSON_BYTES) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}
	int rc = ensure_neuron_adapter_loaded();
	if (rc != NPU_OK) {
		init_resp(&resp, rc);
		goto done;
	}
	s = alloc_session_slot(cidx);
	if (!s) {
		init_resp(&resp, NPU_ERR_LIMIT);
		goto done;
	}
	size_t len = (size_t)req->alloc_bytes;
	json = malloc(len + 1);
	spec = calloc(1, sizeof(*spec));
	if (!json || !spec) {
		init_resp(&resp, NPU_ERR_NOMEM);
		goto done;
	}
	if (lseek(fds[0], 0, SEEK_SET) < 0) {
		init_resp(&resp, NPU_ERR_IO);
		goto done;
	}
	size_t off = 0;
	while (off < len) {
		ssize_t n = read(fds[0], json + off, len - off);
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0) {
			init_resp(&resp, NPU_ERR_IO);
			goto done;
		}
		off += (size_t)n;
	}
	json[len] = '\0';

	if (parse_graph_json(json, len, spec) != 0) {
		fprintf(stderr, "npud: invalid graph JSON\n");
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}
	struct graph_ctx *gctx = compile_graph(spec);
	if (!gctx) {
		init_resp(&resp, NPU_ERR_BACKEND);
		goto done;
	}

	s->is_graph = true;
	s->graph_handle = gctx;
	init_resp(&resp, NPU_OK);
	resp.payload.info.session_id = s->id;
	resp.payload.info.num_inputs = gctx->num_inputs;
	resp.payload.info.num_outputs = gctx->num_outputs;
	resp.payload.info.dmabuf_direct = 1;

done:
	if (s && resp.status != NPU_OK)
		free_session_slot(s);
	free(spec);
	free(json);
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

void graph_handle_run(int cidx, int cfd, const struct npu_req *req,
		      int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct session_entry *s = find_session(cidx, req->session_id);
	struct graph_ctx *gctx = (s && s->is_graph) ? s->graph_handle : NULL;
	void *exec = NULL;
	void *mems[NPU_MAX_IO * 2] = {0};
	uint32_t nmems = 0;

	if (!gctx) {
		init_resp(&resp, NPU_ERR_INVALID_SESSION);
		goto done;
	}
	uint32_t nin = req->num_inputs;
	uint32_t nout = req->num_outputs;
	if (nin != gctx->num_inputs || nout != gctx->num_outputs ||
	    nfds != (size_t)(nin + nout)) {
		init_resp(&resp, NPU_ERR_FDS);
		goto done;
	}
	if (g_na.exec_create(gctx->comp, &exec) != 0 || !exec) {
		init_resp(&resp, NPU_ERR_BACKEND);
		goto done;
	}

	for (uint32_t i = 0; i < nin; i++) {
		off_t sz = lseek(fds[i], 0, SEEK_END);
		if (sz <= 0 || (uint64_t)sz > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto done;
		}
		void *mem = NULL;
		if (g_na.mem_create_from_fd((size_t)sz, PROT_READ | PROT_WRITE, fds[i], 0, &mem) != 0 ||
		    !mem) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto done;
		}
		mems[nmems++] = mem;
		if (g_na.exec_set_in_mem(exec, (int32_t)i, NULL, mem, 0, (size_t)sz) != 0) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto done;
		}
	}
	for (uint32_t i = 0; i < nout; i++) {
		off_t sz = lseek(fds[nin + i], 0, SEEK_END);
		if (sz <= 0 || (uint64_t)sz > NPU_MAX_TENSOR_BYTES) {
			init_resp(&resp, NPU_ERR_SIZE);
			goto done;
		}
		void *mem = NULL;
		if (g_na.mem_create_from_fd((size_t)sz, PROT_READ | PROT_WRITE, fds[nin + i], 0, &mem) != 0 ||
		    !mem) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto done;
		}
		mems[nmems++] = mem;
		if (g_na.exec_set_out_mem(exec, (int32_t)i, NULL, mem, 0, (size_t)sz) != 0) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto done;
		}
	}

	uint64_t t0 = now_us();
	int rc = g_na.exec_compute(exec);
	uint64_t elapsed = now_us() - t0;
	if (rc != 0) {
		fprintf(stderr, "npud: NeuronExecution_compute failed (%d)\n", rc);
		init_resp(&resp, NPU_ERR_BACKEND);
	} else {
		init_resp(&resp, NPU_OK);
		resp.exec_us = elapsed;
	}

done:
	if (exec && g_na.exec_free)
		g_na.exec_free(exec);
	for (uint32_t i = 0; i < nmems; i++)
		g_na.mem_free(mems[i]);
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

void graph_release_session(struct session_entry *s)
{
	struct graph_ctx *gctx = s->graph_handle;
	if (!gctx)
		return;
	if (gctx->comp && g_na.comp_free)
		g_na.comp_free(gctx->comp);
	if (gctx->model && g_na.model_free)
		g_na.model_free(gctx->model);
	free(gctx);
	s->graph_handle = NULL;
}

void graph_release_all(void)
{
	if (g_na.so) {
		dlclose(g_na.so);
		memset(&g_na, 0, sizeof(g_na));
	}
}
