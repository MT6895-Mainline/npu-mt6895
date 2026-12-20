// SPDX-License-Identifier: MIT
/*
 * Dynamic graph backend via libneuronusdk_adapter.mtk.so.6 standard Neuron C API.
 * Parses JSON computation graphs directly in C and builds/compiles/executes
 * NeuronModel objects with zero-copy DMA-BUF I/O (NeuronMemory_createFromFd),
 * avoiding libneuron_graph_delegate.mtk.so's broken CUSTOM/"mtk" extension path.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npud_internal.h"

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
	NEURON_TENSOR_QUANT8_SYMM = 13,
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
	NEURON_OP_SUB               = 36,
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
	int  (*comp_set_priority)(void *comp, int priority);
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

struct graph_instance {
	struct model_instance base;
	char *json;
	size_t len;
	void    *model;
	void    *comp;
};

static struct neuron_adapter_api g_na;

static int ensure_neuron_adapter_loaded(void)
{
	if (g_na.so)
		return NPU_OK;
	void *so = dlopen(g_cfg.graph_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.graph_lib, dlerror());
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
	g_na.comp_set_priority       = dlsym(so, "NeuronCompilation_setPriority");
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
	fprintf(stderr, "npud: loaded %s for graph backend\n", g_cfg.graph_lib);
	return NPU_OK;
}

static void load_graph(void)
{
	(void)ensure_neuron_adapter_loaded();
}

struct npu_backend_caps graph_caps(void)
{
	static pthread_once_t once = PTHREAD_ONCE_INIT;
	pthread_once(&once, load_graph);
	struct npu_backend_caps caps = {0};
	if (g_na.so) {
		caps.flags = INFERENCE_FEATURES | NPU_CAP_NEURON | NPU_CAP_DMABUF_DIRECT;
		caps.options = INFERENCE_OPTIONS | (g_na.comp_set_opt ? NPU_OPT_COMPILE_OPTS : 0);
		caps.metadata = NPU_TENSOR_SHAPE | NPU_TENSOR_RANK | NPU_TENSOR_DTYPE |
				NPU_TENSOR_QUANTIZATION | NPU_TENSOR_LAYOUT;
	}
	return caps;
}

/* ---- Minimal recursive-descent JSON parser for graph specs ---- */

struct jcur {
	const char *p;
	const char *end;
	bool unsupported;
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
		if (out) {
			if (!ch || n + 1 >= cap)
				return -1;
			out[n++] = ch;
		}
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
	if (endp == c->p || endp > c->end || !isfinite(v))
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
		if (j_number(c, &v) != 0 || v < 0 || v > UINT32_MAX || (uint32_t)v != v)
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
	if (!strcasecmp(name, "int8"))    return NEURON_TENSOR_QUANT8_SYMM;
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
	uint32_t layout;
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
	op->builtin_code = -1;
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
				char name[64];
				if (j_string(c, name, sizeof(name)) != 0) return -1;
				op->builtin_code = parse_op_code(name);
			} else {
				double v = 0;
				if (j_number(c, &v) || v < 0 || v > INT32_MAX || (int)v != v) return -1;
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
		} else if (!strcmp(key, "layout")) {
			char name[16];
			if (j_string(c, name, sizeof(name))) return -1;
			if (!strcmp(name, "NHWC")) t->layout = NPU_LAYOUT_NHWC;
			else if (!strcmp(name, "NCHW")) t->layout = NPU_LAYOUT_NCHW;
			else if (!strcmp(name, "FLAT")) t->layout = NPU_LAYOUT_FLAT;
			else return -1;
		} else if (!strcmp(key, "scale")) {
			double v = 0;
			if (j_number(c, &v) || v < 0 || v > FLT_MAX) return -1;
			t->scale = (float)v;
		} else if (!strcmp(key, "zero_point")) {
			double v = 0;
			if (j_number(c, &v) || v < INT32_MIN || v > INT32_MAX || (int32_t)v != v) return -1;
			t->zero_point = (int32_t)v;
		} else if (!strcmp(key, "buffer")) {
			double v;
			if (j_number(c, &v) || v < 0 || v > UINT32_MAX || (uint32_t)v != v) return -1;
			if (v != 0)
				c->unsupported = true;
		} else {
			if (!strcmp(key, "data") || !strcmp(key, "value") ||
			    !strcmp(key, "weights") || !strcmp(key, "quantization"))
				c->unsupported = true;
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
			if (j_number(c, &v) != 0 || v < 0 || v > UINT32_MAX || (uint32_t)v != v) return -1;
			op->opcode_index = (uint32_t)v;
		} else if (!strcmp(key, "inputs")) {
			if (j_uint_array(c, op->ins, MAX_OP_IO, &op->num_in) != 0) return -1;
		} else if (!strcmp(key, "outputs")) {
			if (j_uint_array(c, op->outs, MAX_OP_IO, &op->num_out) != 0) return -1;
		} else {
			/* Unknown operator attributes can change the result, e.g.
			 * a SOFTMAX beta or a fused activation. */
			if (strcmp(key, "name"))
				c->unsupported = true;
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
				if (parse_subgraph(&cur, g) != 0 || j_char(&cur, ']') != 0)
					return -1;
			}
		} else {
			if (j_skip(&cur, 0) != 0) return -1;
		}
		j_ws(&cur);
		if (cur.p < cur.end && *cur.p == ',') { cur.p++; continue; }
		if (j_char(&cur, '}') != 0) return -1;
		break;
	}
	j_ws(&cur);
	if (cur.p != cur.end || !g->num_opcodes || !g->num_tensors || !g->num_ops ||
	    !g->num_in || !g->num_out)
		return NPU_ERR_PROTO;
	return cur.unsupported ? NPU_ERR_UNSUPPORTED : NPU_OK;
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

/* Lower FP32 SUB to a broadcast multiply by -1 followed by ADD on MT6895. */
static int add_broadcast_float(void *model, int32_t *next_idx, float value)
{
	const uint32_t one = 1;
	struct neuron_operand_type t = {
		.type = NEURON_TENSOR_FLOAT32, .dimension_count = 1, .dimensions = &one,
	};
	int32_t idx = (*next_idx)++;
	if (g_na.model_add_operand(model, &t) != 0 ||
	    g_na.model_set_operand_value(model, idx, &value, sizeof(value)) != 0)
		return -1;
	return idx;
}

static int add_negated(void *model, int32_t *next_idx, const struct g_tensor *t, uint32_t input)
{
	int neg = add_broadcast_float(model, next_idx, -1.0f);
	int act = add_scalar_i32(model, next_idx, 0);
	struct neuron_operand_type tmp = {
		.type = t->type, .dimension_count = t->rank, .dimensions = t->dims,
	};
	if (neg < 0 || act < 0 || g_na.model_add_operand(model, &tmp) != 0)
		return -1;
	uint32_t result = (uint32_t)(*next_idx)++;
	uint32_t args[] = { input, (uint32_t)neg, (uint32_t)act };
	if (g_na.model_add_op(model, NEURON_OP_MUL, 3, args, 1, &result) != 0)
		return -1;
	return (int)result;
}

static bool valid_indices(const struct g_spec *g, const struct g_op *op)
{
	if (op->opcode_index >= g->num_opcodes || !op->num_in || !op->num_out ||
	    op->num_in > MAX_OP_IO || op->num_out > MAX_OP_IO)
		return false;
	for (uint32_t k = 0; k < op->num_in; k++)
		if (op->ins[k] >= g->num_tensors)
			return false;
	for (uint32_t k = 0; k < op->num_out; k++)
		if (op->outs[k] >= g->num_tensors)
			return false;
	return true;
}

static int graph_priority(uint32_t priority)
{
	switch (priority) {
	case NPU_PRIO_LOW:  return 90;
	case NPU_PRIO_HIGH: return 110;
	default:            return 100;
	}
}

static int compile_graph(struct graph_instance *ctx, const struct g_spec *g,
			 const struct npu_open_opts *opts)
{
	int status = NPU_ERR_BACKEND;
	struct npu_option_status *options = &ctx->base.options;
	void *model = NULL, *comp = NULL;
	if (g_na.model_create(&model) != 0 || !model)
		return status;

	int32_t next_idx = 0;
	for (uint32_t i = 0; i < g->num_tensors; i++) {
		const struct g_tensor *t = &g->tensors[i];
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
		if (!valid_indices(g, op)) {
			status = NPU_ERR_PROTO;
			goto fail;
		}
		const struct g_opcode *oc = &g->opcodes[op->opcode_index];
		int ntype = oc->custom_code[0] ? parse_op_code(oc->custom_code) : oc->builtin_code;
		uint32_t ins[MAX_OP_IO + 2];
		uint32_t nin = op->num_in;
		memcpy(ins, op->ins, nin * sizeof(ins[0]));
		if (ntype == NEURON_OP_SUB && nin == 2 &&
		    g->tensors[ins[1]].type == NEURON_TENSOR_FLOAT32) {
			int neg = add_negated(model, &next_idx, &g->tensors[ins[1]], ins[1]);
			if (neg < 0) goto fail;
			ins[1] = (uint32_t)neg;
			ntype = NEURON_OP_ADD;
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
	if (opts->priority && g_na.comp_set_priority &&
	    !g_na.comp_set_priority(comp, graph_priority(opts->priority)))
		options->vendor_priority = graph_priority(opts->priority);
	if (opts->compile_opts[0] && g_na.comp_set_opt && !g_na.comp_set_opt(comp, opts->compile_opts))
		options->applied |= NPU_OPT_COMPILE_OPTS;
	if (finish_options(options, opts)) {
		status = NPU_ERR_UNSUPPORTED;
		goto fail;
	}
	int crc = g_na.comp_finish(comp);
	if (crc != 0) {
		fprintf(stderr, "npud: NeuronCompilation_finish failed (%d)\n", crc);
		goto fail;
	}

	ctx->model = model;
	ctx->comp = comp;
	return NPU_OK;

fail:
	if (comp) g_na.comp_free(comp);
	if (model) g_na.model_free(model);
	return status;
}

static int tensor_desc(const struct g_tensor *t, struct npu_tensor_desc *desc)
{
	uint32_t dtype, elem;
	int32_t max_zero = 0;
	bool quantized = false;
	switch (t->type) {
	case NEURON_TENSOR_FLOAT32: dtype = NPU_DTYPE_FP32; elem = 4; break;
	case NEURON_TENSOR_FLOAT16: dtype = NPU_DTYPE_FP16; elem = 2; break;
	case NEURON_TENSOR_INT32:   dtype = NPU_DTYPE_INT32; elem = 4; break;
	case NEURON_TENSOR_BOOL8:   dtype = NPU_DTYPE_BOOL8; elem = 1; break;
	case NEURON_TENSOR_QUANT8_ASYMM:
		dtype = NPU_DTYPE_UINT8; elem = 1; quantized = true; max_zero = UINT8_MAX;
		break;
	case NEURON_TENSOR_QUANT8_SYMM:
		dtype = NPU_DTYPE_INT8; elem = 1; quantized = true;
		break;
	case NEURON_TENSOR_QUANT16_SYMM:
		dtype = NPU_DTYPE_INT16; elem = 2; quantized = true;
		break;
	case NEURON_TENSOR_QUANT16_ASYMM:
		dtype = NPU_DTYPE_UINT16; elem = 2; quantized = true; max_zero = UINT16_MAX;
		break;
	default:
		return NPU_ERR_PROTO;
	}
	if (!t->rank || t->rank > NPU_MAX_DIMS || (quantized && !(t->scale > 0)) ||
	    t->zero_point < 0 || t->zero_point > max_zero)
		return NPU_ERR_PROTO;
	uint64_t bytes = elem;
	for (uint32_t i = 0; i < t->rank; i++) {
		if (!t->dims[i] || t->dims[i] > NPU_MAX_TENSOR_BYTES / bytes)
			return NPU_ERR_SIZE;
		bytes *= t->dims[i];
	}
	*desc = (struct npu_tensor_desc) {
		.bytes = bytes, .dtype = dtype, .rank = t->rank, .layout = t->layout,
		.flags = NPU_TENSOR_DTYPE | NPU_TENSOR_RANK | NPU_TENSOR_SHAPE |
			 (quantized ? NPU_TENSOR_QUANTIZATION : 0) |
			 (t->layout ? NPU_TENSOR_LAYOUT : 0),
		.scale = t->scale, .zero_point = t->zero_point,
	};
	memcpy(desc->dims, t->dims, t->rank * sizeof(t->dims[0]));
	return NPU_OK;
}

static int graph_info(const struct g_spec *spec, struct model_instance *info)
{
	struct npu_tensor_desc descs[MAX_GRAPH_TENSORS];
	for (uint32_t i = 0; i < spec->num_tensors; i++) {
		int rc = tensor_desc(&spec->tensors[i], &descs[i]);
		if (rc != NPU_OK)
			return rc;
	}
	for (uint32_t i = 0; i < spec->num_ops; i++) {
		const struct g_op *op = &spec->ops[i];
		if (!valid_indices(spec, op))
			return NPU_ERR_PROTO;
		const struct g_opcode *oc = &spec->opcodes[op->opcode_index];
		int code = oc->custom_code[0] ? parse_op_code(oc->custom_code) : oc->builtin_code;
		if (code < 0)
			return NPU_ERR_PROTO;
		/* The JSON format currently supplies tensor operands only.
		 * Convolutions and pooling need scalar parameters we cannot bind. */
		switch (code) {
		case NEURON_OP_CONV_2D:
		case NEURON_OP_DEPTHWISE_CONV_2D:
		case NEURON_OP_AVERAGE_POOL_2D:
		case NEURON_OP_MAX_POOL_2D:
			return NPU_ERR_UNSUPPORTED;
		case NEURON_OP_ADD:
		case NEURON_OP_MUL:
		case NEURON_OP_SUB:
			if (op->num_in != 2 || op->num_out != 1)
				return NPU_ERR_PROTO;
			break;
		case NEURON_OP_RELU1:
		case NEURON_OP_SOFTMAX:
		case NEURON_OP_TANH:
			if (op->num_in != 1 || op->num_out != 1)
				return NPU_ERR_PROTO;
			break;
		}
		if (code == NEURON_OP_LOGISTIC || code == NEURON_OP_RELU || code == NEURON_OP_RELU6) {
			if (op->num_in != 1 || op->num_out != 1)
				return NPU_ERR_PROTO;
			const struct npu_tensor_desc *in = &descs[op->ins[0]];
			const struct npu_tensor_desc *out = &descs[op->outs[0]];
			if (in->rank != out->rank || memcmp(in->dims, out->dims, sizeof(in->dims)))
				return NPU_ERR_PROTO;
			if (in->dtype != NPU_DTYPE_UINT8 || out->dtype != NPU_DTYPE_UINT8) {
				fprintf(stderr, "npud: MT6895 graph activation %d requires UINT8\n", code);
				return NPU_ERR_BACKEND;
			}
			if (code == NEURON_OP_LOGISTIC && (out->scale != 1.0f / 256 || out->zero_point))
				return NPU_ERR_PROTO;
		}
	}
	for (uint32_t i = 0; i < spec->num_in; i++) {
		if (spec->ins[i] >= spec->num_tensors)
			return NPU_ERR_PROTO;
		info->inputs[i] = descs[spec->ins[i]];
	}
	for (uint32_t i = 0; i < spec->num_out; i++) {
		if (spec->outs[i] >= spec->num_tensors)
			return NPU_ERR_PROTO;
		info->outputs[i] = descs[spec->outs[i]];
	}
	info->num_inputs = spec->num_in;
	info->num_outputs = spec->num_out;
	return NPU_OK;
}

static int graph_run_model(struct inference_job *job, struct npu_profile *profile,
			   struct npu_completion *completion)
{
	(void)completion;
	struct model_instance *m = job->model;
	const int *fds = job->fds;
	size_t nfds = job->nfds;
	struct graph_instance *ctx = (struct graph_instance *)m;
	void *exec = NULL;
	void *mems[NPU_MAX_IO * 2] = {0};
	int status = NPU_ERR_BACKEND;
	if (g_na.exec_create(ctx->comp, &exec) != 0 || !exec)
		goto done;
	for (size_t i = 0; i < nfds; i++) {
		bool input = i < m->num_inputs;
		int32_t idx = (int32_t)(input ? i : i - m->num_inputs);
		size_t bytes = (input ? m->inputs : m->outputs)[idx].bytes;
		/* The DMA heap rounds allocations to pages. Bind only the tensor. */
		if (g_na.mem_create_from_fd(bytes, PROT_READ | PROT_WRITE, fds[i], 0,
					     &mems[i]) != 0 || !mems[i])
			goto done;
		int rc = input ? g_na.exec_set_in_mem(exec, idx, NULL, mems[i], 0, bytes)
			       : g_na.exec_set_out_mem(exec, idx, NULL, mems[i], 0, bytes);
		if (rc != 0)
			goto done;
	}
	uint64_t start = now_us();
	int rc = g_na.exec_compute(exec);
	profile->exec_us = now_us() - start;
	profile->flags |= NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER | NPU_PROFILE_DIRECT;
	if (rc == 0)
		status = NPU_OK;
	else
		fprintf(stderr, "npud: NeuronExecution_compute failed (%d)\n", rc);
done:
	if (exec)
		g_na.exec_free(exec);
	for (size_t i = 0; i < nfds; i++)
		if (mems[i])
			g_na.mem_free(mems[i]);
	return status;
}

static void destroy_graph(struct model_instance *m)
{
	struct graph_instance *ctx = (struct graph_instance *)m;
	g_na.comp_free(ctx->comp);
	g_na.model_free(ctx->model);
	munmap(ctx->json, ctx->len + 1);
	free(ctx);
}

static const struct model_ops graph_ops = {
	.backend = NPU_BACKEND_GRAPH,
	.start = graph_run_model,
	.destroy = destroy_graph,
};

int graph_compile_json(struct inference_session *s, int fd, size_t len,
		       const struct npu_open_opts *opts)
{
	char *json = map_source(fd, len);
	if (!json)
		return NPU_ERR_PROTO;
	struct model_key key = {
		.content = json, .bytes = len, .opts = *opts,
		.hash = (opts->flags & NPU_OPT_NO_CACHE) ? 0 : npu_hash_bytes(json, len),
	};
	struct model_slot *slot;
	int rc = reserve_model(s, &graph_ops, &key, &slot);
	if (rc || !slot) {
		munmap(json, len + 1);
		return rc;
	}
	struct graph_instance *ctx = calloc(1, sizeof(*ctx));
	struct g_spec *spec = calloc(1, sizeof(*spec));
	if (!ctx || !spec)
		rc = NPU_ERR_NOMEM;
	else
		rc = parse_graph_json(json, len, spec);
	if (!rc)
		rc = graph_info(spec, &ctx->base);
	if (!rc)
		rc = begin_options(&ctx->base.options, opts, graph_caps());
	if (!rc)
		rc = compile_graph(ctx, spec, opts);
	free(spec);
	if (rc) {
		/* Withdraw the key before unmapping bytes used by cache lookups. */
		publish_model(s, slot, NULL);
		munmap(json, len + 1);
		free(ctx);
	} else {
		ctx->json = json;
		ctx->len = len;
		ctx->base.dmabuf_mode = NPU_DMABUF_DIRECT;
		ctx->base.job_size = sizeof(struct inference_job);
		publish_model(s, slot, &ctx->base);
	}
	return rc;
}

void graph_release_all(void)
{
	if (g_na.so) {
		dlclose(g_na.so);
		memset(&g_na, 0, sizeof(g_na));
	}
}
