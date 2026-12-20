// SPDX-License-Identifier: MIT
/*
 * Hardware EDMA backend via libapu_mdw.so C API + libapusys_edma.so descriptor
 * generators (bypassing the C++ EdmaEngine facade and its NULL third-arg bug
 * in EdmaDesGPad / EdmaDesGBayerToRGGB).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "npud_internal.h"

/* ---- Recovered libapusys_edma.so ABI structs (verified via disassembly) ---- */

#define EDMA_UNIFY_INFO_SIZE 0x124u

typedef struct edma_unify_info {
	uint32_t info_type;      /* +0x00 */
	uint64_t internal_ptr0;  /* +0x04 packed, keep 0 */
	uint64_t internal_ptr1;  /* +0x0c packed, keep 0 */
	uint8_t  payload[0x110]; /* +0x14..+0x123 */
} __attribute__((packed)) edma_unify_info_t;

typedef struct edma_general_shape {
	uint8_t  src_type_size;     /* payload+0x00 (P+0x14) */
	uint32_t in_format;         /* payload+0x01 (P+0x15) */
	uint32_t out_format;        /* payload+0x05 (P+0x19) */
	uint32_t in_buf_addr;       /* payload+0x09 (P+0x1d) */
	uint32_t out_buf_addr;      /* payload+0x0d (P+0x21) */
	uint32_t size_x;            /* payload+0x11 (P+0x25) */
	uint32_t size_y;            /* payload+0x15 (P+0x29) */
	uint32_t size_z;            /* payload+0x19 (P+0x2d) */
	uint32_t field_31;          /* payload+0x1d (P+0x31) */
	uint32_t field_35;          /* payload+0x21 (P+0x35) */
	uint16_t u16_39;            /* payload+0x25 (P+0x39) */
	uint16_t u16_3b;            /* payload+0x27 (P+0x3b) */
	uint16_t u16_3d;            /* payload+0x29 (P+0x3d) */
	uint16_t u16_3f;            /* payload+0x2b (P+0x3f) */
	uint16_t u16_41;            /* payload+0x2d (P+0x41) */
	uint8_t  rsv_2f[6];         /* payload+0x2f..+0x34 */
	uint32_t tile_num_override; /* payload+0x35 (P+0x49) */
	uint8_t  rsv_tail[0x110 - 0x39];
} __attribute__((packed)) edma_general_shape_t;

typedef struct edma_pad_shape {
	uint8_t  padding_mode;       /* P+0x14; 0 or 1 */
	uint8_t  in_format;          /* P+0x15 */
	uint8_t  element_size;       /* P+0x16; 1/2/4 bytes */
	uint8_t  _rsv0;              /* P+0x17 */
	uint32_t input_width;        /* P+0x18 */
	uint32_t input_height;       /* P+0x1c */
	uint32_t pad_x0;             /* P+0x20 left */
	uint32_t pad_x1;             /* P+0x24 right */
	uint32_t pad_y0;             /* P+0x28 top */
	uint32_t pad_y1;             /* P+0x2c bottom */
	uint32_t in_stride_x;        /* P+0x30 elements */
	uint32_t in_stride_y_scale;  /* P+0x34 */
	uint32_t out_stride_x;       /* P+0x38 elements */
	uint32_t out_stride_y_scale; /* P+0x3c */
	uint32_t padding_constant;   /* P+0x40 */
	uint32_t src_addr;           /* P+0x44 */
	uint32_t dst_addr;           /* P+0x48 */
} __attribute__((packed)) edma_pad_shape_t;

typedef struct edma_bayer_shape {
	uint8_t  bayer_order;    /* P+0x14 */
	uint8_t  in_bits;        /* P+0x15; 10 or 12 */
	uint8_t  out_bits;       /* P+0x16; 16 */
	uint8_t  _rsv0;          /* P+0x17 */
	uint32_t input_width;    /* P+0x18 */
	uint32_t input_height;   /* P+0x1c */
	uint32_t input_stride_x; /* P+0x20 */
	uint32_t input_stride_y; /* P+0x24 */
	uint32_t output_width;   /* P+0x28 */
	uint32_t output_height;  /* P+0x2c */
	uint32_t output_pitch_x; /* P+0x30 */
	uint32_t output_pitch_y; /* P+0x34 */
	uint32_t input_addr;     /* P+0x38 */
	uint32_t output_addr;    /* P+0x3c */
} __attribute__((packed)) edma_bayer_shape_t;

_Static_assert(sizeof(edma_unify_info_t) == EDMA_UNIFY_INFO_SIZE, "edma_unify_info size");
_Static_assert(offsetof(edma_unify_info_t, payload) == 0x14, "edma_unify_info payload offset");
_Static_assert(offsetof(edma_general_shape_t, in_format) == 0x01, "general in_format offset");
_Static_assert(offsetof(edma_general_shape_t, size_y) == 0x15, "general size_y offset");
_Static_assert(offsetof(edma_general_shape_t, tile_num_override) == 0x35, "general tile_num offset");
_Static_assert(sizeof(edma_pad_shape_t) == 0x38, "edma_pad_shape size");
_Static_assert(offsetof(edma_pad_shape_t, dst_addr) == 0x34, "pad dst_addr offset");
_Static_assert(sizeof(edma_bayer_shape_t) == 0x2c, "edma_bayer_shape size");
_Static_assert(offsetof(edma_bayer_shape_t, output_addr) == 0x28, "bayer output_addr offset");

/* ---- libapu_mdw.so & libapusys_edma.so function pointers ---- */

typedef void     *(*fn_session_create)(void);
typedef int       (*fn_session_delete)(void *);
typedef void     *(*fn_session_create_cmd)(void *);
typedef void      (*fn_session_delete_cmd)(void *, void *);
typedef void     *(*fn_session_mem_alloc)(void *, uint32_t, uint32_t, uint32_t, unsigned long);
typedef void      (*fn_session_mem_free)(void *, void *);
typedef void     *(*fn_session_mem_import)(void *, int, uint32_t);
typedef void      (*fn_session_mem_unimport)(void *, void *);
typedef void      (*fn_session_mem_flush)(void *, void *);
typedef uint64_t  (*fn_session_mem_get_info)(void *, void *, uint32_t);
typedef void     *(*fn_session_cmdbuf_alloc)(void *, uint32_t, uint32_t);
typedef void      (*fn_session_cmdbuf_free)(void *, void *);
typedef int       (*fn_session_query_meta)(void *, uint32_t, void *);
typedef int       (*fn_cmd_set_param)(void *, uint32_t, unsigned long);
typedef int       (*fn_cmd_build)(void *);
typedef int       (*fn_cmd_run)(void *);
typedef int       (*fn_cmd_wait)(void *);
typedef void     *(*fn_cmd_create_subcmd)(void *, uint32_t);
typedef int       (*fn_subcmd_add_cmdbuf)(void *, void *, uint32_t);
typedef int       (*fn_subcmd_set_param)(void *, uint32_t, unsigned long);

typedef void     (*fn_rotate_tile)(uint8_t, uint8_t, uint32_t, uint32_t, uint32_t,
				   uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t *);
typedef int      (*fn_fill3)(edma_unify_info_t *, void *, void *);
typedef uint32_t (*fn_qdsize_h)(uint8_t, edma_unify_info_t *);
typedef uint32_t (*fn_qdnum_h)(uint8_t, edma_unify_info_t *);
typedef uint32_t (*fn_qdsize)(edma_unify_info_t *);
typedef uint32_t (*fn_qdnum)(edma_unify_info_t *);

struct edma_api {
	void   *mdw_so;
	void   *edma_so;
	void   *session;
	uint8_t hwver;

	fn_session_create       session_create;
	fn_session_delete       session_delete;
	fn_session_create_cmd   create_cmd;
	fn_session_delete_cmd   delete_cmd;
	fn_session_mem_alloc    mem_alloc;
	fn_session_mem_free     mem_free;
	fn_session_mem_import   mem_import;
	fn_session_mem_unimport mem_unimport;
	fn_session_mem_flush    mem_flush;
	fn_session_mem_get_info mem_get_info;
	fn_session_cmdbuf_alloc cmdbuf_alloc;
	fn_session_cmdbuf_free  cmdbuf_free;
	fn_session_query_meta   query_meta;
	fn_cmd_set_param        cmd_set_param;
	fn_cmd_build            cmd_build;
	fn_cmd_run              cmd_run;
	fn_cmd_wait             cmd_wait;
	fn_cmd_create_subcmd    create_subcmd;
	fn_subcmd_add_cmdbuf    add_cmdbuf;
	fn_subcmd_set_param     sub_set_param;

	fn_rotate_tile rotate_tile;
	fn_fill3    fill_data;
	fn_fill3    fill_pad;
	fn_fill3    fill_bayer;
	fn_qdsize_h qdsize;
	fn_qdnum_h  qdnum;
	fn_qdsize   qpad_size;
	fn_qdnum    qpad_num;
	fn_qdsize   qbayer_size;
};

static struct edma_api g_edma;

static int resolve_edma(void)
{

	void *mdw = dlopen("libapu_mdw.so.2", RTLD_NOW | RTLD_GLOBAL);
	if (!mdw)
		mdw = dlopen("libapu_mdw.so", RTLD_NOW | RTLD_GLOBAL);
	if (!mdw) {
		fprintf(stderr, "npud: dlopen libapu_mdw.so.2 failed: %s\n", dlerror());
		return NPU_ERR_BACKEND;
	}
	void *edma = dlopen(g_cfg.edma_lib, RTLD_NOW | RTLD_GLOBAL);
	if (!edma) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.edma_lib, dlerror());
		dlclose(mdw);
		return NPU_ERR_BACKEND;
	}

	g_edma.mdw_so  = mdw;
	g_edma.edma_so = edma;

	g_edma.session_create = must_sym(mdw, "apusysSession_createInstance");
	g_edma.session_delete = must_sym(mdw, "apusysSession_deleteInstance");
	g_edma.create_cmd     = must_sym(mdw, "apusysSession_createCmd");
	g_edma.delete_cmd     = must_sym(mdw, "apusysSession_deleteCmd");
	g_edma.mem_alloc      = must_sym(mdw, "apusysSession_memAlloc");
	g_edma.mem_free       = must_sym(mdw, "apusysSession_memFree");
	g_edma.mem_import     = must_sym(mdw, "apusysSession_memImport");
	g_edma.mem_unimport   = must_sym(mdw, "apusysSession_memUnImport");
	g_edma.mem_flush      = dlsym(mdw, "apusysSession_memFlush");
	g_edma.mem_get_info   = must_sym(mdw, "apusysSession_memGetInfoFromHostPtr");
	g_edma.cmdbuf_alloc   = must_sym(mdw, "apusysSession_cmdBufAlloc");
	g_edma.cmdbuf_free    = must_sym(mdw, "apusysSession_cmdBufFree");
	g_edma.query_meta     = dlsym(mdw, "apusysSession_queryDeviceMetaData");
	g_edma.cmd_set_param  = must_sym(mdw, "apusysCmd_setParam");
	g_edma.cmd_build      = must_sym(mdw, "apusysCmd_build");
	g_edma.cmd_run        = must_sym(mdw, "apusysCmd_run");
	g_edma.cmd_wait       = must_sym(mdw, "apusysCmd_wait");
	g_edma.create_subcmd  = must_sym(mdw, "apusysCmd_createSubcmd");
	g_edma.add_cmdbuf     = must_sym(mdw, "apusysSubCmd_addCmdBuf");
	g_edma.sub_set_param  = must_sym(mdw, "apusysSubCmd_setParam");

	g_edma.rotate_tile = must_sym(edma, "_Z17gen_tile_rotationhhjjjjjjjjPj");
	g_edma.fill_data   = must_sym(edma, "_Z12fillDescDataP13edmaUnifyInfoPvS1_");
	g_edma.fill_pad    = must_sym(edma, "_Z11fillDescPadP13edmaUnifyInfoPvS1_");
	g_edma.fill_bayer  = must_sym(edma, "_Z19fillDescBayerToRGGBP13edmaUnifyInfoPvS1_");
	g_edma.qdsize      = must_sym(edma, "_Z15edma_queryDSizehP13edmaUnifyInfo");
	g_edma.qdnum       = must_sym(edma, "_Z14edma_queryDNumhP13edmaUnifyInfo");
	g_edma.qpad_size   = must_sym(edma, "_Z18edma_queryPadDSizeP13edmaUnifyInfo");
	g_edma.qpad_num    = must_sym(edma, "_Z17edma_queryPadDNumP13edmaUnifyInfo");
	g_edma.qbayer_size = must_sym(edma, "_Z26edma_queryBayerToRGGBDSizeP13edmaUnifyInfo");

	if (!g_edma.session_create || !g_edma.session_delete || !g_edma.create_cmd ||
	    !g_edma.delete_cmd || !g_edma.mem_alloc || !g_edma.mem_free ||
	    !g_edma.mem_import || !g_edma.mem_unimport ||
	    !g_edma.mem_get_info || !g_edma.cmdbuf_alloc || !g_edma.cmdbuf_free ||
	    !g_edma.cmd_set_param || !g_edma.cmd_build || !g_edma.cmd_run ||
	    !g_edma.cmd_wait || !g_edma.create_subcmd || !g_edma.add_cmdbuf ||
	    !g_edma.sub_set_param || !g_edma.rotate_tile ||
	    !g_edma.fill_pad || !g_edma.fill_bayer || !g_edma.qdsize ||
	    !g_edma.fill_data ||
	    !g_edma.qdnum ||
	    !g_edma.qpad_size || !g_edma.qpad_num || !g_edma.qbayer_size) {
		edma_release_all();
		return NPU_ERR_BACKEND;
	}

	return NPU_OK;
}

static void load_edma(void)
{
	(void)resolve_edma();
}

struct npu_backend_caps edma_caps(void)
{
	static pthread_once_t once = PTHREAD_ONCE_INIT;
	pthread_once(&once, load_edma);
	return (struct npu_backend_caps) {
		.flags = g_edma.edma_so ? NPU_CAP_PROFILE | NPU_CAP_DMABUF_DIRECT : 0,
	};
}

static int ensure_edma_loaded(void)
{
	if (g_edma.session)
		return NPU_OK;
	if (!edma_caps().flags)
		return NPU_ERR_BACKEND;
	g_edma.session = g_edma.session_create();
	if (!g_edma.session) {
		fprintf(stderr, "npud: apusysSession_createInstance failed\n");
		return NPU_ERR_BACKEND;
	}
	uint8_t meta[64] = {0};
	if (g_edma.query_meta)
		(void)g_edma.query_meta(g_edma.session, 4, meta);
	g_edma.hwver = meta[0];
	fprintf(stderr, "npud: loaded %s (hwver=0x%02x)\n", g_cfg.edma_lib, g_edma.hwver);
	return NPU_OK;
}

/* edma_mu serializes all submissions. MDW tracks device memory and
 * command buffers in separate registries. The former supplies the IOVA,
 * the latter must contain exactly the active command bytes. */
struct edma_workspace {
	void *hdr, *mem;
	uint32_t capacity, iova;
	struct {
		void *data;
		uint32_t size;
	} cmd[2]; /* full batch and final short batch */
};
static struct edma_workspace workspaces[NPU_EDMA_BAYER_TO_RGGB + 1];

static void release_workspace(struct edma_workspace *ws)
{
	if (ws->mem)
		g_edma.mem_free(g_edma.session, ws->mem);
	if (ws->hdr)
		g_edma.cmdbuf_free(g_edma.session, ws->hdr);
	for (unsigned i = 0; i < 2; i++)
		if (ws->cmd[i].data)
			g_edma.cmdbuf_free(g_edma.session, ws->cmd[i].data);
	*ws = (struct edma_workspace){0};
}

static int prepare_workspace(struct edma_workspace *ws, uint32_t bytes)
{
	if (ws->capacity != bytes) {
		release_workspace(ws);
		ws->mem = g_edma.mem_alloc(g_edma.session, bytes, 0x20, 0, 2);
		ws->hdr = g_edma.cmdbuf_alloc(g_edma.session, 0x15, 0x80);
		if (!ws->mem || !ws->hdr)
			return NPU_ERR_NOMEM;
		if (!edma_iova32(g_edma.mem_get_info(g_edma.session, ws->mem, 1), bytes, &ws->iova))
			return NPU_ERR_SIZE;
		ws->capacity = bytes;
	}
	memset(ws->hdr, 0, 0x15);
	memcpy((uint8_t *)ws->hdr + 0x0c, &ws->iova, sizeof(ws->iova));
	return NPU_OK;
}

static int edma_submit_2buf(struct edma_workspace *ws, uint32_t dnum, uint32_t dsize,
			    struct npu_profile *profile)
{
	if (!dsize || dsize > ws->capacity)
		return -1;
	unsigned slot = dsize != ws->capacity;
	if (ws->cmd[slot].size != dsize) {
		if (ws->cmd[slot].data)
			g_edma.cmdbuf_free(g_edma.session, ws->cmd[slot].data);
		ws->cmd[slot].data = g_edma.cmdbuf_alloc(g_edma.session, dsize, 0x80);
		if (!ws->cmd[slot].data)
			return -1;
		ws->cmd[slot].size = dsize;
	}
	void *desc_cb = ws->cmd[slot].data;
	memcpy(desc_cb, ws->mem, dsize);
	uint8_t *h = ws->hdr;
	uint32_t dnum_le = dnum;
	memcpy(h + 0x08, &dnum_le, sizeof(dnum_le));
	h[0x14] = 1;

	if (g_edma.mem_flush)
		g_edma.mem_flush(g_edma.session, ws->mem);

	void *cmd = g_edma.create_cmd(g_edma.session);
	if (!cmd)
		return -1;
	if (g_edma.cmd_set_param(cmd, 0, 0) != 0) {
		g_edma.delete_cmd(g_edma.session, cmd);
		return -1;
	}
	void *sub = g_edma.create_subcmd(cmd, 4); /* device type 4 = EDMA */
	if (!sub) {
		g_edma.delete_cmd(g_edma.session, cmd);
		return -1;
	}
	int rc = g_edma.add_cmdbuf(sub, ws->hdr, 1);
	if (rc == 0) rc = g_edma.add_cmdbuf(sub, desc_cb, 1);
	if (rc == 0) rc = g_edma.sub_set_param(sub, 0, 0x55);
	if (rc == 0) rc = g_edma.cmd_build(cmd);
	if (rc == 0) {
		uint64_t start = now_us();
		rc = g_edma.cmd_run(cmd);
		profile->exec_us += now_us() - start;
	}
	if (rc != 0)
		fprintf(stderr, "npud: EDMA submit failed rc=%d (dnum=%u dsize=%u iova=0x%x)\n",
			rc, dnum, dsize, ws->iova);
	g_edma.delete_cmd(g_edma.session, cmd);
	return rc;
}

/* Strides are bytes. Only the last active byte of the last row has to fit. */
static bool plane_fits(uint64_t row, uint64_t rows, uint32_t *stride, uint64_t capacity)
{
	if (!row || !rows || row > capacity)
		return false;
	if (!*stride)
		*stride = (uint32_t)row;
	return *stride >= row && rows - 1 <= (capacity - row) / *stride;
}

/* Resolve defaults and reject unrepresentable layouts before importing either FD. */
static int validate_layout(struct npu_edma_desc *d, uint64_t src_size, uint64_t dst_size)
{
	uint64_t w = d->width, h = d->height;
	uint64_t src_row, dst_row, dst_rows = h;
	if (!w || !h)
		return NPU_ERR_PROTO;
	if (d->op == NPU_EDMA_ROTATE && !d->rotation)
		d->op = NPU_EDMA_COPY;
	if (!d->bpp)
		d->bpp = d->op == NPU_EDMA_BAYER_TO_RGGB ? 10 : 1;
	switch (d->op) {
	case NPU_EDMA_COPY:
		src_row = dst_row = w * d->bpp;
		break;
	case NPU_EDMA_PAD: {
		if (d->bpp != 1 && d->bpp != 2 && d->bpp != 4)
			return NPU_ERR_PROTO;
		uint64_t dst_width = w + d->pad[2] + d->pad[3];
		dst_rows += (uint64_t)d->pad[0] + d->pad[1];
		if (dst_width > UINT16_MAX || dst_rows > UINT16_MAX ||
		    d->src_stride % d->bpp || d->dst_stride % d->bpp)
			return NPU_ERR_SIZE;
		src_row = w * d->bpp;
		dst_row = dst_width * d->bpp;
		break;
	}
	case NPU_EDMA_ROTATE:
		if ((d->rotation != 90 && d->rotation != 180 && d->rotation != 270) ||
		    (d->bpp != 1 && d->bpp != 2 && d->bpp != 4))
			return NPU_ERR_PROTO;
		if (w > UINT16_MAX || h > UINT16_MAX)
			return NPU_ERR_SIZE;
		src_row = w * d->bpp;
		dst_row = (d->rotation == 180 ? w : h) * d->bpp;
		dst_rows = d->rotation == 180 ? h : w;
		break;
	case NPU_EDMA_BAYER_TO_RGGB:
		if ((d->bpp != 10 && d->bpp != 12) || (w & 1) || (h & 1))
			return NPU_ERR_PROTO;
		if (w > UINT16_MAX || h > UINT16_MAX)
			return NPU_ERR_SIZE;
		/* Width in the Bayer descriptor counts horizontal pixel pairs. */
		if (w * d->bpp % 8)
			return NPU_ERR_SIZE;
		src_row = w * d->bpp / 8;
		dst_row = (w / 2) * 8;
		dst_rows = h / 2;
		break;
	default:
		return NPU_ERR_PROTO;
	}
	/* PAD and Bayer encode active row sizes in 16-bit fields. COPY and
	 * ROTATE split their work into smaller descriptors. */
	if ((d->op == NPU_EDMA_PAD || d->op == NPU_EDMA_BAYER_TO_RGGB) &&
	    (src_row > UINT16_MAX || dst_row > UINT16_MAX))
		return NPU_ERR_SIZE;
	if (!plane_fits(src_row, h, &d->src_stride, src_size) ||
	    !plane_fits(dst_row, dst_rows, &d->dst_stride, dst_size))
		return NPU_ERR_SIZE;
	return NPU_OK;
}

/* A DATA descriptor copies one contiguous span. Keep a bounded list and
 * split large spans to avoid fillDescData's restrictions above 64 KiB. */
enum { COPY_CHUNK = 32768, COPY_BATCH = 128, DATA_DESC_BYTES = 64 };

static int copy_rows(const struct npu_edma_desc *d, uint32_t src, uint32_t dst,
		     struct edma_workspace *ws, struct npu_profile *profile)
{
	uint32_t bytes = d->width * d->bpp, rows = d->height;
	if (d->src_stride == bytes && d->dst_stride == bytes) {
		bytes *= rows;
		rows = 1;
	}
	edma_unify_info_t info = { .info_type = 4 };
	edma_general_shape_t *g = (edma_general_shape_t *)info.payload;
	uint32_t count = 0;
	for (uint32_t y = 0; y < rows; y++) {
		for (uint32_t x = 0; x < bytes;) {
			uint32_t len = bytes - x;
			if (len > COPY_CHUNK)
				len = COPY_CHUNK;
			g->in_buf_addr = src + y * d->src_stride + x;
			g->out_buf_addr = dst + y * d->dst_stride + x;
			g->size_y = len;
			uint8_t *desc = (uint8_t *)ws->mem + count * DATA_DESC_BYTES;
			if (g_edma.fill_data(&info, desc, ws->mem) != 0)
				return -1;
			count++;
			x += len;
			if (count == COPY_BATCH || (x == bytes && y + 1 == rows)) {
				if (edma_submit_2buf(ws, count,
						     count * DATA_DESC_BYTES, profile) != 0)
					return -1;
				count = 0;
			}
		}
	}
	return 0;
}

/* The vendor fillDescV0 wrapper assumes a square, tightly packed image
 * and chooses 4-byte pixels for every format except one 16-bit format.
 * Supply the geometry and byte pitches directly to its tile generator.
 * Each tile uses a 256-byte transform followed by a 64-byte store. */
enum { ROT_TILE = 64, ROT_BYTES = 320, ROT_BATCH = 32 };

static int rotate_tiles(const struct npu_edma_desc *d, uint32_t src, uint32_t dst,
			struct edma_workspace *ws, struct npu_profile *profile)
{
	uint32_t count = 0;
	for (uint32_t y = 0; y < d->height; y += ROT_TILE) {
		uint32_t h = d->height - y;
		if (h > ROT_TILE)
			h = ROT_TILE;
		for (uint32_t x = 0; x < d->width; x += ROT_TILE) {
			uint32_t w = d->width - x;
			if (w > ROT_TILE)
				w = ROT_TILE;
			uint32_t dx, dy;
			switch (d->rotation) {
			case 90:  dx = d->height - y - h; dy = x; break;
			case 180: dx = d->width - x - w; dy = d->height - y - h; break;
			case 270: dx = y; dy = d->width - x - w; break;
			default: return -1;
			}
			uint32_t from = src + y * d->src_stride + x * d->bpp;
			uint32_t to = dst + dy * d->dst_stride + dx * d->bpp;
			void *tile = (uint8_t *)ws->mem + count * ROT_BYTES;
			g_edma.rotate_tile(d->rotation / 90, 0, 0, from, to, d->src_stride,
					   d->dst_stride, d->bpp, w, h, tile);
			count++;
			if (count == ROT_BATCH || (x + w == d->width && y + h == d->height)) {
				if (edma_submit_2buf(ws, 2 * count, count * ROT_BYTES, profile))
					return -1;
				count = 0;
			}
		}
	}
	return 0;
}

void edma_handle_run(int cfd, const struct npu_req *req, int *fds, size_t nfds, uint64_t queue_us)
{
	struct npu_resp resp;
	struct npu_edma_desc d = req->edma;
	struct npu_profile profile = {
		.queue_us = queue_us,
		.flags = NPU_PROFILE_QUEUE | NPU_PROFILE_EXEC | NPU_PROFILE_TRANSFER | NPU_PROFILE_DIRECT,
	};
	void *src_host = NULL, *dst_host = NULL;
	struct edma_workspace *ws = NULL;

	if (nfds != 2) {
		init_resp(&resp, NPU_ERR_FDS);
		goto done;
	}
	off_t src_sz = lseek(fds[0], 0, SEEK_END);
	off_t dst_sz = lseek(fds[1], 0, SEEK_END);
	if (src_sz <= 0 || dst_sz <= 0 ||
	    (uint64_t)src_sz > NPU_MAX_TENSOR_BYTES ||
	    (uint64_t)dst_sz > NPU_MAX_TENSOR_BYTES) {
		init_resp(&resp, NPU_ERR_SIZE);
		goto done;
	}

	int rc = validate_layout(&d, (uint64_t)src_sz, (uint64_t)dst_sz);
	if (rc == NPU_OK)
		rc = ensure_edma_loaded();
	if (rc != NPU_OK) {
		init_resp(&resp, rc);
		goto done;
	}

	src_host = g_edma.mem_import(g_edma.session, fds[0], (uint32_t)src_sz);
	dst_host = g_edma.mem_import(g_edma.session, fds[1], (uint32_t)dst_sz);
	if (!src_host || !dst_host) {
		fprintf(stderr, "npud: EDMA memImport failed (src=%p dst=%p)\n",
			src_host, dst_host);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto done;
	}
	uint32_t src_iova, dst_iova;
	if (!edma_iova32(g_edma.mem_get_info(g_edma.session, src_host, 1), src_sz, &src_iova) ||
	    !edma_iova32(g_edma.mem_get_info(g_edma.session, dst_host, 1), dst_sz, &dst_iova)) {
		init_resp(&resp, NPU_ERR_SIZE);
		goto done;
	}

	edma_unify_info_t t;
	memset(&t, 0, sizeof(t));
	uint32_t dnum = 0, dsize = 0;

	switch (d.op) {
	case NPU_EDMA_COPY:
		t.info_type = 4;
		if (g_edma.qdsize(4, &t) != DATA_DESC_BYTES || g_edma.qdnum(4, &t) != 1) {
			init_resp(&resp, NPU_ERR_BACKEND);
			goto done;
		}
		dsize = DATA_DESC_BYTES * COPY_BATCH;
		dnum = 1;
		break;
	case NPU_EDMA_PAD: {
		t.info_type = 16;
		edma_pad_shape_t *p = (edma_pad_shape_t *)t.payload;
		p->padding_mode       = 0;
		p->in_format          = 0;
		p->element_size       = (uint8_t)d.bpp;
		p->input_width        = d.width;
		p->input_height       = d.height;
		p->pad_x0             = d.pad[2]; /* left */
		p->pad_x1             = d.pad[3]; /* right */
		p->pad_y0             = d.pad[0]; /* top */
		p->pad_y1             = d.pad[1]; /* bottom */
		p->in_stride_x        = d.src_stride / d.bpp;
		p->in_stride_y_scale  = 1;
		p->out_stride_x       = d.dst_stride / d.bpp;
		p->out_stride_y_scale = 1;
		p->padding_constant   = 0;
		p->src_addr           = src_iova;
		p->dst_addr           = dst_iova;
		dnum  = g_edma.qpad_num(&t);
		dsize = g_edma.qpad_size(&t);
		break;
	}
	case NPU_EDMA_ROTATE:
		dsize = ROT_BYTES * ROT_BATCH;
		dnum = 2;
		break;
	case NPU_EDMA_BAYER_TO_RGGB: {
		t.info_type = 17;
		edma_bayer_shape_t *b = (edma_bayer_shape_t *)t.payload;
		uint8_t in_bits = (uint8_t)d.bpp;
		b->bayer_order    = 0;
		b->in_bits        = in_bits;
		b->out_bits       = 16;
		b->input_width    = d.width / 2;
		b->input_height   = d.height;
		b->input_stride_x = d.src_stride;
		b->input_stride_y = d.height;
		b->output_width   = d.width / 2;
		b->output_height  = d.height / 2;
		b->output_pitch_x = d.dst_stride;
		b->output_pitch_y = b->output_height;
		b->input_addr     = src_iova;
		b->output_addr    = dst_iova;
		dnum  = 1;
		dsize = g_edma.qbayer_size(&t);
		break;
	}
	default:
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}

	if (!dnum || !dsize || dsize > NPU_MAX_TENSOR_BYTES || dnum > dsize / DATA_DESC_BYTES) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}

	ws = &workspaces[d.op];
	rc = prepare_workspace(ws, dsize);
	if (rc) {
		init_resp(&resp, rc);
		goto done;
	}
	if (d.op == NPU_EDMA_COPY || d.op == NPU_EDMA_ROTATE) {
		if (d.op == NPU_EDMA_COPY)
			rc = copy_rows(&d, src_iova, dst_iova, ws, &profile);
		else
			rc = rotate_tiles(&d, src_iova, dst_iova, ws, &profile);
		init_resp(&resp, rc ? NPU_ERR_BACKEND : NPU_OK);
		resp.profile = profile;
		goto done;
	}
	int frc = -1;
	switch (d.op) {
	case NPU_EDMA_PAD:
		frc = (g_edma.fill_pad(&t, ws->mem, ws->mem) == 0) ? 0 : -1;
		break;
	case NPU_EDMA_BAYER_TO_RGGB:
		frc = (g_edma.fill_bayer(&t, ws->mem, ws->mem) == 0) ? 0 : -1;
		break;
	}
	if (frc != 0) {
		fprintf(stderr, "npud: EDMA fillDesc failed op=%u hwver=0x%02x\n",
			d.op, g_edma.hwver);
		init_resp(&resp, NPU_ERR_BACKEND);
		goto done;
	}

	int result = edma_submit_2buf(ws, dnum, dsize, &profile);
	init_resp(&resp, result ? NPU_ERR_BACKEND : NPU_OK);
	resp.profile = profile;

done:
	/* Do not retain oversized scratch allocations or a failed submission. */
	if (ws && (resp.status != NPU_OK || ws->capacity > 65536))
		release_workspace(ws);
	if (src_host && g_edma.mem_unimport)
		g_edma.mem_unimport(g_edma.session, src_host);
	if (dst_host && g_edma.mem_unimport)
		g_edma.mem_unimport(g_edma.session, dst_host);
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, req->type, &resp, NULL, 0);
}

void edma_release_all(void)
{
	for (unsigned i = 0; i < sizeof(workspaces) / sizeof(workspaces[0]); ++i)
		release_workspace(&workspaces[i]);
	if (g_edma.session && g_edma.session_delete)
		g_edma.session_delete(g_edma.session);
	if (g_edma.edma_so)
		dlclose(g_edma.edma_so);
	if (g_edma.mdw_so)
		dlclose(g_edma.mdw_so);
	memset(&g_edma, 0, sizeof(g_edma));
}
