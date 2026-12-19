// SPDX-License-Identifier: MIT
/*
 * Hardware EDMA backend scaffold (libapusys_edma.so).
 *
 * Lazily opens libapusys_edma.so and verifies the exported C++ EdmaEngine
 * and descriptor generator symbols are present. Because libapusys_edma.so
 * exposes only C++ classes (EdmaEngine / edmaUnifyInfo) without a stable C ABI,
 * execution returns NPU_ERR_BACKEND until the exact struct layouts are verified
 * against the stock binary to avoid unsafe memory access.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "npud_internal.h"

struct edma_api {
	void *so;
	void *ctor;
	void *dtor;
	void *init_cmd;
	void *run_cmd;
	void *fill_pad;
	void *fill_bayer_to_rggb;
	void *gen_tile_rotation;
};

static struct edma_api g_edma;

static int ensure_edma_loaded(void)
{
	if (g_edma.so)
		return NPU_OK;
	void *so = dlopen(g_cfg.edma_lib, RTLD_NOW | RTLD_LOCAL);
	if (!so) {
		fprintf(stderr, "npud: dlopen %s failed: %s\n", g_cfg.edma_lib, dlerror());
		return NPU_ERR_BACKEND;
	}
	g_edma.ctor               = must_sym(so, "_ZN10EdmaEngineC1EPKc");
	g_edma.dtor               = must_sym(so, "_ZN10EdmaEngineD1Ev");
	g_edma.init_cmd           = must_sym(so, "_ZN10EdmaEngine7initCmdEv");
	g_edma.run_cmd            = must_sym(so, "_ZN10EdmaEngine6runCmdEP7edmaCmd");
	g_edma.fill_pad           = dlsym(so, "_Z11fillDescPadP13edmaUnifyInfoPvS1_");
	g_edma.fill_bayer_to_rggb = dlsym(so, "_Z19fillDescBayerToRGGBP13edmaUnifyInfoPvS1_");
	g_edma.gen_tile_rotation  = dlsym(so, "_Z22edma_gen_tile_rotationhhjjjjPj");
	if (!g_edma.ctor || !g_edma.dtor || !g_edma.init_cmd || !g_edma.run_cmd) {
		dlclose(so);
		memset(&g_edma, 0, sizeof(g_edma));
		return NPU_ERR_BACKEND;
	}
	g_edma.so = so;
	fprintf(stderr, "npud: loaded %s (EDMA descriptor symbols ready)\n", g_cfg.edma_lib);
	return NPU_OK;
}

void edma_handle_run(int cfd, const struct npu_req *req, int *fds, size_t nfds)
{
	struct npu_resp resp;
	struct npu_edma_desc desc;

	if (nfds != 3 || req->alloc_bytes != sizeof(desc)) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}
	if (lseek(fds[2], 0, SEEK_SET) < 0 ||
	    read(fds[2], &desc, sizeof(desc)) != (ssize_t)sizeof(desc)) {
		init_resp(&resp, NPU_ERR_IO);
		goto done;
	}
	if (desc.op > NPU_EDMA_BAYER_TO_RGGB || !desc.width || !desc.height) {
		init_resp(&resp, NPU_ERR_PROTO);
		goto done;
	}
	int rc = ensure_edma_loaded();
	if (rc != NPU_OK) {
		init_resp(&resp, rc);
		goto done;
	}
	/* Reject until EdmaEngine / edmaUnifyInfo C++ struct layouts are verified. */
	fprintf(stderr, "npud: EDMA op=%u (%ux%u) ABI layout not yet bound\n",
		desc.op, desc.width, desc.height);
	init_resp(&resp, NPU_ERR_BACKEND);

done:
	for (size_t i = 0; i < nfds; i++)
		close(fds[i]);
	send_resp(cfd, &resp, NULL, 0);
}

void edma_release_all(void)
{
	if (g_edma.so) {
		dlclose(g_edma.so);
		memset(&g_edma, 0, sizeof(g_edma));
	}
}
