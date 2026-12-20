/* SPDX-License-Identifier: MIT */
#ifndef MVPUD_INTERNAL_H
#define MVPUD_INTERNAL_H

#include "common.h"

struct mvpu_config {
	const char *mvpu_lib;
	bool force_copy;
};

extern struct mvpu_config g_cfg;

struct mvpu_job {
	struct session owner;
	const struct npu_cl_launch *launch;
	uint32_t work_dim, num_buffers, num_scalars;
	int *fds;
	size_t nfds;
};

struct npu_backend_caps mvpu_caps(uint32_t *max_wg_size);
int mvpu_build(int cidx, const char *name, int fd, size_t len, uint64_t *kernel_id);
int mvpu_run(void *arg, struct npu_profile *profile);
int mvpu_close_kernel(int cidx, uint64_t id);
void mvpu_close_client(int cidx);
void mvpu_release_all(void);

#endif
