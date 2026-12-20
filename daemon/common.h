/* SPDX-License-Identifier: MIT */
#ifndef NPU_DAEMON_COMMON_H
#define NPU_DAEMON_COMMON_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "npu_proto.h"
#include "job.h"

#define MAX_CLIENTS  32
#define MAX_SESSIONS 64

/* A nonzero ID belongs to exactly one connection in this daemon. */
struct session {
	int client_idx;
	uint64_t id;
};

void *must_sym(void *so, const char *name);
char *map_source(int fd, size_t len);
bool is_dmabuf(int fd);
bool vendor_build(const void *symbol, const uint8_t build_id[16]);
void sync_buf(int fd, uint64_t flags);
void init_resp(struct npu_resp *resp, int32_t status);
int send_resp(int cfd, uint32_t type, struct npu_resp *resp, const int *fds, size_t nfds);
int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds);

#endif
