// SPDX-License-Identifier: MIT
/*
 * Vendor loading, sealed input and RPC helpers shared by npud and mvpud.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/vfs.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <unistd.h>

#include "common.h"

void *must_sym(void *so, const char *name)
{
	void *fn = dlsym(so, name);
	if (!fn)
		fprintf(stderr, "npu: missing %s (%s)\n", name, dlerror());
	return fn;
}

/* Vendor extensions depend on the precise arm64 library ABI. Match the
 * in-memory GNU build ID, even if the file on disk was replaced. */
bool vendor_build(const void *symbol, const uint8_t build_id[16])
{
	Dl_info info;
	if (!symbol || !dladdr(symbol, &info) || !info.dli_fbase)
		return false;
	const uint8_t *base = info.dli_fbase;
	const ElfW(Ehdr) *eh = (const void *)base;
	if (eh->e_machine != EM_AARCH64 || eh->e_phentsize != sizeof(ElfW(Phdr)))
		return false;
	const ElfW(Phdr) *ph = (const void *)(base + eh->e_phoff);
	for (size_t i = 0; i < eh->e_phnum; ++i) {
		if (ph[i].p_type != PT_NOTE)
			continue;
		/* A file note need not have a readable mapping. */
		bool mapped = false;
		for (size_t j = 0; j < eh->e_phnum; ++j) {
			if (ph[j].p_type == PT_LOAD && (ph[j].p_flags & PF_R) &&
			    ph[i].p_vaddr >= ph[j].p_vaddr && ph[i].p_filesz <= ph[j].p_filesz &&
			    ph[i].p_vaddr - ph[j].p_vaddr <= ph[j].p_filesz - ph[i].p_filesz)
				mapped = true;
		}
		if (!mapped)
			continue;
		const uint8_t *p = base + ph[i].p_vaddr;
		size_t left = ph[i].p_filesz;
		while (left >= sizeof(ElfW(Nhdr))) {
			ElfW(Nhdr) note;
			memcpy(&note, p, sizeof(note));
			size_t bytes = sizeof(note) + ((note.n_namesz + 3UL) & ~3UL) +
				       ((note.n_descsz + 3UL) & ~3UL);
			if (left < bytes)
				break;
			if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
			    note.n_descsz == 16 && !memcmp(p + sizeof(note), "GNU", 4))
				return !memcmp(p + sizeof(note) + 4, build_id, 16);
			left -= bytes;
			p += bytes;
		}
	}
	return false;
}

char *map_source(int fd, size_t len)
{
	struct stat st;
	int seals = fcntl(fd, F_GET_SEALS);
	if (seals < 0 || (seals & NPU_IMMUTABLE_SEALS) != NPU_IMMUTABLE_SEALS ||
	    fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != (off_t)len + 1)
		return NULL;
	char *data = mmap(NULL, len + 1, PROT_READ, MAP_PRIVATE, fd, 0);
	if (data == MAP_FAILED)
		return NULL;
	if (data[len]) {
		munmap(data, len + 1);
		return NULL;
	}
	return data;
}

bool is_dmabuf(int fd)
{
	struct statfs fs;
	/* DMA_BUF_MAGIC from linux/magic.h is missing in older NDKs. */
	return fstatfs(fd, &fs) == 0 && fs.f_type == 0x444d4142;
}

void sync_buf(int fd, uint64_t flags)
{
	struct dma_buf_sync sync = { .flags = flags };
	while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) != 0 && errno == EINTR)
		;
}

void init_resp(struct npu_resp *resp, int32_t status)
{
	memset(resp, 0, NPU_RESP_HEADER);
	resp->magic = NPU_PROTO_MAGIC;
	resp->version = NPU_PROTO_VERSION;
	resp->status = status;
}

int send_resp(int cfd, uint32_t type, struct npu_resp *resp, const int *fds, size_t nfds)
{
	resp->type = type;
	size_t len = npu_resp_bytes(resp, sizeof(*resp));
	if (!len)
		return -1;
	struct iovec iov = { .iov_base = resp, .iov_len = len };
	struct msghdr msg = { .msg_iov = &iov, .msg_iovlen = 1 };
	char cbuf[CMSG_SPACE(sizeof(int) * 4)];

	if (nfds > 0) {
		if (nfds > 4)
			return -1;
		memset(cbuf, 0, sizeof(cbuf));
		msg.msg_control = cbuf;
		msg.msg_controllen = CMSG_SPACE(sizeof(int) * nfds);
		struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
		cmsg->cmsg_level = SOL_SOCKET;
		cmsg->cmsg_type = SCM_RIGHTS;
		cmsg->cmsg_len = CMSG_LEN(sizeof(int) * nfds);
		memcpy(CMSG_DATA(cmsg), fds, sizeof(int) * nfds);
	}
	ssize_t n;
	do {
		n = sendmsg(cfd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
	} while (n < 0 && errno == EINTR);
	if (n == (ssize_t)len)
		return 0;
	/* A lost reply would desynchronize the connection. Never block a backend
	 * on a client that stopped reading its replies. */
	shutdown(cfd, SHUT_RDWR);
	return -1;
}

int recv_req(int cfd, struct npu_req *req, int *fds, size_t *nfds)
{
	struct iovec iov = { .iov_base = req, .iov_len = sizeof(*req) };
	char cbuf[CMSG_SPACE(sizeof(int) * (NPU_MAX_IO * 2))];
	struct msghdr msg = {
		.msg_iov = &iov,
		.msg_iovlen = 1,
		.msg_control = cbuf,
		.msg_controllen = sizeof(cbuf),
	};
	*nfds = 0;

	ssize_t n;
	do {
		n = recvmsg(cfd, &msg, MSG_CMSG_CLOEXEC);
	} while (n < 0 && errno == EINTR);
	if (n <= 0)
		return n == 0 ? 0 : -1;

	size_t got_fds = 0;
	for (struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg); cmsg; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
		if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
			size_t cnt = (cmsg->cmsg_len - CMSG_LEN(0)) / sizeof(int);
			const int *in = (const int *)CMSG_DATA(cmsg);
			for (size_t i = 0; i < cnt; i++) {
				if (got_fds < NPU_MAX_IO * 2)
					fds[got_fds++] = in[i];
				else
					close(in[i]);
			}
		}
	}
	*nfds = got_fds;

	if ((msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) ||
	    (size_t)n < NPU_REQ_HEADER || req->magic != NPU_PROTO_MAGIC ||
	    req->version != NPU_PROTO_VERSION || (size_t)n != npu_req_bytes(req)) {
		for (size_t i = 0; i < got_fds; i++)
			close(fds[i]);
		*nfds = 0;
		return -2;
	}
	return 1;
}
