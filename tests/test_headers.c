// SPDX-License-Identifier: MIT
/* Compile as both C11 and C++17 using only the installed API headers. */
#include <npu_mt6895.h>

#if defined(NPU_PROTO_MAGIC) || defined(NPU_PROTO_VERSION)
#error "Private IPC definitions leaked into the client API"
#endif

int main(void)
{
	npu_ctx *ctx = npu_connect(NULL);
	if (!ctx)
		return 1;
	struct npu_caps caps;
	int rc = npu_get_caps(ctx, &caps);
	npu_disconnect(ctx);
	return rc == NPU_OK && caps.max_models && caps.max_sessions && caps.max_jobs ? 0 : 1;
}
