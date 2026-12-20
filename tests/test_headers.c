// SPDX-License-Identifier: MIT
/* Compile as both C11 and C++17 using only the installed API headers. */
#include <npu_mt6895.h>

#if defined(NPU_PROTO_MAGIC) || defined(NPU_PROTO_VERSION)
#error "Private IPC definitions leaked into the client API"
#endif

#ifdef __cplusplus
#include <type_traits>
#define DISTINCT(a, b) static_assert(!std::is_same_v<a, b>)
#else
#define DISTINCT(a, b) _Static_assert(_Generic((a *)0, b *: 0, default: 1), #a " aliases " #b)
#endif

DISTINCT(npu_dla_model, npu_graph_model);
DISTINCT(npu_dla_model, npu_cl_kernel);
DISTINCT(npu_graph_model, npu_cl_kernel);
DISTINCT(npu_inference, npu_dla_model);
DISTINCT(npu_inference, npu_graph_model);
DISTINCT(npu_inference, npu_cl_kernel);

/* These calls and signatures must type-check without any pointer casts. */
void check_handles(npu_ctx *ctx, int fd, const char *text, size_t len,
		   const struct npu_cl_launch_desc *launch)
{
	npu_dla_model *dla = npu_dla_open_fd(ctx, fd, NULL);
	npu_graph_model *graph = npu_graph_compile_json(ctx, text, len, NULL);
	npu_cl_kernel *kernel = npu_cl_build(ctx, "ping", text);
	npu_inference *views[] = { npu_dla_inference(dla), npu_graph_inference(graph) };
	struct npu_model_info info;
	for (size_t i = 0; i < 2; ++i)
		npu_get_info(views[i], &info);
	npu_cl_run(kernel, launch, NULL);
	npu_cl_release(kernel);
	npu_graph_close(graph);
	npu_dla_close(dla);
}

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
