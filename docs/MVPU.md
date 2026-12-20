# MVPU OpenCL 1.2 & Batch

Programmable vision DSP backend backed by `libmvpu_runtime.so` and `libmvpu_clc_cl_compiler.so` (non-secure path). The optional `mvpud` daemon owns the MVPU device and its kernel handles. It can execute concurrently with DLA and Graph inference on MDLA. A kernel launch is synchronous. To overlap devices from one thread, submit inference with `npu_submit`, call `npu_cl_run` with independent buffers, then collect the inference with `npu_wait`. The two devices have independent completion order. Finish any producer before a consumer reads its output.

## API

```c
npu_cl_kernel *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source);

int npu_cl_run(npu_cl_kernel *kernel, const struct npu_cl_launch_desc *desc,
               struct npu_profile *profile);
void npu_cl_release(npu_cl_kernel *kernel);
```

After `mvpud` restarts, keep the context, release any stale kernel and call `npu_cl_build` again. A stale release frees the local handle without touching any kernel on the replacement connection. See [connection handling](API.md#connection--diagnostics).

## Limits & Argument Rules

| Item | Limit / Rule |
| --- | --- |
| Source length | `<= NPU_CL_MAX_SRC` (`64 KiB`), sent via `memfd` |
| `work_dim` | `1`, `2`, or `3` |
| Buffer args | `0..NPU_MAX_IO` (`16`), **must come first** in kernel signature |
| `buffers[i].mode` | Set each FD to `NPU_CL_BUF_READ`, `NPU_CL_BUF_WRITE` or `NPU_CL_BUF_RW`. Zero is invalid. |
| `buffers[i].offset` | First byte in the DMA-BUF. The kernel sees this as byte zero. |
| `buffers[i].bytes` | Required length in bytes, from 1 to `NPU_MAX_TENSOR_BYTES`. The entire range must fit in the FD. |
| Scalar args | `0..NPU_CL_MAX_SCALARS` (`8`) trailing 32-bit values (`int32`/`uint32`/`float`) |
| `repeat` | 0 or 1 for a single launch. 2 through 255 require `caps.mvpu.flags & NPU_CAP_MVPU_BATCH`. |
| Hardware `MaxWG` | `64` |
| 1D `global_work_size` | `65536` fails with `-63` (`CL_INVALID_GLOBAL_WORK_SIZE`); `16384` works |

## Implementation Notes

On the verified K50 library, the daemon imports whole DMA-BUF arguments using the MTK extension to `clCreateBuffer`. A subrange, an unavailable extension or an import failure selects a temporary OpenCL buffer for that argument. This can be mixed with other directly imported arguments. Check `profile.flags & NPU_PROFILE_DIRECT` to see whether all buffers used direct import.

The daemon uploads readable staged ranges once before the batch and reads writable staged ranges back once after it. Bytes outside those ranges remain unchanged. Use `NPU_CL_BUF_RW` if the kernel needs to preserve existing data within a writable range. A missing Batch extension returns `NPU_ERR_UNSUPPORTED` for repeated launches. [Profiling](API.md#profiling) measures execution of the complete batch.

The kernel driver caps 32-bit code-domain allocations below `0xfffff000` to avoid MVPU protection-table overflow.

## Minimal Example

```c
const char *src =
    "__kernel void inc(__global int *a) {\n"
    "    int i = get_global_id(0);\n"
    "    a[i] += 1;\n"
    "}\n";

/* fd holds 1024 initialized int32 values. End CPU access before launch. */
npu_cl_kernel *cl = npu_cl_build(ctx, "inc", src);
if (!cl)
    return npu_last_error(ctx);

struct npu_cl_launch_desc desc = {
    .work_dim = 1,
    .gsz = { 1024 },
    .num_buffers = 1,
    .buffers = { { .fd = fd, .mode = NPU_CL_BUF_RW, .offset = 0,
                   .bytes = 1024 * sizeof(int32_t) } },
    .repeat = 4,
};
struct npu_profile profile;
int rc = npu_cl_run(cl, &desc, &profile);
npu_cl_release(cl);
return rc;
```

## Baseline (Redmi K50)

- `vec_mix` (`16384×int32`): `0` mismatches, `ip_time ~0.90 ms`, `total ~1.2–1.5 ms`.
- `matmul_f32` (`64×64`): `0` mismatches, `ip_time ~13.0 ms`.
- `npu_cl_run` (`1024×int32`, `repeat=4`): `p[0]=14`, `48.7 ms`.
