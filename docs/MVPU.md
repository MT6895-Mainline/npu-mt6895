# MVPU OpenCL 1.2 & Batch

Programmable vision DSP backend backed by `libmvpu_runtime.so` and `libmvpu_clc_cl_compiler.so` (non-secure path). Disable at daemon start via `--disable-mvpu` (or `NPU_ENABLE_MVPU=0` in `run-npud`).

## API

```c
npu_session *npu_cl_build(npu_ctx *ctx, const char *kernel_name, const char *source);

int npu_cl_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
               const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
               const uint32_t *scalars, size_t num_scalars, uint64_t *out_exec_us);

int npu_cl_batch_run(npu_session *sess, uint32_t work_dim, const uint32_t gsz[3],
                     const int *buf_fds, size_t num_bufs, uint32_t buf_modes,
                     const uint32_t *scalars, size_t num_scalars,
                     uint32_t repeat, uint64_t *out_exec_us);
```

## Limits & Argument Rules

| Item | Limit / Rule |
| --- | --- |
| Source length | `<= NPU_CL_MAX_SRC` (`64 KiB`), sent via `memfd` |
| `work_dim` | `1`, `2`, or `3` |
| Buffer args | `0..NPU_MAX_IO` (`16`), **must come first** in kernel signature |
| `buf_modes` | 2 bits per buffer: `NPU_CL_BUF_READ = 1`, `WRITE = 2`, `RW = 3` (default `RW` if `0`) |
| Scalar args | `0..NPU_CL_MAX_SCALARS` (`8`) trailing 32-bit values (`int32`/`uint32`/`float`) |
| `repeat` (batch) | `1..255` (`0` treated as `1`) |
| Hardware `MaxWG` | `64` |
| 1D `global_work_size` | `65536` fails with `-63` (`CL_INVALID_GLOBAL_WORK_SIZE`); `16384` works |

## Implementation Notes

- **Native MTK Batch**: `npu_cl_batch_run` uses the native `clCreateBatchMTK(ctx, dev, name, NULL, &err)` → `clBatchNDRangeKernelMTK` (10 args) → `clFinalizeBatchMTK` → `clEnqueueBatchMTK` → `clReleaseBatchMTK` pipeline verified on K50.
- **32-bit DMA upper-bound fix**: The kernel driver caps 32-bit code-domain allocations below `0xfffff000` to avoid MVPU protection-table overflow (`0x100000000`).

## Minimal Example

```c
const char *src =
    "__kernel void inc(__global int *a) {\n"
    "    int i = get_global_id(0);\n"
    "    a[i] += 1;\n"
    "}\n";

npu_session *cl = npu_cl_build(ctx, "inc", src);
int bfd = -1;
npu_alloc_dmabuf(ctx, 1024 * sizeof(int), &bfd);
/* fill bfd with initial values (wrapped in DMA_BUF_IOCTL_SYNC) */

uint32_t gsz[3] = { 1024, 1, 1 };
uint64_t exec_us = 0;
int rc = npu_cl_batch_run(cl, 1, gsz, &bfd, 1, NPU_CL_BUF_RW, NULL, 0, 4, &exec_us);

close(bfd);
npu_close(cl);
```

## Baseline (Redmi K50)

- `vec_mix` (`16384×int32`): `0` mismatches, `ip_time ~0.90 ms`, `total ~1.2–1.5 ms`.
- `matmul_f32` (`64×64`): `0` mismatches, `ip_time ~13.0 ms`.
- `npu_cl_batch_run` (`1024×int32`, `repeat=4`): `p[0]=14`, `48.7 ms`.
