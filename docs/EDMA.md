# Hardware EDMA (`libapusys_edma.so`)

Dedicated APU DMA engine interface for 2D memory copy, padding, tile rotation, and Bayer-to-RGGB layout conversion.

## Status

**Symbol-verified scaffold (ABI guard active).** `backend_edma.c` lazily opens `libapusys_edma.so` and resolves the exported symbols:

- `_ZN10EdmaEngineC1EPKc` / `_ZN10EdmaEngineD1Ev`
- `_ZN10EdmaEngine7initCmdEv` / `_ZN10EdmaEngine6runCmdEP7edmaCmd`
- `_Z11fillDescPadP13edmaUnifyInfoPvS1_`
- `_Z19fillDescBayerToRGGBP13edmaUnifyInfoPvS1_`
- `_Z22edma_gen_tile_rotationhhjjjjPj`

Because `libapusys_edma.so` exposes only C++ classes (`EdmaEngine` / `edmaUnifyInfo`) without a stable C ABI, `npu_edma_run()` safely returns `NPU_ERR_BACKEND` until the exact struct layouts are verified against the stock binary.

## API

```c
int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
                 const struct npu_edma_desc *desc, uint64_t *out_exec_us);
```

### Operations (`enum npu_edma_op`)

| Value | Name | Purpose |
| ---: | --- | --- |
| `0` | `NPU_EDMA_COPY` | 2D / strided copy |
| `1` | `NPU_EDMA_PAD` | Hardware border padding |
| `2` | `NPU_EDMA_ROTATE` | Tile rotation (`0` / `90` / `180` / `270`) |
| `3` | `NPU_EDMA_BAYER_TO_RGGB` | Bayer-to-RGGB unpacking |

### Descriptor (`struct npu_edma_desc`)

```c
struct npu_edma_desc {
    uint32_t op;         /* enum npu_edma_op */
    uint32_t width;      /* non-zero required */
    uint32_t height;     /* non-zero required */
    uint32_t src_stride; /* bytes */
    uint32_t dst_stride; /* bytes */
    uint32_t bpp;        /* bytes per pixel */
    uint32_t rotation;   /* 0, 90, 180, 270 */
    uint32_t pad[4];     /* top, bottom, left, right */
};
```

## Validation Rules

- `src_fd` and `dst_fd` must be valid DMA-BUF fds.
- `desc.op <= NPU_EDMA_BAYER_TO_RGGB`, `width > 0`, and `height > 0`.
- Protocol message: `NPU_MSG_EDMA_RUN` (passes `src_fd`, `dst_fd`, and a `memfd` carrying `struct npu_edma_desc`).

## Remaining Work

1. Verify exact sizes and field offsets of `EdmaEngine`, `edmaCmd`, and `edmaUnifyInfo` in `libapusys_edma.so`.
2. Wire `COPY`, `PAD`, `ROTATE`, and `BAYER_TO_RGGB` execution paths and remove the `NPU_ERR_BACKEND` guard.
3. Add an on-device correctness benchmark comparing EDMA rotation against CPU/Vulkan for camera preview.
