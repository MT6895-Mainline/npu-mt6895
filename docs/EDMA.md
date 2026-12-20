# Hardware EDMA on MT6895

`npud` uses the MediaTek descriptor generators in `libapusys_edma.so.3` and submits EDMA jobs through `libapu_mdw.so.2` (falling back to `libapu_mdw.so`). The public call is synchronous.

```c
int npu_edma_run(npu_ctx *ctx, int src_fd, int dst_fd,
                 const struct npu_edma_desc *desc, struct npu_profile *profile);
```

Use separate source and destination DMA-BUFs. Set `width` and `height` to the input dimensions in pixels. Both strides are **bytes per row**. A zero stride selects the minimum pitch for that plane. Initialize all unused fields to zero.

| Operation | Input and output |
| --- | --- |
| `NPU_EDMA_COPY` | Copy exactly `width × bpp` bytes per row, leaving destination pitch gaps untouched. `bpp` defaults to 1. |
| `NPU_EDMA_PAD` | Zero-fill borders in `pad[4]` order top, bottom, left, right. Strides must be multiples of the element size (1, 2 or 4 bytes). |
| `NPU_EDMA_ROTATE` | Clockwise degrees 0, 90, 180 or 270. Use 1, 2 or 4 bytes per pixel. At 90 and 270 degrees the output width is the input height. Zero degrees uses COPY. |
| `NPU_EDMA_BAYER_TO_RGGB` | Set `bpp` to 10 (default) or 12 **bits** per input sample. Use even dimensions and whole-byte rows. Each input row is a contiguous little-endian bitstream. Each 2×2 cell produces four 16-bit samples in row-major order. |

For Bayer conversion the minimum source pitch is `width × bits / 8` and the minimum destination pitch is `width / 2 × 8`. The destination has `height / 2` rows. The descriptor generator counts horizontal pixel pairs internally. Pass the full image width to the public API.

The daemon checks each plane through its last active byte before importing either FD. It validates the full 64-bit device address and length for both imports and the descriptor allocation before encoding 32-bit addresses. A zero address or a span crossing the 4 GiB boundary returns `NPU_ERR_SIZE` before submission. PAD and Bayer operations accept active row lengths up to 65535 bytes. Invalid dimensions, unsupported formats and insufficient capacity return an error. A failed hardware submission can leave partial output, so only use the destination after `NPU_OK`.

The daemon reuses the device descriptor allocation and command header for each operation. Full batches and short final batches use separate command buffers sized to the active descriptors. MDW tracks command buffers separately from device memory, so submission still copies the active descriptors once. Source and destination pixels stay in their original DMA-BUFs. Scratch allocations above 64 KiB and failed submissions are released immediately.

## Device verification

Run `test-npu /run/npu-mt6895/npu.sock --backends` on a K50 with the matching daemon. [The tests](../tests/test_backends.c) compare active pixels against CPU references and check the pitch gaps and the guard area after the final row. Cases include unequal strides, descriptor batches, rectangular rotations, asymmetric padding, RAW10 and RAW12.
