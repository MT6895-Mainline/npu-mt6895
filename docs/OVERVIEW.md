# MT6895 NPU (APUSYS) Overview

## Install NeuroPilot 6

MediaTek distributes its proprietary runtime separately. Run the [installer](../tools/npu-neuropilot) on the target device with internet access and review the license when prompted.

```sh
sudo npu-neuropilot enable  # Direct from MediaTek GitLab by default
# To try the GitHub mirrors through gh-proxy.com first, use
# sudo npu-neuropilot enable -p
npu-cli caps
```

Look for `dla=1`, `graph=1` and `edma=1`. The optional MVPU service controls `mvpu_cl` separately.

## Hardware

Redmi K50 (`rubens` / Dimensity 8100 / MT6895) integrates the 5th-gen NPU 580: **MDLA 3.0 × 2** and **MVPU × 1**. The Linux driver (`mtk-apusys.ko`) and unified `npu-mt6895` runtime expose MDLA 3.0, JSON dynamic graphs and EDMA to normal Debian glibc applications over a `video`-group Unix socket using the native **NeuroPilot 6** stack (`/opt/mtk-neuropilot/lib`).

(MT6895 MVPU 1.0 is not shipped in NeuroPilot 6. It is provided by an optional, isolated bionic daemon `mvpud` on `/run/npu-mt6895/mvpu.sock` using the stock `libmvpu_runtime.so` stack, activated on demand by `mvpu-mt6895.socket` and transparently routed by `libnpu-mt6895`.)

## Architecture

```text
Debian app (glibc, video group, no sudo)
  └─ libnpu-mt6895 / npu-cli  (transparently routes npu_cl_* to mvpud)
       ├─ SOCK_SEQPACKET + SCM_RIGHTS ──► /run/npu-mt6895/npu.sock  (npu-mt6895.socket)
       │    npud (native aarch64 glibc, NeuroPilot 6, 30s idle exit)
       │      ├─ backend_neuron.c  (.dla via libneuronusdk_runtime.mtk.so.6, zero-copy fd>=0)
       │      ├─ backend_graph.c   (JSON dynamic graph via libneuronusdk_adapter.mtk.so.6)
       │      └─ backend_edma.c    (hardware EDMA via libapusys_edma.so.3 + libapu_mdw.so.2)
       │
       └─ SOCK_SEQPACKET + SCM_RIGHTS ──► /run/npu-mt6895/mvpu.sock (mvpu-mt6895.socket, optional)
            mvpud (bionic via rubens-bionic-run, 30s idle exit)
              └─ backend_mvpu.c    (stock libmvpu_runtime.so OpenCL 1.2 + Batch)
       ▼
/dev/apusys (mtk-apusys.ko) → APU firmware → MDLA×2 / EDMA / MVPU×1
```

DLA and Graph models expose borrowed inference views. Both use the same bounded job table in `npud`. After probing direct DMA-BUF import, the DLA backend can submit up to two requests per instance to the native RuntimeV2 queue. Completion callbacks record results. Daemon threads release buffers and model references before notifying clients. Graph and synchronous DLA paths run one job at a time per instance.

EDMA uses a separate device lock. OpenCL kernels execute in `mvpud` with a separate socket and device lock. MVPU remains available even when all inference slots are occupied.

## Key Properties

- **Privilege isolation**: `/dev/apusys` requires `CAP_SYS_RAWIO` and stays `0600 root:root`. Clients only need `video` group access to `/run/npu-mt6895/npu.sock`.
- **Native glibc runtime**: `npud` runs directly against the NeuroPilot 6 libraries installed under `/opt/mtk-neuropilot/lib` by `npu-neuropilot` (no Android NDK or bionic container required).
- **On-demand & idle reclaim**: `systemd/npu-mt6895.socket` starts `npud` on first connection; after `--idle-timeout` (default `30 s`) with no clients, `npud` exits and the kernel reclaims the **180 MiB** Reviser VLM (`15 × 12 MiB`) back to `0` (~1.7 MiB fixed firmware buffers remain).
- **Multi-opts instance caching**: Sessions share instances with matching model content, format and options. In-flight jobs keep their model alive until execution finishes. Each session owns its own completion records.

## Hardware & Driver Notes

- **IOMMUs**: `19010000.iommu` (32-bit code domain) and `19015000.iommu` (34-bit data domain).
- **32-bit boundary fix**: Protection regions encode an exclusive 32-bit end address, so `4 KiB` buffers at `0xfffff000` fail (`0x100000000` overflows). The kernel driver caps code-domain allocations below the last page.
- **Kernel config**: Requires `CONFIG_MTK_APUSYS_MT6895=m` and `CONFIG_MTK_IOMMU_MT6895=y`.

## Testing

```sh
# Host unit tests (ABI, FNV-1a hashing, priority scheduler, timeout, drain)
make -C src/npu-mt6895 BUILD_DIR="$(mktemp -d /tmp/npu-unit.XXXXXXXX)" test

# Phone read-only health check
sudo rubens-test npu
cat /sys/bus/platform/devices/1901[05]000.iommu/power/runtime_status
sudo cat /sys/kernel/debug/mt6895-apu-vlm-bytes

# Graph and EDMA numerical tests without a model file
test-npu /run/npu-mt6895/npu.sock --backends

# End-to-end inference, concurrent MVPU when available, Graph and EDMA
sudo npu-neuropilot compile /opt/npu-models/unet_bayer_fast_npu.tflite /tmp/unet.dla
test-npu /run/npu-mt6895/npu.sock /tmp/unet.dla
```

## IPC

The client and both daemons use protocol 7 with one exact-length request and response per RPC. Both sides validate the message type and payload size. A synchronous inference uses 40 request bytes and 48 response bytes. An asynchronous submit and successful wait use 160 bytes in total. These sizes exclude ancillary FD data. Model opens return a session ID and I/O counts. OpenCL builds return only the kernel ID. Only `npu_get_info()` transfers tensor descriptors, limited to the active inputs and outputs.

## Troubleshooting

```sh
uname -r && ls -l /dev/apusys
grep -E 'apu-mbox|apu-wdt' /proc/interrupts
sudo dmesg | grep -Ei 'mt6895-apusys|19010000.iommu|19015000.iommu'
sudo journalctl -u npu-mt6895.service --no-pager -n 40
```

- Missing `/dev/apusys`: verify `CONFIG_MTK_APUSYS_MT6895=m` is enabled in the booted kernel `.config` and matched with Rubens DTB/sysmod.
- Watchdog timeout: the driver locks down and retains DMA buffers to avoid corruption; save `/sys/kernel/debug/mt6895-apu-log` and reboot.
