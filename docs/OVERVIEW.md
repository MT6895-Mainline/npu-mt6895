# MT6895 NPU (APUSYS) Overview

Redmi K50 (`rubens` / Dimensity 8100 / MT6895) integrates the 5th-gen NPU 580: **MDLA 3.0 × 2** and **MVPU × 1**. The Linux driver (`mtk-apusys.ko`) and unified `npu-mt6895` runtime expose these accelerators to normal Debian glibc applications over a `video`-group Unix socket.

## Architecture

```text
Debian app (glibc, video group, no sudo)
  └─ libnpu-mt6895 / npu-cli
       │  SOCK_SEQPACKET + SCM_RIGHTS (DMA-BUF fds)
       ▼  /run/npu-mt6895/npu.sock  (root:video 0660, systemd socket activated)
npud (bionic, root / CAP_SYS_RAWIO, exclusive /dev/apusys, 30s idle exit)
  ├─ npud.c            (one ordered worker per connection, up to 32 clients)
  ├─ scheduler.c       (two workers by default and 64 shared inference slots)
  ├─ backend_neuron.c  (.dla via libneuron_runtime.5.so, zero-copy fd>=0)
  ├─ backend_tflite.c  (.tflite via libtflite_mtk.so + deep fusion / low latency / cache_dir)
  ├─ backend_mvpu.c    (MVPU OpenCL 1.2 + Batch via libmvpu_runtime.so)
  ├─ backend_graph.c   (JSON dynamic graph via libneuron_adapter_mgvi.so)
  └─ backend_edma.c    (hardware EDMA via libapusys_edma.so)
       │  Launched on demand by rubens-bionic-run
       ▼  Private mount namespace + read-only mount --bind
/dev/apusys (mtk-apusys.ko) → APU firmware → MDLA×2 / MVPU×1
```

## Key Properties

- **Privilege isolation**: `/dev/apusys` requires `CAP_SYS_RAWIO` and stays `0600 root:root`. Clients only need `video` group access to `/run/npu-mt6895/npu.sock`.
- **Zero-copy bionic runtime**: `rubens-bionic-run` mounts stock system/vendor libraries read-only with `mount --bind` into a private namespace (no copying `.so` files to tmpfs).
- **On-demand & idle reclaim**: `systemd/npu-mt6895.socket` starts `npud` on first connection; after `--idle-timeout` (default `30 s`) with no clients, `npud` exits and the kernel reclaims the **180 MiB** Reviser VLM (`15 × 12 MiB`) back to `0` (~1.7 MiB fixed firmware buffers remain).
- **Multi-opts instance caching**: Sessions share instances with matching model content, format and options. In-flight jobs keep their model alive until execution finishes. Each session owns its own completion records.
- The TFLite Neuron delegate requires `libneuron_adapter_mgvi.so` on the K50. The launcher mounts it with the other TFLite dependencies.
- **TFLite offline tuning**: Verified on `unet_bayer_fast_npu.tflite` (`40/40` nodes delegated): enabling `DEEP_FUSION | LOW_LATENCY` with `priority = NPU_PRIO_HIGH` reduced execution latency from `93.35 ms` to `42.99–44.17 ms` and wrote Neuron disk cache files under `cache_dir`.

## Hardware & Driver Notes

- **IOMMUs**: `19010000.iommu` (32-bit code domain) and `19015000.iommu` (34-bit data domain).
- **32-bit boundary fix**: MVPU protection regions encode an exclusive 32-bit end address, so `4 KiB` buffers at `0xfffff000` fail (`0x100000000` overflows). The kernel driver caps code-domain allocations below the last page.
- **MVPU OpenCL limits**: Reports `MaxWG=64`; 1D `global_work_size=65536` fails with `-63` (`CL_INVALID_GLOBAL_WORK_SIZE`), while `16384` works.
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

# Phone end-to-end client test
test-npu /run/npu-mt6895/npu.sock /opt/npu-models/unet_bayer_fast_npu.tflite
```

## IPC

The client and daemon use protocol 6 with one exact-length request and response per RPC. Both sides validate the message type and payload size. A synchronous inference uses 40 request bytes and 48 response bytes. An asynchronous submit and successful wait use 160 bytes in total. These sizes exclude ancillary FD data. Model opens return a session ID and I/O counts. Only `npu_get_info()` transfers tensor descriptors, limited to the active inputs and outputs.

## Verification Baseline (Redmi K50, 2026-12-19)

- Kernel `7.3.6-gd26ec71dfd56-dirty #30`, `CONFIG_MTK_APUSYS_MT6895=m`, `rubens-test npu` 8/8 passed.
- `npu_get_caps()` reported `backends=0x1f` for DLA, TFLite, MVPU, Graph and EDMA. DLA reported direct DMA-BUF access by default and the copy path with `--no-dmabuf-fd`.
- The TFLite delegate took all 40 nodes of `unet_bayer_fast_npu.tflite`.
- During a 3.07 s TFLite open, a second connection completed 187 capability queries with a median latency of 342 µs and a maximum of 808 µs in one run.
- Waiting from a different session or connection left the result available to the owner. Closing a session with 64 outstanding DLA jobs let another client submit once those jobs finished, while the first connection remained open. Idle exit returned the 180 MiB VLM allocation to zero.
- Pending bring-up items
  - Full `s2idle` suspend/resume retest for MVPU.

## API verification on Redmi K50, 2026-12-20

- An isolated daemon reported all five backends, two MDLA cores and 64 job slots. Five DLA submissions produced five epoll notifications. Four completed and the fifth was canceled while queued. Each result could be collected once.
- The TFLite UINT8 RELU test exposed shape `1×64×64×4`, scale `0.125` and zero point `128`. All 16,384 output codes matched the reference. The FP32 TFLite model, direct and forced-copy DLA paths, JSON graphs and EDMA operations also passed.
- The FP32 UNet and UINT8 RELU models ran with direct DMA-BUF import. UNet produced byte-identical output with direct import and forced copies for zero input.
- MVPU `vec_mix` produced zero mismatches for both a single launch and a native two-launch batch with directly imported DMA-BUFs. Writing 64 KiB into a 1 MiB allocation at offsets 0 and 8196 left all guard bytes intact. The APU watchdog interrupt count remained zero.

### Worker pool measurements

On the K50, two private instances of each model ran ten pairs of asynchronous inferences after warmup. The table gives mean wall time from submitting the first job to collecting both results. All outputs matched their serial references byte for byte.

| Model | `--workers 1` | Default (2) |
| --- | ---: | ---: |
| DLA, `quantize_mtk_0.00246_1800-360620_singleinput_bs1_1285.dla` | 92.62 ms | 60.83 ms |
| TFLite, `unet_bayer_fast_npu.tflite` | 118.89 ms | 70.57 ms |

These timings cover one run on this device. Sessions sharing a cached instance still serialize.

## Troubleshooting

```sh
uname -r && ls -l /dev/apusys
grep -E 'apu-mbox|apu-wdt' /proc/interrupts
sudo dmesg | grep -Ei 'mt6895-apusys|19010000.iommu|19015000.iommu'
sudo journalctl -u npu-mt6895.service --no-pager -n 40
```

- Missing `/dev/apusys`: verify `CONFIG_MTK_APUSYS_MT6895=m` is enabled in the booted kernel `.config` and matched with Rubens DTB/sysmod.
- Watchdog timeout: the driver locks down and retains DMA buffers to avoid corruption; save `/sys/kernel/debug/mt6895-apu-log` and reboot.
