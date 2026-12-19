# npu-mt6895

System-level Neuron Runtime V2 wrapper for MT6895 (`rubens`) on Linux.

## Architecture

- **`npud`** (`daemon/npud.c`, Android bionic ARM64): runs on demand inside a zero-copy private bionic namespace launched by [`glue/scripts/rubens-bionic-run`](../../glue/scripts/rubens-bionic-run). Only `npud` opens `/dev/apusys` (`CAP_SYS_RAWIO`).
- **`libnpu-mt6895`** (`lib/npu_client.c`, Debian glibc ARM64): small open C client library communicating over `SOCK_SEQPACKET` + `SCM_RIGHTS` DMA-BUF file descriptors. Clients never load Android `.so` files or touch `/dev/apusys`.
- **On-demand & zero idle footprint**: `systemd/npu-mt6895.socket` (`SocketGroup=video`, `SocketMode=0660`) activates `npud` on first connection. After `--idle-timeout` seconds with no connected clients (default `30`), `npud` releases cached models and exits, tearing down its private mount namespace and letting the kernel reclaim the 180 MiB Reviser backing pages.

## Build & Sysmod Integration

```sh
./build.sh npu-mt6895
```

Outputs are installed to `build/npu-mt6895/` (intermediates in `workspace/build/npu-mt6895/`). Packaging `kernel`/`sysmod`/`kernel-isp` via `kernel/build-kernel-img.py` stages:
- `/mnt/sysmod/glue/scripts/rubens-bionic-run` (also linked at `/usr/local/bin/rubens-bionic-run`)
- `/mnt/sysmod/glue/libexec/npu-mt6895/{npud,run-npud,npu-cli,test-npu}`
- `/mnt/sysmod/glue/lib/libnpu-mt6895.so{,.1}` and `/mnt/sysmod/glue/include/{npu_mt6895,npu_proto}.h`
- `/mnt/sysmod/glue/npu-mt6895/models.conf` (overridden by `/etc/npu-mt6895/models.conf` if present)
- `/mnt/sysmod/glue/units/npu-mt6895.{socket,service}` and `sockets.target.wants/npu-mt6895.socket`

To build standalone into a temporary directory:

```sh
work=$(mktemp -d /tmp/npu-mt6895.XXXXXXXX)
make -C src/npu-mt6895 BUILD_DIR="$work" all
```

Requirements:
- `aarch64-linux-gnu-gcc` (or pass `HOST_CC=...`) for `libnpu-mt6895`, `npu-cli`, `test-npu`.
- Android NDK (`ANDROID_NDK_HOME`, or auto-detected under `~/Android/Sdk/ndk/*`) for `npud`.

## Model Manifest

`systemd/models.conf.example` maps trusted model IDs to paths inside the bionic chroot:

```text
camera-sample /vendor/etc/camera/quantize_mtk_0.00246_1800-360620_singleinput_bs1_1285.dla
```

Clients can only open registered model IDs; client-supplied filesystem paths are rejected.

## CLI & Test

```sh
npu-cli list
npu-cli info camera-sample
npu-cli run camera-sample --zeros
test-npu /run/npu-mt6895/npu.sock camera-sample
```

`run-npud` launches `npud` via `rubens-bionic-run` with read-only `mount --bind` for the vendor libraries and model directory. No vendor `.so` files are copied to tmpfs or committed to the repository.
