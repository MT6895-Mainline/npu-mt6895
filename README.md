# npu-mt6895

On-demand Linux daemon and C client library for the MediaTek MT6895 (Dimensity 8100 / NPU 580) APUSYS stack. Exposes `/dev/apusys` over a `video`-group `SOCK_SEQPACKET` socket (`/run/npu-mt6895/npu.sock`) so Debian glibc applications can run NPU workloads without `sudo`, Android `.so` files, or direct device access.

## Backends

All vendor libraries are lazy-loaded inside `npud` (Android bionic) and mounted read-only via `mount --bind` — no vendor blobs are stored in this repo or copied to tmpfs.

| Backend | Vendor library | Client API | Notes |
| --- | --- | --- | --- |
| `.dla` models | `libneuron_runtime.5.so` | `npu_open` / `npu_run` | Zero-copy `buffer=NULL, fd>=0` (auto-fallback to `mmap` + sync if rejected) |
| `.tflite` models | `libtflite_mtk.so` | `npu_open` / `npu_run` | `ANeuroPilotTFLite` C API on Neuron/MDLA (no `ncc-tflite` needed); reports `rank`/`dims`/`dtype` |
| Camera NR stream | `libneuron_adapter_mgvi.so` | `npu_stream_open` / `npu_stream_run` | Built-in `rubens-preview-nr` (1664×1804, persistent DMA-BUFs, `boost=100`) |
| MVPU OpenCL 1.2 | `libmvpu_runtime.so` | `npu_cl_build` / `npu_cl_run` | Non-secure OpenCL path (`memfd` source, up to 8 scalar args); disable via `--disable-mvpu` |

## Layout

- `daemon/npud.c`: CLI args, socket loop, request dispatch
- `daemon/ipc.c`: `SOCK_SEQPACKET` + `SCM_RIGHTS`, DMA-BUF helpers, manifest & session registry
- `daemon/backend_{neuron,tflite,adapter,mvpu}.c`: lazy-loaded vendor backends
- `daemon/apuware_stub.c`: minimal `libapuwareutils_v2.mtk.so` shim for `.tflite` outside Android (returns empty HW config and no-op perf-lock hooks)

## Build

Requires an arm64 glibc cross compiler (`HOST_CC`) and an Android NDK (`ANDROID_NDK_HOME`, auto-detected under `~/Android/Sdk/ndk/*` and `/opt/android-ndk*`).

```sh
# Standalone
make BUILD_DIR="$(mktemp -d /tmp/npu-mt6895.XXXXXXXX)" all

# From rubens-distro parent repo (outputs to build/npu-mt6895/)
./build.sh npu-mt6895
```

Outputs: `npud`, `libapuwareutils_v2.mtk.so`, `libnpu-mt6895.so` (`.a`), `npu-cli`, `test-npu`.

## Usage

### CLI & Test

Clients only need `video` group membership (no `sudo`):

```sh
npu-cli list
npu-cli info camera-sample
npu-cli run camera-sample --zeros       # or raw input0.bin [input1.bin ...]
test-npu /run/npu-mt6895/npu.sock camera-sample
```

### C API

Link against `libnpu-mt6895` (`#include <npu_mt6895.h>`):

```c
npu_ctx *ctx = npu_connect(NULL);                        // /run/npu-mt6895/npu.sock
npu_session *s = npu_open(ctx, "camera-sample");         // registered ID only
struct npu_model_info info;
npu_get_info(s, &info);
int in_fd, out_fd;
npu_alloc_dmabuf(ctx, info.inputs[0].bytes, &in_fd);
npu_alloc_dmabuf(ctx, info.outputs[0].bytes, &out_fd);
/* fill in_fd with DMA_BUF_IOCTL_SYNC around mmap writes */
npu_run(s, &in_fd, 1, &out_fd, 1, NULL);
/* read out_fd with DMA_BUF_IOCTL_SYNC around mmap reads */
close(in_fd); close(out_fd);
npu_close(s);
npu_disconnect(ctx);
```

See `include/npu_mt6895.h` for `npu_stream_*` and `npu_cl_*`.

## Configuration

### Model Manifest (`models.conf`)

Maps trusted model IDs to absolute paths inside the bionic root (clients cannot supply paths). Format:

```text
# <model_id> <path-inside-bionic-chroot>
camera-sample /vendor/etc/camera/quantize_mtk_0.00246_1800-360620_singleinput_bs1_1285.dla
```

`run-npud` checks `$NPU_MODELS_CONF`, then `/etc/npu-mt6895/models.conf`, then `/mnt/sysmod/glue/npu-mt6895/models.conf`, and automatically bind-mounts every `/vendor/<dir>/` or host model directory referenced in the file read-only. If `/run/rubens-vendor/lib64/libapuwareutils_v2.mtk.so` is missing, it mounts the built-in shim automatically.

### `npud` Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--models <file>` | `/etc/npu-mt6895/models.conf` | Model manifest path |
| `--socket <path>` | `/run/npu-mt6895/npu.sock` | Listen path (ignored under systemd `LISTEN_FDS=1`) |
| `--group <gid>` | — | `chown` socket group in standalone mode |
| `--idle-timeout <sec>` | `30` | Exit after N idle seconds with no clients (`0` = stay running) |
| `--dma-heap <path>` | `/dev/dma_heap/system` | DMA-BUF heap device |
| `--runtime-lib <lib>` | `libneuron_runtime.5.so` | Neuron Runtime V2 library |
| `--tflite-lib <lib>` | `libtflite_mtk.so` | Neuron TFLite (`ANeuroPilotTFLite`) library |
| `--adapter-lib <lib>` | `libneuron_adapter_mgvi.so` | Neuron Adapter library |
| `--mvpu-lib <lib>` | `libmvpu_runtime.so` | MVPU OpenCL runtime library |
| `--disable-mvpu` | off | Reject `NPU_MSG_CL_BUILD` (strict `.dla`-only mode) |
| `--no-dmabuf-fd` | off | Force `mmap` + `fd=-1` copy path |

### `run-npud` Environment Variables

| Variable | Description |
| --- | --- |
| `RUBENS_BIONIC_RUN` | Path to zero-copy bionic launcher (default `/mnt/sysmod/glue/scripts/rubens-bionic-run`) |
| `NPU_MODELS_CONF` | Override `models.conf` path |
| `NPU_VENDOR_LIBS` | Space-separated override for `--vendor-lib` list |
| `NPU_ENABLE_MVPU=0` | Skip mounting MVPU vendor libraries |

## Memory & Security

- **Idle footprint**: `systemd/npu-mt6895.socket` starts `npud` on first connection; after `--idle-timeout` with no clients, `npud` releases all handles and exits, returning memory and private mounts to `0` (only the kernel driver's ~1.7 MiB fixed firmware buffers remain).
- **Isolation**: Only `npud` holds `/dev/apusys` (`CAP_SYS_RAWIO`). Client sockets use `0660 root:video`. Abrupt client disconnects release all client-owned sessions and stream buffers immediately.
- **OpenCL trade-off**: `NPU_MSG_CL_BUILD` lets `video`-group clients compile and execute OpenCL C source on MVPU. Pass `--disable-mvpu` (or `NPU_ENABLE_MVPU=0`) where only allow-listed `.dla` models should be permitted.

## License

MIT — see [LICENSE](LICENSE).
