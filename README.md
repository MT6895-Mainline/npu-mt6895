# npu-mt6895

On-demand Linux daemon and C client library for the MediaTek MT6895 (Dimensity 8100 / NPU 580) APUSYS stack. Exposes `/dev/apusys` over a `video`-group `SOCK_SEQPACKET` socket (`/run/npu-mt6895/npu.sock`) so Debian glibc applications can run NPU workloads without `sudo`, Android `.so` files, or direct device access.

## Install NeuroPilot 6

MediaTek distributes its proprietary runtime separately. Run the [installer](tools/npu-neuropilot) on the target device with internet access and review the license when prompted.

```sh
sudo npu-neuropilot enable
npu-cli caps
```

Look for `dla=1`, `graph=1` and `edma=1`. The optional MVPU service controls `mvpu_cl` separately.

## Documentation

- [Overview & Hardware Notes](docs/OVERVIEW.md) — architecture, memory reclaim, testing, troubleshooting
- [C API Reference](docs/API.md) — core API, options, capability bits, and error codes
- [MVPU OpenCL 1.2 & Batch](docs/MVPU.md) — kernel rules, limits, batching, example
- [Hardware EDMA](docs/EDMA.md) — `struct npu_edma_desc`, layouts and stride rules
- [Dynamic JSON Graph](docs/GRAPH.md) — `npu_graph_compile_json`, UINT8 activation requirements

## Backends

`npud` runs natively under Debian glibc against NeuroPilot 6 (`/opt/mtk-neuropilot/lib`). Because NeuroPilot 6 does not include MT6895 MVPU 1.0, MVPU OpenCL 1.2 is served by an optional, isolated bionic daemon (`mvpud`, launched on demand by `mvpu-mt6895.socket` + `rubens-bionic-run` on `/run/npu-mt6895/mvpu.sock`). `libnpu-mt6895` routes `npu_cl_build` / `npu_cl_run` and merges MVPU capabilities transparently when `mvpud` is enabled.

| Backend | Daemon / Library | Client API | Status |
| --- | --- | --- | --- |
| `.dla` models | `npud` / `libneuronusdk_runtime.mtk.so.6` | `npu_dla_open` / `npu_dla_open_fd` / `npu_dla_inference` / `npu_dla_close` | Working (native glibc, zero-copy `fd>=0`) |
| MVPU OpenCL 1.2 | `mvpud` (optional) / stock `libmvpu_runtime.so` | `npu_cl_build` / `npu_cl_run` / `npu_cl_release` | Isolated bionic daemon, transparent client routing |
| JSON dynamic graph | `npud` / `libneuronusdk_adapter.mtk.so.6` | `npu_graph_compile_json` / `npu_graph_inference` / `npu_graph_close` | FP32 arithmetic and UINT8 activations tested (native glibc) |
| Hardware EDMA | `npud` / `libapusys_edma.so.3` + `libapu_mdw.so.2` | `npu_edma_run` | COPY, PAD, ROTATE and Bayer conversion tested (native glibc) |

Compile TFLite files to DLA with `npu-neuropilot compile` before opening them.

DLA and Graph models own an `npu_inference` view for `npu_get_info`, `npu_run`, `npu_submit`, `npu_wait` and `npu_cancel`. MVPU kernels can run concurrently with inference through a separate socket on the same context. See [handle ownership](docs/API.md#models-and-inference-views). Rebuild applications for ABI 2 and deploy protocol 7 on both daemons.

## Layout

- Applications include `include/npu_mt6895.h`, which imports the public types in `include/npu_types.h`.
- The client library and both daemons share the private packets in `internal/npu_proto.h`.
- `daemon/npud.c`: native glibc daemon CLI args, socket loop, request dispatch
- `daemon/mvpud.c`: optional standalone bionic MVPU OpenCL daemon (`mvpu-mt6895.socket`)
- `daemon/ipc.c`: `SOCK_SEQPACKET` + `SCM_RIGHTS`, shared by both daemons
- `daemon/models.c` manages inference sessions and the model registry. `daemon/inference.c` handles DMA-BUF allocation, options and metadata.
- `daemon/job.c` runs synchronous device jobs under independent locks.
- `daemon/scheduler.c` manages admission, priority, cancellation and eventfd notification. The DLA backend submits direct DMA-BUF requests to the RuntimeV2 queue.
- `daemon/backend_{neuron,graph,edma}.c`: lazy-loaded NeuroPilot 6 backends
- `daemon/backend_mvpu.c`: stock MVPU OpenCL 1.2 + Batch backend (`mvpud`)
- `tests/test_unit.c`: scheduler and ABI tests
- `tests/test_rpc.py` exercises the host client and both daemons over real sockets with controlled Neuron and OpenCL test doubles (Linux, Python 3.8+)
- `tests/test_npu.c` and `tests/test_backends.c` cover device inference, concurrent MVPU, EDMA and Graph. Use `test-npu /run/npu-mt6895/npu.sock --backends` for EDMA and Graph only.

Use `npu-cli caps` for per-backend functions, settings, metadata and resource limits. `npu-cli info <path>` shows the tensor fields known for the model. `npu-cli run <path> --async --zeros` prints queue, transfer and execution times and the actual FD import status.

## Build & Test

Requires an arm64 glibc cross compiler (`HOST_CC`). No Android NDK is needed for `npud` and the client library; install NeuroPilot 6 into `/opt/mtk-neuropilot/` and `/etc/apusys/mt6895/nhw` with `sudo npu-neuropilot enable`. Set `ANDROID_NDK_HOME` to also build the optional bionic `mvpud` daemon (`make mvpud`).

```sh
# Host C11 and C++17 header checks, unit tests and RPC tests
make BUILD_DIR="$(mktemp -d /tmp/npu-unit.XXXXXXXX)" test

# Standalone cross build
make BUILD_DIR="$(mktemp -d /tmp/npu-mt6895.XXXXXXXX)" all

# From rubens-distro parent repo (outputs to build/npu-mt6895/)
./build.sh npu-mt6895
```

## CLI Quick Reference

```sh
npu-cli caps
npu-cli info <model_path>
npu-cli run <model_path> [--low-latency] \
    [--priority low|medium|high] [--boost 1..100] \
    [--async] --zeros | <in0.bin> ...
```

## NeuroPilot 6 Runtime (`npu-neuropilot`)

[`npu-neuropilot`](tools/npu-neuropilot) installs Neuron 6 (`neuron/6`, `ncc-tflite 6.3.3`), APUSYS MDW v2 (`mdw/android13`) and the ONNX Runtime execution provider under `/opt/mtk-neuropilot/`. It also copies `mt8188/nhw` to `/etc/apusys/mt6895/nhw`. This keeps proprietary MediaTek binaries out of distro images.

`enable`, `check` and `update` connect directly to MediaTek GitLab first and fall back to GitHub mirrors on failure. With `-p` or `--proxy`, they try the GitHub mirrors through `gh-proxy.com` first and fall back to direct GitLab access.

```sh
sudo npu-neuropilot            # interactive menu (enable / check / update / status / disable)
sudo npu-neuropilot enable     # install from MediaTek GitLab by default
npu-neuropilot check           # check all three repositories (exit 10 = update)
sudo npu-neuropilot update     # atomic update to latest upstream commits
sudo npu-neuropilot compile in.tflite out.dla   # --arch=mdla3.0 --num-mdla=2 --relax-fp32 --opt-bw --l1-size-kb=2048
npu-neuropilot run out.dla -i in.bin -o out.bin -c 20 -b 100
sudo npu-neuropilot disable    # remove /opt/mtk-neuropilot, managed nhw and /usr/local/bin wrappers
```

Verified on Redmi K50 (`unet_bayer_fast_npu.tflite`, `1×256×256×4` FP32): compiling with `--arch=mdla3.0 --num-mdla=2 --relax-fp32 --opt-bw --l1-size-kb=2048` ran in `23.80–24.05 ms`, bit-exact against unoptimized Neuron 6 (`262144/262144`, `apu-wdt=0`). It does not load stock Neuron 5 (`V212802`) `.dla` models or include `libtflite_mtk.so` / MT6895 MVPU 1.0.

## License

MIT — see [LICENSE](LICENSE).
