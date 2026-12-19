# npu-mt6895

On-demand Linux daemon and C client library for the MediaTek MT6895 (Dimensity 8100 / NPU 580) APUSYS stack. Exposes `/dev/apusys` over a `video`-group `SOCK_SEQPACKET` socket (`/run/npu-mt6895/npu.sock`) so Debian glibc applications can run NPU workloads without `sudo`, Android `.so` files, or direct device access.

## Documentation

- [Overview & Hardware Notes](docs/OVERVIEW.md) — architecture, memory reclaim, testing, verification baseline, troubleshooting
- [C API Reference](docs/API.md) — core API, options, capability bits, and error codes
- [MVPU OpenCL 1.2 & Batch](docs/MVPU.md) — kernel rules, limits, batching, example
- [Hardware EDMA](docs/EDMA.md) — `struct npu_edma_desc`, layouts and stride rules
- [Dynamic JSON Graph](docs/GRAPH.md) — `npu_open_graph_json`, UINT8 activation requirements

## Backends

The launcher mounts vendor libraries read-only. The bionic daemon resolves entry points on the first capability query or when a backend is first used. It creates model instances, OpenCL contexts and EDMA sessions on demand.

| Backend | Vendor library | Client API | Status |
| --- | --- | --- | --- |
| `.dla` models | `libneuron_runtime.5.so` | `npu_open` / `npu_open_fd` / `npu_run` / `npu_submit` | Working (zero-copy `fd>=0`) |
| `.tflite` models | `libtflite_mtk.so` | `npu_open` / `npu_open_fd` / `npu_run` / `npu_submit` | Direct DMA-BUF import for fully delegated FP32 and UINT8 models, deep fusion, low latency, disk cache |
| MVPU OpenCL 1.2 | `libmvpu_runtime.so` | `npu_cl_build` / `npu_cl_run` | DMA-BUF import, byte ranges and native `clCreateBatchMTK` |
| JSON dynamic graph | `libneuron_adapter_mgvi.so` | `npu_open_graph_json` / `npu_run` / `npu_submit` | FP32 arithmetic and UINT8 activations tested |
| Hardware EDMA | `libapusys_edma.so` | `npu_edma_run` | COPY, PAD, ROTATE and Bayer conversion tested |

## Layout

- Applications include `include/npu_mt6895.h`, which imports the public types in `include/npu_types.h`.
- The client library and daemon share the private packets in `internal/npu_proto.h`.
- `daemon/npud.c`: CLI args, socket loop, request dispatch
- `daemon/ipc.c`: `SOCK_SEQPACKET` + `SCM_RIGHTS`, DMA-BUF helpers and session registry
- `daemon/scheduler.c`: two inference workers by default, per-instance serialization, priority scheduling, queued cancellation and eventfd notification
- `daemon/backend_{neuron,tflite,mvpu,graph,edma}.c`: lazy-loaded vendor backends
- `daemon/apuware_stub.c`: minimal `libapuwareutils_v2.mtk.so` shim for `.tflite` outside Android
- `tests/test_unit.c`: scheduler and ABI tests
- `tests/test_rpc.py` and `tests/mock_neuron.c` exercise the host daemon and client over a real socket with a controlled Neuron test double (Linux, Python 3.8+)
- `tests/test_npu.c` and `tests/test_backends.c` cover device inference, EDMA and Graph. Use `test-npu /run/npu-mt6895/npu.sock --backends` for EDMA and Graph only.

Use `npu-cli caps` for per-backend functions, settings, metadata and resource limits. `npu-cli info <path>` shows the tensor fields known for the model. `npu-cli run <path> --async --zeros` prints queue, transfer and execution times and the actual FD import status.

## Build & Test

Requires an arm64 glibc cross compiler (`HOST_CC`) and an Android NDK (`ANDROID_NDK_HOME`, auto-detected under `~/Android/Sdk/ndk/*` and `/opt/android-ndk*`).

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
npu-cli run <model_path> [--deep-fusion] [--low-latency] [--no-fp16] [--disallow-cpu] \
    [--priority low|medium|high] [--boost 1..100] [--warmup N] [--cache-dir /tmp/npu-mt6895] \
    [--async] --zeros | <in0.bin> ...
```

## License

MIT — see [LICENSE](LICENSE).
