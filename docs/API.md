# npu-mt6895 C API

Include `<npu_mt6895.h>` from C11 or C++17 and link with `libnpu-mt6895.so` or `libnpu-mt6895.a`. The entry header includes [npu_types.h](../include/npu_types.h). Only these two headers are installed.

## Connection & Diagnostics

```c
npu_ctx    *npu_connect(const char *sock_path);     /* NULL -> NPU_DEFAULT_SOCK */
void        npu_disconnect(npu_ctx *ctx);
int         npu_get_caps(npu_ctx *ctx, struct npu_caps *out);
int         npu_last_error(const npu_ctx *ctx);     /* last operation status */
const char *npu_strerror(int err);
```

Pass NULL to `npu_connect()` to use `/run/npu-mt6895/npu.sock`. If the call returns NULL, inspect `errno`. Once connected, each operation on a context or its sessions records its status. A successful operation resets the status to `NPU_OK`. Read `npu_last_error(ctx)` immediately after a failed open or build, before another call such as `npu_close()`. Reading the status leaves it unchanged. `npu_last_error(NULL)` returns `NPU_ERR_PROTO`.

Use a separate `npu_ctx` for each concurrent request stream. Calls sharing one context must be serialized, including calls on different sessions. The daemon serves up to 32 connections independently. A blocking call on one connection leaves the listener and other connections free to handle requests.

`npu_get_caps()` reports the IPC version in `caps.proto_version` and detects available DLA, TFLite, MVPU, Graph and EDMA backends based on the device and mounted libraries. The Graph bit indicates the presence of the Neuron adapter. Each operator still has type constraints. [RELU, RELU6 and LOGISTIC require UINT8 on MT6895](GRAPH.md#activation-types-on-redmi-k50).

Use the returned limits for resource planning. All connections share the model, session and job slots. Exhausting any pool returns `NPU_ERR_LIMIT`.

| Capability | This build | What counts |
| --- | ---: | --- |
| `max_io` | 16 | Inputs and outputs each have this limit |
| `max_models` | 64 | Live DLA, TFLite and Graph instances, including those retained by unfinished jobs |
| `max_sessions` | 64 | Open sessions, including shared models and MVPU kernels |
| `max_jobs` | 64 | Queued, running and completed inference jobs with uncollected results |

## Sessions & Model Loading

```c
npu_session *npu_open(npu_ctx *ctx, const char *model_path,
                      const struct npu_open_opts *opts);     /* client-side open -> open_fd */
npu_session *npu_open_fd(npu_ctx *ctx, int model_fd, uint32_t format,
                         const struct npu_open_opts *opts);  /* AUTO/DLA/TFLITE */
npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
                                 int enable_cache);          /* Neuron C API */
int          npu_get_info(const npu_session *sess, struct npu_model_info *info);
void         npu_close(npu_session *sess);
```

### Querying the DMA-BUF path

`npu_get_info()` queries the daemon on every call. Check its return value before using the descriptors. It supports DLA, TFLite and Graph sessions. MVPU kernel sessions return `NPU_ERR_INVALID_SESSION`.

| `info.dmabuf_mode` | Meaning |
| --- | --- |
| `NPU_DMABUF_UNKNOWN` | The DLA runtime has yet to probe FD support. Query again after the first successful inference. |
| `NPU_DMABUF_DIRECT` | DLA or Graph passes the FD to the runtime. |
| `NPU_DMABUF_COPY` | TFLite or DLA uses CPU-mapped buffers. DLA also selects this path with `--no-dmabuf-fd`. |

DLA sessions share the probe result for the lifetime of the daemon. `NPU_CAP_DMABUF_DIRECT` reports whether an available backend can try direct access. Graph can still use direct access when DLA uses the copy path.

### `struct npu_open_opts`

Pass NULL for backend defaults. Otherwise zero-initialize the structure and set the desired fields. Use NUL-terminated strings. The client and daemon reject unknown flag bits, invalid enum values, boost hints above 100 and unterminated strings with `NPU_ERR_PROTO`.

| Field | Values / Meaning |
| --- | --- |
| `flags` | `NPU_OPT_DEEP_FUSION`, `NPU_OPT_LOW_LATENCY`, `NPU_OPT_DISALLOW_CPU`, `NPU_OPT_DISABLE_FP16` (FP16 for FP32 is enabled by default) |
| `accel_mode` | `NPU_ACCEL_AUTO`, `NPU_ACCEL_NEURON`, `NPU_ACCEL_CPU` |
| `priority` | `NPU_PRIO_DEFAULT` (0), `NPU_PRIO_LOW` (1), `NPU_PRIO_MEDIUM` (2), `NPU_PRIO_HIGH` (3) |
| `boost_hint` | `0` = default (`100`), `1..100` |
| `boost_duration_ms` | Optional boost duration |
| `warmup_runs` | Optional warmup executions during compile |
| `exec_timeout_ms` / `compile_timeout_ms` | Optional timeouts in milliseconds. The TFLite backend converts them to nanoseconds. |
| `max_partitions` | Optional max delegated partitions |
| `cache_dir[128]` | Optional absolute path (no `..`) for TFLite compile cache |
| `compile_opts[128]` | Optional compiler option string |

The scheduler treats default priority as medium. Backends translate API priorities to vendor QoS values internally. Passing 90, 100 or 110 to the API returns `NPU_ERR_PROTO`.

Sessions with matching model content, format and options can share a live instance across connections. The daemon releases it and removes its temporary file after both the last session and the last outstanding job finish. The client retains ownership of the model FD and its file offset is preserved.

## DMA-BUF & Inference (Sync + Async)

```c
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);
int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
            const int *out_fds, size_t num_out, uint64_t *out_exec_us);

int npu_submit(npu_session *sess, const int *in_fds, size_t num_in,
               const int *out_fds, size_t num_out, uint64_t *out_job_id);
int npu_wait(npu_session *sess, uint64_t job_id, int timeout_ms,
             uint64_t *out_exec_us);
```

- `npu_alloc_dmabuf` accepts 1 through `NPU_MAX_TENSOR_BYTES` bytes. Invalid sizes return `NPU_ERR_SIZE`. A missing output pointer returns `NPU_ERR_PROTO`.
- `npu_run` and `npu_submit` share the priority queue. Higher priorities run first. Equal priorities run in FIFO order.
- Wait on the session that submitted the job. A different connection or session receives `NPU_ERR_INVALID_SESSION` and the owner can still collect the result.
- A negative timeout waits indefinitely. Zero polls. A timeout preserves the job for a later wait. A completed result can be consumed once.
- Close discards unread results for that session. Already submitted work finishes with its own references to the model and buffers. Wait before reusing a buffer or reading the output. Disconnect applies the same cleanup to all sessions on the connection.

## Specialized Accelerators

- [MVPU OpenCL 1.2 & Batch](MVPU.md) — `npu_cl_build` / `npu_cl_run` / `npu_cl_batch_run`, limits, examples
- [Hardware EDMA](EDMA.md) — `npu_edma_run`, `struct npu_edma_desc`, layouts and stride rules
- [Dynamic JSON Graph](GRAPH.md) — `npu_open_graph_json`, UINT8 activation requirements, limits

## Error Codes (`enum npu_status`)

| Code | Value | Meaning |
| --- | ---: | --- |
| `NPU_OK` | `0` | Success |
| `NPU_ERR_PROTO` | `-1` | Invalid request / argument / version |
| `NPU_ERR_INVALID_SESSION` | `-2` | Unknown or wrong-kind session / job ID |
| `NPU_ERR_SIZE` | `-3` | Buffer size too small or too large |
| `NPU_ERR_FDS` | `-4` | Wrong fd count |
| `NPU_ERR_NOMEM` | `-5` | Allocation failed |
| `NPU_ERR_BUSY` | `-6` | Device busy |
| `NPU_ERR_BACKEND` | `-7` | Vendor backend error or unimplemented ABI |
| `NPU_ERR_LIMIT` | `-8` | Session / model / queue limit reached |
| `NPU_ERR_IO` | `-9` | Socket or memory I/O error |
| `NPU_ERR_TIMEOUT` | `-10` | Async wait timed out |
