# npu-mt6895 C API & Protocol (v2)

Single-header C11 API (`#include <npu_mt6895.h>`, `libnpu-mt6895.so` / `.a`) speaking `NPU_PROTO_VERSION = 2` over `/run/npu-mt6895/npu.sock` (`SOCK_SEQPACKET` + `SCM_RIGHTS`).

## Connection & Diagnostics

```c
npu_ctx    *npu_connect(const char *sock_path);     /* NULL -> NPU_DEFAULT_SOCK */
void        npu_disconnect(npu_ctx *ctx);
int         npu_get_caps(npu_ctx *ctx, struct npu_caps *out);
int         npu_last_error(const npu_ctx *ctx);     /* enum npu_status after NULL */
const char *npu_strerror(int err);
```

Use a separate `npu_ctx` for each concurrent request stream. Calls sharing one context must be serialized, including calls on different sessions. The daemon serves up to 32 connections independently. A blocking call on one connection leaves the listener and other connections free to handle requests.

`npu_get_caps` reports protocol version 2 and the available DLA, TFLite, MVPU, Graph and EDMA backends based on the device and mounted libraries. The Graph bit indicates the presence of the Neuron adapter. Each operator still has type constraints. [RELU, RELU6 and LOGISTIC require UINT8 on MT6895](GRAPH.md#activation-types-on-redmi-k50). The limits are 16 inputs, 16 outputs, 64 model instances and 64 sessions. A v1 peer receives `NPU_ERR_PROTO`. Rebuild applications with the matching v2 headers and client library when upgrading the daemon.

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

### `struct npu_open_opts`

| Field | Values / Meaning |
| --- | --- |
| `flags` | `NPU_OPT_DEEP_FUSION`, `NPU_OPT_LOW_LATENCY`, `NPU_OPT_DISALLOW_CPU`, `NPU_OPT_DISABLE_FP16` (FP16 for FP32 is enabled by default) |
| `accel_mode` | `NPU_ACCEL_AUTO`, `NPU_ACCEL_NEURON`, `NPU_ACCEL_CPU` |
| `priority` | `NPU_PRIO_DEFAULT`, `NPU_PRIO_LOW` (`90`), `NPU_PRIO_MEDIUM` (`100`), `NPU_PRIO_HIGH` (`110`) |
| `boost_hint` | `0` = default (`100`), `1..100` |
| `boost_duration_ms` | Optional boost duration |
| `warmup_runs` | Optional warmup executions during compile |
| `exec_timeout_ms` / `compile_timeout_ms` | Optional timeouts (converted to ns for Neuron) |
| `max_partitions` | Optional max delegated partitions |
| `cache_dir[128]` | Optional absolute path (no `..`) for TFLite compile cache |
| `compile_opts[128]` | Optional compiler option string |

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

- `npu_run` and `npu_submit` share one 64-slot priority queue. Equal priorities run in FIFO order. Default priority maps to medium.
- Wait on the session that submitted the job. The v2 WAIT request carries both `session_id` and `job_id`. A different connection or session receives `NPU_ERR_INVALID_SESSION` and the owner can still collect the result.
- A negative timeout waits indefinitely. Zero polls. A timeout preserves the job for a later wait. A completed result can be consumed once.
- Close discards unread results for that session. Already submitted work finishes with its own references to the model and buffers. Wait before reusing a buffer or reading the output. Disconnect applies the same cleanup to all sessions on the connection.

## Specialized Accelerators

Each specialized interface has its own document:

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
