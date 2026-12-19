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

Pass NULL to `npu_connect()` to use `/run/npu-mt6895/npu.sock`. If the call returns NULL, inspect `errno`. The daemon confirms admission before the first RPC. A full connection pool returns `EBUSY`, and a missing greeting times out after five seconds with `ETIMEDOUT`. Once connected, each operation on a context or its sessions records its status. A successful operation resets the status to `NPU_OK`. Read `npu_last_error(ctx)` immediately after a failed open or build, before another call such as `npu_close()`. Reading the status leaves it unchanged. `npu_last_error(NULL)` returns `NPU_ERR_PROTO`.

Use a separate `npu_ctx` for each concurrent request stream. Calls sharing one context must be serialized, including calls on different sessions. The daemon serves up to 32 connections independently. A blocking call on one connection leaves the listener and other connections free to handle requests.

The first `npu_get_caps()` resolves the required vendor functions. `caps.backends` reports the available backends. `caps.flags` is the union of their features. Inspect `caps.dla`, `caps.tflite`, `caps.graph`, `caps.mvpu` and `caps.edma` individually.

| Per-backend field | How to use it |
| --- | --- |
| `flags` | Check `NPU_CAP_*` bits for execution, profiling, eventfd, cancellation and native MVPU Batch. Zero means unavailable. |
| `options` | Check `NPU_OPT_*` bits before requesting settings. Availability can depend on the selected accelerator. |
| `metadata` | Check `NPU_TENSOR_*` bits for fields the runtime may report. Always inspect each tensor's own flags. |

MVPU discovery checks the device and all five Batch symbols. `max_wg_size` is zero if the device query fails. A backend can still reject a model. For example, [RELU, RELU6 and LOGISTIC require UINT8 on MT6895](GRAPH.md#activation-types-on-redmi-k50).

Use the returned limits for resource planning. All connections share the model, session and job slots. Exhausting any pool returns `NPU_ERR_LIMIT`.

| Capability | This build | What counts |
| --- | ---: | --- |
| `max_io` | 16 | Inputs and outputs each have this limit |
| `max_models` | 64 | Live DLA, TFLite and Graph instances, including those retained by unfinished jobs |
| `max_sessions` | 64 | Open sessions, including shared models and MVPU kernels |
| `max_jobs` | 64 | Queued, running and completed inference jobs with uncollected results |
| `max_workers` | 2 by default | Concurrent DLA, TFLite and Graph inferences in the shared scheduler |

The daemon starts two inference workers by default. Set `npud --workers N` (1–64) to change the pool size. `npu_get_caps()` reports the configured count in `max_workers`. The vendor runtime controls placement on the two MDLA cores. MVPU and EDMA serialize calls independently.

Workers can run different model instances concurrently. Jobs sharing a model instance execute one at a time, including across sessions and connections. A job waiting for its instance stays queued and cancelable. The worker can pick another eligible job. To run the same model concurrently, open separate sessions with `NPU_OPT_NO_CACHE`, provide separate output buffers and submit to both before waiting. Private instances use additional memory and model slots.

## Sessions & Model Loading

```c
npu_session *npu_open(npu_ctx *ctx, const char *model_path,
                      const struct npu_open_opts *opts);     /* client-side open -> open_fd */
npu_session *npu_open_fd(npu_ctx *ctx, int model_fd, uint32_t format,
                         const struct npu_open_opts *opts);  /* AUTO/DLA/TFLITE */
npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
                                 const struct npu_open_opts *opts);
int          npu_get_info(const npu_session *sess, struct npu_model_info *info);
void         npu_close(npu_session *sess);
```

### Tensor metadata

`info.backend` identifies the model backend. Each input or output has a logical I/O size in `bytes`. Use `npu_tensor_storage_bytes(&desc)` when allocating the DMA-BUF. It takes the larger of the logical size and any known padded size. Both inputs and outputs must satisfy that capacity. The logical tensor length passed to the vendor remains `bytes`. Read the other fields only when their bit is set in `tensor.flags`.

| Bit | Fields |
| --- | --- |
| `NPU_TENSOR_RANK` | `rank` |
| `NPU_TENSOR_SHAPE` | Logical dimensions in `dims[0..rank)` |
| `NPU_TENSOR_PADDED_SHAPE` | Storage dimensions in `padded_dims[0..rank)` |
| `NPU_TENSOR_PADDED_BYTES` | Storage size in `padded_bytes` |
| `NPU_TENSOR_DTYPE` | `dtype` as `NPU_DTYPE_*` |
| `NPU_TENSOR_LAYOUT` | Explicit `layout` as `NPU_LAYOUT_*` |
| `NPU_TENSOR_QUANTIZATION` | Per-tensor `scale` and `zero_point`, including zero. Real value = (code − zero_point) × scale. |

The K50 DLA library provides separate logical and padded sizes. It exposes an input rank and padded dimensions but lacks an output rank and reliable dtype, quantization and layout getters. Those fields remain unknown. TFLite reports shape and dtype through the runtime. The daemon reads scalar scale and zero point for the first subgraph's I/O from the [TFLite schema](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/mlir/lite/schema/schema.fbs). Per-axis quantization leaves the scalar bit clear. Graph uses the supplied JSON metadata.

### Querying the DMA-BUF path

`npu_get_info()` queries the daemon on every call. Check its return value before using the descriptors. It supports DLA, TFLite and Graph sessions. MVPU kernel sessions return `NPU_ERR_INVALID_SESSION`.

| `info.dmabuf_mode` | Meaning |
| --- | --- |
| `NPU_DMABUF_UNKNOWN` | A DLA or TFLite model has yet to try FD import. Query again after the first successful inference. |
| `NPU_DMABUF_DIRECT` | DLA, TFLite or Graph passes all I/O FDs to the runtime. |
| `NPU_DMABUF_COPY` | TFLite or DLA uses CPU-mapped buffers. |

`NPU_CAP_DMABUF_DIRECT` means a backend can attempt FD import. Check `profile.flags & NPU_PROFILE_DIRECT` for the actual path of a particular call. All I/O arguments must use the FD path for this bit to be set. The bit describes the runtime boundary. Vendor libraries can still perform internal transfers.

DLA records the first successful path per instance. TFLite reports the most recent successful path and checks each new set of buffers. All sessions sharing the instance see the same value. The K50 Neuron delegate can import distinct DMA-BUFs for static FP32 and UINT8 I/O when a single delegated partition handles the entire model. Other cases use the interpreter copy path, including CPU execution, partial delegation and aliased buffers. An import failure falls back before invocation. A failed invocation returns an error without retrying inference.

The TFLite and MVPU extensions require a matching vendor library build ID. Unknown builds use the copy path. Use `npud --no-dmabuf-fd` to force the copy path for DLA, TFLite and MVPU. Graph and EDMA always import FDs.

### `struct npu_open_opts`

Pass NULL for backend defaults. Otherwise zero-initialize the structure and set the desired fields. Use NUL-terminated strings. The client and daemon reject unknown flag bits, invalid enum values, boost hints above 100 and unterminated strings with `NPU_ERR_PROTO`.

| Field | Values / Meaning |
| --- | --- |
| `flags` | `NPU_OPT_DEEP_FUSION`, `NPU_OPT_LOW_LATENCY`, `NPU_OPT_DISALLOW_CPU`, `NPU_OPT_DISABLE_FP16` (FP16 for FP32 is enabled by default), `NPU_OPT_NO_CACHE` (private live instance) |
| `required` | Bitmask of explicitly requested options that must take effect |
| `accel_mode` | `NPU_ACCEL_AUTO`, `NPU_ACCEL_NEURON`, `NPU_ACCEL_CPU` |
| `priority` | `NPU_PRIO_DEFAULT` (0), `NPU_PRIO_LOW` (1), `NPU_PRIO_MEDIUM` (2), `NPU_PRIO_HIGH` (3) |
| `boost_hint` | `0` = default (`100`), `1..100` |
| `boost_duration_ms` | 0 through 60,000 ms |
| `warmup_runs` | 0 through 32 warmup executions |
| `exec_timeout_ms` / `compile_timeout_ms` | Up to 60,000 ms for execution and 300,000 ms for compilation. Zero leaves the vendor default. TFLite converts milliseconds to nanoseconds. |
| `max_partitions` | 0 through 1024 delegated partitions |
| `cache_dir[128]` | Empty or `NPU_CACHE_DIR` (`/tmp/npu-mt6895` in the private bionic root). The daemon requires a private directory it owns and rejects symlinks. |
| `compile_opts[128]` | Optional compiler option string |

### Checking applied settings

`npu_get_info()` returns `info.options.requested`, `applied` and `ignored` as masks. Read `info.options.effective` for accepted values and the selected accelerator and scheduler priority. `vendor_priority` is zero when no vendor priority was confirmed. A setter returning success confirms that the runtime accepted a setting. It cannot guarantee performance or the execution device of every operator.

Explicit accelerator selection, `DISALLOW_CPU`, `DISABLE_FP16` and nonzero timeouts are mandatory. Add other settings to `required` to make them mandatory. An unavailable or rejected mandatory setting fails open with `NPU_ERR_UNSUPPORTED`. A required bit with no matching request or CPU mode combined with `DISALLOW_CPU` returns `NPU_ERR_PROTO`.

```c
struct npu_open_opts opts = {
    .priority = NPU_PRIO_HIGH,
    .boost_hint = 80,
    .required = NPU_OPT_BOOST_HINT,
};
npu_session *s = npu_open(ctx, path, &opts);
if (!s)
    return npu_last_error(ctx);
```

| Backend | Available settings |
| --- | --- |
| All inference sessions | Scheduler priority, accelerator selection and private instances. AUTO selects Neuron. |
| DLA | Native execution satisfies `DISALLOW_CPU`. QoS can set boost and low latency. The vendor deadline lacks verified timeout semantics, so an execution timeout is rejected. |
| TFLite | CPU mode or Neuron. In Neuron mode, supported setters control fusion, latency, FP16, boost, warmup, timeouts, partitions, disk cache and compiler options. The NNAPI-only CPU switch cannot guarantee full Neuron delegation, so `DISALLOW_CPU` is rejected. |
| Graph | Neuron with an optional compiler string. Priority also goes to the vendor when available. |

The scheduler treats default priority as medium. Backends translate API priorities to vendor QoS values internally. Passing 90, 100 or 110 to the API returns `NPU_ERR_PROTO`.

File models can be up to `NPU_MAX_MODEL_BYTES` (256 MiB). Sessions with matching content, format and options can share a live instance across connections. The caller owns the original FD and its file position stays unchanged. The instance retains its immutable file until the last session and job release it.

- For `npu_open_fd` with a memfd sealed against writes, growth and shrinkage (`F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK`), the daemon retains the received FD directly. Reopening the same live inode with matching options skips the content scan.
- For ordinary files the daemon reads directly into a private snapshot and seals it. If a live model has matching size, format and options, the daemon first checks the content hash to avoid creating another snapshot on a hit. A miss in that case also verifies the snapshot against the lookup hash.
- The client places JSON graphs and OpenCL source in sealed memfds. The daemon maps the source read-only for parsing or compilation.

## DMA-BUF & Inference (Sync + Async)

```c
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);
int npu_run(npu_session *sess, const int *in_fds, size_t num_in,
            const int *out_fds, size_t num_out, struct npu_profile *profile);

uint64_t npu_pending_job(const npu_session *sess);
int npu_submit(npu_session *sess, const int *in_fds, size_t num_in,
               const int *out_fds, size_t num_out, uint64_t *out_job_id,
               int *out_event_fd);
int npu_cancel(npu_session *sess, uint64_t job_id);
int npu_wait(npu_session *sess, uint64_t job_id, int timeout_ms,
             struct npu_profile *profile);
```

- `npu_alloc_dmabuf` accepts 1 through `NPU_MAX_TENSOR_BYTES` bytes. Invalid sizes return `NPU_ERR_SIZE`. A missing output pointer returns `NPU_ERR_PROTO`.
- `npu_run` and `npu_submit` share the priority queue. Workers select the highest priority among eligible jobs, with FIFO ordering for ties. Jobs can finish out of order.
- Wait on the session that submitted the job. A different connection or session receives `NPU_ERR_INVALID_SESSION` and the owner can still collect the result.
- Zero polls. A negative timeout uses the daemon limit. Positive values are capped at that limit. A completed result can be consumed once.
- Close discards unread results for that session. Already submitted work finishes with its own references to the model and buffers. Wait before reusing a buffer or reading the output. Disconnect applies the same cleanup to all sessions on the connection.

### Timeouts and recovery

`npud --job-timeout-ms N` sets the maximum queue age and the upper bound on each blocking wait, including synchronous inference. The default is 60,000 ms. Valid values are 1 through 300,000 ms. These are daemon limits independent of vendor options.

- `NPU_ERR_TIMEOUT` means the wait ended. **Keep the buffers untouched.** After a synchronous timeout obtain the job ID with `npu_pending_job(sess)`. Call `npu_wait` on that ID until you collect a terminal result. Another synchronous run on that session returns `NPU_ERR_BUSY` while the result is pending. For asynchronous jobs retain the original ID.
- `NPU_ERR_EXPIRED` is a terminal result. The job exceeded the queue limit before execution. It releases its references and signals any eventfd. Collect it once, just like a canceled job.
- A running vendor call keeps its model, buffers and worker until it returns. If it still has not returned 30 seconds beyond the daemon limit measured from execution start, the watchdog terminates the daemon. All connections are lost. Discard in-flight buffers, reconnect and reopen sessions. Systemd socket activation can launch a new process. A standalone daemon must be restarted by its supervisor.
- SIGTERM and SIGINT allow five seconds to drain before forced shutdown. This is a process-level fallback. It cannot guarantee recovery from an uninterruptible kernel or firmware fault.

### Completion and cancellation

Pass NULL for `out_event_fd` to use `npu_wait` alone. Otherwise the daemon returns a caller-owned nonblocking eventfd with close-on-exec. Register it with `EPOLLIN`. Completion signals once after buffer cleanup, including backend failure or cancellation. Reading the counter and collecting the job result are independent. Close the descriptor when finished. Never write to it or change its blocking mode. Use a bounded poll and check the connection if the daemon might exit before signaling.

```c
uint64_t id;
int fd;
int rc = npu_submit(s, inputs, ni, outputs, no, &id, &fd);
if (rc != NPU_OK)
    return rc;
struct pollfd event = { .fd = fd, .events = POLLIN };
struct npu_profile profile;
for (;;) {
    int ready = poll(&event, 1, 1000);
    if (ready < 0 && errno == EINTR)
        continue;
    rc = npu_wait(s, id, ready < 0 ? -1 : 0, &profile);
    if (rc != NPU_ERR_TIMEOUT)
        break;
}
close(fd);
return rc;
```

Cancel from the submitting session. A successful `npu_cancel` prevents the queued job from running, releases its resources and signals the eventfd. Collect the final `NPU_ERR_CANCELED` result with `npu_wait` to free its slot. Running jobs return `NPU_ERR_BUSY` and keep executing. Finished jobs return `NPU_ERR_ALREADY_DONE` and retain their results. Closing a session detaches outstanding work. An eventfd remains usable as a completion signal after detach.

### Profiling

Pass a `struct npu_profile *` to `npu_run`, `npu_wait`, `npu_cl_run` or `npu_edma_run`, or NULL to discard timing. Read the profile only on success. These are daemon-side monotonic wall times in microseconds. Check `profile.flags` for the corresponding `NPU_PROFILE_QUEUE`, `NPU_PROFILE_TRANSFER` and `NPU_PROFILE_EXEC` bits. A valid zero can indicate direct access or a sub-microsecond interval. Use `NPU_PROFILE_DIRECT` to distinguish FD import from a fast copy.

| Backend | `queue_us` | `transfer_us` | `exec_us` |
| --- | --- | --- | --- |
| DLA | Scheduler wait | CPU synchronization on the fallback path | All vendor run attempts, including initial probing |
| TFLite | Scheduler wait | Zero for direct import, otherwise input and output copies with CPU synchronization | Invoke |
| Graph | Scheduler wait | Zero for FD binding | Compute |
| MVPU | Backend lock wait | Blocking uploads and readbacks for staged arguments | Enqueue through finish for the entire launch or batch |
| EDMA | Backend lock wait | Zero for direct imports | Sum of device command runs, including the requested copy or transform |

Socket I/O, model loading, memory mapping, argument binding, command construction and batch finalization are outside these three intervals. Measure end-to-end latency at the caller when those costs matter. A wait timeout preserves the job for a later wait.

## Specialized Accelerators

- [MVPU OpenCL 1.2 & Batch](MVPU.md) — `npu_cl_build` / `npu_cl_run`, limits, examples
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
| `NPU_ERR_BUSY` | `-6` | Job already running |
| `NPU_ERR_BACKEND` | `-7` | Vendor backend error or unimplemented ABI |
| `NPU_ERR_LIMIT` | `-8` | Session / model / queue limit reached |
| `NPU_ERR_IO` | `-9` | Socket or memory I/O error |
| `NPU_ERR_TIMEOUT` | `-10` | Wait timed out, job still outstanding |
| `NPU_ERR_UNSUPPORTED` | `-11` | Required option or feature unavailable |
| `NPU_ERR_CANCELED` | `-12` | Collected result of a canceled job |
| `NPU_ERR_ALREADY_DONE` | `-13` | Tried to cancel a finished job |
| `NPU_ERR_EXPIRED` | `-14` | Job exceeded the queue limit before execution |
