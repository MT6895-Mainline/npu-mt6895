# npu-mt6895 C API

Include `<npu_mt6895.h>` from C11 or C++17 and link with `libnpu-mt6895.so` or `libnpu-mt6895.a`. The entry header includes [npu_types.h](../include/npu_types.h). Only these two headers are installed. This API uses `libnpu-mt6895.so.2` and IPC protocol 7. Rebuild applications and deploy the client and both daemons together. Static users link with `-pthread`.

## Connection & Diagnostics

```c
npu_ctx    *npu_connect(const char *sock_path);     /* NULL -> NPU_DEFAULT_SOCK */
void        npu_disconnect(npu_ctx *ctx);
int         npu_get_caps(npu_ctx *ctx, struct npu_caps *out);
int         npu_last_error(const npu_ctx *ctx);     /* last operation status */
const char *npu_strerror(int err);
```

Pass NULL to `npu_connect()` to use `/run/npu-mt6895/npu.sock`. If the call returns NULL, inspect `errno`. The daemon confirms admission before the first RPC. A full connection pool returns `EBUSY`, and a missing greeting times out after five seconds with `ETIMEDOUT`. Once connected, each operation on a context or its sessions records its status. A successful operation resets the status to `NPU_OK`. Read `npu_last_error(ctx)` immediately after a failed open or build, before calling another operation. Reading the status leaves it unchanged. `npu_last_error(NULL)` returns `NPU_ERR_PROTO`.

Each context has independent RPC streams for `npud` and `mvpud`. An MVPU launch can run on another thread during a blocking DLA or Graph call on the same context. Within one stream each request waits for the preceding reply. Use separate contexts for concurrent blocking calls on the same stream or to keep last-error reporting independent. Serialize access to an individual handle. Release all handles and finish all calls before disconnecting. Each daemon accepts up to 32 connections.

After an MVPU daemon restart, `npu_get_caps` and `npu_cl_build` can reconnect on the existing context. Release old kernels and rebuild them. A launch interrupted by connection loss can return `NPU_ERR_IO`. Once the connection is invalidated, old kernel IDs return `NPU_ERR_INVALID_SESSION`, even if the new daemon reuses the same numbers. Launches are never replayed automatically. DLA and Graph handles on the other stream remain valid.

The first `npu_get_caps()` resolves the required runtime functions. `caps.backends` reports the available backends. `caps.flags` is the union of their features. Inspect `caps.dla`, `caps.graph`, `caps.mvpu` and `caps.edma` individually.

| Per-backend field | How to use it |
| --- | --- |
| `flags` | Check `NPU_CAP_*` bits for execution, profiling, eventfd and cancellation. Zero means unavailable. |
| `options` | Check `NPU_OPT_*` bits before requesting settings. Availability can depend on the selected accelerator. |
| `metadata` | Check `NPU_TENSOR_*` bits for fields the runtime may report. Always inspect each tensor's own flags. |

A backend can still reject a model. For example, [RELU, RELU6 and LOGISTIC require UINT8 on MT6895](GRAPH.md#activation-types-on-redmi-k50).

Use the returned limits for resource planning. Connections to the same daemon share its slots. MVPU has its own 64 kernel slots and consumes no inference workers, models or jobs. Exhausting any pool returns `NPU_ERR_LIMIT`.

| Capability | This build | What counts |
| --- | ---: | --- |
| `max_io` | 16 | Inputs and outputs each have this limit |
| `max_models` | 64 | Live DLA and Graph instances, including those retained by unfinished jobs |
| `max_sessions` | 64 | Open DLA and Graph handles, including those sharing an instance |
| `max_jobs` | 64 | Queued, running and completed inference jobs with uncollected results |
| `max_workers` | 2 by default | Concurrent DLA and Graph inferences in the shared scheduler |

The default limit is two active inferences across DLA and Graph. Set `npud --workers N` (1–64) to change it. `npu_get_caps()` reports the limit in `max_workers`. The first inference starts one dispatch thread. The daemon adds threads as needed up to the configured limit. The vendor runtime controls placement on the two MDLA cores. EDMA serializes calls independently.

- **DLA** uses `NeuronRuntimeV2_run` for the first DMA-BUF import probe. After direct FD import succeeds, `NeuronRuntimeV2_enqueue` can accept up to two jobs per shared runtime within the global limit. The runtime has one execution thread and can queue the next request. Each job retains its own descriptors and buffers through completion. An enqueue or callback error ends that job with `NPU_ERR_BACKEND`.
- **Graph**, mapped or CPU-backed DLA transfers, and DLA libraries without `enqueue` use synchronous calls. They execute one job at a time per instance.
- **Sharing** applies across sessions and connections. Use separate output buffers for outstanding jobs. To request independent runtimes for the same model, open separate sessions with `NPU_OPT_NO_CACHE`. Private instances use additional memory and model slots.

## Models and inference views

| Owned handle | Create | Borrow an inference view | Release |
| --- | --- | --- | --- |
| `npu_dla_model *` | `npu_dla_open` or `npu_dla_open_fd` | `npu_dla_inference` | `npu_dla_close` |
| `npu_graph_model *` | `npu_graph_compile_json` | `npu_graph_inference` | `npu_graph_close` |
| `npu_cl_kernel *` | `npu_cl_build` | Use `npu_cl_run` directly | `npu_cl_release` |

The model owns its `npu_inference` view. Borrow it for tensor queries, execution, waiting and cancellation. The view expires when you close that model, even if another handle shares its compiled instance. Accessors return NULL for a null model. Every release function accepts NULL. EDMA takes a context and a transfer descriptor directly.

```c
npu_dla_model *npu_dla_open(npu_ctx *ctx, const char *path, const struct npu_open_opts *opts);
npu_dla_model *npu_dla_open_fd(npu_ctx *ctx, int fd, const struct npu_open_opts *opts);
npu_graph_model *npu_graph_compile_json(npu_ctx *ctx, const char *json, size_t len,
                                        const struct npu_open_opts *opts);
int npu_get_info(const npu_inference *infer, struct npu_model_info *info);
```

The path is opened by the client. A TFLite file returns `NPU_ERR_UNSUPPORTED`. Compile it to DLA with `npu-neuropilot compile input.tflite output.dla` before opening it.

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

The K50 NeuroPilot 6 runtime reports input and output ranks, padded sizes and dimensions, and data types when the corresponding getters succeed. An absent getter or an unrepresentable type leaves its validity bit clear. Padded dimensions describe storage. Logical shape, layout and quantization remain unknown for DLA. Graph uses the supplied JSON metadata.

### Querying the DMA-BUF path

`npu_get_info()` queries the daemon on every call. Check its return value before using the descriptors. It supports DLA and Graph sessions.

| `info.dmabuf_mode` | Meaning |
| --- | --- |
| `NPU_DMABUF_UNKNOWN` | A DLA model has yet to try FD import. Query again after the first successful inference. |
| `NPU_DMABUF_DIRECT` | DLA or Graph passes all I/O FDs to the runtime. |
| `NPU_DMABUF_COPY` | DLA uses CPU-mapped buffers. |

`NPU_CAP_DMABUF_DIRECT` means a backend can attempt FD import. Check `profile.flags & NPU_PROFILE_DIRECT` for the actual path of a particular call. All I/O arguments must use the FD path for this bit to be set. The bit describes the runtime boundary. Vendor libraries can still perform internal transfers.

DLA records the first successful path per instance. All handles sharing the instance see the same value.

Use `npud --no-dmabuf-fd` to force the copy path for DLA. Graph and EDMA always import FDs.

### `struct npu_open_opts`

Pass NULL for backend defaults. Otherwise zero-initialize the structure and set the desired fields. Use NUL-terminated strings. The client and daemon reject unknown flag bits, invalid enum values, boost hints above 100 and unterminated strings with `NPU_ERR_PROTO`.

| Field | Values / Meaning |
| --- | --- |
| `flags` | Combine `NPU_OPT_NO_CACHE` for a private instance and `NPU_OPT_LOW_LATENCY` for DLA QoS. |
| `required` | Bitmask of explicitly requested options that must take effect. |
| `priority` | `NPU_PRIO_DEFAULT` (0), `NPU_PRIO_LOW` (1), `NPU_PRIO_MEDIUM` (2), `NPU_PRIO_HIGH` (3). |
| `boost_hint` | DLA QoS hint from 1 to 100. Zero leaves the default. |
| `compile_opts[128]` | Optional NUL-terminated Graph compiler string. |

### Checking applied settings

`npu_get_info()` returns `info.options.requested`, `applied` and `ignored` as masks. Read `info.options.effective` for accepted values and scheduler priority. `vendor_priority` records the raw priority accepted by the vendor setter. The DLA runtime uses 0, 1 and 2 for low, medium and high. The Graph adapter uses 90, 100 and 110. Zero also denotes an unconfirmed vendor setting. Use `effective.priority` for scheduler priority. A successful setter confirms that the vendor accepted a hint. It does not measure the resulting clock speed or latency.

To require a setting, include its flag or the corresponding field bit (`NPU_OPT_PRIORITY`, `NPU_OPT_BOOST_HINT` or `NPU_OPT_COMPILE_OPTS`) in `required`. A required bit without a matching request returns `NPU_ERR_PROTO`. If the backend cannot apply a required setting, model creation fails with `NPU_ERR_UNSUPPORTED`.

```c
struct npu_open_opts opts = {
    .priority = NPU_PRIO_HIGH,
    .boost_hint = 80,
    .required = NPU_OPT_BOOST_HINT,
};
npu_dla_model *model = npu_dla_open(ctx, path, &opts);
if (!model)
    return npu_last_error(ctx);
npu_inference *infer = npu_dla_inference(model);
struct npu_model_info info;
int rc = npu_get_info(infer, &info);
npu_dla_close(model);
return rc;
```

| Backend | Available settings |
| --- | --- |
| All inference sessions | Scheduler priority and private instances. |
| DLA | Boost and low latency when the vendor QoS setter is available. Low latency requests the SDK turbo hint. Without an explicit boost request the setter uses 100. |
| Graph | Neuron with an optional compiler string. Priority also goes to the vendor when available. |

The scheduler treats default priority as medium. Backends translate API priorities to vendor QoS values internally. Passing 90, 100 or 110 to the API returns `NPU_ERR_PROTO`.

File models can be up to `NPU_MAX_MODEL_BYTES` (256 MiB). Sessions with matching content, format and options can share a live instance across connections. The caller owns the original FD and its file position stays unchanged. The instance retains its immutable file until the last session and job release it.

- For `npu_dla_open_fd` with a memfd sealed against writes, growth and shrinkage (`F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK`), the daemon pins the same file with its own descriptor. Reopening the same live inode with matching options skips the content scan.
- For ordinary files the daemon reads directly into a private snapshot and seals it. If a live model has matching size, format and options, the daemon first checks the content hash to avoid creating another snapshot on a hit. A miss in that case also verifies the snapshot against the lookup hash.
- The client places JSON graphs and OpenCL source in sealed memfds. The daemon maps the source read-only for parsing or compilation.

## DMA-BUF & Inference (Sync + Async)

```c
int npu_alloc_dmabuf(npu_ctx *ctx, size_t bytes, int *out_fd);
int npu_run(npu_inference *infer, const int *in_fds, size_t num_in,
            const int *out_fds, size_t num_out, struct npu_profile *profile);

uint64_t npu_pending_job(const npu_inference *infer);
int npu_submit(npu_inference *infer, const int *in_fds, size_t num_in,
               const int *out_fds, size_t num_out, uint64_t *out_job_id,
               int *out_event_fd);
int npu_cancel(npu_inference *infer, uint64_t job_id);
int npu_wait(npu_inference *infer, uint64_t job_id, int timeout_ms,
             struct npu_profile *profile);
```

- `npu_alloc_dmabuf` accepts 1 through `NPU_MAX_TENSOR_BYTES` bytes. Invalid sizes return `NPU_ERR_SIZE`. A missing output pointer returns `NPU_ERR_PROTO`.
- `npu_run` and `npu_submit` share the priority queue. Workers select the highest priority among eligible jobs, with FIFO ordering for ties. Jobs can finish out of order.
- Wait on the session that submitted the job. A different connection or session receives `NPU_ERR_INVALID_SESSION` and the owner can still collect the result.
- Zero polls. A negative timeout uses the daemon limit. Positive values are capped at that limit. A completed result can be consumed once.
- Closing the model discards unread results for its session. Already submitted work finishes with its own references to the model and buffers. Wait before reusing a buffer or reading the output. Disconnect applies the same cleanup to all sessions on the connection.

### Timeouts and recovery

`npud --job-timeout-ms N` sets the maximum queue age and the upper bound on each blocking wait, including synchronous inference. The default is 60,000 ms. Valid values are 1 through 300,000 ms. These limits apply to all inference jobs.

- `NPU_ERR_TIMEOUT` means the wait ended. **Keep the buffers untouched.** After a synchronous timeout obtain the job ID with `npu_pending_job(infer)`. Call `npu_wait` on that ID until you collect a terminal result. Another synchronous run on that session returns `NPU_ERR_BUSY` while the result is pending. For asynchronous jobs retain the original ID.
- `NPU_ERR_EXPIRED` is a terminal result. The job exceeded the queue limit before execution. It releases its references and signals any eventfd. Collect it once, just like a canceled job.
- An active job keeps its model and buffers until the synchronous call returns or the native completion callback arrives. If the job is still active 30 seconds beyond the daemon limit measured from dispatch, the watchdog terminates the daemon. All connections are lost. Discard in-flight buffers, reconnect and reopen sessions. Systemd socket activation can launch a new process. A standalone daemon must be restarted by its supervisor.
- SIGTERM and SIGINT allow five seconds to drain before forced shutdown. This is a process-level fallback. It cannot guarantee recovery from an uninterruptible kernel or firmware fault.

### Completion and cancellation

Pass NULL for `out_event_fd` to use `npu_wait` alone. Otherwise the daemon returns a caller-owned nonblocking eventfd with close-on-exec. Register it with `EPOLLIN`. Completion signals once after buffer cleanup, including backend failure or cancellation. Reading the counter and collecting the job result are independent. Close the descriptor when finished. Never write to it or change its blocking mode. Use a bounded poll and check the connection if the daemon might exit before signaling.

```c
uint64_t id;
int fd;
int rc = npu_submit(infer, inputs, ni, outputs, no, &id, &fd);
if (rc != NPU_OK)
    return rc;
struct pollfd event = { .fd = fd, .events = POLLIN };
struct npu_profile profile;
for (;;) {
    int ready = poll(&event, 1, 1000);
    if (ready < 0 && errno == EINTR)
        continue;
    rc = npu_wait(infer, id, ready < 0 ? -1 : 0, &profile);
    if (rc != NPU_ERR_TIMEOUT)
        break;
}
close(fd);
return rc;
```

Cancel from the submitting session. A successful `npu_cancel` prevents the queued job from running, releases its resources and signals the eventfd. Collect the final `NPU_ERR_CANCELED` result with `npu_wait` to free its slot. Cancellation returns `NPU_ERR_BUSY` once dispatch starts, including while a job waits inside the vendor queue. With `--workers 1`, subsequent jobs stay cancelable until the active job finishes. Finished jobs return `NPU_ERR_ALREADY_DONE` and retain their results. Closing a model detaches outstanding work. An eventfd remains usable as a completion signal after detach.

### Profiling

Pass a `struct npu_profile *` to `npu_run`, `npu_wait`, `npu_cl_run` or `npu_edma_run`, or NULL to discard timing. Read the profile only on success. These are daemon-side monotonic wall times in microseconds. Check `profile.flags` for the corresponding `NPU_PROFILE_QUEUE`, `NPU_PROFILE_TRANSFER` and `NPU_PROFILE_EXEC` bits. A valid zero can indicate direct access or a sub-microsecond interval. Use `NPU_PROFILE_DIRECT` to distinguish FD import from a fast copy.

| Backend | `queue_us` | `transfer_us` | `exec_us` |
| --- | --- | --- | --- |
| DLA | Scheduler wait | CPU synchronization on the fallback path | Time from enqueue to callback, including native queue wait, or the sum of synchronous run attempts during probing and fallback |
| Graph | Scheduler wait | Zero for FD binding | Compute |
| MVPU | MVPU device lock wait | Staged transfers and CPU synchronization | Complete kernel or batch |
| EDMA | Backend lock wait | Zero for direct imports | Sum of device command runs, including the requested copy or transform |

Socket I/O, model loading, memory mapping, argument binding, command construction and batch finalization are outside these three intervals. Measure end-to-end latency at the caller when those costs matter. A wait timeout preserves the job for a later wait.

## Specialized Accelerators

- [MVPU OpenCL](MVPU.md) — `npu_cl_build`, `npu_cl_run` and `npu_cl_release`
- [Hardware EDMA](EDMA.md) — `npu_edma_run`, `struct npu_edma_desc`, layouts and stride rules
- [Dynamic JSON Graph](GRAPH.md) — `npu_graph_compile_json`, UINT8 activation requirements, limits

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
