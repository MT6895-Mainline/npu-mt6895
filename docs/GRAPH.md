# Dynamic JSON Graph (`libneuron_graph_delegate.mtk.so`)

Builds and runs Neuron computation graphs directly from JSON descriptions via the `ANeuroPilotGraph_*` C API — **no `ncc-tflite` compiler and no `.tflite` FlatBuffer required**.

## Status

- `npud` successfully loads `libneuron_graph_delegate.mtk.so` (alongside `vendor.mediatek.hardware.apuware.utils@2.0.so`), resolves all `ANeuroPilotGraph_*` symbols, and calls `ANeuroPilotGraph_createFromJson`.
- `npu_open_graph_json` and `npu_graph_run` are both exposed on the client and wired to `NPU_MSG_GRAPH_OPEN` / `NPU_MSG_GRAPH_RUN`.
- Empty/invalid JSON (`"{}"`) is cleanly rejected with `NPU_ERR_BACKEND` (vendor rc `10`).
- **Pending**:
  - Reverse the exact MediaTek JsonCpp schema expected by `convertJson2Graph` and run an end-to-end inference + `enable_cache = 1` test.

## API

```c
npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
                                 int enable_cache);
int          npu_graph_run(npu_session *sess, const int *in_fds, size_t num_in,
                           const int *out_fds, size_t num_out, uint64_t *out_exec_us);
```

- `json` / `len`: UTF-8 JSON graph description, `0 < len <= 2 MiB` (`MAX_GRAPH_JSON_BYTES`), sent via `memfd`.
- `enable_cache`: non-zero calls `ANeuroPilotGraph_cacheGraph(true)` before creating the graph.
- Close with `npu_close(sess)`.

## Underlying Vendor Symbols

| Symbol | Role |
| --- | --- |
| `ANeuroPilotGraph_createFromJson` | Compile graph from JSON string |
| `ANeuroPilotGraph_cacheGraph` | Optional compilation caching toggle |
| `ANeuroPilotGraph_setInputDatas` | Bind input `(fd, size)` array |
| `ANeuroPilotGraph_setOutputDatas` | Bind output `(fd, size)` array |
| `ANeuroPilotGraph_invoke` | Execute graph |
| `ANeuroPilotGraph_free` | Release handle |

## Protocol Messages

- `NPU_MSG_GRAPH_OPEN`: `flags & 1` = `enable_cache`, `alloc_bytes = len`, 1 `memfd` carrying the JSON.
- `NPU_MSG_GRAPH_RUN`: `session_id`, `num_inputs`, `num_outputs`, and `num_inputs + num_outputs` DMA-BUF fds.
