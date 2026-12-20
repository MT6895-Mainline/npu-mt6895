# Dynamic JSON graphs on MT6895

The daemon parses one JSON subgraph and compiles it with the Neuron C API in `libneuronusdk_adapter.mtk.so.6`. The client passes JSON text to `npu_graph_compile_json()`. The maximum length is 2 MiB.

The JSON interface accepts tensor inputs and outputs. For ADD, MUL and SUB it supplies the activation scalar for no fused activation. For SOFTMAX it supplies a beta of 1. Unsupported operator attributes, embedded tensor constants, convolutions and pooling return `NPU_ERR_UNSUPPORTED` before vendor compilation. These operations require parameters the current JSON interface cannot bind. For models with weights, compile the model to DLA first.

## Activation types on Redmi K50

**Use quantized UINT8 inputs and outputs for RELU, RELU6 and LOGISTIC on MT6895.** The vendor compiler can return `6` from `NeuronCompilation_finish` for FP32 activations. The daemon now checks these types before compilation. A mismatched graph returns a null graph handle and `npu_last_error(ctx)` reports `NPU_ERR_BACKEND` (-7). The runtime does not silently quantize a floating-point graph.

The following cases ran on the K50 with shape `[1,16,16,4]`. Each activation test exercised all 256 input codes four times. The input represents `x = (code - 128) × 0.125`.

| Operator | Input type, scale, zero point | Output type, scale, zero point | CPU reference |
| --- | --- | --- | --- |
| RELU | UINT8, 0.125, 128 | UINT8, 0.125, 128 | Clamp codes below 128 to 128 |
| RELU6 | UINT8, 0.125, 128 | UINT8, 0.125, 128 | Clamp codes to [128, 176] |
| LOGISTIC (SIGMOID) | UINT8, 0.125, 128 | UINT8, 1/256, 0 | Round 256 / (1 + exp(−x)) and saturate at 255 |
| ADD followed by RELU | Two UINT8 inputs, 0.125, 128 | UINT8, 0.125, 128 | Add the dequantized values and clamp at zero |

The RELU and RELU6 scales above are tested examples. For quantized LOGISTIC use output scale `0.00390625` and zero point `0`. Input and output quantization differ for this operator. FP32 ADD, MUL and SUB also passed the on-device arithmetic tests. The runtime implements FP32 SUB as multiplication of the second operand by −1 followed by ADD.

## Minimal RELU6 graph

```json
{
  "operator_codes": [{"custom_code": "RELU6"}],
  "subgraphs": [{
    "tensors": [
      {"type": "uint8", "shape": [1,16,16,4], "scale": 0.125, "zero_point": 128},
      {"type": "uint8", "shape": [1,16,16,4], "scale": 0.125, "zero_point": 128}
    ],
    "inputs": [0],
    "outputs": [1],
    "operators": [{"opcode_index": 0, "inputs": [0], "outputs": [1]}]
  }]
}
```

The operator index selects an entry in `operator_codes`. Input and output indices select entries in `tensors`. This example has one 1024-byte input and one 1024-byte output. To run LOGISTIC, change the operator name and the second tensor's scale and zero point as specified above.

## C API

```c
npu_graph_model *graph = npu_graph_compile_json(ctx, json, len, NULL);
if (!graph)
    return npu_last_error(ctx);
npu_inference *infer = npu_graph_inference(graph);
int rc = npu_run(infer, &input_fd, 1, &output_fd, 1, NULL);
if (rc == NPU_ERR_TIMEOUT) {
    uint64_t job = npu_pending_job(infer);
    while (rc == NPU_ERR_TIMEOUT)
        rc = npu_wait(infer, job, -1, NULL);
}
npu_graph_close(graph);
return rc;
```

Pass DMA-BUF descriptors in the order of the subgraph's input and output arrays. The inference view is valid until `npu_graph_close()`. See [the device tests](../tests/test_backends.c) for the numerical checks.

Graph inference views support `npu_get_info`, `npu_run` and `npu_submit` / `npu_wait`. The returned descriptors carry the logical byte count, dimensions, dtype, scale and zero point. An optional tensor `layout` field accepts `NHWC`, `NCHW` or `FLAT`. It describes the supplied order and causes no data conversion. An omitted layout remains unknown.

Byte-identical JSON with matching options can share a compiled instance while another session or job holds it. Set `NPU_OPT_NO_CACHE` in `opts.flags` for a private instance. Use `opts.priority` for scheduling and `opts.compile_opts` for compiler hints. See [applied settings](API.md#checking-applied-settings). The daemon releases the compilation when its last session and job finish.
