# Dynamic JSON graphs on MT6895

The daemon parses one JSON subgraph and compiles it with the Neuron C API in `libneuron_adapter_mgvi.so`. The client passes JSON text to `npu_open_graph_json()`. The maximum length is 2 MiB.

## Activation types on Redmi K50

**Use quantized UINT8 inputs and outputs for RELU, RELU6 and LOGISTIC on MT6895.** The vendor compiler can return `6` from `NeuronCompilation_finish` for FP32 activations. The daemon now checks these types before compilation. A mismatched graph returns a null session and `npu_last_error(ctx)` reports `NPU_ERR_BACKEND` (-7). The runtime does not silently quantize a floating-point graph.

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
npu_session *npu_open_graph_json(npu_ctx *ctx, const char *json, size_t len,
                                 int enable_cache);
int npu_graph_run(npu_session *sess, const int *in_fds, size_t num_in,
                  const int *out_fds, size_t num_out, uint64_t *out_exec_us);
```

Pass DMA-BUF descriptors in the order of the subgraph's input and output arrays. Close the session with `npu_close()`. See [the device tests](../tests/test_backends.c) for the numerical checks.

Graph sessions support `npu_get_info`, `npu_run` and `npu_submit` / `npu_wait`. The original `npu_graph_run` entry point uses the same queue. The returned descriptors carry the logical byte count, dimensions, dtype, scale and zero point. The JSON format does not specify a layout.

With `enable_cache != 0`, byte-identical JSON can share a compiled instance while another cache-enabled session or job still holds it. A zero flag requests a private instance. The daemon releases the compilation when its last session and job finish.

To reproduce the checks on the phone, run `test-npu /run/npu-mt6895/npu.sock --backends`. The LOGISTIC test allows a one-code rounding difference. All four activation cases matched the reference exactly on the tested K50.
