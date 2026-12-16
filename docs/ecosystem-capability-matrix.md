# YSCV capability matrix

<!-- Updated for YSCV 0.3.0 by @enthropy7, 2026-12-16. -->

Use this page to choose a crate and identify what to test on the target
device. For changes in 0.3.0, see the [migration notes](api-stability.md#migrating-from-020).

## Inference and numerical operations

| Task | Entry point | What to check |
|---|---|---|
| Start a CPU application | [`yscv::prelude`](../crates/yscv/README.md) | Import image, video and detection APIs from their own crates. |
| Load and run ONNX | [`OnnxLoader` and `OnnxRunner`](onnx-inference.md) | Check names, shapes, data types, opset and operator attributes against a known input and output. |
| Check operator support | [CPU dispatch](../crates/yscv-onnx/src/runner/dispatch.rs) | The count of dispatch entries does not establish full coverage of an opset. Check the relevant operator implementation and tests. |
| Investigate QDQ rounding | [CPU reduction order](feature-flags.md#yscv_qdq_ordered) | Compare intermediate values, raw outputs and selected detections with the same input and quantization parameters. |
| Edit or quantize a model | [`yscv-onnx`](../crates/yscv-onnx/README.md) | Edit the decoded model and build another executable. Validate quantized outputs against a floating-point reference. |
| Run a decoder with cached keys and values | [KV cache](../crates/yscv-onnx/src/runner/kv_cache.rs) and [LLM benchmark](../apps/llm-bench/README.md) | Match the export's cache names and shapes. Measure prefill and token generation separately. |
| Create and transform tensors | [`yscv-tensor`](../crates/yscv-tensor/README.md) | Verify layout, strides and broadcast dimensions. Reshaping alone preserves element order. |
| Use matrix, convolution, attention or spline kernels | [`yscv-kernels`](../crates/yscv-kernels/README.md) | Check CPU dispatch and input dimensions. `KanLinear` supports cubic splines on a uniform grid for inference. |
| Tune parallel execution | [`yscv-cpu`](../crates/yscv-cpu/README.md) and [`yscv-threadpool`](../crates/yscv-threadpool/README.md) | Measure the intended number of sessions and application threads. A larger pool can increase latency. |

## Images, detection and video

| Task | Entry point | What to check |
|---|---|---|
| Decode, resize and transform images | [`yscv-imgproc`](../crates/yscv-imgproc/README.md) | Match channel order, pixel range and tensor layout to the model. |
| Decode YOLO outputs, apply NMS or extract regions | [`yscv-detect`](../crates/yscv-detect/README.md) | Check output layout and undo letterboxing. Enable `onnx` to run the model through the detection helpers. |
| Read video files or camera frames | [`yscv-video`](video-pipeline.md) | Test the actual container, codec profile, bit depth and frame types. Camera capture needs `native-camera`. |
| Decode AV1 | [Codec coverage](../crates/yscv-video/README.md#capabilities) | The software path supports a subset of lossless key frames. The hardware path requires a compatible NVDEC device. |
| Encode H.264 on Rockchip | [`yscv-video-mpp`](../crates/yscv-video-mpp/README.md) | Enable `mpp` on 64-bit Linux. Verify NV12 DMA-BUF input, the MPP library and the encoded stream on the board. |

## Optional inference backends

| Backend | Configuration | Validation |
|---|---|---|
| BLAS | [Accelerate or OpenBLAS](feature-flags.md#backend-features) | Compare with the default CPU path at the same batch size and thread count. |
| wgpu | [`gpu`](gpu-backend-guide.md) | Confirm adapter selection, operator coverage, precision and end-to-end latency including transfers. |
| Metal and MPSGraph | [`metal-backend`](mpsgraph-guide.md) on macOS | Compile the target input shapes and compare all named outputs with CPU results. |
| Rockchip RKNN | [`rknn`](edge-deployment.md) | Use a compatible converted model and device runtime. Check the API subset supported by the board. |

## Verification

Run the [quickstart](../QUICKSTART.md) for a model-free smoke test. Use
[the examples](../examples/README.md) with representative inputs and
[the release checklist](api-stability.md#release-checklist) for workspace
checks. When changing coverage, update the relevant row, link the test
or runnable example and record any target-specific limits.
