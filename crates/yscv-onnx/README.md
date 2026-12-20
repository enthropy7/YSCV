# yscv-onnx

Run ONNX models on the CPU or enable a hardware backend. Compile once with
`OnnxLoader::build` and reuse an `OnnxRunner` for repeated CPU inference.

## Run a model from memory

This example creates a one-node ReLU graph, exports it to ONNX bytes
and runs it. It needs no external model or image.

```rust
use yscv_onnx::{
    OnnxExportGraph, OnnxExportNode, OnnxExportValueInfo,
    OnnxLoader, OnnxRunner, export_onnx_model,
};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let value = |name: &str| OnnxExportValueInfo {
        name: name.into(),
        shape: vec![1, 3],
    };
    let graph = OnnxExportGraph {
        nodes: vec![OnnxExportNode {
            name: "activation".into(),
            op_type: "Relu".into(),
            inputs: vec!["x".into()],
            outputs: vec!["y".into()],
            attributes: vec![],
        }],
        inputs: vec![value("x")],
        outputs: vec![value("y")],
        initializers: vec![],
        int64_initializers: vec![],
        opset_version: 13,
    };
    let bytes = export_onnx_model(&graph, "yscv", "relu")?;
    let executable = OnnxLoader::from_bytes(&bytes).build()?;
    let runner = OnnxRunner::new(&executable)?;
    let input = Tensor::from_vec(vec![1, 3], vec![-2.0, 0.0, 3.0])?;
    let outputs = runner.run(&[("x", &input)])?;
    assert_eq!(outputs["y"].data(), &[0.0, 0.0, 3.0]);
    Ok(())
}
```

For a file, use `OnnxLoader::load("model.onnx").build()?`. Inspect
`input_names()` and `output_names()` on the executable and match the
input shape, layout and normalization used when exporting your model.

`OnnxRunner::new` uses the ambient Rayon pool. For an explicit policy,
`OnnxRunner::with_threads(&executable, 1)` selects sequential execution.
A value of `0` requests automatic selection based on CPU topology.

<!-- @enthropy7, 2026-12-16: explain quantization and GPU execution. -->
## Comparing inference results

For a signed INT8 activation, CPU `QuantizeLinear` rounds the scaled value
to the nearest integer with ties to even, adds the zero point and saturates
to [−128, 127]. With per-axis scales, use a vector matching the logical
axis and provide the same number of zero points if present. Both Q and DQ
map logical NCHW axes to the current physical layout.

When a model explicitly quantizes a convolution output, CPU inference
uses [channel-first reduction](../../docs/feature-flags.md#yscv_qdq_ordered)
by default. Set `YSCV_QDQ_ORDERED=0` before loading the model to compare
latency and accuracy with the standard convolution kernels. Compare raw
scores and coordinates before applying confidence thresholds or NMS.

Reuse the executable across frames to keep constant convolution weights
packed. The CPU runner divides output positions among workers. It
preserves the reduction order within each dot product and adds bias
after the last partial sum. With hardware FMA, a product and its
addition can round together. This matters when an activation falls
near a half-integer after scaling.

For scalar scales and zero points, the runner can execute
`QuantizeLinear → DequantizeLinear` in small blocks. Two such pairs can
share a block across `Sigmoid(x) * x`. Each pair still rounds and clamps
independently. Request an intermediate as a model output to inspect it.
The runner keeps shared values available to their other consumers.

The optimizer can turn symmetric activation pairs around `MatMul` into
`QLinearMatMul`. It can also use `QLinearConv` for a single-consumer
chain with symmetric output-channel weights and a compatible integer
bias. This applies to dense convolutions and to depthwise convolutions
with one output channel per input channel. Set `YSCV_QUANT_INT8_FAST=0` before building to disable these
rewrites. Softmax feeding quantization directly or through a transpose
uses a higher-precision normalization on CPU.

`MatMul` broadcasts leading dimensions from the right. For example,
`[2,1,M,K] × [1,3,K,N]` produces `[2,3,M,N]`. A vector on the left
contributes no row dimension. A vector on the right contributes no column
dimension. The wgpu runner delegates vector and broadcast cases to CPU.

The wgpu planner preserves declared outputs and intermediates that other
nodes read. Elementwise addition checks both shape and layout before using
flat buffers. An equal number of elements alone cannot establish
broadcast compatibility. Set `YSCV_GPU_FP32=1` before creating the backend
for a float32 comparison.

## Capabilities

- CPU `QLinearMatMul` with signed INT8 and scalar scales applies
  `(a_scale * b_scale) / y_scale` once per completed dot product.
  Halfway values round to even before adding the output zero point.
- On CPU, `DequantizeLinear` preserves the internal NHWC layout of activations.
  For per-channel scales, specify the axis in ONNX order (axis 1 for NCHW).
- **ONNX rounding**. `Round` rounds halfway values to the nearest even integer.
  Signed INT8 `QuantizeLinear` rounds `x / scale` before adding the zero point.
- `Slice` supports negative strides, `Flatten` accepts negative axes, and `Expand` preserves zero-length broadcast dimensions. `TopK` keeps values and indices in tensor order along any axis. `ArgMax` and `ArgMin` honor `select_last_index` when extrema tie.
- MPSGraph requires static `Slice` and `Expand` arguments and nonempty outputs for both operators. Use the CPU or wgpu runner for reverse slices or empty outputs.
- **Inference API variants**:
  - `run_onnx_model` (owned `FxHashMap<String, Tensor>`)
  - `run_onnx_model_borrowed` (borrowed `FxHashMap`)
  - `run_onnx_model_borrowed_slice` (borrowed `&[(&str, &Tensor)]`, no `FxHashMap` required)
- **122 ONNX CPU operators**: Conv, MatMul, Gemm, Relu/LeakyRelu/Sigmoid/Tanh/Gelu/Erf/Mish/HardSwish/Softmax/LogSoftmax, BatchNormalization/LayerNormalization/InstanceNormalization, MaxPool/AveragePool/GlobalAveragePool, Resize/Upsample, Concat/Split/Reshape/Flatten/Transpose/Gather/GatherElements/GatherND/ScatterElements/ScatterND/Slice/Tile/Expand, Cast/Pad/Clip/Where/Identity/CumSum/ArgMax/ArgMin/TopK, DepthToSpace/SpaceToDepth, GridSample/RoiAlign/NonMaxSuppression, full quantized stack (QuantizeLinear/DequantizeLinear/QLinearConv/QLinearMatMul/MatMulInteger/ConvInteger/DynamicQuantizeLinear), trig + hyperbolic, logical, fused `Conv_Relu` / `BatchNormalization_Relu`, … (see the op dispatch in `src/runner/dispatch.rs`)
- **Source and executable separation**: `OnnxLoader::decode()` returns a canonical `OnnxModel` for inspection, mutation, and export. `OnnxLoader::build()` lowers that source through the def-use IR and returns an immutable `OnnxExecutable`; only executables can be run. Internal fused op names and prepacked weights never leak into the decoded ONNX source.
- **Graph optimizations**: eleven passes over a def-use IR (`src/ir/`), run to a fixed point by a pass driver during executable construction — Dropout removal, inverse Squeeze/Unsqueeze elimination, ConvTranspose(k==s) → Conv1x1 + DepthToSpace, Conv+BatchNormalization folding, Conv+Mul / Conv+Add constant absorption, constant folding, Conv+Relu and BN+Relu fusion, dead node elimination, and a topological reorder. Individual passes can be disabled with `YSCV_ONNX_PASSES=-name`; `YSCV_ONNX_PASS_LOG=1` reports what each sweep changed. Optimization is enabled by default; select `OptimizationLevel::Disabled` on the builder to skip IR passes and QConv scale retargeting. `YSCV_ONNX_OPTIMIZE_OFF=1` does the same when no explicit level was selected. Plan-level fusion, prepacking, and kernel selection still run in disabled builds.
- **Runtime fusion**: Conv+SiLU (Conv→Sigmoid→Mul pattern), Conv+Relu, BN+Relu, Gemm+Relu, Add+Relu (in-place with buffer reuse), Conv+Add residual (in-place, buffer reuse), in-place Add (same-shape last-use)
- **NHWC layout**: Conv outputs stored in NHWC for cache-friendly depthwise/pointwise chains; per-slot layout tracking with automatic NCHW permute when needed. Conv+Add uses in-place addition only for matching layouts and shapes. For mixed layouts or broadcasting, the runner adds in logical NCHW order and applies any fused ReLU.
- **Quantized Conv export**: QDQ/QLinear rewrites serialize source-model Conv weights in standard OIHW form. Runtime KHWC variants live only in `OnnxExecutable` prepacks, so exported models stay ONNX/ORT-compatible and rebuild their fast layouts on the next build.
- **QLinear depthwise fast path**: symmetric `QLinearConv` depthwise 3×3/5×5 stride-1 and measured-win stride-2 tracker weights are packed once at load and executed through reusable runner scratch buffers. NHWC activations route through the multi-arch INT8 depthwise kernel; large NCHW stride-2 tracker layers route through a direct NCHW/KHWC scalar path when that avoids a measured-losing layout materialisation.
- **QLinear pointwise/MatMul prepack**: VNNI-friendly INT8 RHS tensors (`K >= 4`, `N % 16 == 0`) are packed once at load into the AVX-512 VNNI 4×16 layout as well as transposed-B, so explicit QLinearConv pointwise layers do not repack weights per inference.
- **QLinear boundary fast path**: per-tensor `QuantizeLinear` writes internal i8 tensors through scalar/AVX2/AVX-512F/NEON dispatch with packed x86 i8 stores, and matching `DequantizeLinear -> [Relu] -> QuantizeLinear` boundaries stay in the quantized domain at runtime when scale/zero-point match. `QLinearConv` writes i8 outputs into the same side-table, so adjacent quantized ops no longer need f32-coded int8 tensors between them.
- **Quant runtime counters**: `reset_quant_runtime_stats()` /
  `quant_runtime_stats()` report executed QDQ-boundary folds,
  QLinearConv fast/fallback, QLinearMatMul fast/fallback, i8 stores, i8
  materialization, and fused INT8 chain (`quant_chain_executed`) counts.
  Set `YSCV_QUANT_INT8_FAST=0` to disable both the internal QDQ-boundary
  folding and the fused INT8 chain action so the runner falls back to the
  unfused per-op path while still using standard QLinear kernels (used as
  the bitwise reference in the test suite).
- **Fused INT8 PW->DW chain**: `NodeAction::QuantizedPwDw` fuses
  `QLinearConv(pw 1×1) -> DequantizeLinear -> [Relu] -> QuantizeLinear ->
  QLinearConv(dw 3×3 or 5×5)` into a single multi-arch SIMD kernel
  (`int8_fused_pw_dw_3x3`) when all five inputs/outputs use zero
  zero-points, per-tensor scales, and dilations 1. The fused kernel
  streams NHWC i8 PW outputs through a per-worker `kh`-row ring buffer
  (no main-memory boundary tensor between PW and DW), requantises on the
  fly into the next i8, and writes the final NCHW i8 output —
  bitwise-identical to the unfused per-op path.
- **Fused INT8 DW->PW chain**: `NodeAction::QuantizedDwPw` mirrors the
  PW->DW action for the inverted-bottleneck closing pair
  `QLinearConv(dw 3×3 or 5×5) -> DequantizeLinear -> [Relu] ->
  QuantizeLinear -> QLinearConv(pw 1×1)`, dispatched through the
  multi-arch SIMD kernel `int8_fused_dw_pw_3x3`. Each output-row chunk
  computes one DW i32 row from NHWC input directly, requantises to i8,
  and the PW reduction matmuls that row to the chain output
  immediately. The closing-pair PW weight is force-prepacked even when
  `c_out` is not a multiple of 16 (e.g. detection heads with
  `c_out ∈ {1, 4}`); the transposed-B fallback inside
  `pack_i8_b_for_matmul` handles those shapes when the VNNI 4×16
  layout is unavailable.
- **SIMD requant epilogue**: both fused INT8 chain kernels share a
  runtime-dispatched `int8_requant::requant_i32_row_to_i8_dispatch`
  path (AVX-512BW 16-lane / AVX2+SSE4.1 8-lane / NEON 4-lane / scalar
  fallback). Replaces the per-pixel scalar `(a as f32) * composite +
  y_zp` `.round().clamp(-128, 127) as i8` loop in the chain inner
  body. Bitwise-identical to the scalar reference and to the per-op
  QLinearConv requant in `runner/conv/quantized.rs`; the round-half-away-from-zero
  emulation uses a `0.5 - ULP/2 = f32::from_bits(0x3EFFFFFF)` bias to
  avoid the sub-ULP precision pitfall at `v ≈ 0.5`.
- **Residual/fork quant-chain kernels**: `NodeAction::QuantizedForkPair`,
  `QuantizedResidualChain`, and `QuantizedConvDq` cover the residual-style
  tail that cannot be owned by the pure PW->DW / DW->PW pair kernels because
  the midpoint feeds a side branch or a fp32 Conv/Add suffix. Forked PW->DW
  computes the PW matmul once, exposes the graph-visible f32 side tensor for
  residual `Add`, and feeds DW directly from the same NHWC i8 buffer.
  DW-residual suffixes compute DW in int8/i32, preserve QLinear rounding,
  run the fp32 pointwise residual GEMM, and quantize the result inside one
  action. ConvDQ tails compute pointwise QLinearConv and DQ without a
  standalone QLinearConv op. Together these close the residual-style tail
  so no unfused `QLinearConv` is left in the quantized chain
  (`quant_chain_fallback` reaches 0).
- **QLinear multi-thread cleanup**: INT8 depthwise accumulation now has a
  row/pixel-parallel dispatch path, the residual/fork chain glue parallelizes
  NCHW/NHWC layout conversion and requant/dequant rows, and large
  `QuantizeLinear` activation entries split work across the active runner
  pool while still calling the same scalar/AVX2/AVX-512F/NEON quant kernels
  inside each chunk, improving 6T scaling on the quantized path.
- **Tracker quant-chain audit**: `bench_tracker` reports static QLinear
  Conv-chain candidates with the same greedy non-overlapping ownership as
  the runtime plan (`PW->DW`, `DW->PW`, residual/fork suffixes, and split
  `QLinearConv -> DQ` boundaries) next to runtime counters
  (`quant_chain_executed`, `quant_chain_fallback`), making it explicit when a
  quantized model still falls back to per-node QLinearConv instead of planned
  INT8 chain execution.
- **GEMM store fusion**: bias+activation fused directly in blocked GEMM microkernel store phase (all architectures: AVX+FMA, AVX, SSE, NEON, scalar) via `GemmEpilogue` — eliminates separate memory pass for Conv output
- **Pointwise 1×1 fast path**: 1×1 stride-1 convolutions bypass the im2col+conv loop — reshaped directly to `[N*H*W, C_in] × [C_in, C_out]` matmul with fused bias+activation
- **Depthwise activation fusion**: ReLU fused into depthwise SIMD store (AVX+FMA, AVX, SSE, NEON) — eliminates separate activation pass
- **Bias preload**: bias vectors for common channel counts (16, 24) preloaded into SIMD registers before the row loop, eliminating per-row memory accesses
- **Quantization**: INT4 weight-only (`quantize_weights_int4`) + INT8 symmetric/asymmetric/per-channel inference support; per-tensor activation-statistics collection for PTQ via `CalibrationCollector` (install a `CalibrationScope` before running inference, read aggregated min/max with `snapshot()`); `MinMax → QuantParams` derivation in `quantize::derive` (asymmetric uint8 / symmetric int8 / per-channel int8 / per-channel int4)
- **Fused-chain calibration**: calibration runs record local DW/PW intermediates inside zero-env fused Conv chains; normal inference keeps the streaming/no-intermediate path, while PTQ gets the activation stats needed for QLinear/QDQ coverage.
- **LLM inference**: autoregressive `generate()` with KV-cache, top-k/top-p sampling, temperature, repetition penalty; RoPE and GroupQueryAttention for decoder-only transformers
- **GPU inference**: wgpu (Vulkan/Metal/DX12) has per-op CPU fallback. MPSGraph has a triple-buffered `submit`/`wait` API for compatible models. The recorded Metal runner uploads precomputed values only when they are fixed for the plan. Unsupported runtime operators return a compile error.
- **Model export**: save decoded or edited source graphs to standard ONNX format; optimized graphs remain internal to executables
- **Typed errors**: every `OnnxError` variant carries typed fields, not a pre-rendered message. Tensor, kernel and IR failures nest as `Tensor`/`Kernel`/`Ir`; a CPU node failure comes back as `AtNode { node, op_type, source }` around the op's own error; protobuf and file errors keep their source (`Decode`, `Encode`, `Io { path, source }`).

## Features

| Feature | Use |
|---|---|
| `gpu` | wgpu inference |
| `metal-backend` | Metal and MPSGraph on macOS |
| `blas` | Enable BLAS through `yscv-kernels` |
| `rknn` | Expose Rockchip runtime support in `yscv-kernels` |
| `profile` | Enable profiling instrumentation |

## Checks

```sh
cargo test -p yscv-onnx
cargo test -p yscv-onnx --doc
```

For two-dimensional QLinearConv, the integer grouped convolution path
accounts for both dilation axes when computing output sizes and sampling
input taps. Bias is optional on the float fallback as well.
