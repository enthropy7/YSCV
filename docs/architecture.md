# Architecture Guide

## Crate layers

Start with `cargo tree -p yscv -e normal` to see the inference dependencies.
For the vision path, compare `cargo tree -p yscv-detect -e normal` with
the same command using `--features onnx`.

**CPU and tensor primitives**

`yscv-cpu` detects and caches host CPU identity and instruction set
support. `yscv-tensor` owns tensor storage, shape validation, conversions,
arithmetic and reductions. `yscv-threadpool` provides the scheduling
interface shared by CPU kernels and ONNX execution.

**Compute**

`yscv-kernels` implements the `Backend` trait for CPU and optional GPU
execution. The ONNX runner also calls kernel functions directly. Look
under [ops](../crates/yscv-kernels/src/ops/) for convolution, matrix
multiplication and SIMD implementations. Check the
[dispatch report](feature-flags.md#cpu-dispatch-inspection) for the
available paths on a given host.

**ONNX inference**

`yscv-onnx` decodes models and compiles execution plans. It shares
`yscv-threadpool` with `yscv-kernels`. The `yscv` facade re-exports
`yscv-cpu`, `yscv-tensor`, `yscv-kernels` and `yscv-onnx`.

**Vision libraries**

`yscv-imgproc` provides 183 image operations. `yscv-video` handles video
decoding, containers and cameras. The standalone `yscv-video-mpp` crate
loads the Rockchip H.264 encoder at runtime with its `mpp` feature.
`yscv-detect` uses `yscv-video` and
`yscv-tensor`. Its optional `onnx` feature enables model execution.

**Applications**

`apps/bench` and `apps/llm-bench` are benchmark harnesses. The
[examples](../examples/README.md) demonstrate the public APIs.

## SIMD dispatch model

There are two distinct SIMD systems in the project.

### f32 operations (yscv-kernels, yscv-tensor)

These use capability-first runtime dispatch: AVX-512 and AVX2/FMA on x86
where a kernel has those lanes, AVX/SSE fallbacks on older x86, NEON on
aarch64, then scalar everywhere else. This simplified example illustrates the dispatch pattern.

```rust
pub fn relu_slice_dispatch(data: &mut [f32]) {
    let features = yscv_cpu::host_cpu().features;
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if features.avx { return unsafe { relu_avx(data) }; }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if features.sse { return unsafe { relu_sse(data) }; }
    #[cfg(target_arch = "aarch64")]
    if features.neon { return unsafe { relu_neon(data) }; }
    relu_scalar(data);
}
```

Each implementation is marked with `#[target_feature(enable = "...")]` so the compiler generates appropriate instructions. The CPU identity is detected once through `yscv-cpu`; later dispatch checks read cached feature booleans. `yscv_kernels::runtime_dispatch_report()` exposes the typed dispatch snapshot used by benchmark logs, and `runtime_config_report()` records active `YSCV_*` runtime overrides in stable order.

[Microarchitecture dispatch](microarch-dispatch.md) describes the design
and proposed extensions. Check the actual dispatch code for a given kernel.

### u8 image operations (yscv-imgproc)

These use a three-tier dispatch: NEON or AVX2 or SSSE3/SSE2 → scalar. The operations are more specialized than f32 kernels and use architecture-specific tricks:

- **aarch64**: `vextq_u8` for byte shifts, `vld3q_u8` for RGB deinterleave, `vqtbl1q_u8` for gather
- **x86_64 AVX2**: `_mm256_max_epu8`/`_mm256_min_epu8` for morphology, `_mm256_maddubs_epi16` for grayscale
- **x86_64 SSE**: `_mm_alignr_epi8` (SSSE3) for byte shifts, `_mm_shuffle_epi8` for gather, manual deinterleave for RGB

## Threading model

`yscv-threadpool` defines the `ParallelScope` interface used by kernels
and ONNX. The default `AmbientRayonScope` delegates to Rayon. Selecting
`YSCV_POOL=yscv` uses the custom pool at call sites that use the scope.
Other implementations, including platform-specific image operations,
can have their own scheduling paths.

`OnnxRunner` borrows an immutable executable. Reuse it across requests
with the same model. See [CPU thread policies](onnx-inference.md#cpu-threads)
and [pool configuration](../crates/yscv-threadpool/README.md).

## Memory patterns

- Libraries leave the global allocator to the application. Benchmark
  binaries use `mimalloc`. Keep the allocator consistent when comparing runs.
- [AlignedVec](../crates/yscv-tensor/src/aligned.rs) allocates storage
  aligned to at least 64 bytes. A kernel that skips initialization must
  write all elements before any read.
- [Video frame sharing](video-pipeline.md) allows readers to share a
  frame. Pixel layout conversion, resizing and tensor construction may
  require separate buffers.
- ONNX executables own prepacked weights. The borrowed input API lets
  callers retain their tensors across runs. See the [ownership guide](onnx-inference.md#choose-the-right-api).

## Key files

If you need to change something, these are the most important files:

| What | Where |
|---|---|
| u8 image ops (SIMD) | `crates/yscv-imgproc/src/ops/` (`u8_filters.rs`, `color.rs`, …) |
| f32 SIMD kernels | `crates/yscv-kernels/src/ops/simd/` |
| Tensor SIMD | `crates/yscv-tensor/src/simd/` |
| Tensor core | `crates/yscv-tensor/src/tensor.rs` |
| Parallel execution | `crates/yscv-threadpool/src/` |
| CPU backend | `crates/yscv-kernels/src/backend/` |
| ONNX runtime | `crates/yscv-onnx/src/runner/` (`mod.rs` + dispatch submodules) |
| ONNX optimizer IR | `crates/yscv-onnx/src/ir/` (def-use graph, pass driver) |
| ONNX optimizer passes | `crates/yscv-onnx/src/optimizer/` (one `Pass` impl per file) |
| Conv / MatMul kernels | `crates/yscv-kernels/src/ops/conv/`, `ops/matmul/` |
| Metal plan compiler | `crates/yscv-onnx/src/runner/metal/` |
| Benchmark harness | `apps/bench/src/main.rs` |
| OpenCV comparison | `benchmarks/python/bench_opencv.py` |
| CI pipeline | `.github/workflows/ci.yml` |
| Release config | `Cargo.toml` (workspace root), `.cargo/config.toml` |

## ONNX compilation pipeline

`OnnxLoader` separates decoded source from execution. `.decode()` produces a canonical `OnnxModel` for inspection, mutation, quantization, and ONNX export. `.build()` lowers the source into the def-use IR, optionally runs graph passes and QConv scale retargeting, then lowers directly into an immutable `OnnxExecutable`. Optimized IR is never written back into the source model. The executable owns the lowered nodes and initializers, runtime index, fused plan actions, prepacked weights, and resolved kernels; every CPU, GPU, and Metal runner accepts this type rather than `OnnxModel`.

`OptimizationLevel::Enabled` is the default. `Disabled` skips IR passes and QConv retargeting but retains plan-level fusion, prepacking, layout selection, and kernel selection. Mutating a source model never changes an existing executable; build another snapshot with `OnnxLoader::from_model`.

## GPU execution pipeline

The runtime exposes three entry points for different backends. Operator
coverage depends on the graph, shapes, device and precision.

| Path | Execution | Where to start |
|---|---|---|
| wgpu | `GpuBackend` uses WGSL compute shaders. The ONNX runner supports one-shot calls, a reusable weight cache and compiled f16 plans. | [Device setup and reuse](gpu-backend-guide.md) |
| Native Metal | `compile_metal_plan` lowers supported operations into a Metal plan. Shader selection is internal to the backend. | [Metal runner](../crates/yscv-onnx/src/runner/metal/) |
| MPSGraph | `compile_mpsgraph_plan` takes named inputs. Execute synchronously or submit and wait for each result. | [Apple guide](mpsgraph-guide.md) |

Keep the CPU result as a reference. Measure the complete path including
input upload, synchronization and output readback before choosing a backend.

### Metal source files

| What | Where |
|---|---|
| Metal backend | `crates/yscv-kernels/src/metal/mod.rs` |
| Metal plan compiler | `crates/yscv-onnx/src/runner/metal/` |
| Conv GEMM shader | `crates/yscv-kernels/src/shaders/conv_gemm_metal_basic.metal` |
| Winograd shader | `crates/yscv-kernels/src/shaders/conv_winograd.metal` |
| Utility shaders | `crates/yscv-kernels/src/shaders/metal_ops.metal` |
| SIMD group shader | `crates/yscv-kernels/src/shaders/conv_gemm_simd.metal` |

## Safety invariants

Review unsafe code against these requirements.
[The comment check](../scripts/check-safety-comments.sh) covers its listed files.

1. Every block has a `// SAFETY:` comment explaining why invariants hold
2. `debug_assert!` bounds checks guard FFI boundaries (BLAS sgemm, conv2d direct)
3. `AlignedVec::uninitialized` callers must write every element before read
4. Pointer arithmetic in inner loops is bounded by plan/dimension validation at function entry
5. `#[target_feature]` functions are only called after runtime feature detection
