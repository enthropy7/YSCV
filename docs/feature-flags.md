# Feature flags — what they do and how to set them up

<!-- Updated for YSCV 0.3.0 by @enthropy7, 2026-12-16. -->

Set features on the crate that provides the functionality. The `yscv`
facade has no feature flags. Use the same source for all YSCV dependencies
so Cargo can combine their features.

For specific backends with lots of surface area (MPSGraph, wgpu) see
the dedicated guides linked inline.

---

## Cargo features by crate

| Crate | Features |
|---|---|
| `yscv-onnx` | `blas`, `gpu`, `metal-backend`, `rknn`, `profile` |
| `yscv-kernels` | `blas`, `gpu`, `metal-backend`, `rknn`, `neon-v7` |
| `yscv-imgproc` | `neon-v7` |
| `yscv-detect` | `onnx` |
| `yscv-video` | `native-camera`, `neon-v7`, `videotoolbox`, `vaapi`, `nvdec`, `media-foundation`, `hw-decode`, `rga`, `drm` |
| `yscv-video-mpp` | `mpp` |

---

## How to set features

In your `Cargo.toml`:

```toml
[dependencies]
yscv-onnx = { version = "0.3", features = ["gpu"] }
yscv-video = { version = "0.3", features = ["native-camera", "vaapi"] }
```

On the command line:

```bash
cargo build --release -p yscv-onnx --features rknn
cargo run   --release --features "metal-backend gpu" --example bench_mpsgraph
cargo test --workspace --features "gpu rknn native-camera"
```

---

## Backend features

Enable the backend you intend to use and call its execution API.

### `blas` — BLAS-accelerated matmul

macOS links Accelerate automatically. On Linux and Windows, YSCV uses
its own CPU kernels by default. To try OpenBLAS, install the library
and enable `blas` on `yscv-onnx` or `yscv-kernels`.

- On Debian or Ubuntu, install `libopenblas-dev`. On Fedora, install `openblas-devel`.
- On Windows, use `vcpkg install openblas:x64-windows` and set `VCPKG_ROOT`,
  or set `OPENBLAS_PATH` to the directory containing the library.

```sh
cargo build -p yscv-onnx --release
cargo build -p yscv-onnx --release --features blas
```

Compare both builds with the same model, thread count and batch size.
Large matrix products can benefit from BLAS. With small convolutions,
fusion of bias and activation can matter more. Record both Rayon and
OpenBLAS thread settings to identify oversubscription.

Measured on the public Siamese tracker (Conv 85 %, DW 9 %, MatMul 5 %),
Zen 4 6C/12T, 2026-04 arc state:

| path | 1T p50 | 6T p50 |
|---|---:|---:|
| yscv **no-BLAS**  | 11.22 ms | **3.17 ms** |
| yscv **with BLAS** | 13.00 ms | 8.75 ms |
| ONNX Runtime 1.24 | 8.07 ms  | 1.74 ms |

These are historical results for one workload. See the
[benchmark archive](performance-benchmarks.md) for other configurations.

### CPU dispatch inspection

Runtime CPU identity is centralized in `yscv-cpu`. Raw
`is_*_feature_detected!` probes are allowed only in
`crates/yscv-cpu/src/detect_*`; `scripts/check-runtime-dispatch.sh`
enforces that the rest of the workspace reads cached
`host_cpu().features`.

For benchmark logs and bug reports:

```rust
println!("{}", yscv_kernels::dispatch_report());
```

For structured tooling:

```rust
let dispatch = yscv_kernels::runtime_dispatch_report();
let config = yscv_kernels::runtime_config_report();
```

`runtime_dispatch_report()` includes the cached CPU identity, standalone
SIMD paths, matmul/conv dispatch gates, INT8 paths, and
`RuntimeConfigReport`. `runtime_config_report()` records every active
`YSCV_*` environment override visible to the process in stable name order,
so new A/B knobs show up automatically without updating a hand-written
allowlist.

### `YSCV_AVX512_SGEMM` — AVX-512 MR=12×NR=32 GEMM kernel (x86_64)

Default **OFF**. Set `YSCV_AVX512_SGEMM=1` to enable.

Uses the full 32-ZMM register file (24 accumulators, 2 B-load,
1 A-broadcast, 5 epilogue scratch). Epilogue supports: bias, residual,
Relu (all in asm), SiLU (ZMM post-store pass via bit-trick exp).
m-tail (<12 rows) handled via tail_tile copy path.
Session prepack also produces NR=32 layout (`PackedB::data_nr32`) when
enabled, eliminating per-inference B packing.

Shapes routed through 12×32: n%32==0 && m≥12 && k≥16.
Shapes that fall through: routed to MR=4×24 AVX2 (default).

**Zen 4 note:** 4×24 AVX2 wins on AMD Zen 4 (verified 2026-05-14).
Measured regression: +156µs 1T vs 4×24 baseline even with session
prepack. Zen 4 executes 2 YMM FMAs/clock vs 1 ZMM FMA/clock, giving
4×24 a 2× throughput advantage for the tracker's shape mix.
Enable on Intel (Sapphire Rapids+) or AMD Zen 5 where ZMM is native.

### `YSCV_QUANT_FAST`

This setting applies to the [tracker export benchmark](../apps/llm-bench/src/bin/quantize_tracker.rs).
When run with `--format qdq`, the tool defaults to `YSCV_QUANT_FAST=1` behavior.
Constant QDQ weight dequantizers are folded into fp32 initializers and QDQ
pairs between Conv-like nodes are stripped. This keeps the exported tracker
model runnable while restoring loader-time Conv layout normalisation and weight
prepacking for yscv benchmarks. Regular, grouped, and depthwise Conv weights
are exported in standard OIHW quantized form before the yscv-fast cleanup folds
constant weight DQ nodes for reload; dead quantized tensors/scales are pruned
after fold/strip. Set `YSCV_QUANT_FAST=0` when debugging the fully explicit
QDQ graph.

<!-- @enthropy7, 2026-12-16: document the CPU QDQ default. -->
### `YSCV_QDQ_ORDERED`

Enabled by default. Set `YSCV_QDQ_ORDERED=0` before loading a model to
use the usual CPU convolution kernels for explicit `Conv → QuantizeLinear`
pairs. This can reduce latency. Check the effect on detections because a
small change in a sum near a rounding boundary can change an integer
activation by one step.

For unfused 2D convolutions without dilation, the ordered path visits
weights by input channel, kernel row and kernel column. It adds products
in panels of 128, combines the panel sums in order and adds bias last.
Depthwise convolutions with multiplier one visit taps in row order.
Other grouped convolutions and explicit `QLinearConv` use the standard
kernels. The setting does not control graph rewrites.

### `YSCV_QUANT_INT8_FAST`

Set this to `0` before model construction to keep eligible symmetric QDQ
matrix products and convolutions as separate operations. With optimization
enabled, the default plan can apply a single composite multiplier after
accumulation. A per-channel bias must use the product of the activation
and weight scales. Depthwise convolution requires one input and one
output per group. Shared convolution outputs stay in floating point.

The default also combines eligible `DequantizeLinear → [Relu] →
QuantizeLinear` boundaries. Use `quant_runtime_stats()` to count these
operations. Scalar `QuantizeLinear → DequantizeLinear` pairs with
constant parameters can reuse a temporary block, including across SiLU.
Calibration and shape tracing execute these pairs one node at a time.

Set `YSCV_QUANT_INT8_FAST=0` to compare against separate Q/DQ operations.
Explicit `QLinearConv` and `QLinearMatMul` nodes remain enabled.

### `metal-backend` on macOS

Use the [Apple guide](mpsgraph-guide.md) for synchronous inference,
pipelining and multiple inputs. Metal APIs are gated on both the feature
and the target OS. Compile with named tensors and run MPSGraph with
named f32 slices.

### `gpu` for wgpu

The [wgpu guide](gpu-backend-guide.md) shows one-shot inference, device
and weight reuse, and compiled plans. `GpuBackend::new` requests a
high-performance adapter. Set `YSCV_GPU_FP32=1` before initialization
to disable automatic f16 selection when comparing against CPU results.
Unset the variable to restore automatic selection.

### `rknn` — Rockchip NPU (edge deployment)

Loads the RKNN runtime via `dlopen`: `librknnrt.so` on the RK35xx parts,
or the mini runtime `librknnmrt.so` on RV1103 / RV1106, which has no
matmul, custom-op or multi-core entry points. Builds on any platform; runs
only on Rockchip SoCs with the runtime lib installed. The RV1106 is 32-bit
ARM with uClibc-ng — see [`edge-deployment.md`](edge-deployment.md#rv1103--rv1106-32-bit-arm-uclibc-ng)
for that build.

**Full guide**: [`edge-deployment.md`](edge-deployment.md) — DMA-BUF
zero-copy, SRAM, MPP zero-copy from hardware decoder, dynamic-shape
matmul, custom OpenCL ops.

Quick example:
```rust
use yscv_kernels::{RknnPipelinedPool, NpuCoreMask};
let pool = RknnPipelinedPool::new(&model_bytes,
    &[NpuCoreMask::Core0, NpuCoreMask::Core1, NpuCoreMask::Core2])?;
```

Host setup on the Rockchip board:
```bash
# librknnrt.so from rockchip-linux/rknn-toolkit2 release
sudo cp librknnrt.so /usr/lib/aarch64-linux-gnu/
sudo ldconfig
# RV1106: librknnmrt.so ships in /oem/usr/lib, outside the default path
export LD_LIBRARY_PATH=/oem/usr/lib
```

## Camera capture — `native-camera`

Enable this feature on `yscv-video`. On Linux, the V4L2 build uses
bindgen, which needs libclang. Check device permissions and container
access for the selected camera. macOS applications may need a camera
usage description, and Windows applications need camera permission.

```toml
yscv-video = { version = "0.3", features = ["native-camera"] }
```

`CameraConfig::default()` selects device 0 at 640 × 480 and 30 frames
per second. The camera must support the requested settings.

```rust
use yscv_video::{CameraConfig, CameraFrameSource};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut camera = CameraFrameSource::open(CameraConfig::default())?;
    if let Some(frame) = camera.next_rgb8_frame()? {
        println!("{}x{}", frame.width(), frame.height());
    }
    Ok(())
}
```

Without `native-camera`, `CameraFrameSource::open` returns
`VideoError::CameraBackendDisabled` for a valid configuration.

## Hardware video decode — `videotoolbox` / `vaapi` / `nvdec` / `media-foundation`

Enable the feature for the platform. `hw-decode` is an empty Cargo feature
and has no effect on backend selection. `HwVideoDecoder::new` checks the
compiled backends at runtime. H.264 and HEVC have software
fallbacks. Automatic AV1 decoding requires NVDEC. The explicit AV1 software
path supports a subset of lossless key frames, including color and palettes.
Unsupported frames return a decoding error.

| Flag | Platform | Codecs |
|---|---|---|
| `videotoolbox` | macOS | H.264, HEVC |
| `vaapi` | Linux | Progressive 4:2:0 H.264 Constrained Baseline/Main/High 8-bit and HEVC Main/Main 10 with explicit short-term references, weighted prediction, WPP, tiles and dependent segments |
| `nvdec` | Linux / Windows + NVIDIA | H.264, HEVC, AV1 (Ampere+) |
| `media-foundation` | Windows | H.264 and HEVC software fallback |

For example, to request VA-API on Linux, use the following dependency.

```toml
yscv-video = { version = "0.3", features = ["vaapi"] }
```

System deps per platform:

- **macOS VideoToolbox**: built-in, no install.
- **Linux VA-API**: `sudo apt install libva-dev intel-media-va-driver`
  (or `mesa-va-drivers` for AMD). Check with `vainfo`.
- **NVIDIA NVDEC**: ships with the NVIDIA driver. `nvidia-smi` must work.
- **Windows MediaFoundation**: built into Windows 10+.

Check the selected decoder on the target machine. A successful H.264
initialization may have selected the software fallback.

```rust
use yscv_video::{VideoCodec, hw_decode::HwVideoDecoder};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let decoder = HwVideoDecoder::new(VideoCodec::H264)?;
    println!("{:?}", decoder.backend());
    Ok(())
}
```

See [video I/O](video-pipeline.md) for container and format limits.

## Miscellaneous flags

### `neon-v7` — 32-bit ARM SIMD

Enabled by default in `yscv-video`, `yscv-imgproc` and `yscv-kernels`. Requires nightly on 32-bit ARM for NEON intrinsics and
`target_feature`; execution still checks the cached runtime NEON capability.
This includes the contiguous RGB8-to-BGRA8 surface conversion. AArch64 NEON
and x86 SSSE3 do not require this feature; all paths have scalar fallbacks.
Disable default features for stable 32-bit ARM builds without NEON.

### `rga` — Rockchip raster acceleration

Enable `rga` on `yscv-video` for the [RGA module](../crates/yscv-video/src/rga.rs).
It loads `librga.so` at runtime for hardware image operations. Check
library availability on the target board before using it.

### `drm` — Linux KMS display output (yscv-video)

Direct framebuffer output via DRM/KMS. For headless edge devices
displaying video without X/Wayland.

Setup:
```bash
# User needs access to /dev/dri/card0
sudo usermod -aG video $USER
```

```toml
yscv-video = { version = "0.3", features = ["drm"] }
```

### `mpp` — Rockchip H.264 encoding

Enable `mpp` on [`yscv-video-mpp`](../crates/yscv-video-mpp/README.md)
for NV12 DMA-BUF input on 64-bit Linux. `librockchip_mpp.so` is loaded
at runtime. The feature is off by default and independent of `yscv-video`.

```toml
yscv-video-mpp = { version = "0.3", features = ["mpp"] }
```

### `profile` — per-op ONNX profiling

Enable `profile` for additional timing instrumentation in the wgpu and
Metal runners. The CPU function `profile_onnx_model_cpu` is also available
in the default build. It takes an executable and an owned map of input
names to tensors.

```toml
yscv-onnx = { version = "0.3", features = ["profile"] }
```

```rust
use yscv_onnx::profile_onnx_model_cpu;
// Runs one unfused inference and prints a per-op timing table plus a
// "Top <filter> layers" detail table. Conv rows show the dispatched
// microkernel as `runner-dispatch` or `runner-dispatch/kernel-sub-path`:
//   0.42ms  [1,3,128,128] → [1,16,64,64]  k=[3,3] s=[2,2] via nhwc-padded/first-layer-rgb at stem
//   0.10ms  [1,64,40,40]  → [1,64,40,40]  k=[3,3] s=[1,1] via dw-nhwc-padded/dw-avx512 at neck.dw
//   0.31ms  [64,128]      → [64,96]                       via blocked-mr4 at head.proj   (MatMul)
profile_onnx_model_cpu(&executable, inputs)?;
```

Keep profiling separate from your baseline latency measurements.

Runtime knobs (no rebuild needed):

- `YSCV_PROFILE_FILTER=<spec>` — narrow the detail table and the JSON to a
  node subset. The spec is comma-separated: a bare token matches an op type
  exactly (`Conv`, `Conv,MatMul`), `name:<substr>` matches a node-name
  substring (`name:head`). Unset → the default Conv detail table and an
  unfiltered JSON.
- `YSCV_PROFILE_JSON=<path>` — additionally write a machine-readable per-node
  JSON (name/op/ms/shapes; Conv nodes also carry `kernel_shape`, `strides` and
  the dispatched `kernel`). Consumed by `scripts/gap_diff.py`.
- `YSCV_RUNNER_PROFILE=<path>` — aggregate per-node timings over the *fused*
  runner path across a whole bench loop; dump with `dump_runner_profile`. Each
  node carries the same dispatched-`kernel` label as the CPU profiler (Conv
  sub-path / MatMul-Gemm family); fused streaming kernels (e.g. `FusedDwPw`)
  bypass the instrumented dispatch and carry none.

Diff two profiles with `scripts/gap_diff.py a.json b.json`: `--filter` takes
the same spec as `YSCV_PROFILE_FILTER`, and `--per-node` diffs node-by-node,
flagging a dispatched-kernel change as `old→new` — ideal for a
baseline-vs-change comparison of the same model.

---

## Runtime perf env toggles (ONNX CPU kernels)

Cargo features select backend code at build time. For ONNX CPU
micro-tuning and A/B you also have runtime env toggles.

The most-used knobs are listed below. This is a curated subset — the complete
list of every environment variable yscv reads (kernels, runner, thread pool,
Metal, wgpu, benches, CI scripts), with defaults and parsing rules, is
[`env-vars.md`](env-vars.md).

- `YSCV_FUSED_PW_DW_STREAM_OFF=1` — disable PW->DW streaming fused path.
- `YSCV_FUSED_PW_DW_PW2X_OFF=1` — disable NEON PW2X inner-loop variant.
- `YSCV_FUSED_PW_DW_W_TILE=<N>` — override fused PW->DW strip-mining tile.
- `YSCV_FUSED_PW_DW_DW_INTERIOR=1` — opt into the experimental AVX-512
  stride-1/stride-2 depthwise interior fast path inside PW->DW fusion.
- `YSCV_FUSED_DW_PW_STREAM_OFF=1` — disable DW->PW streaming fused path.
- `YSCV_FUSED_DW_PW_STREAM_PADDED=1` — enable the padded DW->PW streaming
  variant (off by default on every target).
- `YSCV_FUSED_DW_PW_ROW_BATCH=<N>` — override DW->PW streaming y-band size.
- `YSCV_DIRECT_CONV_WORK_MAX=<N>` — direct-3x3 routing threshold.
- `YSCV_NO_POINTWISE_16X16_DIRECT=1` — disable the direct NHWC 1×1
  `K=16,N=16` pointwise kernel with fused bias/residual/activation epilogue.
- `YSCV_NO_POINTWISE_NX16_DIRECT=1` — disable the single-thread direct
  NHWC residual pointwise kernel for small-`M`, `N % 16 == 0` ConvAdd blocks.
- `YSCV_POOL=yscv` — route standalone `par_chunks_mut_dispatch` kernels
  through the pinned yscv thread pool instead of Rayon. This is useful for
  single-op CPU benches and lowers the softmax parallel threshold for the
  low-overhead pool; the default remains Rayon unless this env var is set.
  Standalone ReLU uses its explicitly supplied Rayon pool when one is provided.
- `YSCV_POOL_SPIN_US=<N>` — keep yscv-pool workers in a short idle spin before
  parking. Default is `0`, which is tuned for normal inference graphs. For
  tight standalone single-op microbench loops with `YSCV_POOL=yscv`, values
  around `200` can remove the last park/unpark overhead on Zen 4.
- `YSCV_X86_MEMORY_SIMD=avx2` — on x86/x86_64 with AVX-512 available,
  route memory-bound standalone elementwise/ReLU dispatch through the
  256-bit AVX path for A/B measurement. Default keeps AVX-512 enabled.
- `YSCV_NO_ARM_LOW_K_BLOCKED=1` and
  `YSCV_ARM_LOW_K_BLOCKED_MIN_WORK_FMAS=<N>` — low-k blocked matmul route.
- `YSCV_NO_X86_LOW_K_BLOCKED=1` — disable the x86 low-k pointwise route
  through the blocked 4x24/4x16 AVX+FMA GEMM kernels.

Symmetric `QLinearConv` depthwise 3x3/5x5 stride-1 nodes, plus measured-win
stride-2 tracker shapes, route through the multi-arch INT8 depthwise kernel
automatically. Unsupported QLinear shapes fall back to the portable path, so
there is no runtime flag for this route.
VNNI-friendly explicit QLinear pointwise/MatMul weights (`K >= 4`,
`N % 16 == 0`) are also packed once at model load into the AVX-512 VNNI 4x16
RHS layout; this is part of the standard runtime index and has no separate
feature flag. Entry `QuantizeLinear` nodes that produce QLinear activation
edges write direct i8 side-table tensors via the shared scalar/AVX2/AVX-512F/
NEON quantizer; x86 paths pack SIMD lanes directly to i8, avoiding the old scalar collection path for real quant-domain
storage.

Canonical env var reference (every variable, with defaults and scope):
[`env-vars.md`](env-vars.md). Kernel routing map and tracker reproduction
commands: [`onnx-cpu-kernels.md`](onnx-cpu-kernels.md).

### Graph optimizer toggles

These act on IR optimization during executable construction rather than on a
kernel, so they change the executable graph rather than how a single op computes.

- `YSCV_ONNX_PASSES=-<name>[,-<name>…]` — disable individual optimizer passes
  by name. Use it to bisect which pass changed a result: `-fold_constants`,
  `-fold_conv_batchnorm`, `-fuse_activation`, and so on. Pass names are the
  ones printed by `YSCV_ONNX_PASS_LOG`.
- `YSCV_ONNX_PASS_LOG=1` — print each pass as it runs, with the node count and
  graph-cost delta it produced. The first thing to reach for when a model
  optimizes to something unexpected.
- `YSCV_REORDER_FUSION_OFF=1` — skip the topological reorder. Fusion no longer
  depends on it, so this is a way to check that: a model whose plan changes
  with this set has a matcher still relying on node adjacency.
- `YSCV_FUSED_PW_DW_PW_REDUCE_OFF=1` — keep `PW_expand → DW → PW_reduce` blocks
  as separate plan actions instead of merging them into the streaming kernel.
  The reference path when checking the merge's arithmetic.

---

## Combination recipes

From the workspace root, select the target crates and their features.

```bash
# Apple Silicon
cargo build -p yscv-onnx -p yscv-video --features "metal-backend videotoolbox native-camera"

# Linux with OpenBLAS, wgpu and VA-API
cargo build -p yscv-onnx -p yscv-video --features "blas gpu vaapi"

# Windows with wgpu and Media Foundation
cargo build -p yscv-onnx -p yscv-video --features "gpu media-foundation"
```

## Deep-dive guides

For flags with lots of surface area, the table above links out:

- [`mpsgraph-guide.md`](mpsgraph-guide.md) — `metal-backend` (MPSGraph API, pipelining)
- [`gpu-backend-guide.md`](gpu-backend-guide.md) — `gpu` (wgpu, multi-GPU, compiled plans)
- [`edge-deployment.md`](edge-deployment.md) — `rknn` (DMA-BUF, SRAM, custom ops)
- [`video-pipeline.md`](video-pipeline.md) — HW decode + container parsing

---

## Reporting flag bugs

If a feature works on one platform but not another, open an issue with:

- **Feature list** from your `Cargo.toml`
- `rustc --version`, `uname -a`, GPU / CPU model
- Exact error or symptom
- `cargo tree -e features -p <crate>` output — shows what got resolved
