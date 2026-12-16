# Feature flags — what they do and how to set them up

Set features on the crate that provides the functionality. The `yscv`
facade has no feature flags. Use the same source for all YSCV dependencies
so Cargo can combine their features.

For specific backends with lots of surface area (MPSGraph, wgpu) see
the dedicated guides linked inline.

---

## TL;DR — the map

| Crate | Features |
|---|---|
| `yscv-onnx` | `blas`, `gpu`, `metal-backend`, `rknn`, `profile` |
| `yscv-kernels` | `blas`, `gpu`, `metal-backend`, `rknn`, `neon-v7` |
| `yscv-detect` | `onnx` |
| `yscv-video` | `native-camera`, `neon-v7`, `videotoolbox`, `vaapi`, `nvdec`, `media-foundation`, `hw-decode`, `rga`, `drm` |
| `yscv-video-mpp` | `mpp` |

---

## How to set features

In your `Cargo.toml`:

```toml
[dependencies]
yscv-onnx = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["gpu"] }
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["native-camera", "vaapi"] }
```

On the command line:

```bash
cargo build --release -p yscv-onnx --features rknn
cargo run   --release --features "metal-backend gpu" --example bench_mpsgraph
cargo test --workspace --features "gpu rknn native-camera"
```

---

## Backend flags (pick what you're deploying on)

Enable the backend you intend to use and call its execution API.

### `blas` — BLAS-accelerated matmul

The default matmul path is yscv's own hand-tuned SIMD/asm GEMM, with
one platform exception:

- **macOS** — `Accelerate.framework` is linked **unconditionally** (it
  ships with the OS, zero setup — no feature flag involved). Its AMX
  matrix accelerator is 3–13× faster than any NEON kernel on raw sgemm
  and ~1.6–1.9× faster end-to-end on YOLOv8n/YOLO11n, so opting out
  would only slow you down.

On Linux/Windows the `blas` feature (default OFF) opts in to OpenBLAS:

- **Linux** — `libopenblas.so.0`. Install with
  `sudo apt install libopenblas-dev` (Debian/Ubuntu) or
  `sudo dnf install openblas-devel` (Fedora).
- **Windows** — OpenBLAS via vcpkg. `vcpkg install openblas:x64-windows`
  and set `OPENBLAS_PATH` or `VCPKG_ROOT` env.

**Turn ON when**:

- Transformer attention (`QKᵀ`, `AV` — big square-ish GEMM).
- ResNet / ViT classification (FC 2048×1000 output).
- LLM K/V projection, output head, any decoder step.
- Graphs where one MatMul is tens of millions of FLOPs and there's no
  adjacent fusion opportunity.
- macOS anywhere — `Accelerate` + AMX is hard to beat and cheap to link.

**Turn OFF when**:

- Conv-heavy graphs (object detectors, Siamese trackers, U-Nets,
  segmentation). Our blocked GEMM fuses Conv+Bias+Residual+Activation
  in registers; BLAS can't — it writes GEMM output first, then a
  separate pass adds bias/residual and applies activation.
- You're on Linux / Windows with OpenBLAS 0.3.x and hit the
  oversubscription wall — our non-BLAS path hands all work to rayon
  and scales cleanly; OpenBLAS's internal threadpool fights rayon
  even with `OPENBLAS_NUM_THREADS=1`.
- You care about single-binary deployment and don't want to carry
  `libopenblas` into a container image.

Measured on the public Siamese tracker (Conv 85 %, DW 9 %, MatMul 5 %),
Zen 4 6C/12T, 2026-04 arc state:

| path | 1T p50 | 6T p50 |
|---|---:|---:|
| yscv **no-BLAS**  | 11.22 ms | **3.17 ms** |
| yscv **with BLAS** | 13.00 ms | 8.75 ms |
| ONNX Runtime 1.24 | 8.07 ms  | 1.74 ms |

BLAS makes this workload **2.76× slower at 6T** because it breaks
the fused-epilogue path (`row_gemm_set_parallel_fused`,
`blocked_gemm` MR=4×24 / MR=12×32 with in-register residual+bias+
activation) — all the R4 / R7 / R9 / A2 landings in the April arc
only fire on the non-BLAS branch.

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

`quantize_tracker --format qdq` defaults to `YSCV_QUANT_FAST=1` behavior:
constant QDQ weight dequantizers are folded into fp32 initializers and QDQ
pairs between Conv-like nodes are stripped. This keeps the exported tracker
model runnable while restoring loader-time Conv layout normalisation and weight
prepacking for yscv benchmarks. Regular, grouped, and depthwise Conv weights
are exported in standard OIHW quantized form before the yscv-fast cleanup folds
constant weight DQ nodes for reload; dead quantized tensors/scales are pruned
after fold/strip. Set `YSCV_QUANT_FAST=0` when debugging the fully explicit
QDQ graph.

### `YSCV_QUANT_INT8_FAST`

Runtime A/B knob for quantized ONNX execution. By default yscv folds
matching `DequantizeLinear -> [Relu] -> QuantizeLinear` boundaries into a
single quant-domain action and records those executions in
`quant_runtime_stats()`. Set `YSCV_QUANT_INT8_FAST=0` to force the explicit
Q/DQ boundary path while leaving standard `QLinearConv` / `QLinearMatMul`
kernels enabled. This is a debug/measurement escape hatch, not a production
tuning flag.

On Transformer workloads the tradeoff inverts: one big sgemm per
attention head is the bulk of the work, and an external BLAS
(Accelerate, OpenBLAS) outperforms yscv's hand-tuned blocked GEMM there.

```toml
# Default CPU path
yscv-onnx = { git = "https://github.com/enthropy7/YSCV", branch = "main" }

# Alternative with OpenBLAS on Linux or Windows
yscv-onnx = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["blas"] }
```

See [`performance-benchmarks.md`](performance-benchmarks.md) for the
tracker-specific numbers. On small-channel depthwise/pointwise models
like the tracker, the custom blocked-GEMM + streaming-fused Conv paths
beat a generic BLAS call, so the non-BLAS build is often faster there.

### `metal-backend` — Apple MPSGraph (macOS GPU, yscv's fastest backend on Apple Silicon)

Enables `compile_mpsgraph_plan` / `run_mpsgraph_plan` / pipelined
submit+wait API. Requires macOS 13+, best on Apple Silicon.

**Full guide**: [`mpsgraph-guide.md`](mpsgraph-guide.md) — when to use,
API, pipelining, troubleshooting, performance numbers.

Quick example:
```rust
use yscv_onnx::{OnnxLoader, compile_mpsgraph_plan, run_mpsgraph_plan};
let executable = OnnxLoader::load("model.onnx").build()?;
let plan = compile_mpsgraph_plan(&executable, &[("images", &sample)])?;
let outputs = run_mpsgraph_plan(&plan, &[("images", bytes)])?;
```

### `gpu` — wgpu cross-platform GPU (Linux / Windows / macOS)

Vulkan / Metal / DX12 / OpenGL via `wgpu`. Works on AMD, NVIDIA, Intel,
Apple, Adreno, Mali — single Rust binary.

**Full guide**: [`gpu-backend-guide.md`](gpu-backend-guide.md) — platform
selection, compiled plans, multi-GPU, NixOS LD setup, fp16/fp32
toggle, troubleshooting.

Quick example:
```rust
use yscv_onnx::{OnnxLoader, run_onnx_model_gpu};
let executable = OnnxLoader::load("model.onnx").build()?;
let outputs = run_onnx_model_gpu(&executable, inputs)?;
```

Runtime flags:
- `YSCV_GPU_FP32=1` — disable opportunistic fp16 (`SHADER_F16`),
  force every kernel + buffer through fp32. Output becomes 1-ULP
  identical to the CPU runner; latency rises ~12-15 % on memory-bound
  graphs. Use for accuracy A/B; ship default fp16.
- `WGPU_BACKEND={vulkan|dx12|metal|gl}` — pin the backend (wgpu env;
  default is "best-of"). Useful for forcing software fallback in CI.
- `WGPU_ADAPTER_NAME=...` — pick a specific GPU when multiple are
  visible.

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

Native platform camera APIs for live capture. Wraps `nokhwa` crate
which handles the three platforms uniformly.

Setup per platform:

- **Linux** — V4L2 always available, no extra install. Permissions:
  user must be in `video` group (`sudo usermod -aG video $USER`).
- **macOS** — AVFoundation, works out of the box. On first access
  macOS prompts for camera permission (`Info.plist` NSCameraUsageDescription
  needed for app bundles; console apps typically prompt in Terminal).
- **Windows** — MediaFoundation, works out of the box. UWP apps need
  `Webcam` capability in the manifest.

Setup in Cargo:
```toml
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["native-camera"] }
```

Usage:
```rust
use yscv_video::{CameraConfig, V4l2Camera};  // Linux

let mut cam = V4l2Camera::open(CameraConfig {
    device: "/dev/video0".into(),
    width: 1280, height: 720,
    fps: 60,
    format: yscv_video::PixelFormat::Nv12,
})?;
loop {
    let frame = cam.capture_frame()?;
    // process frame…
}
```

**On Rockchip boards**: V4L2 works; for zero-copy to NPU use
`VIDIOC_EXPBUF` to get a DMA-BUF fd, then `RknnBackend::wrap_fd` to
bind it as an NPU input. Full recipe in [`edge-deployment.md`](edge-deployment.md).

---

## Hardware video decode — `videotoolbox` / `vaapi` / `nvdec` / `media-foundation`

YSCV detects hardware availability at runtime. H.264 and HEVC have software
fallbacks. Automatic AV1 decoding requires NVDEC. The explicit AV1 software
path supports a subset of lossless key frames, including color and palettes.
Unsupported frames return a decoding error.

| Flag | Platform | Codecs |
|---|---|---|
| `videotoolbox` | macOS / iOS | H.264, HEVC, ProRes |
| `vaapi` | Linux | Progressive 4:2:0 H.264 Constrained Baseline/Main/High 8-bit and HEVC Main/Main 10 with explicit short-term references, weighted prediction, WPP, tiles and dependent segments |
| `nvdec` | Linux / Windows + NVIDIA | H.264, HEVC, AV1 (Ampere+) |
| `media-foundation` | Windows | H.264 and HEVC software fallback |

Setup:
```toml
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["videotoolbox"] }   # macOS
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["vaapi"] }          # Linux/Intel/AMD
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["nvdec"] }          # Linux/Windows NVIDIA
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["media-foundation"] }# Windows
```

System deps per platform:

- **macOS VideoToolbox**: built-in, no install.
- **Linux VA-API**: `sudo apt install libva-dev intel-media-va-driver`
  (or `mesa-va-drivers` for AMD). Check with `vainfo`.
- **NVIDIA NVDEC**: ships with the NVIDIA driver. `nvidia-smi` must work.
- **Windows MediaFoundation**: built into Windows 10+.

The hardware decoder selects an available backend:

```rust
use yscv_video::{VideoCodec, VideoDecoder, hw_decode::HwVideoDecoder};

let mut decoder = HwVideoDecoder::new(VideoCodec::H264)?;
let frame = decoder.decode(packet, timestamp_us)?;
```

See [`video-pipeline.md`](video-pipeline.md) for container parsing
(MP4/MKV), zero-copy decode, and performance numbers vs ffmpeg.

---

## Miscellaneous flags

### `neon-v7` — 32-bit ARM SIMD in `yscv-video`

Enabled by default. Requires nightly on 32-bit ARM for NEON intrinsics and
`target_feature`; execution still checks the cached runtime NEON capability.
This includes the contiguous RGB8-to-BGRA8 surface conversion. AArch64 NEON
and x86 SSSE3 do not require this feature; all paths have scalar fallbacks.
Disable default features for stable 32-bit ARM builds without NEON.

### `drm` — Linux KMS display output (yscv-video)

Direct framebuffer output via DRM/KMS. For headless edge devices
displaying video without X/Wayland.

Setup:
```bash
# User needs access to /dev/dri/card0
sudo usermod -aG video $USER
```

```toml
yscv-video = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["drm"] }
```

### `mpp` — Rockchip H.264 encoding

Enable `mpp` on [`yscv-video-mpp`](../crates/yscv-video-mpp/README.md)
for NV12 DMA-BUF input on 64-bit Linux. `librockchip_mpp.so` is loaded
at runtime. The feature is off by default and independent of `yscv-video`.

```toml
yscv-video-mpp = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["mpp"] }
```

### `profile` — per-op ONNX profiling

Instruments every op in the ONNX runner with wall-time measurement.
Useful to find which op is a bottleneck.

```toml
yscv-onnx = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["profile"] }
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

Overhead is small (~1% per op) but leave it off in production — the
counters persist across runs.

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
