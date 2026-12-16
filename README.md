> **Status: work in progress.** Report any bugs, unsoundness etc in issues or open a PR.
> The self-contained crates — `yscv-tensor`, `yscv-kernels`,
> `yscv-imgproc`, `yscv-video` — stand on their own already. Dropping the WIP label is the
> 1.0.0 milestone.

# yscv
![Crates.io User Total Downloads](https://img.shields.io/crates/udt/370586)
[![Crates.io](https://img.shields.io/crates/v/yscv)](https://crates.io/crates/yscv)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows%20%7C%20ARM64-lightgrey)
![MSRV](https://img.shields.io/badge/MSRV-1.94-blue?logo=rust)
![Rust](https://img.shields.io/badge/Rust-2024_edition-orange?logo=rust)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

YSCV runs ONNX models in Rust. Its CPU runtime supports 122 operators,
graph optimization and INT4/INT8 inference. You can add image processing,
video decoding and object detection independently.

### Project focus

**YSCV is built for CPU inference on edge devices** — Raspberry Pi, Rockchip / Allwinner SBCs, drone boards, factory PCs, anything ARM Cortex-A or low-power x86. The north star is a **drop-in replacement for ONNX Runtime's CPU execution provider**: load an ONNX model, call run, and a single crate auto-detects the best path for the host — no execution-provider wiring, no backend selection, no build-time target pinning. Hot paths are hand-tuned SIMD (NEON / AVX / SSE / scalar) with rayon multi-thread fork-join, selected at runtime by detected ISA, and — increasingly — by detected **microarchitecture** (see [`docs/microarch-dispatch.md`](docs/microarch-dispatch.md) for the vision and the dispatch roadmap). On a public Siamese tracker we are within ~7% of ORT-CPU single-thread on x86 and faster than ORT on ARM SBCs and Apple M1; **the CPU benchmarks (x86 / ARM / Apple M1) and the M1 GPU path (MPSGraph vs CoreML) are freshly measured on current hardware** (the YOLO / video Metal sections are still pending re-measurement) — see [`docs/performance-benchmarks.md`](docs/performance-benchmarks.md). Other backends — wgpu cross-platform GPU, Apple MPSGraph, Rockchip RKNN NPU, optional BLAS — exist as opt-in features and keep getting wider, but they're not the headline target. PRs are welcome; see [`CONTRIBUTING.md`](CONTRIBUTING.md).


### Agent-friendly documentation

YSCV is structured so that an AI coding agent can wire it into a downstream project end-to-end without prior context: every crate has a focused `README.md` describing its surface, [`docs/cookbook.md`](docs/cookbook.md) has recipes per task, [`docs/feature-flags.md`](docs/feature-flags.md) is exhaustive on Cargo features and runtime env knobs, [`AGENTS.md`](AGENTS.md) has the workflow + style rules verbatim, and per-op profile labels (`YSCV_RUNNER_PROFILE=path` dumps fused-path JSON) make hot-path issues self-diagnosing. The benefit is downstream: agents can build working code on top of yscv quickly, not the other way around. **Responsibility for any rests with and only with the human author submitting it.**

> **First time here?** → **[QUICKSTART](QUICKSTART.md)** (5 minutes to a running program) · **[Tutorial](docs/getting-started.md)** (full walkthrough) · **[Cookbook](docs/cookbook.md)** (recipes by task) · **[Feature flags](docs/feature-flags.md)** (what to enable for your target) · **[Edge / Rockchip](docs/edge-deployment.md)** (NPU deployment) · **[Examples](examples/README.md)** (worked code) · **[Troubleshooting](docs/troubleshooting.md)** (when things break) · **[Docs hub](docs/README.md)** (everything else)

We built this because deploying ML in production shouldn't require Docker containers with PyTorch, CUDA drivers, and a prayer. YSCV compiles to one binary that runs on a Raspberry Pi, a cloud VM, or a factory floor computer. Every hot path has hand-tuned SIMD for ARM and x86 — 603 `#[target_feature]`-gated functions selected by runtime CPU detection, so one binary picks the best path for the host it lands on.

## Quick Start

The `main` branch has a smaller API than the published `0.2.0` release.
Use a Git dependency to try it. See the [migration notes](CHANGELOG.md#unreleased)
if you already use the umbrella crate.

```toml
[dependencies]
yscv = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
```

Build the model once and reuse the runner. Replace the input name and
shape with those from your ONNX model.

```rust
use yscv::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxLoader::load("model.onnx").build()?;
    let runner = OnnxRunner::new(&model)?;
    let input = Tensor::zeros(vec![1, 3, 224, 224])?;
    let outputs = runner.run(&[("input", &input)])?;
    println!("{} outputs", outputs.len());
    Ok(())
}
```

## Object detection

From a checkout, run the [YOLO example](examples/src/yolo_detect.rs) with
a YOLOv8 or YOLO11 ONNX export and an image.

```bash
cargo run --release --example yolo_detect -- model.onnx photo.jpg
```

## Performance

YSCV is profiled and tuned on real edge hardware — the hot paths (Conv, MatMul,
depthwise, pointwise, the fused streaming kernels) are hand-written SIMD with
runtime dispatch, benchmarked per thread count against ONNX Runtime / XNNPACK on
the target board, and against NumPy / PyTorch / OpenCV / ffmpeg for the
standalone ops. The kernel work is mapped in
[docs/onnx-cpu-kernels.md](docs/onnx-cpu-kernels.md) (per-op hot-path map,
asm-vs-intrinsics coverage, A/B env toggles); the direction for broadening
per-hardware performance is in
[docs/microarch-dispatch.md](docs/microarch-dispatch.md).

> **Benchmarks (current CPU suite).** The CPU sections of
> [docs/performance-benchmarks.md](docs/performance-benchmarks.md) are freshly
> measured on fixed hardware with pinned competitor versions and a regenerable
> script. On a public Siamese tracker, AMD Ryzen 5 7500F (Zen 4):
> **8.63 ms / 1T (116 FPS), 2.52 ms / 6T (396 FPS)** — roughly 7% behind ONNX
> Runtime 1.24.4 single-thread, with ORT scaling better across cores (the gap
> widens to ~1.45× at 6T). **On the Orange Pi Zero 3 (Cortex-A53) — the actual
> deployment target — the picture inverts: yscv is 1.5–1.6× *faster* than ORT**
> on the same tracker (321 ms vs 496 ms / 1T). **On the Apple M1, yscv is
> 1.9× / 4.3× faster than ORT-CPU at 1 / 4 threads** (15.4 / 5.46 ms), and its
> MPSGraph GPU path runs the tracker at 1.26 ms sync (792 FPS, 1.3× over ORT
> CoreML) up to 2688 FPS pipelined. On single ops yscv is at parity
> with NumPy/PyTorch on memory-bound elementwise and faster on transcendentals
> and activations; it beats ORT-CPU across the board (on the A53, up to ~11× on
> activations like sigmoid/gelu). See
> [docs/performance-benchmarks.md](docs/performance-benchmarks.md) for the
> tables, methodology, and exact reproduction commands. The older
> YOLO / Metal / video numbers in that doc were measured on different
> hardware and dates and are marked *pending re-measurement* — treat those as
> provisional.

## What's inside

The workspace contains ten public crates. The `yscv` facade re-exports
`cpu`, `tensor`, `kernels` and `onnx`. Kernels and ONNX use `yscv-threadpool`
internally. Import `yscv-imgproc`, `yscv-video`, `yscv-video-mpp` and
`yscv-detect` directly in applications that need them.

| Crate | Purpose |
|-------|---------|
| `yscv-cpu` | Cached host CPU identity (`Microarch`, `CpuFeatures`, `host_cpu`) shared by runtime dispatch |
| `yscv-tensor` | N-dimensional tensor with 159 ops, f32/f16/bf16, SIMD-accelerated |
| `yscv-kernels` | CPU + GPU compute backends, 264 SIMD functions, 61 WGSL + 4 Metal shaders |
| `yscv-threadpool` | Shared parallel execution for kernels and ONNX |
| `yscv-imgproc` | 183 image processing ops (blur, edges, morphology, features, HOG, color) |
| `yscv-video` | H.264/HEVC/AV1 decoder (parallel tile/WPP, weighted prediction, AV1 inter MC), hardware decode, camera I/O, MP4 / MKV parsing, audio metadata |
| `yscv-video-mpp` | Standalone Rockchip H.264 encoder for NV12 DMA-BUF input (opt-in `mpp` feature) |
| `yscv-detect` | YOLOv8/v11 pipeline, NMS, heatmap decoding |
| `yscv-onnx` | 122 op ONNX CPU runtime, INT4/INT8 quantization, LLM generation (KV-cache, RoPE, GQA), graph optimizer, Metal/MPSGraph GPU |
| `yscv` | Inference facade and prelude |

## Building

```bash
cargo build --workspace --release
cargo test --workspace --release
cargo run --example image_processing -- photo.jpg ./output
cargo run --example yolo_detect -- model.onnx photo.jpg  # YOLOv8/v11 detection
```

### GPU / Metal (Apple Silicon)

```bash
# wgpu backend (Vulkan / Metal / DX12 — cross-platform)
cargo run --release --example bench_gpu --features gpu -- model.onnx

# Metal-native backend (macOS only)
cargo run --release --example bench_mpsgraph --features metal-backend  # MPSGraph + per-op comparison
cargo run --release --example bench_metal_yolo --features metal-backend
cargo run --release --example bench_mps_gemm  --features metal-backend

# Both features can be combined
cargo test --workspace --features metal-backend
cargo clippy --workspace --features metal-backend
```

The `gpu` feature uses wgpu and works on any platform with Vulkan, Metal, or DX12. The `metal-backend` feature talks to Metal directly via `metal-rs` and provides two backends: **MPSGraph** (whole-model graph compilation, the fastest of yscv's own backends on Apple Silicon — ~4.8 ms YOLOv8n *(measured on Apple M1, pending re-measurement)*; also exposes a triple-buffered `submit_mpsgraph_plan` / `wait_mpsgraph_plan` pipelined API that overlaps CPU marshaling with GPU compute for higher throughput on sustained inference, multi-input models supported) and **Metal per-op** (individual op dispatch with Winograd + MPS GEMM, fallback for unsupported models). On macOS, `metal-backend` is what you want.

### System dependencies

YSCV builds with zero required system dependencies. Optional:

- **OpenBLAS** (Linux/Windows) — faster matmul. `apt install libopenblas-dev` or `brew install openblas`. macOS uses Accelerate automatically.
- **protoc** — for ONNX proto generation. Without it, a built-in fallback is used. `apt install protobuf-compiler` or `brew install protobuf`.

### Feature flags

> **Full reference**: [`docs/feature-flags.md`](docs/feature-flags.md) —
> every flag, what it does, setup steps per platform, combination
> recipes, troubleshooting. Start there if unsure what to enable.

Quick summary of the big ones:

| Flag | What it does | Platforms |
|------|-------------|-----------|
| `gpu` | GPU acceleration via wgpu (Vulkan / Metal / DX12) | All |
| `metal-backend` | Metal-native GPU pipeline (yscv's fastest backend on Apple Silicon) | macOS only |
| `rknn` | Rockchip NPU via `librknnrt.so` (RK3588 / RK3576) or `librknnmrt.so` (RV1103 / RV1106) — `dlopen` at runtime, full SDK 2.4.3a0 | Linux ARM64 / ARMv7 (Rockchip device) |
| `native-camera` | Real camera capture (V4L2 / AVFoundation / MediaFoundation) | All |
| `blas` | OpenBLAS matmul on Linux/Windows (opt-in; default is yscv's hand-tuned kernels). macOS always uses Accelerate/AMX — no flag needed | Linux / Windows |

### Multi-architecture SIMD

All hot paths have hand-tuned SIMD for three architectures with runtime CPU detection:

| | macOS (Apple Silicon) | Linux/Windows (x86_64) | Linux (ARM64) |
|---|---|---|---|
| **f32 tensor ops** | NEON 4× unroll | AVX 4× unroll → SSE fallback | NEON 4× unroll |
| **u8 image ops** | NEON 16B/iter | AVX2 32B/iter → SSE2/SSSE3 16B/iter | NEON 16B/iter |
| **Activations** | NEON 3-term poly | AVX/SSE poly | NEON 3-term poly |
| **MatMul / Conv** | Accelerate AMX (always on) + NEON kernels | Hand-tuned AVX/SSE kernels (opt-in OpenBLAS) | Hand-tuned NEON kernels (opt-in OpenBLAS) |
| **Vectorized math** | vDSP (Accelerate) | AVX/SSE kernels | NEON kernels |
| **Threading** | GCD dispatch_apply (~0.3µs) | std::thread::scope (~1µs) | std::thread::scope (~1µs) |
| **GPU inference** | MPSGraph | wgpu/Vulkan | wgpu/Vulkan |
| **Softmax** | Fused NEON | Fused AVX/SSE | Fused NEON |
| **Bench-harness allocator** | mimalloc | mimalloc | mimalloc |

SIMD dispatch is automatic at runtime — no need for `-C target-cpu` flags (though they help: `-C target-cpu=apple-m1` or `-C target-cpu=native` for best codegen). The framework detects CPU features once through `yscv-cpu` and routes kernels through cached `host_cpu().features` gates. `yscv_kernels::runtime_dispatch_report()` exposes the typed CPU/kernel selection snapshot, while `runtime_config_report()` records active `YSCV_*` A/B overrides for reproducible benchmark logs. 603 `#[target_feature]`-gated functions total, all with scalar fallback for WASM/RISC-V/Miri.

The allocator row applies to the benchmark and latency harnesses, which all
install mimalloc so their numbers stay comparable. The library crates set no
global allocator — that is a whole-program choice, so it belongs to your
binary. If you want mimalloc in your own build, add the two lines yourself:

```rust
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;
```

### Recommended release profile

For best performance, the workspace already includes an optimized release profile in `Cargo.toml`:

```toml
[profile.release]
lto = "thin"
codegen-units = 1
```

For Apple Silicon specifically, add to `.cargo/config.toml`:

```toml
[target.aarch64-apple-darwin]
rustflags = ["-C", "target-cpu=apple-m1"]
```

## Architecture and recipes

See the [architecture guide](docs/architecture.md) for dispatch and threading.
The [cookbook](docs/cookbook.md) covers image preprocessing, ONNX inference,
YOLO detection, video, cross-compilation and benchmarking.

## License

Licensed under [LICENSE](LICENSE).
