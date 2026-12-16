# yscv — Agent and Contributor Guide

This document describes what the yscv project is, how it works, and the rules for making changes. It is written for both human contributors and AI coding agents.

## What is yscv?

YSCV runs ONNX models in Rust. The project focuses on CPU inference,
image processing, video decoding and object detection.

## Project shape

The workspace has ten library crates, two benchmark apps (`apps/bench`
and `apps/llm-bench`) and 16 examples. Run `cargo test --workspace` for
the default suite. CI also checks feature combinations and benchmarks.

Key crates and what they do:

- **yscv-tensor** — the foundation. 159 tensor methods, f32/f16/bf16 dtype, SIMD (AVX/SSE/NEON).
- **yscv-kernels** — CPU and GPU compute backends. SIMD dispatch (AVX + SSE + NEON with scalar fallback), 61 WGSL + 4 Metal compute shaders, rayon threading.
- **yscv-cpu** detects host CPU features for runtime dispatch.
- **yscv-threadpool** provides parallel execution for ONNX and kernels.
- **yscv-imgproc** — 183 free public image processing functions in `ops/`. The u8 operations (grayscale, blur, morphology, edge detection, resize) have hand-written NEON, AVX2 and SSE/SSSE3 SIMD and beat OpenCV 4.13 on all benchmarked operations.
- **yscv-video** — H.264/HEVC software decode (4.5×/1.4× faster than ffmpeg), MP4/MKV demux, HW decode (VideoToolbox/VAAPI/NVDEC/MediaFoundation), audio metadata extraction (AAC/ALAC/Opus/Vorbis/MP3/FLAC), camera I/O (V4L2/AVFoundation/MediaFoundation via `nokhwa`). 220 tests, 21 named SIMD functions (8 NEON + 11 SSE2 + 2 AVX2).
- **yscv-video-mpp** provides hardware H.264 encoding on Rockchip Linux boards.
- **yscv-detect** — YOLOv8 + YOLOv11 ONNX pipelines, NMS (hard/soft/batched), heatmap decoding, anchor generation, RoI pool/align.
- **yscv-onnx** — 122-op ONNX CPU runtime with INT8 quantization, graph optimization (Conv+BN folding, constant folding, Conv+ReLU/BN+ReLU fusion, dead code elimination), fp16/bf16 cast-compute-cast, dynamic shapes; Metal/MPSGraph plan compiler with ~17 op kinds.
- **yscv** re-exports the CPU, tensor, kernel and ONNX APIs.

## Performance philosophy

Hot paths use hand-written SIMD intrinsics with runtime feature detection. The dispatch pattern is consistent across the codebase:

1. On macOS, GCD `dispatch_apply` for near-zero-overhead parallelism.
2. On all platforms, rayon work-stealing for multi-threaded execution.
3. aarch64 NEON and x86_64 SSE/SSSE3 SIMD paths for all u8 image ops.
4. Scalar fallback for everything else (other architectures, miri).

The `[profile.release]` uses `lto = "thin"` and `codegen-units = 1`. Target-specific CPU flags are set in `.cargo/config.toml` (apple-m1, neoverse-n1, x86-64-v3).

## Project priorities (read this first)

The project's centre of gravity is **CPU inference on edge devices** —
Cortex-A SBCs, Rockchip / Allwinner boards, low-power x86, drone
flight controllers. Every change is judged against that target first.
Other backends (wgpu GPU, Apple MPSGraph, Rockchip RKNN, x86 BLAS)
are valuable opt-in extensions but never trump CPU edge perf in a
trade-off. If you're not sure which side a change falls on, run
`onnx-fps` (or the closest representative microbench) on a Cortex-A
class CPU before and after — that's the canonical comparison.

Within that target, three things matter, in order:

1. **Blazing fast.** Anything that lands on a hot path needs SIMD
   coverage (NEON + AVX/SSE + scalar fallback), runtime feature
   detection, and a measured win over the previous code on the
   shape range it targets. "It compiles and the test passes" is
   not enough for an inference loop.
2. **Minimal code.** Smallest correct change. Iterators over hand
   loops where the compiler vectorises them; no unwrap, no dead
   code, no `#[allow(dead_code)]` shortcuts. New abstractions only
   if they earn their keep — three similar lines beat a premature
   trait family.
3. **New functionality is welcome** — but only with the full kit:
   correctness tests (unit + integration where shapes vary),
   criterion microbench against a known baseline, and at least one
   end-to-end use case (a public model, a CLI flag, an `examples/`
   demo, or a `private/onnx-fps` recipe). Fancy code without a
   workload that exercises it accumulates dead weight.

PRs are welcome. The bar is high but the path is documented; if
you're improving an SBC inference number or fixing an issue, that
goes in fast.

## Rules for making changes

Every change should follow this workflow:

1. **Confirm scope** — understand what you are changing and why.
2. **Implement minimally** — make the smallest correct change. Do not over-engineer.
3. **Test** — add or update tests. New logic needs tests. Performance code needs benchmarks.
4. **Document** — if behavior or public APIs changed, update docs in the same commit.
5. **Update capability matrix** — if a new capability was added, update `docs/ecosystem-capability-matrix.md`.
6. **Check freshness** — verify that `AGENTS.md` and `context.md` still reflect reality.

### Technical constraints

- No Python bindings or Python runtime in the main path.
- `unsafe` is allowed only on measured hot paths, must include `SAFETY` comments, and must pass `cargo +nightly miri test`.
- Use `thiserror` for error enums. Do not hand-write `Display`/`Error` impls.
- Public APIs must be documented.
- Prefer Rust-native implementations over C/C++ wrappers.

### Quality gate

- New logic must have tests (unit, integration, or golden-file where relevant).
- Performance-sensitive code should have benchmarks.
- Core numerical operators need reference-parity tests against documented formulas.
- Public API changes require documentation updates.

## Capability tracking

See [the capability matrix](docs/ecosystem-capability-matrix.md) for current coverage and gaps.

## Roadmap

- HEVC CTU decoding (H.265 video) — infrastructure complete, CTU decode in progress.
- Async GPU command buffer queueing — for overlapped compute/transfer.
