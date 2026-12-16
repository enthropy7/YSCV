# yscv documentation

Pick your starting point.

## Just landed here?

| You want to... | Read first |
|---|---|
| Run something **right now** (5 min) | [QUICKSTART.md](../QUICKSTART.md) |
| Walk through the framework end-to-end | [getting-started.md](getting-started.md) |
| Find recipes for a specific task | [cookbook.md](cookbook.md) |
| Try the worked examples | [../examples/README.md](../examples/README.md) |
| Something is broken | [troubleshooting.md](troubleshooting.md) |

---

## By topic

### Getting started

- **[QUICKSTART.md](../QUICKSTART.md)** — run image processing and ONNX inference.
- **[getting-started.md](getting-started.md)** — full progressive
  tutorial through every layer of the framework. Start here for a
  proper walkthrough.
- **[cookbook.md](cookbook.md)** — recipes for inference and vision.

### Inference

- **[onnx-inference.md](onnx-inference.md)** — ONNX runtime: CPU
  (122 ops), Apple MPSGraph, wgpu (cross-platform GPU). Triple-
  buffered submit/wait API for sustained throughput.
- **[onnx-cpu-kernels.md](onnx-cpu-kernels.md)** — CPU hot-path map
  for ONNX Conv/MatMul: fused kernels, asm vs intrinsics coverage,
  Orange Pi tracker numbers, and A/B env toggles.
- **[microarch-dispatch.md](microarch-dispatch.md)** — north-star
  vision (drop-in ORT-CPU replacement, one crate, runtime auto-detect)
  and the per-microarchitecture kernel dispatch architecture: the
  `Cpu`/`Microarch` identity layer, capability-first selection table,
  per-core kernel files, and the zero-regression phased roadmap.
- **[mpsgraph-guide.md](mpsgraph-guide.md)** — standalone guide for
  the Apple Silicon MPSGraph path: when to use, full API reference,
  sync vs pipelined, multi-input models, fallback, troubleshooting.
  One-stop shop for yscv's fastest backend on macOS.
- **[gpu-backend-guide.md](gpu-backend-guide.md)** — standalone guide
  for the wgpu cross-platform GPU path (Vulkan / Metal / DX12 / GL):
  platform selection, compiled f16 plans, multi-GPU,
  WGPU_BACKEND env var, troubleshooting. The one to read on
  Linux/Windows.
- **[feature-flags.md](feature-flags.md)** — canonical reference for
  every Cargo feature flag across the workspace: what it does, setup
  per platform, combination recipes.
- **[env-vars.md](env-vars.md)** — canonical reference for every
  environment variable the workspace reads: kernel A/B knobs, thread
  pool, profiling, Metal/wgpu, benches and CI scripts, with defaults
  and value-parsing rules.
- **[../crates/yscv-onnx/README.md](../crates/yscv-onnx/README.md)** —
  ONNX-specific layer documentation.
- **[../crates/yscv-kernels/README.md](../crates/yscv-kernels/README.md)** —
  CPU SIMD + GPU kernels, RKNN backend with full SDK 2.4.3a0
  coverage.

### Video

- **[video-pipeline.md](video-pipeline.md)** — H.264 / HEVC / AV1
  software decode (faster than ffmpeg), hardware decode
  (VideoToolbox / VAAPI / NVDEC / MediaFoundation), MP4 / MKV
  container parsing, audio metadata.
### Architecture & references

- **[architecture.md](architecture.md)** — crate dependency layers,
  `yscv-cpu` host identity, SIMD dispatch model (AVX-512/AVX2/AVX/SSE/NEON +
  scalar fallback), threading strategy, memory patterns, source-file map.
- **[ecosystem-capability-matrix.md](ecosystem-capability-matrix.md)** —
  canonical map of every capability area, status, and gap relative
  to a Python CV/DL stack.
- **[performance-benchmarks.md](performance-benchmarks.md)** — measured
  CPU tracker + single-op tables vs onnxruntime / NumPy / PyTorch (x86
  Zen 4 + Orange Pi A53), with methodology and reproduction commands;
  Apple-Silicon / Metal / video sections retained as provisional.
- **[api-stability.md](api-stability.md)** — versioning policy,
  per-crate stability tiers, release checklist, publish order.

### Operations

- **[troubleshooting.md](troubleshooting.md)** — common build /
  runtime / performance errors with concrete fixes per platform.

### Per-crate READMEs

| Crate | What it does |
|---|---|
| [yscv](../crates/yscv/README.md) | Inference facade and prelude. |
| [yscv-cpu](../crates/yscv-cpu/README.md) | Cached host CPU identity and runtime feature detection shared by dispatch. |
| [yscv-tensor](../crates/yscv-tensor/README.md) | N-dim tensor with 159 ops, f32/f16/bf16, SIMD-aligned storage. |
| [yscv-kernels](../crates/yscv-kernels/README.md) | CPU + GPU compute backends, 292 SIMD functions, RKNN bindings. |
| [yscv-threadpool](../crates/yscv-threadpool/README.md) | Parallel execution for kernels and inference. |
| [yscv-imgproc](../crates/yscv-imgproc/README.md) | 183 image-processing ops (blur, edges, morphology, features, color). |
| [yscv-video](../crates/yscv-video/README.md) | H.264/HEVC/AV1 codecs, hardware decode, MP4/MKV, V4L2 camera, audio. |
| [yscv-video-mpp](../crates/yscv-video-mpp/README.md) | Rockchip H.264 hardware encoding. |
| [yscv-detect](../crates/yscv-detect/README.md) | YOLOv8/v11 pipeline, NMS, heatmap decoding. |
| [yscv-onnx](../crates/yscv-onnx/README.md) | 122 op ONNX CPU runtime, INT4/INT8 quantization, LLM generation, MPSGraph GPU. |

---

## By role

### "I'm building a CV product, want a single binary"

1. [QUICKSTART](../QUICKSTART.md) — run the examples.
2. [cookbook.md §image processing](cookbook.md) — find the ops you need.
3. [yscv-imgproc README](../crates/yscv-imgproc/README.md) — the full op catalogue.

### "I'm deploying on a Rockchip / drone / FPV board"

1. [Feature flags](feature-flags.md) — select the backend.
2. [Edge deployment](edge-deployment.md) — RKNN support and memory requirements.
3. [Troubleshooting](troubleshooting.md) — diagnose build and runtime problems.

### "I'm evaluating yscv for production"

1. [README.md (top-level)](../README.md) — what is yscv, what's the pitch.
2. [performance-benchmarks.md](performance-benchmarks.md) — how fast on what hardware vs whom.
3. [ecosystem-capability-matrix.md](ecosystem-capability-matrix.md) — capability gaps vs Python stack.
4. [architecture.md](architecture.md) — design philosophy + crate layering.
5. [api-stability.md](api-stability.md) — versioning + breaking-change policy.

### "I want to contribute"

1. [architecture.md](architecture.md) — understand the layers first.
2. [ecosystem-capability-matrix.md](ecosystem-capability-matrix.md) — find what's missing.
3. [api-stability.md](api-stability.md) — what's safe to change vs needs RFC.
4. Open an issue or PR. We respond fast.
