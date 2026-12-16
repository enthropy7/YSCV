# yscv — Project Context

Current state of the yscv framework.

Project priority is CPU inference on edge devices (Cortex-A SBCs,
low-power x86). GPU and RKNN backends are opt-in. See
[`README.md`](README.md) and [`AGENTS.md`](AGENTS.md) for the rules
and PR workflow.

## Architecture

10 library crates, 2 benchmark apps, 1 examples crate (16 examples).

```
yscv workspace
├── yscv-cpu             ← Cached host CPU identity and runtime feature detection
├── yscv-tensor          ← N-dimensional tensor, f32/f16/bf16, SIMD ops
├── yscv-kernels         ← CPU + GPU compute backends, SIMD, RKNN NPU
├── yscv-threadpool      ← Work-stealing pool + rayon scope abstraction, opt-in PersistentSection
├── yscv-imgproc         ← 183 image ops, u8/f32 SIMD
├── yscv-video           ← H.264/HEVC/AV1 decode, V4L2, MJPEG, H.264 encode, MAVLink, overlay, framebuffer, checked byte surfaces, latest-frame broadcast
├── yscv-video-mpp       ← Rockchip H.264 encoding from NV12 DMA-BUF frames
├── yscv-detect          ← YOLOv8/v11, NMS, heatmap, RoI align
├── yscv-onnx            ← 122-op ONNX runtime, OnnxLoader source decode → IR → OnnxExecutable planning, INT4/INT8 quantization (incl. fused PW->DW + DW->PW chain actions with SIMD requant epilogue), GPU, Metal, KV-cache, generation
└── yscv                 ← Facade re-exporting cpu, tensor, kernels and onnx
```

## Verification

Run `cargo test --workspace` for the local test total. Target and feature
selection affect which tests run. `bash scripts/check-doc-counts.sh`
checks the API and shader counts below against source.

## Metrics

| Metric | Value |
|--------|-------|
| ONNX operators | **122** |
| Tensor methods | **159** |
| Imgproc ops | **183** |
| WGSL + Metal shaders | **61 + 4** |
| Unsafe blocks in the ten files checked by `scripts/check-safety-comments.sh` | **256** |
| Fuzz targets | **5** |

## Build

- Edition 2024, MSRV 1.94
- Release: `lto = "thin"`, `codegen-units = 1`
- BLAS uses Accelerate on macOS and optional OpenBLAS on Linux and Windows
- GPU: wgpu (Vulkan/Metal/DX12) + Metal-native
- NPU: RKNN (Rockchip, `--features rknn`)
