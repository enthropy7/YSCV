# yscv examples

Each example is self-contained and runs with a single `cargo run`
command. They're grouped by what you're trying to learn — start at the
top of whichever section matches your goal.

> **First time here?** Read [QUICKSTART.md](../QUICKSTART.md) first —
> it's the 5-minute path to a working program.

---

## Image processing

| Example | What it shows |
|---|---|
| **[image_processing.rs](src/image_processing.rs)** | Load → grayscale → blur → save. The "hello world" of yscv. |

```bash
cargo run --release --example image_processing -- photo.jpg ./output
```

## Detection

| Example | What it shows |
|---|---|
| **[detect_objects.rs](src/detect_objects.rs)** | Draw simulated detections on an image. |
| **[yolo_detect.rs](src/yolo_detect.rs)** | YOLOv8/v11 with the full pipeline — preprocess, run, NMS, decode bboxes. See [troubleshooting](../docs/troubleshooting.md#onnx-tensor-layout-mismatch) for layout errors. |
| **[yolo_vis.rs](src/yolo_vis.rs)** | YOLO + draw bounding boxes onto the image, save annotated output. |

```bash
cargo run --release --example yolo_detect -- yolov8n.onnx photo.jpg
cargo run --release --features metal-backend --example yolo_vis -- yolov8n.onnx photo.jpg out.png
```

## Kernel inference

[kan_sensor.rs](src/kan_sensor.rs) runs a KAN layer with sensor data.

## ONNX inference (CPU + GPU)

| Example | What it shows | Features |
|---|---|---|
| **[bench_gpu.rs](src/bench_gpu.rs)** | wgpu (Vulkan / Metal / DX12) inference benchmark. | `gpu` |
| **[bench_mpsgraph.rs](src/bench_mpsgraph.rs)** | Apple MPSGraph: CPU vs Metal-per-op vs MPSGraph for any ONNX. | `metal-backend` |
| **[bench_mpsgraph_only.rs](src/bench_mpsgraph_only.rs)** | MPSGraph alone, focused on plan compile + dispatch latency. | `metal-backend` |
| **[bench_metal_yolo.rs](src/bench_metal_yolo.rs)** | YOLO on Metal-per-op (Winograd + MPS GEMM). | `metal-backend` |
| **[bench_metal_conv.rs](src/bench_metal_conv.rs)** | Single-op Conv2d benchmark on Metal — for diagnosing kernel perf. | `metal-backend` |
| **[bench_metal_vball.rs](src/bench_metal_vball.rs)** | VballNet (DSConv) inference on Metal vs CPU. | `metal-backend` |
| **[bench_mps_gemm.rs](src/bench_mps_gemm.rs)** | Raw MPS GEMM benchmark — establishes the "ceiling" for matmul-bound models. | `metal-backend` |
| **[debug_metal_yolo.rs](src/debug_metal_yolo.rs)** | Per-op profiling for YOLO on Metal — finds which op is slow. | `metal-backend` |
| **[bench_vball_cpu.rs](src/bench_vball_cpu.rs)** | VballNet CPU inference for comparison against the Metal version. | none |

```bash
cargo run --release --example bench_gpu --features gpu -- model.onnx
cargo run --release --features metal-backend --example bench_mpsgraph
```

## Video

| Example | What it shows |
|---|---|
| **[bench_video_decode.rs](src/bench_video_decode.rs)** | H.264 / HEVC / AV1 decoder benchmark vs ffmpeg. |
| [edge_pipeline.rs](src/edge_pipeline.rs) | Synthetic frame processing using `yscv-video`. |

```bash
cargo run --release --example bench_video_decode -- video.mp4
```

## Choosing a feature combination

The "Features" column above tells you which `--features` flag(s) the
example needs. Defaults:

```bash
cargo run --release --example <name>                              # CPU only
cargo run --release --features gpu --example <name>               # + wgpu cross-platform GPU
cargo run --release --features metal-backend --example <name>     # + Metal-native (macOS)
cargo run --release --features rknn --example <name>              # + Rockchip NPU (Linux ARM)
```

For build performance, combine features in a single `cargo build` —
incremental compile shares the upstream artifacts.

## Running on real hardware

Most examples accept a `model.onnx` / image / video as a CLI argument.
Check the input name and shape expected by the example.

```bash
# Download a YOLO model
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.onnx

cargo run --release --example yolo_detect -- yolov8n.onnx photo.jpg
cargo run --release --features metal-backend --example bench_mpsgraph -- yolov8n.onnx 50
```

## Got stuck?

| Symptom | Doc |
|---|---|
| Build fails, missing system lib | [docs/troubleshooting.md](../docs/troubleshooting.md) |
| `librknnrt.so not found` on Mac/dev host | Expected — RKNN dispatcher only loads on the actual board |
| Inference works but slow | [docs/performance-benchmarks.md](../docs/performance-benchmarks.md) for expected numbers per backend |
| Want to write a custom op | [docs/architecture.md](../docs/architecture.md) explains kernel dispatch |
