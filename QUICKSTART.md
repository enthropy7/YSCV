# Quickstart

## Run an example

From a checkout of `main`, process the bundled test image. This writes
grayscale, blurred, edge and threshold images to `output/`.

```bash
cargo run --example image_processing -- examples/src/testtraffic.png output
```

For object detection, supply a YOLOv8 ONNX export with input `images`
and shape `[1, 3, 640, 640]`.

```bash
cargo run --release --example yolo_detect -- yolov8n.onnx examples/src/testtraffic.png
```

If a model fails with mismatched tensor layouts, see
[ONNX troubleshooting](docs/troubleshooting.md#onnx-tensor-layout-mismatch).

## Choose dependencies

The `main` branch contains breaking changes since the `0.2.0` release.
Use the same Git source for the YSCV dependencies in your project.

```toml
[dependencies]
yscv = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
```

[Load a model and run inference](crates/yscv/README.md) with
`yscv::prelude::*`. Add individual crates for the vision tasks you use.

| Task | Dependency | Import |
|---|---|---|
| Decode and resize images | `yscv-imgproc` | `yscv_imgproc` |
| Decode video or read a camera | `yscv-video` | `yscv_video` |
| Encode H.264 on Rockchip Linux | `yscv-video-mpp` with `mpp` | `yscv_video_mpp` |
| Preprocess YOLO inputs and decode detections | `yscv-detect` | `yscv_detect` |

Configure acceleration on `yscv-onnx` or `yscv-kernels`.
See the [feature guide](docs/feature-flags.md) for combinations.

## What to read next

| Goal | Doc |
|---|---|
| Full feature catalogue | [README.md](README.md) |
| Step-by-step tutorial through every layer | [docs/getting-started.md](docs/getting-started.md) |
| Recipes for specific tasks | [docs/cookbook.md](docs/cookbook.md) |
| RKNN / Rockchip deep dive | [docs/edge-deployment.md](docs/edge-deployment.md) |
| Things broken? Look here first | [docs/troubleshooting.md](docs/troubleshooting.md) |
| What every example does | [examples/README.md](examples/README.md) |
| How fast is fast | [docs/performance-benchmarks.md](docs/performance-benchmarks.md) |
| What yscv can do today | [docs/ecosystem-capability-matrix.md](docs/ecosystem-capability-matrix.md) |
