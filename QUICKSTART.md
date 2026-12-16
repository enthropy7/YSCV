# Quickstart

<!-- Updated for YSCV 0.3.0 by @enthropy7, 2026-12-16. -->

## Run an example

From a checkout of `v0.3.0`, run the ONNX example in the crate documentation.
It creates a ReLU model in memory, loads it and checks that `[-2, 0, 3]`
becomes `[0, 0, 3]`.

```sh
cargo test --locked -p yscv-onnx --doc
```

Next, process the bundled test image. This writes
grayscale, blurred, edge and threshold images to `output/`.

```bash
cargo run --example image_processing -- examples/src/testtraffic.png output
```

For object detection, supply a YOLOv8 ONNX export with input `images`
and shape `[1, 3, 640, 640]`.

```bash
cargo run -p yscv-llm-bench --bin inspect -- yolov8n.onnx
cargo run --release --example yolo_detect -- yolov8n.onnx examples/src/testtraffic.png
```

The inspector prints input and output names before optimization. Check the
shape and preprocessing against the model export settings.

If a model fails with mismatched tensor layouts, see
[ONNX troubleshooting](docs/troubleshooting.md#onnx-tensor-layout-mismatch).

## Choose dependencies

Use the same minor version for all YSCV dependencies. To upgrade an
existing project, see the [migration guide](docs/api-stability.md#migrating-from-020).

```toml
[dependencies]
yscv = "0.3"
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
| Project overview and crate selection | [README.md](README.md) |
| Create an application and run a model | [docs/getting-started.md](docs/getting-started.md) |
| Recipes for specific tasks | [docs/cookbook.md](docs/cookbook.md) |
| RKNN / Rockchip deep dive | [docs/edge-deployment.md](docs/edge-deployment.md) |
| Diagnose build and runtime errors | [docs/troubleshooting.md](docs/troubleshooting.md) |
| What every example does | [examples/README.md](examples/README.md) |
| Historical benchmark results | [docs/performance-benchmarks.md](docs/performance-benchmarks.md) |
| What yscv can do today | [docs/ecosystem-capability-matrix.md](docs/ecosystem-capability-matrix.md) |
