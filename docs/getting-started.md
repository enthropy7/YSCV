# Getting started with YSCV

This tutorial uses the unreleased API on `main`. You need Rust 1.94 or later.

## Step 1 — Create a project

```bash
cargo new vision-demo
cd vision-demo
```

Replace the empty `[dependencies]` section of `Cargo.toml` with this one. The `yscv` prelude supplies
inference types. Import image functions from `yscv_imgproc`.

```toml
[dependencies]
yscv = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
yscv-imgproc = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
```

## Step 2 — Process an image

Copy an RGB JPEG to `vision-demo/input.jpg`. Replace `src/main.rs` with
the following program and run it from the project root. It writes a
blurred grayscale image to `output.png`.

```rust
use yscv_imgproc::{gaussian_blur_3x3, imread, imwrite, rgb_to_grayscale};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = imread("input.jpg")?;
    let gray = rgb_to_grayscale(&img)?;
    let blurred = gaussian_blur_3x3(&gray)?;
    imwrite("output.png", &blurred)?;
    Ok(())
}
```

```bash
cargo run --release
```

See [the image processing recipes](cookbook.md#image-processing) for more transforms.

---

## Step 3 — Run a pre-trained ONNX model

Save your YOLOv8 ONNX export as `vision-demo/yolov8n.onnx` and replace
`src/main.rs` with the program below. Check that the input name is `images` and
the shape is `[1, 3, 640, 640]`. This example runs one zero-filled input
to check the model interface.

```rust
use yscv::prelude::*;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let executable = OnnxLoader::load("yolov8n.onnx").build()?;
    let runner = OnnxRunner::new(&executable)?;
    let input = Tensor::zeros(vec![1, 3, 640, 640])?;
    for (name, tensor) in runner.run(&[("images", &input)])? {
        println!("{name} {:?}", tensor.shape());
    }
    Ok(())
}
```

```bash
cargo run --release
```

For a real image, follow the [YOLO example](../examples/src/yolo_detect.rs).
It resizes the image, converts it to NCHW and decodes the model outputs.

## Step 4 — Choose an accelerator

The CPU path uses runtime SIMD dispatch. For accelerated builds, enable
the matching [feature](feature-flags.md) on the underlying crate.
See the [wgpu](gpu-backend-guide.md), [MPSGraph](mpsgraph-guide.md)
and [Rockchip](edge-deployment.md) guides for model setup and execution.

## Where to next

| If you want to... | Read |
|---|---|
| Browse image-processing ops | [Image processing](cookbook.md#image-processing) |
| Decode video and check codec limits | [docs/video-pipeline.md](video-pipeline.md) |
| Cross-compile for ARM Linux | [docs/cookbook.md §cross-compilation](cookbook.md#cross-compilation-and-deployment) |
| Understand the architecture | [docs/architecture.md](architecture.md) |
| Compare against PyTorch / OpenCV / ORT | [docs/performance-benchmarks.md](performance-benchmarks.md) |
| Wire up a custom NPU op | [docs/edge-deployment.md §custom ops](edge-deployment.md) |
| See what's still missing | [docs/ecosystem-capability-matrix.md](ecosystem-capability-matrix.md) |
| Diagnose errors | [docs/troubleshooting.md](troubleshooting.md) |
