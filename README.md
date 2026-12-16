# YSCV

<!-- YSCV Community licensing update by @enthropy7, 2026-12-16. -->

[![Crates.io](https://img.shields.io/crates/v/yscv)](https://crates.io/crates/yscv)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows%20%7C%20ARM64-lightgrey)
![MSRV](https://img.shields.io/badge/MSRV-1.94-blue?logo=rust)
![Rust](https://img.shields.io/badge/Rust-2024_edition-orange?logo=rust)
[![Community License 1.0](https://img.shields.io/badge/Community_License-1.0-blue.svg)](LICENSE)

YSCV runs ONNX models in Rust, with a focus on CPU inference on ARM and
x86 devices. It also provides separate libraries for image processing,
video I/O and object detection. The CPU inference path runs without a
Python interpreter or an ONNX Runtime installation.

**Development branch.** The API on `main` has changed since `0.2.0`.
Existing applications can stay on the published release. For the new
imports, see [migration notes](docs/api-stability.md#migrating-from-020).

[Quickstart](QUICKSTART.md) · [Examples](examples/README.md) ·
[Documentation](docs/README.md) · [Troubleshooting](docs/troubleshooting.md)

## Try it from a checkout

Use Rust 1.94 or later. These commands exercise an ONNX model created
in memory and process the bundled image. No model download is needed.

```sh
cargo test --locked -p yscv-onnx --doc
cargo run --locked --example image_processing -- examples/src/testtraffic.png output
```

The first command checks the [ReLU result](crates/yscv-onnx/README.md#run-a-model-from-memory).
The second writes four PNGs to `output/`. For detection, supply a YOLOv8
ONNX export and follow the [model checks](QUICKSTART.md#run-an-example).

## Run inference in your application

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

For multiple inputs, pass a pair for each name in `model.input_names()`.
Look up outputs by name. The [inference guide](docs/onnx-inference.md)
covers input layout, threading, graph optimization and model diagnostics.

## Choose a crate

The ten public crates share one workspace. `yscv` brings in the CPU, tensor,
kernel and ONNX libraries directly and the thread pool transitively.
Import the vision libraries separately when your application needs them.

| Crate | Use it for |
|---|---|
| [yscv](crates/yscv/README.md) | Inference prelude and `cpu`, `tensor`, `kernels`, `onnx` modules |
| [yscv-onnx](crates/yscv-onnx/README.md) | ONNX loading, graph optimization, CPU inference, quantization and optional hardware backends |
| [yscv-tensor](crates/yscv-tensor/README.md) | Tensor storage, broadcasting, indexing and reductions |
| [yscv-kernels](crates/yscv-kernels/README.md) | Convolution, matrix multiplication, attention and hardware dispatch |
| [yscv-cpu](crates/yscv-cpu/README.md) | Cached CPU identity and instruction set detection |
| [yscv-threadpool](crates/yscv-threadpool/README.md) | Parallel execution shared by kernels and ONNX |
| [yscv-imgproc](crates/yscv-imgproc/README.md) | Image I/O, color conversion, resizing and preprocessing |
| [yscv-video](crates/yscv-video/README.md) | MP4/MKV, supported H.264, HEVC and AV1 streams, cameras and frame delivery |
| [yscv-video-mpp](crates/yscv-video-mpp/README.md) | Hardware H.264 encoding from NV12 DMA-BUF frames on Rockchip Linux |
| [yscv-detect](crates/yscv-detect/README.md) | YOLO decoding, letterboxing, NMS and heatmaps |

## Build and deployment

```sh
cargo build --locked --release -p yscv
cargo test --locked --workspace
cargo doc --locked --workspace --no-deps
```

Install `protoc` for ONNX schema generation. The build script has a
fallback for hosts without it. The libraries leave the global allocator
to the application. The workspace release profile uses thin LTO and one
code generation unit.

| Target | Configuration |
|---|---|
| ARM64 or x86 CPU | Start with defaults. SIMD paths are selected at runtime. |
| Linux or Windows with OpenBLAS | Enable `yscv-onnx/blas` and install OpenBLAS. macOS uses Accelerate. |
| Vulkan, Metal or DX12 via wgpu | Enable `yscv-onnx/gpu` and use the [GPU API](docs/gpu-backend-guide.md). |
| Apple Silicon | Enable `yscv-onnx/metal-backend` and compile a [Metal or MPSGraph plan](docs/mpsgraph-guide.md). |
| Rockchip NPU | Use `yscv-kernels/rknn` with a compatible runtime and [RKNN model](docs/edge-deployment.md). |

Configure features on the [individual crates](docs/feature-flags.md).
Check [model and codec limits](docs/ecosystem-capability-matrix.md) before deployment.

## Performance

Use the [benchmark archive](docs/performance-benchmarks.md) to compare
specific models, hardware and thread counts. For your own measurements,
see the [reproduction commands](docs/onnx-cpu-kernels.md) and
[profiling controls](docs/env-vars.md#profiling).

## Contributing

All contributions are subject to the [Contributor License Agreement](CLA.md).
Contributors retain copyright and authorize commercial use and sublicensing,
including use in proprietary products. [Contribution guidelines](CONTRIBUTING.md)
cover submission, confirmation and technical review.

## License

The [Apache 2.0 baseline](https://github.com/enthropy7/YSCV/tree/9b41e240744a332411b27c13c2067bc6c8606503)
and earlier releases keep their original licenses. See [NOTICE](NOTICE).

The [YSCV Community License](LICENSE) permits noncommercial personal,
educational and research use of new material. Modifications, including
local changes, require submission within 30 calendar days and before
distribution.

For commercial licensing or evaluation, [contact @enthropy7](https://github.com/enthropy7/YSCV/issues/new?template=licensing.md).
