# ONNX inference

Start with the CPU path to establish a reference for your model. You can
[run a complete example without downloading weights](../crates/yscv-onnx/README.md#run-a-model-from-memory)
or [create a Rust application](getting-started.md).

## Inspect the model

From a repository checkout, pass a local ONNX export to the inspector.

```sh
cargo run --locked -p yscv-llm-bench --bin inspect -- model.onnx
cargo run --locked -p yscv-llm-bench --bin inspect -- model.onnx output0
```

The first command lists input names, output names and graph counts.
The optional second argument selects a node or output name and prints its
immediate inputs. The inspector reads the source graph before optimization.
Confirm the expected shapes, normalization and channel order with the exporter.

## Build once and reuse the runner

Use `yscv` as shown in [the root README](../README.md#run-inference-in-your-application).
This example assumes a single image input named `images` with dimensions
`[batch, channels, height, width]`. It checks the interface using zeros.
For meaningful predictions, replace the input with preprocessed data.

```rust
use yscv::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxLoader::load("model.onnx").build()?;
    println!("inputs {:?}", model.input_names());
    println!("outputs {:?}", model.output_names());

    let runner = OnnxRunner::new(&model)?;
    let input = Tensor::zeros(vec![1, 3, 640, 640])?;
    for _ in 0..2 {
        let outputs = runner.run(&[("images", &input)])?;
        for name in model.output_names() {
            let tensor = outputs.get(name).ok_or("missing model output")?;
            println!("{name} {:?}", tensor.shape());
        }
    }
    Ok(())
}
```

`OnnxRunner` borrows its `OnnxExecutable`. Keep the executable alive for
the runner's lifetime. Each `run` borrows named tensors for that call and
returns owned tensors keyed by output name. Iterate `output_names()` when
order matters. For multiple inputs, pass all the pairs in one slice.

```rust
let outputs = runner.run(&[("image", &image), ("mask", &mask)])?;
```

## Choose the right API

| Task | API | What to keep |
|---|---|---|
| Load a file or bytes | `OnnxLoader::load(path)` or `OnnxLoader::from_bytes(bytes)` | Call `build()` for execution |
| Inspect or edit a graph | `decode()` | The source `OnnxModel` |
| Execute an edited model | `OnnxLoader::from_model(&source).build()?` | Rebuild after further edits |
| Use borrowed inputs | `runner.run(&[("x", &input)])` | The caller retains the input tensors |
| Pass already prepared NHWC images | `runner.run_nhwc(&[("images", &image)], &["images"])` | The listed image tensors must already be NHWC |
| Transfer owned inputs | `runner.run_owned(inputs)` | Takes `rustc_hash::FxHashMap<String, Tensor>` |

`build()` produces an immutable snapshot. The optimized node list and
prepacked weights can differ from the original ONNX graph. Export edits
from the source model using `yscv_onnx::save_onnx_model_to_file`.

## Input and output checks

1. Match the names exactly. The example name `images` is model-specific.
2. Confirm dtype, batch dimension, channel order, pixel range and layout.
   Reshaping HWC data to CHW does not transpose the pixels.
3. For YOLO, preserve the resize scale and padding to map boxes back to the
   original image. See the [complete example](../examples/src/yolo_detect.rs).
4. Compare output names, shapes and values against a reference on the same
   input before applying postprocessing. Check finite values as well as tolerances.

## CPU threads

| Constructor | Policy |
|---|---|
| `OnnxRunner::new(&model)` | Uses the ambient Rayon pool |
| `OnnxRunner::with_threads(&model, 0)` | Selects performance cores when topology permits |
| `OnnxRunner::with_threads(&model, 1)` | Sequential runner |
| `OnnxRunner::with_threads(&model, n)` for `n >= 2` | Requests a thread count subject to the runtime's CPU and SMT limits |

When serving concurrent requests, measure total throughput and tail latency
with the intended number of sessions. Separate model loading, first-run
initialization and steady-state timing. See [CPU benchmarks](onnx-cpu-kernels.md#reproduction-commands).

## Diagnose an optimization issue

For a controlled comparison, build a second executable from the same
source with IR optimizations disabled.

```rust
let source = OnnxLoader::load("model.onnx").decode()?;
let normal = OnnxLoader::from_model(&source).build()?;
let reference = OnnxLoader::from_model(&source)
    .optimization_level(OptimizationLevel::Disabled)
    .build()?;
```

Run the same inputs through both. Record the model export settings,
input shapes, thread count and first divergent output. The
[troubleshooting guide](troubleshooting.md#onnx-tensor-layout-mismatch)
includes a YOLO11n layout issue and a command-line workaround.

## Accelerators and coverage

The [count of CPU dispatch arms](../context.md#metrics) does not imply
complete support for every operator attribute, opset or backend. Validate
each model on the intended device. Enabling a feature makes its API available.
The application chooses which backend to call.

| Backend | Entry point |
|---|---|
| [wgpu](gpu-backend-guide.md) | `run_onnx_model_gpu`, or a reusable GPU plan |
| [Apple MPSGraph](mpsgraph-guide.md) | `compile_mpsgraph_plan` and `run_mpsgraph_plan` |
| [Apple Metal per-op](mpsgraph-guide.md#fallback-options) | `compile_metal_plan` and `run_metal_plan` |
| [Rockchip RKNN](edge-deployment.md) | Prepare a compatible RKNN model and use the `yscv-kernels` API |
