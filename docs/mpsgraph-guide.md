# MPSGraph on Apple Silicon

Use `metal-backend` on macOS to compile an ONNX executable into a reusable
MPSGraph plan. The CPU runner is a useful reference for the same inputs.

```toml
[dependencies]
yscv-onnx = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["metal-backend"] }
yscv-tensor = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
```

## Synchronous inference

The compiler takes named tensor references. The run and submit calls take
named slices of f32 values. Results are `Tensor` values keyed by output name.

```rust
use yscv_onnx::{OnnxLoader, compile_mpsgraph_plan, run_mpsgraph_plan};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxLoader::load("model.onnx").build()?;
    let image = Tensor::zeros(vec![1, 3, 640, 640])?;
    let plan = compile_mpsgraph_plan(&model, &[("images", &image)])?;
    let outputs = run_mpsgraph_plan(&plan, &[("images", image.data())])?;
    for (name, tensor) in outputs {
        println!("{name} {:?}", tensor.shape());
    }
    Ok(())
}
```

Keep the plan for subsequent frames with the same model, input names and
shapes. Rebuild if any of these change. Verify the input names on your
own export with `model.input_names()`.

## Multiple inputs

Provide every graph input when compiling and running the plan. For example,
a model with an image and a mask can use the following pairs.

```rust
let plan = compile_mpsgraph_plan(&model, &[("image", &image), ("mask", &mask)])?;
let outputs = run_mpsgraph_plan(&plan, &[("image", image.data()), ("mask", mask.data())])?;
```

## Pipelined mode

`submit_mpsgraph_plan` returns an `InferenceHandle`. Collect it with
`wait_mpsgraph_plan` on the same plan. Each handle refers to a slot in
a ring of input and output buffers. Collect the oldest result before the
ring reuses its slot. A device wait on slot reuse does not preserve the
previous result for a late reader.

`YSCV_MPS_PIPELINE` selects the number of slots when the plan is compiled.
It defaults to 3 and is clamped to 1 through 8. For the example below, use
a depth of at least two. For a single slot use the synchronous API.

```rust
use yscv_onnx::{submit_mpsgraph_plan, wait_mpsgraph_plan};

let a = submit_mpsgraph_plan(&plan, &[("images", first.data())])?;
let b = submit_mpsgraph_plan(&plan, &[("images", second.data())])?;
let first_outputs = wait_mpsgraph_plan(&plan, a)?;
let second_outputs = wait_mpsgraph_plan(&plan, b)?;
```

For a longer stream keep a bounded queue and drain outstanding handles
before changing plans. Measure per-frame latency separately from the
number of frames completed per second. The plan widens f16 output values
to f32 tensors, so compare output drift against the CPU path.

## Fallback options

If compilation rejects an operator or shape, retain the original error
when reporting the problem. Choose a fallback explicitly.

| Path | API |
|---|---|
| Metal per-op for a single input | `compile_metal_plan(&model, "images", &image)?` followed by `run_metal_plan(&plan, image.data())?` |
| CPU | `OnnxRunner::new(&model)?.run(&[("images", &image)])?` |
| wgpu | Build with `gpu` and use the [wgpu runner](gpu-backend-guide.md) |

## Verify on macOS

```sh
cargo run --release --example bench_mpsgraph --features metal-backend -- model.onnx 50
```

Use a compatible input and model for the [benchmark harness](../examples/src/bench_mpsgraph.rs).
It compares CPU and Metal execution. See the [measurement archive](performance-benchmarks.md)
for historical results and the [implementation](../crates/yscv-onnx/src/runner/metal/graph.rs)
for the current input and slot handling.
