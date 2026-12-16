# yscv

Rust inference facade. Import the common types from `yscv::prelude` or
use the `cpu`, `tensor`, `kernels` and `onnx` modules directly.

```no_run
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

Use the input name and shape expected by your model. Add `yscv-imgproc`,
`yscv-video` or `yscv-detect` directly when you need image transforms,
video I/O or detection. Accelerator features are configured on the
underlying crates.
