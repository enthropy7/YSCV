# GPU inference with wgpu

Enable `gpu` on `yscv-onnx`. Use the same source for `yscv-kernels` and
`yscv-tensor`. The backend requests a high-performance adapter from wgpu.
A successful compilation does not establish that the target host has a
working adapter or driver.

```toml
[dependencies]
yscv-onnx = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["gpu"] }
yscv-kernels = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["gpu"] }
yscv-tensor = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
```

## One inference

This example assumes a model with a single `images` input. It allocates a
GPU backend for the call. For repeated inference, reuse the device and weights.

```rust
use yscv_onnx::{OnnxLoader, run_onnx_model_gpu};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxLoader::load("model.onnx").build()?;
    let image = Tensor::zeros(vec![1, 3, 640, 640])?;
    let inputs = [("images".to_owned(), image)].into_iter().collect();
    let outputs = run_onnx_model_gpu(&model, inputs)?;
    for (name, tensor) in outputs {
        println!("{name} {:?}", tensor.shape());
    }
    Ok(())
}
```

## Reuse a device and weights

`run_onnx_model_gpu_with` accepts a pre-created device. For the same model
over multiple frames, `run_onnx_model_gpu_cached` also accepts an execution
plan and mutable cache. Create a new cache when switching models.

```rust
use yscv_kernels::GpuBackend;
use yscv_onnx::{GpuWeightCache, OnnxLoader, plan_gpu_execution, run_onnx_model_gpu_cached};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxLoader::load("model.onnx").build()?;
    let gpu = GpuBackend::new()?;
    println!("adapter {}", gpu.adapter_name());
    let plan = plan_gpu_execution(&model);
    let mut weights = GpuWeightCache::new();
    for _ in 0..2 {
        let image = Tensor::zeros(vec![1, 3, 640, 640])?;
        let inputs = [("images".to_owned(), image)].into_iter().collect();
        let outputs = run_onnx_model_gpu_cached(&gpu, &model, inputs, &mut weights, Some(&plan))?;
        println!("{} outputs", outputs.len());
    }
    Ok(())
}
```

## Compiled plans

The compiled f16 path takes one input name and a sample tensor. Use a
compatible device and validate the graph and input shape before deploying.

```rust
use yscv_kernels::GpuBackend;
use yscv_onnx::{
    GpuWeightCache, OnnxLoader, compile_gpu_plan_f16,
    plan_gpu_execution, run_compiled_gpu_f16_fused,
};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = OnnxLoader::load("model.onnx").build()?;
    let gpu = GpuBackend::new()?;
    let plan = plan_gpu_execution(&model);
    let mut weights = GpuWeightCache::new();
    let input = Tensor::zeros(vec![1, 3, 640, 640])?;
    let compiled = compile_gpu_plan_f16(&gpu, &model, &plan, &mut weights, "images", &input)?;
    let outputs = run_compiled_gpu_f16_fused(&gpu, &compiled, input.data())?;
    println!("{} outputs", outputs.len());
    Ok(())
}
```

## Numerical precision

`GpuBackend::new` checks for `SHADER_F16`. To compare the default path
with f32, set `YSCV_GPU_FP32=1` before creating the backend. Remove the
variable entirely to restore automatic selection. Its presence is what
matters. Use the regular GPU API for this comparison. Explicit f16 plans
are a separate path.

Check reference output names, shapes, maximum absolute and relative errors
and application-level metrics. Report the adapter, driver, model, input
shape, precision and thread count with measurements.

## Troubleshooting

| Symptom | Check |
|---|---|
| No adapter | Verify driver installation and device access from the same user or container. On Linux, check `vulkaninfo --summary`. |
| Unexpected device | Log `gpu.adapter_name()`. The current constructor requests a high-performance adapter with all backends enabled. |
| Slow first inference | Measure device creation, plan compilation, upload and steady-state runs separately. |
| Slow repeated inference | Check whether the application creates a backend or a new weight cache per frame. Profile CPU fallbacks and transfers. |
| Different outputs | Start from the [CPU reference](onnx-inference.md) and compare the regular f32 path with the default path. |

For multiple devices, `yscv_kernels::enumerate_gpu_devices()` lists adapters.
`MultiGpuBackend::new_all()` and `device_count()` belong to the kernel API.
The ONNX examples above use a single `GpuBackend`.

## NixOS / non-FHS Linux runtime

If `vulkaninfo` lists devices but `GpuBackend::new()` reports no adapter,
check that the process can load the Vulkan loader and the vendor driver.
On NixOS you can set the search path for one process.

```bash
LD_LIBRARY_PATH=$(nix-build '<nixpkgs>' -A vulkan-loader --no-out-link)/lib:/run/opengl-driver/lib \
  ./my-app
```

Check the adapter count with `yscv-kernels` and its `gpu` feature.

```rust
fn main() {
    println!("{} adapters", yscv_kernels::enumerate_gpu_devices().len());
}
```

An empty list can indicate missing drivers, loader configuration or
insufficient device access. Check those on the deployment host.

## Historical comparison with ONNX Runtime

These measurements used one Siamese tracker on an RTX 4060 with
inputs of shape `[1, 3, 128, 128]` and `[1, 3, 256, 256]`.

| backend | p50 | min | output drift |
|---|---:|---:|---:|
| ORT CUDA EP (cuDNN + Tensor Cores) | 1.42 ms | 1.40 ms | TF32 / mixed |
| yscv `gpu` fp16 (wgpu Vulkan) | 5.25 ms | 5.18 ms | ~2 % |
| yscv `gpu` fp32 (wgpu Vulkan) | 5.82 ms | 5.72 ms | 1 ULP |
| yscv CPU 6T (Zen 4) | 3.05 ms | 2.84 ms | 1 ULP |
| ORT CPU 1T | 8.07 ms | 8.03 ms | reference |

On this model, the six-thread CPU run had lower median latency than
either wgpu run. Compare the same input, warm-up, batch size and
output precision on your hardware. Check output drift before relying on
f16 results. See the [benchmark archive](performance-benchmarks.md) for
other workloads.

## Related guides

- [Feature selection](feature-flags.md)
- [Apple MPSGraph](mpsgraph-guide.md)
- [Model input and output checks](onnx-inference.md#input-and-output-checks)
