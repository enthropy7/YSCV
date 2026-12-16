# yscv-tensor

N-dimensional tensors with f32, f16 and bf16 storage. Use the fallible
arithmetic methods when your application accepts variable input shapes.

```rust
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = Tensor::from_vec(vec![2, 3], vec![1., 2., 3., 4., 5., 6.])?;
    let b = Tensor::ones(vec![2, 3])?;
    let c = a.add(&b)?;
    assert_eq!(c.data(), &[2., 3., 4., 5., 6., 7.]);
    Ok(())
}
```

## Features

- **Data types**: f32, f16 (IEEE 754), bf16 (Brain Float)
- **Broadcasting**: automatic shape expansion following NumPy rules
- **SIMD**: runtime dispatch for NEON (aarch64) and SSE2/AVX (x86_64)
  through cached `yscv-cpu` feature detection
- **Aligned memory**: `AlignedVec` allocations are aligned to at least 64 bytes
- **Operations**: arithmetic, matmul, transpose, reshape, slice, gather, scatter, reduce, clamp, pad, concat, split, topk, sort

Gather and scatter use tensor coordinates for smaller index shapes. Index
tensors must have the same rank as the indexed tensor. Gather returns zero
for invalid index values, scatter skips them, and scatter-add reports an error.

## Elementwise powers

<!-- Updated by @enthropy7, 2026-12-16. -->

`Tensor::pow` broadcasts both operands, including leading singleton axes.
Negative bases with integral exponents give real results. Fractional
powers of negative inputs follow `f32::powf` and return NaN.

## Checks

```sh
cargo test -p yscv-tensor
cargo bench -p yscv-tensor --bench tensor_elementwise_modes
```
