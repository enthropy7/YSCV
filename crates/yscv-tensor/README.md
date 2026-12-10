# yscv-tensor

SIMD-accelerated tensor library. 159 `Tensor` operations in `ops/`, f32/f16/bf16 support, NumPy-style broadcasting, 32-byte aligned memory.

```rust,ignore
use yscv_tensor::Tensor;

let a = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
let b = Tensor::ones(vec![2, 3]);
let c = (&a + &b)?;
```

## Features

- **Data types**: f32, f16 (IEEE 754), bf16 (Brain Float)
- **Broadcasting**: automatic shape expansion following NumPy rules
- **SIMD**: runtime dispatch for NEON (aarch64) and SSE2/AVX (x86_64)
  through cached `yscv-cpu` feature detection
- **Aligned memory**: 32-byte aligned allocations for AVX
- **Operations**: arithmetic, matmul, transpose, reshape, slice, gather, scatter, reduce, clamp, pad, concat, split, topk, sort

Gather and scatter use tensor coordinates for smaller index shapes. Index
tensors must have the same rank as the indexed tensor. Gather returns zero
for invalid index values, scatter skips them, and scatter-add reports an error.

## Optional Features

```toml
[features]
mkl = []      # Intel MKL BLAS backend
armpl = []    # Arm Performance Libraries backend
```

## Tests

207 tests covering shapes, broadcasting, dtypes, edge cases.
