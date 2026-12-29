# Known kernel regressions

<!-- human9000, 2026-12-21. Track numerical regressions after the selective rollback. -->

All six findings are **open at `285cd68`**. That commit restored earlier
arithmetic after benchmarks showed higher latency with the fixes. It also
reverted the corresponding test assertions. A passing workspace suite
therefore does not establish correctness for these cases.

Reproduced on 2026-12-21 with default debug builds on an
Intel Core i5-12500H (Linux x86-64, AVX2 and SSSE3). Results below apply
to the indicated paths. Other CPUs can select different implementations.

## Incorrect outputs

| ID | Operation and input | Observed | Required |
|---|---|---:|---:|
| IMG-1 | AVX2 `grayscale_u8`, first pixel of a 9×35 RGB image, RGB = [0, 29, 58] | 251 | 24 |
| IMG-2 | `median_blur_3x3_u8`, 3×32 grayscale image, row 1, column 1 | 169 | 114 |
| IMG-3 | SSSE3 `sobel_3x3_magnitude_u8`, same image, row 1, column 5 | 108 | 97 |
| CONV-1 | Fused 3×3 and 5×5 bottlenecks, 3 output channels padded to 16, zero convolution, residual −1, final ReLU | −1 | 0 |

For [the byte filters](../crates/yscv-imgproc/src/ops/u8_filters.rs),
generate each byte as `(29 * i) % 253` using its zero-based row-major
index, with interleaved RGB for IMG-1. Coordinates are zero-based.

- **IMG-1** affects image brightness and pixel order. The AVX2 multiply
  interprets the green coefficient 150 as signed, and a final permutation
  reorders pixels. Check every lane against `(77R + 150G + 29B + 128) >> 8`.
- **IMG-2** affects both scalar and vector windows. The selection network
  uses the middle row's median where it needs the median of all three row
  medians. The window is `[[0,29,58], [169,198,227], [85,114,143]]`. Sorting all
  nine samples gives 114 as the fifth value.
- **IMG-3** produces different edge strengths across vector blocks and
  scalar tails. The absolute gradients are 21 and 87. The vector path
  adds them, while the scalar path computes `min(255, max + floor(min/2))`.

For [CONV-1](../crates/yscv-kernels/src/ops/fused_pw_dw_3x3/mod.rs), use
a 1×1 input with one channel, 16 expanded channels, stride 1, zero input
and weights, no biases, and no intermediate activation. The padded path
computes `ReLU(conv) + residual`, allowing negative outputs. The aligned
16-channel control returns the correct `ReLU(conv + residual)`. Test both
kernel sizes and both channel counts.

## Floating-point precision

| ID | Operation and input | Observed | Scalar reference | Error |
|---|---|---:|---:|---:|
| FP-1 | Fused NHWC bias + SiLU, 8 channels, first biased value −1 | −0.2689413 | −0.26894143 | 4 ULP |
| FP-2 | Softmax, 17 identical logits per row | 0.058823522 | 0.05882353 | 2 ULP |

Both exceed the project's one-unit-in-the-last-place (ULP) target.
The [SIMD exponential](../crates/yscv-kernels/src/ops/simd/exp.rs) uses a
degree-four polynomial whose constant term exceeds one. A uniform row
can mix vector and scalar values for `exp(0)`. Compare [fused SiLU](../crates/yscv-kernels/src/ops/simd/activation.rs)
against `z * (1 / (1 + exp(-z)))` in f32 and each softmax value against
`1.0_f32 / 17.0`. Agreement between threaded and sequential paths alone
can miss a shared error.

## Reproduce the failures

From a clone containing both commits, run the following in Bash at the
repository root. This copies the rollback into a temporary directory
and overlays only the tests from the last fixed revision. Both test
commands are expected to report failures on the reference host. Run
them independently if your shell stops on the first failure.

```bash
sample=$(mktemp -d)
git archive 285cd68 | tar -xf - -C "$sample"
git archive 56f76fa crates/yscv-imgproc/tests/filters.rs \
  crates/yscv-kernels/src/tests/{normalization,depthwise}.rs |
  tar -xf - -C "$sample"
(
  cd "$sample" || exit 1
  cargo test --locked -p yscv-imgproc --test filters byte_
  cargo test --locked -p yscv-kernels --lib -- streaming_bottlenecks \
    parallel_softmax_overwrites nhwc_bias_restarts
)
```

The shared window test stops at its first median mismatch (58 instead of
66 on a 3×7 image). To isolate IMG-2 and IMG-3, run this additional check
in the same shell. The assertion reports both values together.

```bash
cat > "$sample/crates/yscv-imgproc/tests/window_check.rs" <<'RS'
use yscv_imgproc::{ImageU8, median_blur_3x3_u8, sobel_3x3_magnitude_u8};

#[test]
fn check_windows() {
    let data = (0..96).map(|i| (29 * i % 253) as u8).collect();
    let image = ImageU8::new(data, 3, 32, 1).expect("3x32 image");
    let median = median_blur_3x3_u8(&image).expect("median").data()[33];
    let sobel = sobel_3x3_magnitude_u8(&image).expect("Sobel").data()[37];
    assert_eq!((median, sobel), (114, 97));
}
RS
(cd "$sample" && cargo test --locked -p yscv-imgproc --test window_check)
```

## Verifying a fix

The earlier fixes were `f930a28` for IMG-1 through IMG-3, `6c4c16f` for
CONV-1 and `56f76fa` for FP-1 and FP-2. Restore the relevant assertions
in the regular suite and compare against independent references across
vector boundaries and tails. Require exact integer results and at most
one ULP for the floating-point cases. Keep the existing memory bounds,
CPU compatibility and ONNX fixes intact.

Follow the [benchmark guide](performance-benchmarks.md) and report
minimum and median latency over at least three runs on the same host
with the same CPU affinity and thread settings. Record the resolving
commit and validation results against each ID when closing it.
