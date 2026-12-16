//! Channel-first CPU reduction order for Conv -> QuantizeLinear. @enthropy7, 2026-12-16.
use super::*;
use crate::plan::{ConvParams, OrderedWeights};

const PANEL: usize = OrderedWeights::PANEL;
const TILE: usize = 384;

pub(super) fn conv(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    khwc: bool,
    p: &ConvParams,
) -> Result<Tensor, OnnxError> {
    let bad_shape = || OnnxError::IncompatibleShapes {
        op: "Conv",
        left: x.shape().to_vec(),
        right: weight.shape().to_vec(),
    };
    let &[batch, h, w, ic] = x.shape() else {
        return Err(bad_shape());
    };
    let &[a, b, c, d] = weight.shape() else {
        return Err(bad_shape());
    };
    let (channels, kh, kw, oc) = match (khwc, p.group > 1) {
        (true, true) => (d, a, b, c),
        (true, false) => (c, a, b, d),
        (false, _) => (b, c, d, a),
    };
    if (p.group == 1 && ic != channels)
        || (p.group > 1 && (ic != oc || channels != 1))
        || ic == 0
        || oc == 0
        || kh == 0
        || kw == 0
        || bias.is_some_and(|v| v.len() != oc)
    {
        return Err(bad_shape());
    }
    let size = |n: usize, low, high, kernel, stride| {
        n.checked_add(low)?
            .checked_add(high)?
            .checked_sub(kernel)?
            .checked_div(stride)?
            .checked_add(1)
    };
    let oh = size(h, p.pad_top, p.pad_bottom, kh, p.stride_h).ok_or_else(bad_shape)?;
    let ow = size(w, p.pad_left, p.pad_right, kw, p.stride_w).ok_or_else(bad_shape)?;
    if p.group > 1 {
        // The depthwise kernel already visits taps in row order. Start
        // at zero so FMA rounds once per tap, then add the bias last.
        let permuted;
        let kernel = if khwc {
            weight
        } else {
            permuted = weight.permute(&[2, 3, 0, 1])?;
            &permuted
        };
        let mut out = yscv_kernels::depthwise_conv2d_nhwc_padded(
            x,
            kernel,
            None,
            p.stride_h,
            p.stride_w,
            p.pad_top,
            p.pad_left,
            p.pad_bottom,
            p.pad_right,
        )?;
        if let Some(b) = bias {
            for row in out.data_mut().chunks_exact_mut(oc) {
                for (v, add) in row.iter_mut().zip(b.data()) {
                    *v += add;
                }
            }
        }
        return Ok(out);
    }
    let mut out = Tensor::zeros(vec![batch, oh, ow, oc])?;
    let image = x.data();
    // Flatten OIHW to a matrix before transposing. Pointwise weights
    // already have this order in the prepacked layout.
    let transposed;
    let reordered;
    let cached = p.ordered_weights.as_ref().filter(|w| {
        khwc && std::ptr::eq(w.source.data(), weight.data()) && w.source.shape() == weight.shape()
    });
    let kernel = if !khwc {
        transposed = weight
            .reshape(vec![oc, weight.len() / oc])?
            .transpose_2d()?;
        transposed.data()
    } else if kh * kw == 1 || channels == 1 {
        weight.data()
    } else if let Some(w) = cached {
        &w.reordered
    } else {
        reordered = OrderedWeights::reorder(weight.data(), channels, oc);
        &reordered
    };
    let k = kernel.len() / oc;
    let bias = bias.map(Tensor::data);
    // A single contiguous panel is already an M by K matrix. Direct
    // GEMM can add the bias in its epilogue without reordering terms.
    if kh == 1 && kw == 1 && !p.has_padding && p.stride_h == 1 && p.stride_w == 1 && k <= PANEL {
        yscv_kernels::matmul_2d_slices_fused_maybe_packed(
            image,
            batch * h * w,
            k,
            kernel,
            oc,
            out.data_mut(),
            None,
            yscv_kernels::GemmEpilogue::new(
                bias.map(<[f32]>::as_ptr),
                yscv_kernels::Activation::None,
            ),
            yscv_kernels::ParallelMatmulConfig::default(),
            None,
        );
        return Ok(out);
    }
    let padding = vec![0.; ic];
    let packed_now;
    let packed = if let Some(w) = cached {
        &w.panels
    } else {
        packed_now = OrderedWeights::pack(kernel, oc);
        &packed_now
    };
    // Balance small feature maps across workers. Align boundaries to
    // four-row microtiles and avoid splitting them into tiny GEMMs.
    let pixels = batch * oh * ow;
    let tiles = pixels
        .div_ceil(TILE)
        .next_multiple_of(rayon::current_num_threads());
    let tile_size = pixels.div_ceil(tiles.max(1)).next_multiple_of(4).max(32);
    // Keep only one spatial tile in scratch. Each panel starts at zero;
    // combine partial products in order, then add the bias exactly once.
    out.data_mut()
        .par_chunks_mut(tile_size * oc)
        .enumerate()
        .for_each_init(
            || {
                (
                    vec![0.0; tile_size * PANEL.min(k)],
                    vec![0.0; tile_size * oc],
                )
            },
            |(lhs, partial), (tile, rows)| {
                let m = rows.len() / oc;
                for start in (0..k).step_by(PANEL) {
                    let depth = (k - start).min(PANEL);
                    for (i, dst) in lhs[..m * depth].chunks_exact_mut(depth).enumerate() {
                        let pos = tile * tile_size + i;
                        let n = pos / ow / oh;
                        let top = pos / ow % oh * p.stride_h;
                        let left = pos % ow * p.stride_w;
                        if kh == 1 && kw == 1 && !p.has_padding {
                            let base = ((n * h + top) * w + left) * ic + start;
                            dst.copy_from_slice(&image[base..base + depth]);
                            continue;
                        }
                        if kh == 3 && kw == 3 {
                            // Gather nine contiguous channel slices once per patch.
                            // Panels may start or end partway through a channel.
                            let taps: [&[f32]; 9] = std::array::from_fn(|j| {
                                let y = (top + j / 3).wrapping_sub(p.pad_top);
                                let x = (left + j % 3).wrapping_sub(p.pad_left);
                                if y < h && x < w {
                                    let base = ((n * h + y) * w + x) * ic;
                                    &image[base..base + ic]
                                } else {
                                    &padding
                                }
                            });
                            let head = ((9 - start % 9) % 9).min(depth);
                            let (prefix, rest) = dst.split_at_mut(head);
                            for (j, v) in prefix.iter_mut().enumerate() {
                                *v = taps[start % 9 + j][start / 9];
                            }
                            let (full, tail) = rest.as_chunks_mut::<9>();
                            let first = (start + head) / 9;
                            for (c, values) in full.iter_mut().enumerate() {
                                *values = taps.map(|tap| tap[first + c]);
                            }
                            for (j, v) in tail.iter_mut().enumerate() {
                                *v = taps[j][first + full.len()];
                            }
                            continue;
                        }
                        for (j, val) in dst.iter_mut().enumerate() {
                            let idx = start + j;
                            let y = (top + idx / kw % kh).wrapping_sub(p.pad_top);
                            let x = (left + idx % kw).wrapping_sub(p.pad_left);
                            *val = if y < h && x < w {
                                image[((n * h + y) * w + x) * ic + idx / kw / kh]
                            } else {
                                0.0
                            };
                        }
                    }
                    let len = rows.len();
                    let panel = packed[start / PANEL].as_deref();
                    // Use the packed kernel for narrow panels, including
                    // the first 3×3 RGB layer. A dense row fallback can
                    // round the product before the add near an int8 tie.
                    let rhs = if panel.is_some() && (oc == 8 || (oc == 16 && depth == 27)) {
                        &[][..]
                    } else {
                        &kernel[start * oc..(start + depth) * oc]
                    };
                    yscv_kernels::matmul_2d_slices_fused_maybe_packed(
                        &lhs[..m * depth],
                        m,
                        depth,
                        rhs,
                        oc,
                        if start == 0 {
                            rows
                        } else {
                            &mut partial[..len]
                        },
                        panel,
                        yscv_kernels::GemmEpilogue::new(None, yscv_kernels::Activation::None),
                        yscv_kernels::ParallelMatmulConfig {
                            min_parallel_shared_dim: usize::MAX,
                            min_parallel_output_elements: usize::MAX,
                        },
                        None,
                    );
                    if start != 0 {
                        for (v, add) in rows.iter_mut().zip(partial.iter()) {
                            *v += add;
                        }
                    }
                }
                if let Some(b) = bias {
                    for vs in rows.chunks_exact_mut(oc) {
                        for (v, add) in vs.iter_mut().zip(b) {
                            *v += add;
                        }
                    }
                }
            },
        );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(group: usize) -> ConvParams {
        ConvParams {
            stride_h: 1,
            stride_w: 2,
            pad_top: 1,
            pad_left: 2,
            pad_bottom: 1,
            pad_right: 0,
            has_padding: true,
            is_pointwise: false,
            group,
            is_depthwise: group > 1,
            ordered_qdq: true,
            ordered_weights: None,
        }
    }

    #[test]
    fn padded_batches_and_partial_panels_match_scalar() -> Result<(), OnnxError> {
        let vals = |len| (0..len).map(|i| (i % 13) as f32 - 6.).collect();
        let x = Tensor::from_vec(vec![2, 9, 15, 16], vals(2 * 9 * 15 * 16))?;
        for group in [1, 16] {
            let ins = 16 / group;
            let w = Tensor::from_vec(vec![16, ins, 3, 3], vals(16 * ins * 9))?;
            let packed = w.permute(if group == 1 {
                &[2, 3, 1, 0]
            } else {
                &[2, 3, 0, 1]
            })?;
            let b = Tensor::from_vec(vec![16], vals(16))?;
            let p = params(group);
            let actual = conv(&x, &w, Some(&b), false, &p)?;
            let other = conv(&x, &packed, Some(&b), true, &p)?;
            assert_eq!(actual.shape(), &[2, 9, 8, 16]);
            assert_eq!(actual.data(), other.data());
            if group == 1 {
                let mut cached = p;
                cached.ordered_weights =
                    OrderedWeights::from_khwc(&packed).map(std::sync::Arc::new);
                assert!(cached.ordered_weights.is_some());
                let y = conv(&x, &packed, Some(&b), true, &cached)?;
                assert_eq!(y.data(), actual.data());
                // Replacing weights with the same shape must bypass the cached panels.
                let zero = Tensor::zeros(packed.shape().to_vec())?;
                let y = conv(&x, &zero, Some(&b), true, &cached)?;
                assert!(
                    y.data()
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .all(|row| row == b.data())
                );
            }
            for (i, &v) in actual.data().iter().enumerate() {
                let (n, y, col, c) = (i / 16 / 8 / 9, i / 16 / 8 % 9, i / 16 % 8, i % 16);
                let mut sum = b.data()[c];
                for k in 0..ins * 9 {
                    let r = (y + k / 3 % 3).wrapping_sub(1);
                    let s = (col * 2 + k % 3).wrapping_sub(2);
                    if r < 9 && s < 15 {
                        let channel = if group == 1 { k / 9 } else { c };
                        sum += x.data()[((n * 9 + r) * 15 + s) * 16 + channel]
                            * w.data()[c * ins * 9 + k];
                    }
                }
                assert_eq!(v, sum);
            }
        }
        Ok(())
    }

    #[test]
    fn rgb_panel_keeps_the_fma_bit_before_rounding() -> Result<(), OnnxError> {
        if cfg!(miri) || !yscv_cpu::host_cpu().features.x86_avx_fma() {
            return Ok(());
        }
        // (1 + 2^-12)^2 - (1 + 2^-11) leaves 2^-24 in a fused
        // multiply-add. Rounding the product first loses that bit.
        let a = 1. + 1. / 4096.;
        let mut pixels = vec![0.; 10 * 10 * 3];
        for row in pixels.as_chunks_mut::<30>().0 {
            row[0] = 1.;
            row[3] = a;
        }
        let x = Tensor::from_vec(vec![1, 10, 10, 3], pixels)?;
        let mut weights = vec![0.; 27 * 16];
        weights[..16].fill(-(1. + 1. / 2048.));
        weights[48..64].fill(a);
        let w = Tensor::from_vec(vec![3, 3, 3, 16], weights)?;
        let b = Tensor::from_vec(vec![16], vec![0.5; 16])?;
        let p = ConvParams {
            stride_w: 1,
            pad_top: 0,
            pad_left: 0,
            pad_bottom: 0,
            has_padding: false,
            ..params(1)
        };
        let y = conv(&x, &w, Some(&b), true, &p)?;
        assert_eq!(y.data()[0], 0.5 + 1. / 16_777_216.);
        assert_eq!(y.data()[0].round_ties_even(), 1.);
        Ok(())
    }

    #[test]
    fn pointwise_partial_products_precede_bias() -> Result<(), OnnxError> {
        let p = ConvParams {
            pad_top: 0,
            pad_left: 0,
            pad_bottom: 0,
            has_padding: false,
            is_pointwise: true,
            ..params(1)
        };
        let mut data = vec![0.; 130];
        data[0] = 1e10;
        data[128] = -1e10;
        data[129] = 1.;
        let x = Tensor::from_vec(vec![1, 1, 1, 130], data)?;
        let w = Tensor::from_vec(vec![1, 130, 1, 1], vec![1.; 130])?;
        let y = conv(&x, &w, Some(&Tensor::scalar(0.25)), false, &p)?;
        assert_eq!(y.data(), &[0.25]);
        Ok(())
    }
}
