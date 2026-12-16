//! Channel-first CPU reduction order for Conv -> QuantizeLinear. @enthropy7, 2026-12-16.
use super::*;
use crate::plan::ConvParams;

const PANEL: usize = 128;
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
    let mut out = Tensor::zeros(vec![batch, oh, ow, oc])?;
    let image = x.data();
    // Flatten OIHW to a matrix before transposing. Pointwise and
    // multiplier-one depthwise prepacked weights already have this order.
    let transposed;
    let mut reordered;
    let kernel = if !khwc {
        transposed = weight
            .reshape(vec![oc, weight.len() / oc])?
            .transpose_2d()?;
        transposed.data()
    } else if kh * kw == 1 || channels == 1 {
        weight.data()
    } else {
        reordered = Vec::with_capacity(weight.len());
        for c in 0..channels {
            for tap in weight.data().chunks_exact(channels * oc) {
                reordered.extend_from_slice(&tap[c * oc..(c + 1) * oc]);
            }
        }
        &reordered
    };
    let k = kernel.len() / oc;
    let bias = bias.map(Tensor::data);
    if p.group > 1 {
        for (pos, row) in out.data_mut().chunks_exact_mut(oc).enumerate() {
            let n = pos / ow / oh;
            let top = pos / ow % oh * p.stride_h;
            let left = pos % ow * p.stride_w;
            for (j, ws) in kernel.chunks_exact(oc).enumerate() {
                let y = (top + j / kw).wrapping_sub(p.pad_top);
                let x = (left + j % kw).wrapping_sub(p.pad_left);
                if y < h && x < w {
                    let base = ((n * h + y) * w + x) * ic;
                    for ((sum, a), b) in row.iter_mut().zip(&image[base..]).zip(ws) {
                        *sum += a * b;
                    }
                }
            }
            if let Some(b) = bias {
                for (v, add) in row.iter_mut().zip(b) {
                    *v += add;
                }
            }
        }
        return Ok(out);
    }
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
    let packed: Vec<_> = kernel
        .chunks(PANEL * oc)
        .map(|slice| {
            let depth = slice.len() / oc;
            (depth >= 32 && oc >= 16).then(|| yscv_kernels::pack_b_for_session(slice, depth, oc))
        })
        .collect();
    let tile_size = TILE.min(batch * oh * ow).max(1);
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
                    yscv_kernels::matmul_2d_slices_fused_maybe_packed(
                        &lhs[..m * depth],
                        m,
                        depth,
                        &kernel[start * oc..(start + depth) * oc],
                        oc,
                        if start == 0 {
                            rows
                        } else {
                            &mut partial[..len]
                        },
                        packed[start / PANEL].as_deref(),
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
