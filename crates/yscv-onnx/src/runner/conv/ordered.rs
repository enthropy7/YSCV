//! Optional CPU reduction order for comparing Conv -> QuantizeLinear with
//! a channel-first im2col implementation. @enthropy7, 2026-12-16.
use super::*;
use crate::plan::ConvParams;

const PANEL: usize = 128;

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
    let weights = weight.permute(match (khwc, p.group > 1) {
        (true, true) => &[3, 0, 1, 2],
        (true, false) => &[2, 0, 1, 3],
        (false, _) => &[1, 2, 3, 0],
    })?;
    let &[channels, kh, kw, oc] = weights.shape() else {
        return Err(bad_shape());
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
    let kernel = weights.data();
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
    // Keep only one spatial tile in scratch. Each panel starts at zero;
    // combine partial products in order, then add the bias exactly once.
    out.data_mut()
        .par_chunks_mut(PANEL * oc)
        .enumerate()
        .for_each_init(
            || (vec![0.0; PANEL * PANEL], vec![0.0; PANEL * oc]),
            |(lhs, partial), (tile, rows)| {
                let m = rows.len() / oc;
                for start in (0..k).step_by(PANEL) {
                    let depth = (k - start).min(PANEL);
                    for (i, dst) in lhs[..m * depth].chunks_exact_mut(depth).enumerate() {
                        let pos = tile * PANEL + i;
                        let n = pos / ow / oh;
                        let top = pos / ow % oh * p.stride_h;
                        let left = pos % ow * p.stride_w;
                        if kh == 1 && kw == 1 && !p.has_padding {
                            let base = ((n * h + top) * w + left) * ic + start;
                            dst.copy_from_slice(&image[base..base + depth]);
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
                    yscv_kernels::matmul_2d_slices(
                        &lhs[..m * depth],
                        m,
                        depth,
                        &kernel[start * oc..(start + depth) * oc],
                        oc,
                        &mut partial[..rows.len()],
                    );
                    for (v, add) in rows.iter_mut().zip(partial.iter()) {
                        *v += add;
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
