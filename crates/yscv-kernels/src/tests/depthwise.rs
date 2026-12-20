// human9000, 2026-12-20. Scalar references for depthwise and streaming convolution.
use crate::core::ops::DepthwiseConv2dSpec;
use crate::{
    Activation, FusedPwDwPwReduce, KernelError, ParallelElementwiseConfig,
    depthwise_conv2d_nhwc_padded_with_activation_with_config_and_pool as padded,
    depthwise_conv2d_nhwc_with_activation_with_config_and_pool as valid,
    fused_pw_expand_dw_pw_reduce_3x3, fused_pw_expand_dw_pw_reduce_5x5,
    pack_pw_reduce_bias_for_fusion, pack_pw_reduce_weight_for_fusion,
};
use yscv_tensor::Tensor;

// Binary fractions keep products and sums exact through all three stages.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed + i / 11) % 13) as f32 / 8. - 0.75)
        .collect()
}

fn depthwise_reference(
    input: &Tensor,
    kernel: &Tensor,
    bias: Option<&Tensor>,
    [pt, pl, pb, pr]: [usize; 4],
    [sh, sw]: [usize; 2],
    relu: bool,
) -> Tensor {
    let [batch, h, w, c] = input.shape().try_into().expect("NHWC");
    let [kh, kw, _, dm] = kernel.shape().try_into().expect("HWCM");
    let oh = (h + pt + pb - kh) / sh + 1;
    let ow = (w + pl + pr - kw) / sw + 1;
    let oc = c * dm;
    let mut result = Vec::with_capacity(batch * oh * ow * oc);
    for n in 0..batch {
        for y in 0..oh {
            for x in 0..ow {
                for channel in 0..oc {
                    let mut sum = bias.map_or(0., |b| b.data()[channel]);
                    for ky in 0..kh {
                        let iy = y * sh + ky;
                        if !(pt..pt + h).contains(&iy) {
                            continue;
                        }
                        for kx in 0..kw {
                            let ix = x * sw + kx;
                            if (pl..pl + w).contains(&ix) {
                                let pixel = (n * h + iy - pt) * w + ix - pl;
                                sum += input.data()[pixel * c + channel / dm]
                                    * kernel.data()[(ky * kw + kx) * oc + channel];
                            }
                        }
                    }
                    result.push(if relu { sum.max(0.) } else { sum });
                }
            }
        }
    }
    Tensor::from_vec(vec![batch, oh, ow, oc], result).expect("reference shape")
}

#[test]
fn depthwise_matches_scalar_at_borders_and_channel_tails() -> Result<(), Box<dyn std::error::Error>>
{
    for (shape, [kh, kw, dm], pads, stride, relu) in [
        ([1, 1, 1, 1], [1, 1, 1], [0; 4], [1, 1], false),
        ([2, 5, 7, 3], [3, 3, 1], [1; 4], [1, 1], true),
        ([1, 6, 9, 8], [3, 5, 1], [1, 2, 0, 1], [2, 2], false),
        ([1, 7, 8, 17], [3, 3, 1], [0, 1, 2, 0], [1, 2], true),
        ([2, 8, 5, 4], [2, 3, 2], [1, 0, 0, 2], [2, 1], false),
        ([1, 5, 6, 3], [3, 2, 3], [2, 1, 0, 1], [2, 2], true),
        ([1, 9, 11, 16], [5, 5, 1], [2; 4], [1, 1], false),
        ([1, 4, 5, 9], [3, 3, 4], [1, 0, 1, 2], [2, 1], true),
        ([1, 6, 7, 1], [2, 2, 5], [0, 1, 1, 0], [1, 2], false),
        ([2, 8, 9, 33], [3, 3, 1], [0; 4], [1, 1], true),
    ] {
        let c = shape[3];
        let input = Tensor::from_vec(shape.to_vec(), values(shape.iter().product(), 5))?;
        let kernel = Tensor::from_vec(vec![kh, kw, c, dm], values(kh * kw * c * dm, 7))?;
        let b = Tensor::from_vec(vec![c * dm], values(c * dm, 3))?;
        let spec = DepthwiseConv2dSpec {
            stride_h: stride[0],
            stride_w: stride[1],
        };
        let activation = if relu {
            Activation::Relu
        } else {
            Activation::None
        };
        for bias in [None, Some(&b)] {
            let config = ParallelElementwiseConfig::disabled();
            let out = padded(
                &input, &kernel, bias, spec, pads[0], pads[1], pads[2], pads[3], activation,
                config, None,
            )?;
            let expected = depthwise_reference(&input, &kernel, bias, pads, stride, relu);
            assert_eq!(out.shape(), expected.shape());
            assert_eq!(out.data(), expected.data(), "shape={shape:?}, dm={dm}");
            let out = valid(&input, &kernel, bias, spec, activation, config, None)?;
            let expected = depthwise_reference(&input, &kernel, bias, [0; 4], stride, relu);
            assert_eq!(out.shape(), expected.shape());
            assert_eq!(out.data(), expected.data());
        }
    }
    Ok(())
}

#[test]
fn depthwise_rejects_invalid_geometry_and_bias() -> Result<(), Box<dyn std::error::Error>> {
    let x = Tensor::zeros(vec![1, 4, 5, 2])?;
    let w = Tensor::zeros(vec![3, 3, 2, 1])?;
    let run = |input: &Tensor, kernel: &Tensor, bias: Option<&Tensor>, stride_h| {
        padded(
            input,
            kernel,
            bias,
            DepthwiseConv2dSpec {
                stride_h,
                stride_w: 1,
            },
            0,
            0,
            0,
            0,
            Activation::None,
            Default::default(),
            None,
        )
    };
    assert!(matches!(
        run(&Tensor::zeros(vec![4, 5, 2])?, &w, None, 1),
        Err(KernelError::InvalidDepthwiseConvRank { .. })
    ));
    assert!(matches!(
        run(&x, &w, None, 0),
        Err(KernelError::InvalidDepthwiseConvParameters { .. })
    ));
    assert!(matches!(
        run(&x, &Tensor::zeros(vec![3, 3, 1, 1])?, None, 1),
        Err(KernelError::DepthwiseConvChannelMismatch { .. })
    ));
    assert!(matches!(
        run(&x, &Tensor::zeros(vec![7, 3, 2, 1])?, None, 1),
        Err(KernelError::DepthwiseConvKernelLargerThanInput { .. })
    ));
    assert!(matches!(
        run(&x, &w, Some(&Tensor::zeros(vec![1])?), 1),
        Err(KernelError::DepthwiseConvBiasShapeMismatch { .. })
    ));
    Ok(())
}

#[test]
fn streaming_bottlenecks_match_three_sequential_convolutions()
-> Result<(), Box<dyn std::error::Error>> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    for size in [3, 5] {
        for (h, w, ce, co, stride, bias, skip) in [
            (1, 1, 5, 1, 1, false, false),
            (5, 7, 16, 3, 1, true, true),
            (9, 9, 32, 17, 2, true, false),
            (8, 6, 24, 16, 1, false, true),
        ] {
            let (n, ci) = (2, 3);
            let input = values(n * h * w * ci, 5);
            let expand = values(ci * ce, 7);
            let eb = values(ce, 3);
            let dw = Tensor::from_vec(vec![size, size, ce, 1], values(size * size * ce, 9))?;
            let db = Tensor::from_vec(vec![ce], values(ce, 4))?;
            let reduce = values(co * ce, 2);
            let rb = values(co, 8);
            let mut expanded = Vec::new();
            for pixel in input.chunks_exact(ci) {
                for e in 0..ce {
                    let dot: f32 = pixel
                        .iter()
                        .enumerate()
                        .map(|(i, x)| x * expand[i * ce + e])
                        .sum();
                    expanded.push((dot + if bias { eb[e] } else { 0. }).max(0.));
                }
            }
            let intermediate = depthwise_reference(
                &Tensor::from_vec(vec![n, h, w, ce], expanded)?,
                &dw,
                bias.then_some(&db),
                [size / 2; 4],
                [stride; 2],
                true,
            );
            let len = intermediate.data().len() / ce * co;
            let residual = values(len, 10);
            let mut output = vec![f32::NAN; len];
            let padded = co.next_multiple_of(16);
            let packed = pack_pw_reduce_weight_for_fusion(&reduce, co, ce, padded);
            let packed_bias = pack_pw_reduce_bias_for_fusion(bias.then_some(&rb), co, padded);
            let run = if size == 3 {
                fused_pw_expand_dw_pw_reduce_3x3
            } else {
                fused_pw_expand_dw_pw_reduce_5x5
            };
            for activation in [Activation::None, Activation::Relu] {
                run(FusedPwDwPwReduce {
                    input: &input,
                    pw_expand_weight: &expand,
                    pw_expand_bias: bias.then_some(&eb),
                    dw_weight: dw.data(),
                    dw_bias: bias.then_some(db.data()),
                    pw_reduce_weight_packed: &packed,
                    pw_reduce_bias: packed_bias.as_deref(),
                    residual: skip.then_some(&residual),
                    output: &mut output,
                    batch: n,
                    in_h: h,
                    in_w: w,
                    c_in: ci,
                    c_exp: ce,
                    c_out: co,
                    c_out_padded: padded,
                    stride,
                    pw_expand_activation: Activation::Relu,
                    dw_activation: Activation::Relu,
                    pw_reduce_activation: activation,
                    thread_pool: bias.then_some(&pool),
                });
                for (p, pixel) in intermediate.data().chunks_exact(ce).enumerate() {
                    for (o, weights) in reduce.chunks_exact(ce).enumerate() {
                        let dot: f32 = pixel.iter().zip(weights).map(|(x, w)| x * w).sum();
                        let i = p * co + o;
                        let expected = dot
                            + if bias { rb[o] } else { 0. }
                            + if skip { residual[i] } else { 0. };
                        assert_eq!(
                            output[i],
                            if activation == Activation::Relu {
                                expected.max(0.)
                            } else {
                                expected
                            },
                            "size={size}, ce={ce}, co={co}, index={i}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
