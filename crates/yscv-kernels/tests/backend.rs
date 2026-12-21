// human9000, 2026-12-20. Check CPU dispatch, forward operations and analytic gradients.
use std::num::NonZeroUsize;

use yscv_kernels::{
    Backend, BackwardOps, BatchNorm2dParams, CpuBackend, GroupNormNhwcParams,
    LayerNormLastDimParams, ParallelElementwiseConfig, ParallelMatmulConfig, RmsNormLastDimParams,
    SeparableConv2dParams, ThreadedCpuBackend, ThreadedCpuBackendConfig,
};
use yscv_tensor::Tensor;

fn tensor(shape: &[usize], values: &[f32]) -> Tensor {
    Tensor::from_vec(shape.to_vec(), values.to_vec()).expect("valid test tensor")
}

fn close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= tol, "index {i}: got {a}, expected {e}");
    }
}

fn assert_backend_parity(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    close(a.data(), b.data(), 1e-6);
}

#[test]
fn cpu_backend_elementwise_and_default_methods_cover_small_and_broadcast_cases()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = CpuBackend;
    let lhs = tensor(&[2, 3], &[-2.0, -0.5, 0.0, 0.5, 1.0, 2.0]);
    let rhs = tensor(&[3], &[2.0, 0.5, 4.0]);
    close(
        backend.add(&lhs, &rhs)?.data(),
        &[0.0, 0.0, 4.0, 2.5, 1.5, 6.0],
        0.0,
    );
    close(
        backend.sub(&lhs, &rhs)?.data(),
        &[-4.0, -1.0, -4.0, -1.5, 0.5, -2.0],
        0.0,
    );
    close(
        backend.mul(&lhs, &rhs)?.data(),
        &[-4.0, -0.25, 0.0, 1.0, 0.5, 8.0],
        0.0,
    );
    close(
        backend.relu(&lhs).data(),
        &[0.0, 0.0, 0.0, 0.5, 1.0, 2.0],
        0.0,
    );
    close(
        backend.sigmoid(&lhs).data(),
        &lhs.data()
            .iter()
            .map(|x| 1.0 / (1.0 + (-x).exp()))
            .collect::<Vec<_>>(),
        1e-6,
    );
    close(
        backend.exp(&lhs).data(),
        &lhs.data().iter().map(|x| x.exp()).collect::<Vec<_>>(),
        1e-6,
    );
    close(
        backend.tanh_act(&lhs).data(),
        &lhs.data().iter().map(|x| x.tanh()).collect::<Vec<_>>(),
        1e-6,
    );
    close(
        backend.neg(&lhs).data(),
        &[2.0, 0.5, 0.0, -0.5, -1.0, -2.0],
        0.0,
    );
    close(
        backend.div(&lhs, &rhs)?.data(),
        &[-1.0, -1.0, 0.0, 0.25, 2.0, 0.5],
        0.0,
    );
    close(
        backend.sqrt(&tensor(&[3], &[0.0, 1.0, 4.0])).data(),
        &[0.0, 1.0, 2.0],
        0.0,
    );
    assert_eq!(backend.transpose_2d(&lhs)?.shape(), &[3, 2]);
    assert_eq!(
        backend.transpose_2d(&lhs)?.data(),
        &[-2.0, 0.5, -0.5, 1.0, 0.0, 2.0]
    );
    close(backend.sum_all(&lhs).data(), &[1.0], 0.0);
    close(
        backend.mul_scalar(&lhs, -2.0).data(),
        &[4.0, 1.0, 0.0, -1.0, -2.0, -4.0],
        0.0,
    );
    close(
        backend.reciprocal(&tensor(&[3], &[2.0, 4.0, 0.5])).data(),
        &[0.5, 0.25, 2.0],
        0.0,
    );
    assert!(backend.add(&lhs, &tensor(&[2], &[1.0, 2.0])).is_err());
    assert!(backend.div(&lhs, &tensor(&[2], &[1.0, 2.0])).is_err());
    Ok(())
}

#[test]
fn cpu_backend_normalization_and_softmax_match_scalar_formulas()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = CpuBackend;
    let x = tensor(&[2, 3], &[1.0, 2.0, 4.0, -1.0, 2.0, 1.0]);
    let gamma = tensor(&[3], &[1.5, 0.5, 2.0]);
    let beta = tensor(&[3], &[0.1, -0.2, 0.3]);
    let mut expected = Vec::new();
    for row in x.data().as_chunks::<3>().0.iter() {
        let mean = row.iter().sum::<f32>() / 3.0;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 3.0;
        expected.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * gamma.data()[i] + beta.data()[i]),
        );
    }
    let ln = backend.layer_norm_last_dim(
        &x,
        LayerNormLastDimParams {
            gamma: &gamma,
            beta: &beta,
            epsilon: 1e-5,
        },
    )?;
    close(ln.data(), &expected, 1e-6);
    let softmax = backend.softmax_last_dim(&x)?;
    let logsoft = backend.log_softmax_last_dim(&x)?;
    let lse = backend.logsumexp_last_dim(&x)?;
    let expected_lse: Vec<_> = x
        .data()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|r| r.iter().map(|&v| f64::from(v).exp()).sum::<f64>().ln())
        .collect();
    let logs: Vec<_> = x
        .data()
        .iter()
        .enumerate()
        .map(|(i, &v)| f64::from(v) - expected_lse[i / 3])
        .collect();
    close(
        lse.data(),
        &expected_lse.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        1e-6,
    );
    close(
        softmax.data(),
        &logs.iter().map(|v| v.exp() as f32).collect::<Vec<_>>(),
        1e-6,
    );
    close(
        logsoft.data(),
        &logs.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        1e-6,
    );
    let bn_input = tensor(&[1, 1, 2, 2], &[2.0, 4.0, 4.0, 8.0]);
    let bn = backend.batch_norm2d_nhwc(
        &bn_input,
        BatchNorm2dParams {
            gamma: &tensor(&[2], &[2.0, 1.0]),
            beta: &tensor(&[2], &[1.0, -1.0]),
            mean: &tensor(&[2], &[1.0, 2.0]),
            variance: &tensor(&[2], &[3.0, 3.0]),
            epsilon: 1.0,
        },
    )?;
    close(bn.data(), &[2.0, 0.0, 4.0, 2.0], 1e-6);
    let gn = backend.group_norm_nhwc(
        &tensor(&[1, 1, 1, 4], &[1.0, 2.0, 3.0, 4.0]),
        GroupNormNhwcParams {
            gamma: &tensor(&[4], &[1.0; 4]),
            beta: &tensor(&[4], &[0.0; 4]),
            num_groups: 2,
            epsilon: 0.75,
        },
    )?;
    close(gn.data(), &[-0.5, 0.5, -0.5, 0.5], 1e-6);
    let rms = backend.rms_norm_last_dim(
        &x,
        RmsNormLastDimParams {
            gamma: &tensor(&[3], &[1.0, 2.0, 0.5]),
            epsilon: 1e-5,
        },
    )?;
    for (src, dst) in x
        .data()
        .as_chunks::<3>()
        .0
        .iter()
        .zip(rms.data().as_chunks::<3>().0.iter())
    {
        let scale = (src.iter().map(|v| v * v).sum::<f32>() / 3.0 + 1e-5)
            .sqrt()
            .recip();
        close(
            dst,
            &[src[0] * scale, src[1] * scale * 2.0, src[2] * scale * 0.5],
            1e-6,
        );
    }
    Ok(())
}

#[test]
fn cpu_backend_spatial_ops_match_independent_nhwc_references()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = CpuBackend;
    let x = tensor(
        &[1, 3, 4, 2],
        &(1..=24).map(|v| v as f32).collect::<Vec<_>>(),
    );
    let max = backend.max_pool2d_nhwc(&x, 2, 2, 1, 2)?;
    assert_eq!(max.shape(), &[1, 2, 2, 2]);
    close(
        max.data(),
        &[11.0, 12.0, 15.0, 16.0, 19.0, 20.0, 23.0, 24.0],
        0.0,
    );
    let avg = backend.avg_pool2d_nhwc(&x, 2, 2, 1, 2)?;
    close(
        avg.data(),
        &[6.0, 7.0, 10.0, 11.0, 14.0, 15.0, 18.0, 19.0],
        0.0,
    );
    let input = tensor(&[1, 2, 2, 1], &[1.0, 2.0, 3.0, 4.0]);
    let k = tensor(&[2, 1, 1, 2], &[1.0, -1.0, 2.0, 0.5]);
    let b = tensor(&[2], &[0.5, 1.0]);
    close(
        backend.conv2d_nhwc(&input, &k, Some(&b), 1, 1)?.data(),
        &[7.5, 1.5, 10.5, 1.0],
        1e-6,
    );
    let dwk = tensor(&[1, 2, 1, 2], &[2.0, -1.0, 3.0, 0.5]);
    close(
        backend
            .depthwise_conv2d_nhwc(&input, &dwk, None, 1, 1)?
            .data(),
        &[8.0, 0.0, 18.0, -1.0],
        1e-6,
    );
    let pointwise = tensor(&[1, 1, 2, 1], &[1.0, 2.0]);
    let sep = backend.separable_conv2d_nhwc(
        &input,
        SeparableConv2dParams {
            depthwise_kernel: &dwk,
            depthwise_bias: Some(&tensor(&[2], &[1.0, -2.0])),
            pointwise_kernel: &pointwise,
            pointwise_bias: Some(&tensor(&[1], &[0.25])),
        },
        1,
        1,
    )?;
    close(sep.data(), &[5.25, 13.25], 1e-6);
    assert!(backend.max_pool2d_nhwc(&input, 0, 1, 1, 1).is_err());
    assert!(
        backend
            .conv2d_nhwc(&input, &k, Some(&tensor(&[1], &[0.0])), 1, 1)
            .is_err()
    );
    Ok(())
}

#[test]
fn threaded_backend_covers_dispatch_thresholds_and_configuration_accessors()
-> Result<(), Box<dyn std::error::Error>> {
    let threaded = ThreadedCpuBackend::new(NonZeroUsize::new(2).expect("two threads"))?;
    assert_eq!(threaded.matmul_config(), ParallelMatmulConfig::default());
    assert_eq!(
        threaded.elementwise_config(),
        ParallelElementwiseConfig::default()
    );
    let disabled = ThreadedCpuBackend::with_full_config(
        NonZeroUsize::new(2).expect("two threads"),
        ThreadedCpuBackendConfig {
            matmul: ParallelMatmulConfig::disabled(),
            elementwise: ParallelElementwiseConfig::disabled(),
        },
    )?;
    assert_eq!(disabled.matmul_config(), ParallelMatmulConfig::disabled());
    let forced = ThreadedCpuBackend::with_full_config(
        NonZeroUsize::new(2).expect("two threads"),
        ThreadedCpuBackendConfig {
            matmul: ParallelMatmulConfig {
                min_parallel_output_elements: 1,
                min_parallel_shared_dim: 1,
            },
            elementwise: ParallelElementwiseConfig {
                min_parallel_elements: 4096,
            },
        },
    )?;
    assert_eq!(
        forced.elementwise_config(),
        ParallelElementwiseConfig {
            min_parallel_elements: 4096
        }
    );
    for len in [1usize, 4095, 4096, 4097, 32_769] {
        let a = tensor(
            &[len],
            &(0..len).map(|i| (i % 37) as f32 - 18.).collect::<Vec<_>>(),
        );
        let b = tensor(
            &[len],
            &(0..len).map(|i| (i % 23) as f32 - 11.).collect::<Vec<_>>(),
        );
        assert_backend_parity(&forced.add(&a, &b)?, &CpuBackend.add(&a, &b)?);
        assert_backend_parity(&forced.relu(&a), &CpuBackend.relu(&a));
        assert_backend_parity(&disabled.add(&a, &b)?, &CpuBackend.add(&a, &b)?);
    }
    Ok(())
}

#[test]
fn threaded_backend_all_forward_operations_keep_sequential_precision()
-> Result<(), Box<dyn std::error::Error>> {
    let cpu = CpuBackend;
    let threaded = ThreadedCpuBackend::with_full_config(
        NonZeroUsize::new(2).expect("two threads"),
        ThreadedCpuBackendConfig {
            matmul: ParallelMatmulConfig {
                min_parallel_output_elements: 1,
                min_parallel_shared_dim: 1,
            },
            elementwise: ParallelElementwiseConfig {
                min_parallel_elements: 1,
            },
        },
    )?;
    let x = tensor(&[2, 4], &[-2.0, -1.0, 0.0, 1.0, 0.5, 1.5, 2.5, 3.5]);
    let y = tensor(&[4], &[0.5, 1.0, -0.5, 2.0]);
    assert_backend_parity(&threaded.add(&x, &y)?, &cpu.add(&x, &y)?);
    assert_backend_parity(&threaded.sub(&x, &y)?, &cpu.sub(&x, &y)?);
    assert_backend_parity(&threaded.mul(&x, &y)?, &cpu.mul(&x, &y)?);
    assert_backend_parity(&threaded.relu(&x), &cpu.relu(&x));
    assert_backend_parity(&threaded.sigmoid(&x), &cpu.sigmoid(&x));
    assert_backend_parity(&threaded.exp(&x), &cpu.exp(&x));
    assert_backend_parity(&threaded.tanh_act(&x), &cpu.tanh_act(&x));
    assert_backend_parity(&threaded.softmax_last_dim(&x)?, &cpu.softmax_last_dim(&x)?);
    assert_backend_parity(
        &threaded.log_softmax_last_dim(&x)?,
        &cpu.log_softmax_last_dim(&x)?,
    );
    assert_backend_parity(
        &threaded.logsumexp_last_dim(&x)?,
        &cpu.logsumexp_last_dim(&x)?,
    );
    let g = tensor(&[4], &[1.0; 4]);
    let z = tensor(&[4], &[0.0; 4]);
    let lp = LayerNormLastDimParams {
        gamma: &g,
        beta: &z,
        epsilon: 1e-5,
    };
    assert_backend_parity(
        &threaded.layer_norm_last_dim(&x, lp)?,
        &cpu.layer_norm_last_dim(&x, lp)?,
    );
    let image = tensor(
        &[1, 4, 4, 2],
        &(0..32).map(|v| (v as f32 - 9.0) / 7.0).collect::<Vec<_>>(),
    );
    assert_backend_parity(
        &threaded.max_pool2d_nhwc(&image, 2, 2, 2, 2)?,
        &cpu.max_pool2d_nhwc(&image, 2, 2, 2, 2)?,
    );
    assert_backend_parity(
        &threaded.avg_pool2d_nhwc(&image, 2, 2, 2, 2)?,
        &cpu.avg_pool2d_nhwc(&image, 2, 2, 2, 2)?,
    );
    let conv_k = tensor(&[2, 2, 2, 3], &[0.125; 24]);
    assert_backend_parity(
        &threaded.conv2d_nhwc(&image, &conv_k, None, 1, 1)?,
        &cpu.conv2d_nhwc(&image, &conv_k, None, 1, 1)?,
    );
    let dw = tensor(&[2, 2, 2, 2], &[0.25; 16]);
    assert_backend_parity(
        &threaded.depthwise_conv2d_nhwc(&image, &dw, None, 1, 1)?,
        &cpu.depthwise_conv2d_nhwc(&image, &dw, None, 1, 1)?,
    );
    let pw = tensor(&[1, 1, 4, 3], &[0.2; 12]);
    let params = SeparableConv2dParams {
        depthwise_kernel: &dw,
        depthwise_bias: None,
        pointwise_kernel: &pw,
        pointwise_bias: None,
    };
    assert_backend_parity(
        &threaded.separable_conv2d_nhwc(&image, params, 1, 1)?,
        &cpu.separable_conv2d_nhwc(&image, params, 1, 1)?,
    );
    let gamma = tensor(&[2], &[1.0, 0.5]);
    let beta = tensor(&[2], &[0.0, 1.0]);
    let mean = tensor(&[2], &[0.0, 0.25]);
    let variance = tensor(&[2], &[1.0, 2.0]);
    let bn = BatchNorm2dParams {
        gamma: &gamma,
        beta: &beta,
        mean: &mean,
        variance: &variance,
        epsilon: 1e-5,
    };
    assert_backend_parity(
        &threaded.batch_norm2d_nhwc(&image, bn)?,
        &cpu.batch_norm2d_nhwc(&image, bn)?,
    );
    let gn = GroupNormNhwcParams {
        gamma: &gamma,
        beta: &beta,
        num_groups: 1,
        epsilon: 1e-5,
    };
    assert_backend_parity(
        &threaded.group_norm_nhwc(&image, gn)?,
        &cpu.group_norm_nhwc(&image, gn)?,
    );
    let rms = RmsNormLastDimParams {
        gamma: &gamma,
        epsilon: 1e-5,
    };
    assert_backend_parity(
        &threaded.rms_norm_last_dim(&image, rms)?,
        &cpu.rms_norm_last_dim(&image, rms)?,
    );
    let a = tensor(&[5, 7], &[0.125; 35]);
    let b = tensor(&[7, 3], &[0.25; 21]);
    assert_backend_parity(&threaded.matmul_2d(&a, &b)?, &cpu.matmul_2d(&a, &b)?);
    Ok(())
}

#[test]
fn backward_elementwise_and_reductions_match_analytic_derivatives()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = CpuBackend;
    let u = tensor(&[2, 3], &[1.0, -2.0, 0.5, 3.0, 4.0, -1.0]);
    let x = tensor(&[2, 3], &[-1.0, 0.0, 2.0, 0.5, -3.0, 1.0]);
    close(
        backend.relu_backward(&u, &x)?.data(),
        &[0.0, 0.0, 0.5, 3.0, 0.0, -1.0],
        0.0,
    );
    let s = tensor(&[2, 3], &[0.2, 0.5, 0.8, 0.1, 0.6, 0.9]);
    close(
        backend.sigmoid_backward(&u, &s)?.data(),
        &u.data()
            .iter()
            .zip(s.data())
            .map(|(a, b)| a * b * (1.0 - b))
            .collect::<Vec<_>>(),
        1e-6,
    );
    let t = tensor(&[2, 3], &[-0.5, 0.0, 0.5, 0.2, -0.8, 1.0]);
    close(
        backend.tanh_backward(&u, &t)?.data(),
        &u.data()
            .iter()
            .zip(t.data())
            .map(|(a, b)| a * (1.0 - b * b))
            .collect::<Vec<_>>(),
        1e-6,
    );
    let e = tensor(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 0.5, 2.0]);
    close(
        backend.exp_backward(&u, &e)?.data(),
        &u.data()
            .iter()
            .zip(e.data())
            .map(|(a, b)| a * b)
            .collect::<Vec<_>>(),
        0.0,
    );
    close(
        backend
            .reduce_sum_backward(&tensor(&[], &[2.5]), &[2, 1, 3])?
            .data(),
        &[2.5; 6],
        0.0,
    );
    let (ga, gb) = backend.add_backward(&u, &x, &s)?;
    assert_eq!(ga.data(), u.data());
    assert_eq!(gb.data(), u.data());
    let (ga, gb) = backend.sub_backward(&u, &x, &s)?;
    close(ga.data(), u.data(), 0.0);
    close(
        gb.data(),
        &u.data().iter().map(|v| -v).collect::<Vec<_>>(),
        0.0,
    );
    let (ga, gb) = backend.mul_backward(&u, &x, &s)?;
    close(
        ga.data(),
        &u.data()
            .iter()
            .zip(s.data())
            .map(|(a, b)| a * b)
            .collect::<Vec<_>>(),
        0.0,
    );
    close(
        gb.data(),
        &u.data()
            .iter()
            .zip(x.data())
            .map(|(a, b)| a * b)
            .collect::<Vec<_>>(),
        0.0,
    );
    let sm = tensor(&[2, 3], &[0.2, 0.3, 0.5, 0.1, 0.4, 0.5]);
    let grad = backend.softmax_backward(&u, &sm)?;
    for (i, row) in grad.data().as_chunks::<3>().0.iter().enumerate() {
        let dot = u.data()[i * 3..i * 3 + 3]
            .iter()
            .zip(&sm.data()[i * 3..i * 3 + 3])
            .map(|(a, b)| a * b)
            .sum::<f32>();
        close(
            row,
            &sm.data()[i * 3..i * 3 + 3]
                .iter()
                .zip(&u.data()[i * 3..i * 3 + 3])
                .map(|(p, g)| p * (g - dot))
                .collect::<Vec<_>>(),
            1e-6,
        );
    }
    Ok(())
}

#[test]
fn backward_matrix_embedding_and_attention_paths_match_reference()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = CpuBackend;
    let lhs = tensor(&[2, 3], &[1.0, 2.0, -1.0, 0.5, 3.0, 2.0]);
    let rhs = tensor(&[3, 2], &[2.0, 1.0, -1.0, 0.5, 3.0, -2.0]);
    let upstream = tensor(&[2, 2], &[1.0, -2.0, 0.5, 3.0]);
    let (gl, gr) = backend.matmul_backward(&upstream, &lhs, &rhs)?;
    close(gl.data(), &[0.0, -2.0, 7.0, 4.0, 1.0, -4.5], 1e-6);
    close(gr.data(), &[1.25, -0.5, 3.5, 5.0, 0.0, 8.0], 1e-6);
    let emb = backend.embedding_backward(
        &tensor(&[3, 2], &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5]),
        &[1, 0, 1],
        3,
        2,
    )?;
    close(emb.data(), &[3.0, 4.0, 0.0, 2.5, 0.0, 0.0], 0.0);
    assert!(
        backend
            .embedding_backward(&tensor(&[1, 2], &[1.0, 1.0]), &[3], 3, 2)
            .is_err()
    );
    let q = tensor(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let k = tensor(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let v = tensor(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let w = tensor(&[2, 3], &[0.5, 0.25, 0.25, 0.2, 0.3, 0.5]);
    let up = tensor(&[2, 2], &[1.0, -1.0, 2.0, 0.5]);
    let (gq, gk, gv) = backend.attention_backward(&up, &q, &k, &v, &w)?;
    assert_eq!(gq.shape(), &[2, 2]);
    assert_eq!(gk.shape(), &[3, 2]);
    assert_eq!(gv.shape(), &[3, 2]);
    close(gv.data(), &[0.9, -0.4, 0.85, -0.1, 1.25, 0.0], 1e-6);
    // The first row sees identical value gradients. The second row
    // sees [3, 8, 13] with weighted mean 9.5.
    let scale = std::f32::consts::FRAC_1_SQRT_2;
    close(gq.data(), &[0., 0., 0.45 * scale, 1.3 * scale], 1e-6);
    close(
        gk.data(),
        &[0., -1.3 * scale, 0., -0.45 * scale, 0., 1.75 * scale],
        1e-6,
    );
    Ok(())
}

#[test]
fn backward_convolution_pool_and_normalization_cover_valid_and_reject_invalid_shapes()
-> Result<(), Box<dyn std::error::Error>> {
    let backend = CpuBackend;
    let input = tensor(&[1, 2, 2, 1], &[1.0, 2.0, 3.0, 4.0]);
    let upstream = tensor(&[1, 1, 1, 1], &[2.0]);
    let k = tensor(&[2, 2, 1, 1], &[1.0, 2.0, 3.0, 4.0]);
    close(
        backend
            .conv2d_weight_backward(&upstream, &input, &[2, 2, 1, 1], 1, 1)?
            .data(),
        &[2.0, 4.0, 6.0, 8.0],
        0.0,
    );
    close(
        backend
            .conv2d_input_backward(&upstream, &k, &[1, 2, 2, 1], 1, 1)?
            .data(),
        &[2.0, 4.0, 6.0, 8.0],
        0.0,
    );
    close(
        backend
            .conv2d_bias_backward(
                &tensor(&[1, 2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                2,
            )?
            .data(),
        &[16.0, 20.0],
        0.0,
    );
    let pool_up = tensor(&[1, 1, 1, 1], &[4.0]);
    close(
        backend
            .max_pool2d_backward(&pool_up, &input, &[1, 2, 2, 1], 2, 2, 1, 1)?
            .data(),
        &[0.0, 0.0, 0.0, 4.0],
        0.0,
    );
    close(
        backend
            .avg_pool2d_backward(&pool_up, &[1, 2, 2, 1], 2, 2, 1, 1)?
            .data(),
        &[1.0; 4],
        0.0,
    );
    let bn = backend.batch_norm2d_input_backward(
        &tensor(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]),
        &tensor(&[2], &[2.0, 3.0]),
        &tensor(&[2], &[3.0, 8.0]),
        1.0,
    )?;
    close(bn.data(), &[1.0, 2.0, 3.0, 4.0], 1e-6);
    let ln = backend.layer_norm_input_backward(
        &tensor(&[1, 3], &[1.0, 2.0, 3.0]),
        &tensor(&[1, 3], &[2.0; 3]),
        &tensor(&[3], &[1.0; 3]),
        0.25,
    )?;
    close(ln.data(), &[-2., 0., 2.], 0.);
    assert!(
        backend
            .conv2d_weight_backward(&tensor(&[1, 1, 1], &[1.0]), &input, &[1, 1, 1, 1], 1, 1)
            .is_err()
    );
    assert!(backend.conv2d_bias_backward(&upstream, 2).is_err());
    assert!(
        backend
            .max_pool2d_backward(
                &tensor(&[1, 1, 1], &[1.0]),
                &input,
                &[1, 2, 2, 1],
                2,
                2,
                1,
                1
            )
            .is_err()
    );
    assert!(
        backend
            .avg_pool2d_backward(&pool_up, &[2, 2, 1], 2, 2, 1, 1)
            .is_err()
    );
    assert!(
        backend
            .batch_norm2d_input_backward(
                &tensor(&[2, 2], &[0.0; 4]),
                &tensor(&[1], &[1.0]),
                &tensor(&[1], &[1.0]),
                1e-5
            )
            .is_err()
    );
    assert!(
        backend
            .layer_norm_input_backward(
                &Tensor::scalar(1.0),
                &Tensor::scalar(1.0),
                &Tensor::scalar(1.0),
                1e-5
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn recurrent_gradients_propagate_across_two_steps() -> Result<(), Box<dyn std::error::Error>> {
    // At zero, tanh has unit derivative and every sigmoid gate is 1/2.
    // Only the candidate has an input weight. The LSTM carries half of
    // the cell gradient and the GRU carries half of the hidden gradient.
    let x = Tensor::zeros(vec![2, 1])?;
    let up = tensor(&[2, 1], &[2., 4.]);
    let state = Tensor::zeros(vec![3, 1])?;
    let weight = tensor(&[1, 1], &[1.]);
    let recurrent = tensor(&[1, 1], &[0.25]);
    let rnn = CpuBackend.rnn_backward(&up, &x, &state, &weight, &recurrent)?;
    assert_eq!(rnn.data(), &[3., 4.]);
    let lstm = CpuBackend.lstm_backward(
        &up,
        &x,
        &state,
        &state,
        &tensor(&[1, 4], &[0., 0., 1., 0.]),
        &Tensor::zeros(vec![1, 4])?,
    )?;
    assert_eq!(lstm.data(), &[1., 1.]);
    let gru = CpuBackend.gru_backward(
        &up,
        &x,
        &state,
        &tensor(&[1, 3], &[0., 0., 1.]),
        &Tensor::zeros(vec![1, 3])?,
    )?;
    assert_eq!(gru.data(), &[2., 2.]);
    assert!(
        CpuBackend
            .rnn_backward(&up, &Tensor::scalar(0.), &state, &weight, &recurrent)
            .is_err()
    );
    assert!(
        CpuBackend
            .lstm_backward(&up, &x, &state, &state, &weight, &recurrent)
            .is_err()
    );
    assert!(
        CpuBackend
            .gru_backward(&up, &x, &state, &weight, &recurrent)
            .is_err()
    );
    Ok(())
}
