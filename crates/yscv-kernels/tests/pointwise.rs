// human9000, 2026-12-20. Check blocked pointwise and row products against dense sums.
use yscv_kernels::{
    Activation, GemmEpilogue, KernelError, ParallelMatmulConfig,
    conv2d_nchwc_pointwise_with_activation_prepacked as pointwise,
    conv2d_nchwc_pointwise_with_residual_activation_prepacked as residual_pointwise,
    matmul_2d_slices_fused_maybe_packed, matmul_row_dispatch, nhwc_to_nchwc, pack_b_for_session,
};
use yscv_tensor::Tensor;

// Small integers keep each product and partial sum exact regardless of reduction order.
fn samples(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * seed + i / 7) % 17) as f32 - 8.)
        .collect()
}

fn product(a: &[f32], b: &[f32], n: usize, col: usize) -> f32 {
    a.iter().enumerate().map(|(i, x)| x * b[i * n + col]).sum()
}

#[test]
fn pointwise_preserves_batches_and_zero_pads_channel_tails()
-> Result<(), Box<dyn std::error::Error>> {
    for (block, width, ci, co) in [
        (4, 1, 3, 5),
        (8, 5, 11, 19),
        (16, 7, 17, 32),
        (8, 13, 35, 18),
    ] {
        let rows = 2 * 3 * width;
        let x = Tensor::from_vec(vec![2, 3, width, ci], samples(rows * ci, 5))?;
        let w = Tensor::from_vec(vec![1, 1, ci, co], samples(ci * co, 9))?;
        let bias = Tensor::from_vec(vec![co], samples(co, 7))?;
        let skip = Tensor::from_vec(vec![2, 3, width, co], samples(rows * co, 3))?;
        let input = nhwc_to_nchwc(&x, block)?;
        let residual = nhwc_to_nchwc(&skip, block)?;
        let packed = pack_b_for_session(w.data(), ci, co);
        for fused in [false, true] {
            let actual = if fused {
                residual_pointwise(
                    &input,
                    &w,
                    Some(&bias),
                    &residual,
                    ci,
                    Activation::Relu,
                    Default::default(),
                    None,
                    Some(&packed),
                )?
            } else {
                pointwise(
                    &input,
                    &w,
                    None,
                    ci,
                    Activation::None,
                    Default::default(),
                    None,
                    None,
                )?
            };
            let mut reference = Vec::with_capacity(rows * co);
            for (row, a) in x.data().chunks_exact(ci).enumerate() {
                for col in 0..co {
                    let dot = product(a, w.data(), co, col);
                    reference.push(if fused {
                        (dot + bias.data()[col] + skip.data()[row * co + col]).max(0.)
                    } else {
                        dot
                    });
                }
            }
            let expected =
                nhwc_to_nchwc(&Tensor::from_vec(skip.shape().to_vec(), reference)?, block)?;
            assert_eq!(actual.layout(), expected.layout());
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(
                actual.data(),
                expected.data(),
                "block={block} ci={ci} co={co} fused={fused}"
            );
        }
    }
    Ok(())
}

#[test]
#[cfg(not(miri))]
fn legacy_pointwise_matches_dense_products() -> Result<(), Box<dyn std::error::Error>> {
    // The dispatch flag is cached for the process. Isolate it from other tests.
    let child = std::process::Command::new(std::env::current_exe()?)
        .env("YSCV_NCHWC_PW_LEGACY", "1")
        .args([
            "--exact",
            stringify!(pointwise_preserves_batches_and_zero_pads_channel_tails),
        ])
        .output()?;
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && stdout.contains("1 passed"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&child.stderr)
    );
    Ok(())
}

#[test]
fn pointwise_rejects_mismatched_channels_and_residuals() -> Result<(), Box<dyn std::error::Error>> {
    let x = Tensor::zeros(vec![1, 1, 2, 3, 8])?;
    let w = Tensor::zeros(vec![1, 1, 7, 9])?;
    let run = |channels, bias| {
        pointwise(
            &x,
            &w,
            bias,
            channels,
            Activation::None,
            Default::default(),
            None,
            None,
        )
    };
    assert!(matches!(
        run(9, None),
        Err(KernelError::InvalidNchwcChannels {
            channels: 9,
            capacity: 8
        })
    ));
    assert!(matches!(
        run(8, None),
        Err(KernelError::NchwcChannelMismatch {
            got: 7,
            expected: 8,
            ..
        })
    ));
    assert!(matches!(
        run(7, Some(&Tensor::zeros(vec![8])?)),
        Err(KernelError::ConvBiasShapeMismatch {
            out_channels: 9,
            ..
        })
    ));
    assert!(matches!(
        residual_pointwise(
            &x,
            &w,
            None,
            &x,
            7,
            Activation::None,
            Default::default(),
            None,
            None
        ),
        Err(KernelError::NchwcShapeMismatch { .. })
    ));
    Ok(())
}

#[test]
#[allow(unsafe_code)]
fn row_products_accumulate_while_matrix_products_overwrite() {
    for (k, n) in [(1, 3), (3, 8), (4, 17), (7, 31), (9, 65), (13, 129)] {
        let a = samples(k, 7);
        let b = samples(k * n, 5);
        let mut out = vec![3.; n];
        let expected: Vec<_> = (0..n).map(|col| product(&a, &b, n, col)).collect();
        // SAFETY: disjoint allocations hold k, k*n and n initialized elements.
        unsafe { matmul_row_dispatch(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), k, n) };
        for (value, dot) in out.iter().zip(&expected) {
            assert_eq!(*value, dot + 3.);
        }
        let packed = pack_b_for_session(&b, k, n);
        for (weights, pack) in [(b.as_slice(), None), (&[][..], Some(packed.as_ref()))] {
            out.fill(f32::NAN);
            matmul_2d_slices_fused_maybe_packed(
                &a,
                1,
                k,
                weights,
                n,
                &mut out,
                pack,
                GemmEpilogue::new(None, Activation::None),
                ParallelMatmulConfig::disabled(),
                None,
            );
            assert_eq!(out, expected);
        }
    }
}
