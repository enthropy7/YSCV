use yscv_tensor::Tensor;

#[cfg(feature = "gpu")]
use super::assert_slice_close;
use crate::{BatchNorm2dParams, LayerNormLastDimParams, batch_norm2d_nhwc, layer_norm_last_dim};

/// Compare GPU batch-norm result with CPU reference.
/// If GPU is not available, the test validates CPU-only logic.
#[test]
fn gpu_batch_norm_matches_cpu() {
    // NHWC input: [1, 2, 2, 3]
    let input = Tensor::from_vec(
        vec![1, 2, 2, 3],
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ],
    )
    .unwrap();
    let gamma = Tensor::from_vec(vec![3], vec![1.0, 1.0, 1.0]).unwrap();
    let beta = Tensor::from_vec(vec![3], vec![0.0, 0.0, 0.0]).unwrap();
    let mean = Tensor::from_vec(vec![3], vec![5.5, 6.5, 7.5]).unwrap();
    let var = Tensor::from_vec(vec![3], vec![11.25, 11.25, 11.25]).unwrap();
    let epsilon = 1e-5;

    let params = BatchNorm2dParams {
        gamma: &gamma,
        beta: &beta,
        mean: &mean,
        variance: &var,
        epsilon,
    };
    let cpu_result = batch_norm2d_nhwc(&input, params).unwrap();

    // Try GPU if available
    #[cfg(feature = "gpu")]
    {
        match crate::gpu_batch_norm(&input, &gamma, &beta, &mean, &var, epsilon) {
            Ok(gpu_result) => {
                assert_eq!(gpu_result.shape(), cpu_result.shape());
                assert_slice_close(gpu_result.data(), cpu_result.data(), 1e-4);
            }
            Err(_) => {
                // GPU not available, skip GPU comparison
            }
        }
    }

    // Verify CPU result is reasonable: normalized values should be centered
    assert_eq!(cpu_result.shape(), &[1, 2, 2, 3]);
    let d = cpu_result.data();
    // First element: (1.0 - 5.5) / sqrt(11.25 + 1e-5) * 1.0 + 0.0
    let expected_0 = (1.0 - 5.5) / (11.25_f32 + epsilon).sqrt();
    assert!((d[0] - expected_0).abs() < 1e-4);
}

/// Compare GPU layer-norm result with CPU reference.
/// If GPU is not available, the test validates CPU-only logic.
#[test]
fn gpu_layer_norm_matches_cpu() {
    let input = Tensor::from_vec(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let gamma = Tensor::from_vec(vec![4], vec![1.0, 1.0, 1.0, 1.0]).unwrap();
    let beta = Tensor::from_vec(vec![4], vec![0.0, 0.0, 0.0, 0.0]).unwrap();
    let epsilon = 1e-5;

    let params = LayerNormLastDimParams {
        gamma: &gamma,
        beta: &beta,
        epsilon,
    };
    let cpu_result = layer_norm_last_dim(&input, params).unwrap();

    #[cfg(feature = "gpu")]
    {
        match crate::gpu_layer_norm(&input, &gamma, &beta, epsilon) {
            Ok(gpu_result) => {
                assert_eq!(gpu_result.shape(), cpu_result.shape());
                assert_slice_close(gpu_result.data(), cpu_result.data(), 1e-4);
            }
            Err(_) => {
                // GPU not available, skip
            }
        }
    }

    // Verify CPU result is reasonable
    assert_eq!(cpu_result.shape(), &[2, 4]);
    let d = cpu_result.data();
    // Row 0: mean=2.5, var=1.25
    // (1.0 - 2.5) / sqrt(1.25 + eps) = -1.5 / ~1.118 = ~-1.3416
    let row0_mean = 2.5_f32;
    let row0_var = 1.25_f32;
    let expected_0 = (1.0 - row0_mean) / (row0_var + epsilon).sqrt();
    assert!((d[0] - expected_0).abs() < 1e-4);
}

/// Compare GPU transpose result with CPU reference.
/// If GPU is not available, the test validates CPU-only logic.
#[test]
fn gpu_transpose_matches_cpu() {
    let input = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

    let cpu_result = input.transpose_2d().unwrap();
    assert_eq!(cpu_result.shape(), &[3, 2]);
    assert_eq!(cpu_result.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    #[cfg(feature = "gpu")]
    {
        match crate::gpu_transpose(&input) {
            Ok(gpu_result) => {
                assert_eq!(gpu_result.shape(), cpu_result.shape());
                assert_slice_close(gpu_result.data(), cpu_result.data(), 1e-6);
            }
            Err(_) => {
                // GPU not available, skip
            }
        }
    }
}

// @enthropy7, 2026-12-16: a vec4 shader must see the final partial vector.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a wgpu device"]
fn gpu_device_vector_tails() -> Result<(), Box<dyn std::error::Error>> {
    use crate::{GpuBackend, GpuBuffer};
    let gpu = GpuBackend::new()?;
    for n in [65, 66, 67, 68, 2058, 1, 2, 3] {
        let data: Vec<_> = (0..n).map(|i| (i % 31 + 1) as f32).collect();
        let twice: Vec<_> = data.iter().map(|x| x * 2.).collect();
        let x = gpu.upload(&Tensor::from_vec(vec![n], data.clone())?);
        let y = gpu.relu_on_device(&x);
        assert_eq!(gpu.download(&y)?.data(), data);
        let sum = gpu.add_on_device(&x, &y);
        assert_eq!(gpu.download(&sum)?.data(), twice);
        if gpu.has_f16_io() {
            let raw = gpu.storage_buf_f16(&data);
            gpu.write_buffer_f16(&raw, &data);
            let half = GpuBuffer::from_raw_parts(raw, n, vec![n]);
            let relu = gpu.relu_f16_on_device(&half)?;
            let sum = gpu.add_f16_on_device(&half, &relu)?;
            assert_eq!(gpu.read_buf_f16(sum.raw_buffer(), n)?, twice);
            let (raw, len) = sum.into_raw();
            gpu.return_output_buf(len, raw);
            let roundtrip = gpu.convert_f16_to_f32_on_device(&relu)?;
            assert_eq!(gpu.download(&roundtrip)?.data(), data);
        }
    }
    Ok(())
}

// @enthropy7, 2026-12-16. The unit term is lost if the dot product
// rounds to half precision after adding it to 2048.
#[cfg(feature = "gpu")]
#[test]
#[ignore = "requires a wgpu device with shader-f16"]
fn gpu_mixed_precision_accumulates_in_f32() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = crate::GpuBackend::new()?;
    if !gpu.has_f16_io() {
        return Ok(());
    }
    let input = gpu.upload(&Tensor::from_vec(
        vec![1, 1, 3, 1],
        vec![2048., 1., -2048.],
    )?);
    let half_input = gpu.convert_f32_to_f16_on_device(&input)?;
    for oc in [5, 65] {
        let kernel = gpu.upload(&Tensor::from_vec(vec![1, 3, 1, oc], vec![1.; 3 * oc])?);
        let bias = gpu.upload(&Tensor::from_vec(vec![oc], vec![0.25; oc])?);
        let out = gpu.im2col_conv_on_device(&input, &kernel, &bias, 1, 1, [0; 4], 0);
        assert_eq!(gpu.download(&out)?.data(), vec![1.25; oc]);
        let half_kernel = gpu.convert_f32_to_f16_on_device(&kernel)?;
        let out =
            gpu.im2col_conv_f16_on_device(&half_input, &half_kernel, &bias, 1, 1, [0; 4], 0)?;
        assert_eq!(
            gpu.read_buf_f16(out.raw_buffer(), out.len())?,
            vec![1.25; oc]
        );
    }
    Ok(())
}
