// human9000, 2026-12-20. Check tensor arithmetic, storage and coordinate mapping.
use yscv_tensor::{DType, Tensor, TensorError};

fn t(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_vec(shape.to_vec(), data.to_vec()).expect("valid tensor fixture")
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tol, "[{i}] {x} != {y}");
    }
}

#[test]
fn comparison_outputs_broadcast_and_write_into_buffers() -> Result<(), TensorError> {
    let a = t(&[2, 3], &[-0.0, 1.0, 3.0, f32::NAN, 2.0, 4.0]);
    let b = t(&[3], &[0.0, 2.0, 3.0]);
    assert_eq!(a.eq_tensor(&b)?.data(), &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
    assert_eq!(a.gt_tensor(&b)?.data(), &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(a.lt_tensor(&b)?.data(), &[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(a.ne_tensor(&b)?.data(), &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert_eq!(a.le_tensor(&b)?.data(), &[1.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
    assert_eq!(a.ge_tensor(&b)?.data(), &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    let lhs = t(&[5], &[-1.0, 0.0, 1.0, 2.0, f32::NAN]);
    let rhs = t(&[5], &[0.0, 0.0, 1.0, 1.0, 1.0]);
    let mut out = Tensor::zeros(vec![5])?;
    lhs.gt_tensor_into(&rhs, &mut out);
    assert_eq!(out.data(), &[0.0, 0.0, 0.0, 1.0, 0.0]);
    lhs.eq_tensor_into(&rhs, &mut out);
    assert_eq!(out.data(), &[0.0, 1.0, 1.0, 0.0, 0.0]);
    lhs.lt_tensor_into(&rhs, &mut out);
    assert_eq!(out.data(), &[1.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(!lhs.all_finite());
    assert!(t(&[3], &[-0.0, 1.0, f32::MAX]).all_finite());
    assert!(a.eq_tensor(&t(&[2], &[0.0, 1.0])).is_err());
    Ok(())
}

#[test]
fn axis_reductions_cover_generic_3d_path_and_singleton_dimensions() -> Result<(), TensorError> {
    let x = t(
        &[2, 2, 3],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
    );
    assert_eq!(x.sum_axis(0)?.shape(), &[2, 3]);
    assert_eq!(x.sum_axis(0)?.data(), &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
    assert_eq!(x.mean_axis(1)?.data(), &[2.5, 3.5, 4.5, 0.5, 1.5, 2.5]);
    assert_eq!(x.max_axis(0)?.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(x.min_axis(2)?.data(), &[1.0, 4.0, -1.0, 2.0]);
    assert_eq!(x.median_axis(0)?.data(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let singleton = t(&[2, 1, 2], &[2.0, 6.0, -2.0, 4.0]);
    assert_eq!(singleton.var_axis(1)?.data(), &[0.0; 4]);
    assert!(x.max_axis(3).is_err());
    assert!(x.mean_axis(3).is_err());
    assert!(x.median_axis(3).is_err());
    let empty = Tensor::from_vec(vec![0], vec![])?;
    assert_eq!(empty.max_value(), f32::NEG_INFINITY);
    assert_eq!(empty.min_value(), f32::INFINITY);
    assert_eq!(empty.median(), 0.0);
    assert_eq!(empty.quantile(0.5), 0.0);
    Ok(())
}

#[test]
fn matrix_linalg_matches_known_solutions_and_factorizations() -> Result<(), TensorError> {
    let a = t(&[2, 2], &[4.0, 7.0, 2.0, 6.0]);
    assert_eq!(a.trace()?, 10.0);
    assert_eq!(a.det()?, 10.0);
    close(a.inv()?.data(), &[0.6, -0.7, -0.2, 0.4], 1e-6);
    let inverse = a.inv()?;
    let product = Tensor::einsum("ij,jk->ik", &[&a, &inverse])?;
    close(product.data(), &[1.0, 0.0, 0.0, 1.0], 1e-6);
    assert_eq!(
        t(&[3], &[1.0, 2.0, 3.0]).dot(&t(&[3], &[4.0, -1.0, 2.0]))?,
        8.0
    );
    assert_eq!(
        t(&[3], &[1.0, 0.0, 0.0])
            .cross(&t(&[3], &[0.0, 1.0, 0.0]))?
            .data(),
        &[0.0, 0.0, 1.0]
    );
    assert_eq!(t(&[3], &[-3.0, 4.0, 12.0]).norm(1.0), 19.0);
    assert_eq!(t(&[3], &[-3.0, 4.0, 12.0]).norm(2.0), 13.0);

    let pivot = t(&[2, 2], &[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(pivot.det()?, -2.0);
    let solved = pivot.solve(&t(&[2], &[1.0, 5.0]))?;
    close(solved.data(), &[1.0, 1.0], 1e-6);
    let spd = t(&[2, 2], &[4.0, 2.0, 2.0, 3.0]);
    let l = spd.cholesky()?;
    close(l.data(), &[2.0, 0.0, 1.0, 2.0_f32.sqrt()], 1e-6);
    let qra = t(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]);
    let (q, r) = qra.qr()?;
    let reconstructed = Tensor::einsum("ij,jk->ik", &[&q, &r])?;
    close(reconstructed.data(), qra.data(), 2e-5);
    close(
        Tensor::einsum("ij,jk->ik", &[&q.transpose_2d()?, &q])?.data(),
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        2e-5,
    );

    assert!(t(&[2, 3], &[0.0; 6]).trace().is_err());
    assert!(Tensor::scalar(1.0).det().is_err());
    assert_eq!(t(&[2, 2], &[1.0, 2.0, 2.0, 4.0]).det()?, 0.0);
    assert!(t(&[2, 2], &[1.0, 2.0, 2.0, 4.0]).inv().is_err());
    assert!(
        t(&[2, 2], &[1.0, 2.0, 2.0, 4.0])
            .solve(&t(&[2], &[3.0, 6.0]))
            .is_err()
    );
    assert!(t(&[2, 2], &[1.0, 2.0, 2.0, 1.0]).cholesky().is_err());
    let (zero_q, zero_r) = Tensor::zeros(vec![2, 3])?.qr()?;
    assert_eq!(zero_q.data(), &[1.0, 0.0, 0.0, 1.0]);
    assert_eq!(zero_r.data(), &[0.0; 6]);
    assert!(t(&[2], &[1.0, 2.0]).cross(&t(&[2], &[3.0, 4.0])).is_err());
    Ok(())
}

#[test]
fn permute_hits_layout_fast_paths_and_general_coordinate_mapping() -> Result<(), TensorError> {
    let x = t(
        &[1, 2, 3, 2],
        &(0..12).map(|v| v as f32).collect::<Vec<_>>(),
    );
    let nhwc_to_nchw = x.permute(&[0, 3, 1, 2])?;
    assert_eq!(nhwc_to_nchw.shape(), &[1, 2, 2, 3]);
    assert_eq!(
        nhwc_to_nchw.data(),
        &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
    );
    let nchw = t(&[1, 2, 2, 3], nhwc_to_nchw.data());
    assert_eq!(nchw.permute(&[0, 2, 3, 1])?.data(), x.data());
    for axes in [[0, 2, 1, 3], [0, 3, 2, 1]] {
        let shuffled = x.permute(&axes)?;
        assert_eq!(shuffled.shape(), axes.map(|a| x.shape()[a]));
        for i in 0..12 {
            let coords = [0, i / 6, (i / 2) % 3, i % 2];
            assert_eq!(shuffled.get(&axes.map(|a| coords[a]))?, i as f32);
        }
    }
    assert_eq!(
        t(&[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            .permute(&[1, 0])?
            .data(),
        &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
    let cube = t(&[2, 2, 3], &(0..12).map(|v| v as f32).collect::<Vec<_>>());
    let transposed = cube.permute(&[0, 2, 1])?;
    assert_eq!(transposed.shape(), &[2, 3, 2]);
    assert_eq!(
        transposed.data(),
        &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0, 6.0, 9.0, 7.0, 10.0, 8.0, 11.0]
    );
    let arbitrary =
        t(&[2, 3, 2], &(0..12).map(|v| v as f32).collect::<Vec<_>>()).permute(&[2, 0, 1])?;
    assert_eq!(
        arbitrary.data(),
        &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
    );
    assert!(x.permute(&[0, 1, 1, 3]).is_err());
    assert!(x.permute(&[0, 1, 2, 4]).is_err());
    Ok(())
}

#[test]
fn einsum_supported_reductions_and_errors_are_exact() -> Result<(), TensorError> {
    let m = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(
        Tensor::einsum("ij->ji", &[&m])?.data(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert_eq!(Tensor::einsum("ij->i", &[&m])?.data(), &[6.0, 15.0]);
    assert_eq!(Tensor::einsum("ij->j", &[&m])?.data(), &[5.0, 7.0, 9.0]);
    assert_eq!(Tensor::einsum("ij->", &[&m])?.item()?, 21.0);
    let square = t(&[2, 2], &[2.0, 3.0, 4.0, 5.0]);
    assert_eq!(Tensor::einsum("ii->i", &[&square])?.data(), &[2.0, 5.0]);
    assert_eq!(
        Tensor::einsum(
            "i,i->",
            &[&t(&[3], &[1.0, 2.0, 3.0]), &t(&[3], &[4.0, 5.0, 6.0])]
        )?
        .item()?,
        32.0
    );
    assert_eq!(Tensor::einsum("ij,ij->", &[&m, &m])?.item()?, 91.0);
    assert!(Tensor::einsum("ij->ik", &[&m]).is_err());
    assert!(Tensor::einsum("ij,jk->ik", &[&m]).is_err());
    assert!(Tensor::einsum("ij->ji", &[&Tensor::scalar(1.0)]).is_err());
    assert!(Tensor::einsum("ii->i", &[&m]).is_err());
    assert!(
        Tensor::einsum(
            "i,i->",
            &[&t(&[2], &[1.0, 2.0]), &t(&[3], &[1.0, 2.0, 3.0])]
        )
        .is_err()
    );
    assert!(Tensor::einsum("ij,ij->", &[&m, &t(&[3, 2], &[0.0; 6])]).is_err());
    assert!(Tensor::einsum("i->", &[&t(&[1], &[1.0])]).is_err());
    assert!(Tensor::einsum("ij->", &[]).is_err());
    Ok(())
}

#[test]
fn chunk_scatter_add_and_index_selection_handle_remainders_and_duplicates()
-> Result<(), TensorError> {
    let x = t(&[2, 5], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    let chunks = x.chunk(2, 1)?;
    assert_eq!(
        chunks.iter().map(|c| c.shape()[1]).collect::<Vec<_>>(),
        &[3, 2]
    );
    assert_eq!(chunks[0].data(), &[0.0, 1.0, 2.0, 5.0, 6.0, 7.0]);
    assert_eq!(chunks[1].data(), &[3.0, 4.0, 8.0, 9.0]);
    assert!(x.chunk(0, 1).is_err());
    let base = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let idx = t(&[2, 3], &[1.0, 1.0, 2.0, 0.0, 2.0, 2.0]);
    let src = t(&[2, 3], &[0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
    assert_eq!(
        base.scatter_add(1, &idx, &src)?.data(),
        &[1.0, 4.0, 5.5, 7.5, 5.0, 16.0]
    );
    assert!(base.scatter_add(1, &idx, &t(&[2, 2], &[1.0; 4])).is_err());
    assert!(base.scatter_add(2, &idx, &src).is_err());
    assert_eq!(
        base.index_select(1, &t(&[3], &[2.0, 0.0, 2.0]))?.data(),
        &[3.0, 1.0, 3.0, 6.0, 4.0, 6.0]
    );
    assert!(base.index_select(1, &t(&[1], &[3.0])).is_err());
    assert_eq!(base.histogram(3, 1.0, 6.0)?.data(), &[2.0, 2.0, 2.0]);
    assert_eq!(
        t(&[5], &[0.0, 2.0, 2.0, 5.0, 7.0]).bincount(4)?.data(),
        &[1.0, 0.0, 2.0, 0.0]
    );
    Ok(())
}

#[test]
fn reshape_is_copy_on_write_and_shape_failures_are_reported() -> Result<(), TensorError> {
    let mut original = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let reshaped = original.reshape(vec![3, 2])?;
    original.set(&[0, 1], 20.0)?;
    assert_eq!(original.data(), &[1.0, 20.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(reshaped.data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert!(reshaped.reshape(vec![4, 2]).is_err());
    assert!(original.set(&[2, 0], 0.0).is_err());
    assert!(original.set(&[0], 0.0).is_err());
    assert!(!t(&[2], &[f32::INFINITY, f32::NEG_INFINITY]).all_finite());
    let fp16 = Tensor::from_f16(vec![3], vec![0x3c00, 0xc000, 0x7c00])?;
    assert_eq!(fp16.get(&[0])?, 1.0);
    assert_eq!(fp16.get(&[1])?, -2.0);
    assert_eq!(fp16.get(&[2])?, f32::INFINITY);
    assert!(fp16.try_data().is_err());
    assert_eq!(fp16.dtype(), DType::F16);
    let mut bf16 = Tensor::from_bf16(vec![2], vec![0x3f80, 0xc000])?;
    assert_eq!(bf16.get(&[0])?, 1.0);
    assert_eq!(bf16.get(&[1])?, -2.0);
    assert!(bf16.try_data_mut().is_err());
    assert_eq!(bf16.dtype(), DType::BF16);
    assert!(Tensor::from_f16(vec![2], vec![0]).is_err());
    assert!(Tensor::from_bf16(vec![2], vec![0]).is_err());
    assert!(Tensor::zeros(vec![usize::MAX, 2]).is_err());
    assert!(matches!(
        Tensor::from_vec(vec![2], vec![1.0]),
        Err(TensorError::SizeMismatch { .. })
    ));
    Ok(())
}

#[test]
fn arithmetic_reuses_output_across_simd_boundaries() -> Result<(), TensorError> {
    for n in [1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 65, 257] {
        let lhs = Tensor::from_vec(vec![n], (0..n).map(|i| (i % 11) as f32 - 5.).collect())?;
        let rhs = Tensor::from_vec(vec![n], (0..n).map(|i| (i % 7) as f32 - 3.).collect())?;
        let mut out = Tensor::zeros(vec![n])?;
        for (write, formula) in [
            (
                Tensor::add_into as fn(&mut Tensor, &Tensor, &Tensor),
                std::ops::Add::add as fn(f32, f32) -> f32,
            ),
            (Tensor::sub_into, std::ops::Sub::sub),
            (Tensor::mul_into, std::ops::Mul::mul),
        ] {
            out.data_mut().fill(f32::NAN);
            write(&mut out, &lhs, &rhs);
            let expected: Vec<_> = lhs
                .data()
                .iter()
                .zip(rhs.data())
                .map(|(&a, &b)| formula(a, b))
                .collect();
            assert_eq!(out.data(), expected);
        }
    }
    Ok(())
}
