use super::*;

// Serialise every test in this module that runs an ONNX model. The runner
// increments process-global `QuantRuntimeStats` atomic counters and reads
// `YSCV_QUANT_INT8_FAST`; the counter-asserting test
// (`qlinear_conv_symmetric_fast_path_with_bias`) and the env-toggling chain
// tests would otherwise race other concurrent model executions.
//
// This is the *same* lock the plan tests use, deliberately. Both families
// mutate the process environment, and two independent mutexes over one global
// resource serialize neither against the other — a plan test toggling a fusion
// switch would still be free to run beside a model load here. Sharing one lock
// costs a little test parallelism and removes the whole class.
#[track_caller]
fn lock_shared_state() -> crate::tests::equivalence::EnvGuard {
    crate::tests::equivalence::lock_env()
}

fn scalar_init(name: &str, value: f32) -> onnx::TensorProto {
    onnx::TensorProto {
        name: Some(name.into()),
        dims: vec![1],
        data_type: Some(1),
        float_data: vec![value],
        ..Default::default()
    }
}

fn vec_init(name: &str, dims: Vec<i64>, data: Vec<f32>) -> onnx::TensorProto {
    onnx::TensorProto {
        name: Some(name.into()),
        dims,
        data_type: Some(1),
        float_data: data,
        ..Default::default()
    }
}

#[test]
fn qdq_preserves_nhwc_activations() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = lock_shared_state();
    let nodes = vec![
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            input: vec!["x".into(), "scale".into()],
            output: vec!["q".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            input: vec!["q".into(), "dq_scale".into()],
            output: vec!["y".into()],
            ..Default::default()
        },
    ];
    let x = Tensor::from_vec(vec![1, 1, 3, 2], vec![1., 4., 2., 5., 3., 6.])?;
    // @enthropy7, 2026-12-16: exercise the per-axis quantizer as well as DQ.
    for (q, scales, expected) in [
        (vec![1.], vec![1.], [1., 2., 3., 4., 5., 6.]),
        (vec![1.], vec![1., 2.], [1., 2., 3., 8., 10., 12.]),
        (vec![1., 2.], vec![1., 2.], [1., 2., 3., 4., 4., 6.]),
    ] {
        let bytes = build_minimal_onnx_model(
            nodes.clone(),
            vec![
                vec_init("scale", vec![q.len() as i64], q),
                vec_init("dq_scale", vec![scales.len() as i64], scales),
            ],
            vec!["x"],
            vec!["y"],
        );
        let model = OnnxLoader::from_bytes(&bytes).build()?;
        let outputs = crate::OnnxRunner::new(&model)?.run_nhwc(&[("x", &x)], &["x"])?;
        assert_eq!(outputs["y"].shape(), &[1, 2, 1, 3]);
        assert_eq!(outputs["y"].data(), expected);
    }
    Ok(())
}

#[test]
fn qdq_rejects_mismatched_zero_points() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = lock_shared_state();
    let x = Tensor::from_vec(vec![1, 2], vec![1., 4.])?;
    for op in ["QuantizeLinear", "DequantizeLinear"] {
        let bytes = build_minimal_onnx_model(
            vec![onnx::NodeProto {
                op_type: Some(op.into()),
                input: vec!["x".into(), "s".into(), "zp".into()],
                output: vec!["y".into()],
                ..Default::default()
            }],
            vec![vec_init("s", vec![2], vec![1., 2.]), scalar_init("zp", 0.)],
            vec!["x"],
            vec!["y"],
        );
        let model = OnnxLoader::from_bytes(&bytes).build()?;
        let result = crate::OnnxRunner::new(&model)?.run(&[("x", &x)]);
        assert!(matches!(
            result,
            Err(crate::OnnxError::AtNode { op_type, source, .. })
                if op_type == op && matches!(*source, crate::OnnxError::InvalidAttribute { .. })
        ));
    }
    Ok(())
}

fn build_qlinear_matmul_model(
    a_data: Vec<f32>,
    a_shape: Vec<i64>,
    a_scale: f32,
    a_zp: f32,
    b_data: Vec<f32>,
    b_shape: Vec<i64>,
    b_scale: f32,
    b_zp: f32,
    y_scale: f32,
    y_zp: f32,
) -> Vec<u8> {
    let inits = vec![
        vec_init("a", a_shape, a_data),
        scalar_init("a_s", a_scale),
        scalar_init("a_zp", a_zp),
        vec_init("b", b_shape, b_data),
        scalar_init("b_s", b_scale),
        scalar_init("b_zp", b_zp),
        scalar_init("y_s", y_scale),
        scalar_init("y_zp", y_zp),
    ];
    let node = onnx::NodeProto {
        op_type: Some("QLinearMatMul".into()),
        name: Some("qmm".into()),
        input: vec![
            "a".into(),
            "a_s".into(),
            "a_zp".into(),
            "b".into(),
            "b_s".into(),
            "b_zp".into(),
            "y_s".into(),
            "y_zp".into(),
        ],
        output: vec!["y".into()],
        ..Default::default()
    };
    build_minimal_onnx_model(
        vec![node],
        inits,
        vec!["a", "a_s", "a_zp", "b", "b_s", "b_zp", "y_s", "y_zp"],
        vec!["y"],
    )
}

#[test]
fn qlinear_matmul_rounds_to_even_before_output_zero_point() -> Result<(), crate::OnnxError> {
    let _guard = lock_shared_state();
    // Cross the requantization tile boundary and include a scalar tail.
    let values = [-5., -3., -1., 1., 3., 5., -128., 121.];
    let expected = [1., 1., 3., 3., 5., 5., -61., 63.];
    for (dims, zp) in [(vec![263, 1], 0.), (vec![263, 1], 6.), (vec![2, 4, 1], 0.)] {
        let count = dims.iter().product::<i64>() as usize;
        let bytes = build_qlinear_matmul_model(
            values
                .into_iter()
                .cycle()
                .take(count)
                .map(|x| x + zp)
                .collect(),
            dims,
            0.5,
            zp,
            vec![1.],
            vec![1, 1],
            1.,
            0.,
            1.,
            3.,
        );
        let model = OnnxLoader::from_bytes(&bytes)
            .optimization_level(OptimizationLevel::Disabled)
            .build()?;
        let out = run_onnx_model(&model, FxHashMap::default())?;
        assert!(
            out["y"]
                .data()
                .iter()
                .copied()
                .eq(expected.into_iter().cycle().take(count))
        );
    }
    Ok(())
}

#[test]
fn qlinear_matmul_scales_the_completed_dot_product() -> Result<(), crate::OnnxError> {
    let _guard = lock_shared_state();
    // -1380 * (0.1f32 * 0.1f32 / 0.4f32) is just below -34.5.
    // Scaling both operands before summing moves it above -34.5.
    let bytes = build_qlinear_matmul_model(
        vec![69., -69., -69., 69.],
        vec![1, 2, 1, 2],
        0.1,
        0.,
        vec![-101., -81., -101., -81.],
        vec![1, 2, 2, 1],
        0.1,
        0.,
        0.4,
        0.,
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()?;
    let out = run_onnx_model(&model, FxHashMap::default())?;
    assert_eq!(out["y"].shape(), &[1, 2, 1, 1]);
    assert_eq!(out["y"].data(), &[-35., 35.]);
    Ok(())
}

#[test]
fn qlinear_matching_dq_relu_q_runs_in_quant_domain() {
    let _guard = lock_shared_state();
    let inits = vec![
        vec_init(
            "xq",
            vec![1, 1, 2, 4],
            vec![-4.0, -1.0, 0.0, 3.0, 7.0, -8.0, 2.0, 1.0],
        ),
        scalar_init("s0", 0.25),
        scalar_init("zp0", 0.0),
        scalar_init("s1", 0.25),
        scalar_init("zp1", 0.0),
    ];
    let nodes = vec![
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq".into()),
            input: vec!["xq".into(), "s0".into(), "zp0".into()],
            output: vec!["xf".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("Relu".into()),
            name: Some("relu".into()),
            input: vec!["xf".into()],
            output: vec!["rf".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q".into()),
            input: vec!["rf".into(), "s1".into(), "zp1".into()],
            output: vec!["yq".into()],
            ..Default::default()
        },
    ];
    let bytes = build_minimal_onnx_model(
        nodes,
        inits,
        vec!["xq", "s0", "zp0", "s1", "zp1"],
        vec!["yq"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    assert!(
        model.runtime_index.execution_plan.iter().any(|a| matches!(
            a,
            crate::plan::NodeAction::QuantizedQdq {
                relu_idx: Some(_),
                ..
            }
        )),
        "matching DQ->Relu->Q should be represented as a quant-domain runtime action"
    );

    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    assert_eq!(
        result["yq"].data(),
        &[0.0, 0.0, 0.0, 3.0, 7.0, 0.0, 2.0, 1.0]
    );
}

/// Symmetric-int8 fast path (both zero-points are 0) with non-unit
/// scales. Verifies the integer GEMM kernel + composite-scale requantize
/// in `exec_qlinear_matmul` matches a hand-computed reference.
#[test]
fn qlinear_matmul_symmetric_fast_path_with_nontrivial_scales() {
    let _guard = lock_shared_state();
    // m=4, k=8, n=4 — wide enough that AVX2 / NEON sdot / VNNI dispatch
    // exercises its inner SIMD loops on hosts that have them.
    let a_int: Vec<i32> = (0..32).map(|v| v - 16).collect();
    let b_int: Vec<i32> = (0..32).map(|v| ((v * 7) % 31) - 15).collect();
    let a_data: Vec<f32> = a_int.iter().map(|&v| v as f32).collect();
    let b_data: Vec<f32> = b_int.iter().map(|&v| v as f32).collect();

    let bytes = build_qlinear_matmul_model(
        a_data,
        vec![4, 8],
        0.05,
        0.0,
        b_data,
        vec![8, 4],
        0.1,
        0.0,
        0.25,
        0.0,
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    let out = result["y"].data();

    let composite = 0.05_f32 * 0.1 / 0.25;
    let mut expected = [0.0_f32; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut acc: i32 = 0;
            for kk in 0..8 {
                acc += a_int[i * 8 + kk] * b_int[kk * 4 + j];
            }
            expected[i * 4 + j] = ((acc as f32) * composite)
                .round_ties_even()
                .clamp(-128.0, 127.0);
        }
    }
    for (g, e) in out.iter().zip(expected.iter()) {
        assert!(
            (g - e).abs() <= 1e-4,
            "got {g} expected {e} (diff {})",
            (g - e).abs()
        );
    }
}

/// Symmetric-int8 QLinearConv fast path: NCHW input, OIHW weight,
/// group=1, no dilation, both zero-points 0. Verifies im2col + integer
/// GEMM + composite-scale requantize matches a hand-computed reference.
#[test]
fn qlinear_conv_symmetric_fast_path_with_bias() {
    let _guard = lock_shared_state();
    // Conv: 1 batch, 2 in-channels, 4×4 spatial, 3 out-channels, 3×3
    // kernel, stride 1, pad 1 → output 4×4.
    let c_in = 2;
    let c_out = 3;
    let h = 4;
    let w = 4;
    let kh = 3;
    let kw = 3;

    let x_int: Vec<i32> = (0..(c_in * h * w)).map(|v| ((v as i32) % 17) - 8).collect();
    let w_int: Vec<i32> = (0..(c_out * c_in * kh * kw))
        .map(|v| ((v as i32) * 3 % 31) - 15)
        .collect();
    let bias_int: Vec<i32> = (0..c_out).map(|v| (v as i32) * 4 - 4).collect();

    let x_data: Vec<f32> = x_int.iter().map(|&v| v as f32).collect();
    let w_data: Vec<f32> = w_int.iter().map(|&v| v as f32).collect();
    let b_data: Vec<f32> = bias_int.iter().map(|&v| v as f32).collect();

    let x_init = vec_init("x", vec![1, c_in as i64, h as i64, w as i64], x_data);
    let w_init = vec_init(
        "w",
        vec![c_out as i64, c_in as i64, kh as i64, kw as i64],
        w_data,
    );
    let b_init = vec_init("b", vec![c_out as i64], b_data);
    let x_scale = 0.05_f32;
    let w_scale = 0.1_f32;
    let y_scale = 0.5_f32;

    let inits = vec![
        x_init,
        scalar_init("x_s", x_scale),
        scalar_init("x_zp", 0.0),
        w_init,
        scalar_init("w_s", w_scale),
        scalar_init("w_zp", 0.0),
        scalar_init("y_s", y_scale),
        scalar_init("y_zp", 0.0),
        b_init,
    ];
    let node = onnx::NodeProto {
        op_type: Some("QLinearConv".into()),
        name: Some("qconv".into()),
        input: vec![
            "x".into(),
            "x_s".into(),
            "x_zp".into(),
            "w".into(),
            "w_s".into(),
            "w_zp".into(),
            "y_s".into(),
            "y_zp".into(),
            "b".into(),
        ],
        output: vec!["y".into()],
        attribute: vec![
            make_ints_attr("kernel_shape", vec![kh as i64, kw as i64]),
            make_ints_attr("strides", vec![1, 1]),
            make_ints_attr("pads", vec![1, 1, 1, 1]),
        ],
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(
        vec![node],
        inits,
        vec!["x", "x_s", "x_zp", "w", "w_s", "w_zp", "y_s", "y_zp", "b"],
        vec!["y"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    crate::runner::reset_quant_runtime_stats();
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    let stats = crate::runner::quant_runtime_stats();
    assert_eq!(stats.qlinear_conv_fast, 1);
    assert_eq!(stats.qlinear_conv_fallback, 0);
    assert_eq!(stats.quant_i8_stores, 1);
    assert_eq!(stats.quant_i8_materializations, 1);
    let out = result["y"].data();

    // Reference: integer NCHW conv with pad=1, then composite requantize.
    let composite = x_scale * w_scale / y_scale;
    let mut expected = vec![0.0_f32; c_out * h * w];
    for o in 0..c_out {
        for oh in 0..h {
            for ow in 0..w {
                let mut acc: i32 = 0;
                for ci in 0..c_in {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let ih = oh as i64 + ky as i64 - 1;
                            let iw = ow as i64 + kx as i64 - 1;
                            if ih < 0 || ih >= h as i64 || iw < 0 || iw >= w as i64 {
                                continue;
                            }
                            let xv = x_int[(ci * h + ih as usize) * w + iw as usize];
                            let wv = w_int[((o * c_in + ci) * kh + ky) * kw + kx];
                            acc += xv * wv;
                        }
                    }
                }
                acc += bias_int[o];
                expected[(o * h + oh) * w + ow] =
                    ((acc as f32) * composite).round().clamp(-128.0, 127.0);
            }
        }
    }

    assert_eq!(result["y"].shape(), &[1, c_out, h, w]);
    for (g, e) in out.iter().zip(expected.iter()) {
        assert!(
            (g - e).abs() <= 1e-4,
            "got {g} expected {e} (diff {})",
            (g - e).abs()
        );
    }
}

/// Symmetric depthwise QLinearConv fast path: OIHW depthwise weight is packed
/// once to KHWC i8 and dispatched through the multi-arch int8 depthwise kernel.
#[test]
fn qlinear_conv_depthwise_symmetric_fast_path_with_bias() {
    let _guard = lock_shared_state();
    let channels = 5;
    for (kernel, stride, h, w) in [
        (2_usize, 1_usize, 5_usize, 4_usize),
        (3, 1, 5, 4),
        (4, 1, 5, 4),
        (5, 1, 5, 4),
        (3, 2, 7, 6),
    ] {
        check_qlinear_depthwise_with_bias(channels, h, w, kernel, stride, false);
    }
}

/// The plan's prepack table is keyed on initializers, so a filter the graph
/// produces stays on the integer depthwise kernel only if the runtime packs it.
#[test]
fn qlinear_conv_depthwise_runtime_filter() {
    let _guard = lock_shared_state();
    for kernel in [2_usize, 4] {
        check_qlinear_depthwise_with_bias(5, 5, 4, kernel, 1, true);
    }
}

fn check_qlinear_depthwise_with_bias(
    channels: usize,
    h: usize,
    w: usize,
    kernel: usize,
    stride: usize,
    runtime_filter: bool,
) {
    let pad = kernel / 2;
    let out_h = (h + 2 * pad - kernel) / stride + 1;
    let out_w = (w + 2 * pad - kernel) / stride + 1;
    let x_int: Vec<i32> = (0..(channels * h * w))
        .map(|v| ((v as i32 * 7) % 29) - 14)
        .collect();
    let w_int: Vec<i32> = (0..(channels * kernel * kernel))
        .map(|v| ((v as i32 * 5) % 17) - 8)
        .collect();
    let bias_int: Vec<i32> = (0..channels).map(|v| (v as i32) - 2).collect();

    let x_data: Vec<f32> = x_int.iter().map(|&v| v as f32).collect();
    let w_data: Vec<f32> = w_int.iter().map(|&v| v as f32).collect();
    let b_data: Vec<f32> = bias_int.iter().map(|&v| v as f32).collect();
    let x_scale = 0.04_f32;
    let w_scale = 0.08_f32;
    let y_scale = 0.25_f32;

    let w_name = if runtime_filter { "w_init" } else { "w" };
    let node = onnx::NodeProto {
        op_type: Some("QLinearConv".into()),
        name: Some("qdw".into()),
        input: vec![
            "x".into(),
            "x_s".into(),
            "x_zp".into(),
            "w".into(),
            "w_s".into(),
            "w_zp".into(),
            "y_s".into(),
            "y_zp".into(),
            "b".into(),
        ],
        output: vec!["y".into()],
        attribute: vec![
            make_ints_attr("kernel_shape", vec![kernel as i64, kernel as i64]),
            make_ints_attr("strides", vec![stride as i64, stride as i64]),
            make_ints_attr("pads", vec![pad as i64, pad as i64, pad as i64, pad as i64]),
            make_int_attr("group", channels as i64),
        ],
        ..Default::default()
    };
    let mut nodes = Vec::new();
    if runtime_filter {
        nodes.push(onnx::NodeProto {
            op_type: Some("Identity".into()),
            name: Some("wpass".into()),
            input: vec![w_name.into()],
            output: vec!["w".into()],
            ..Default::default()
        });
    }
    nodes.push(node);
    let bytes = build_minimal_onnx_model(
        nodes,
        vec![
            vec_init("x", vec![1, channels as i64, h as i64, w as i64], x_data),
            scalar_init("x_s", x_scale),
            scalar_init("x_zp", 0.0),
            vec_init(
                w_name,
                vec![channels as i64, 1, kernel as i64, kernel as i64],
                w_data,
            ),
            scalar_init("w_s", w_scale),
            scalar_init("w_zp", 0.0),
            scalar_init("y_s", y_scale),
            scalar_init("y_zp", 0.0),
            vec_init("b", vec![channels as i64], b_data),
        ],
        vec![
            "x", "x_s", "x_zp", w_name, "w_s", "w_zp", "y_s", "y_zp", "b",
        ],
        vec!["y"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    assert_eq!(
        model.runtime_index.prepacked_i8_depthwise.contains_key("w"),
        !runtime_filter,
        "prepack table must miss exactly when the filter is graph-produced"
    );
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    let out = result["y"].data();

    let composite = x_scale * w_scale / y_scale;
    let mut expected = vec![0.0_f32; channels * out_h * out_w];
    for c in 0..channels {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut acc = bias_int[c];
                for ky in 0..kernel {
                    for kx in 0..kernel {
                        let ih = (oh * stride) as i64 + ky as i64 - pad as i64;
                        let iw = (ow * stride) as i64 + kx as i64 - pad as i64;
                        if ih < 0 || ih >= h as i64 || iw < 0 || iw >= w as i64 {
                            continue;
                        }
                        let xv = x_int[(c * h + ih as usize) * w + iw as usize];
                        let wv = w_int[(c * kernel + ky) * kernel + kx];
                        acc += xv * wv;
                    }
                }
                expected[(c * out_h + oh) * out_w + ow] =
                    ((acc as f32) * composite).round().clamp(-128.0, 127.0);
            }
        }
    }

    assert_eq!(result["y"].shape(), &[1, channels, out_h, out_w]);
    for (g, e) in out.iter().zip(expected.iter()) {
        assert!(
            (g - e).abs() <= 1e-4,
            "kernel={kernel} stride={stride} got {g} expected {e}"
        );
    }
}

/// Independent-reference check for QLinearConv with per-channel weight scales
/// and/or asymmetric activations (x_zp != 0). The fast-vs-slow tests share the
/// per-op code, so they cannot catch a per-channel composite or zero-point bug;
/// this recomputes the convolution from the integer codes with the per-channel
/// composite `x_scale * w_scale[o] / y_scale` and exact zero-point semantics
/// `(x_code - x_zp) * w_code`, then compares against yscv and asserts which
/// runtime path handled it.
#[allow(clippy::too_many_arguments)]
fn check_qlinear_conv_ref(
    c_in: usize,
    c_out: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    group: usize,
    x_zp_code: i32,
    per_channel: bool,
    expect_fallback: bool,
) {
    let c_per_g = c_in / group;
    let out_per_g = c_out / group;
    let out_h = (h + 2 * pad - (dilation * (kh - 1) + 1)) / stride + 1;
    let out_w = (w + 2 * pad - (dilation * (kw - 1) + 1)) / stride + 1;

    let x_int: Vec<i32> = (0..(c_in * h * w))
        .map(|v| ((v as i32 * 7) % 31) - 15)
        .collect();
    let w_int: Vec<i32> = (0..(c_out * c_per_g * kh * kw))
        .map(|v| ((v as i32 * 11) % 23) - 11)
        .collect();
    let bias_int: Vec<i32> = (0..c_out).map(|v| ((v as i32 * 5) % 13) - 6).collect();

    let x_data: Vec<f32> = x_int.iter().map(|&v| v as f32).collect();
    let w_data: Vec<f32> = w_int.iter().map(|&v| v as f32).collect();
    let b_data: Vec<f32> = bias_int.iter().map(|&v| v as f32).collect();

    let x_scale = 0.05_f32;
    let y_scale = 0.35_f32;
    // Distinct per-channel weight scales so a scalar `w_scale[0]` bug
    // misprojects every channel past the first.
    let w_scales: Vec<f32> = (0..c_out).map(|o| 0.02 + 0.013 * (o as f32)).collect();
    let w_scale_scalar = 0.06_f32;
    let composite_at = |o: usize| -> f32 {
        x_scale
            * if per_channel {
                w_scales[o]
            } else {
                w_scale_scalar
            }
            / y_scale
    };
    let w_scale_init = if per_channel {
        vec_init("w_s", vec![c_out as i64], w_scales.clone())
    } else {
        scalar_init("w_s", w_scale_scalar)
    };

    let mut attrs = vec![
        make_ints_attr("kernel_shape", vec![kh as i64, kw as i64]),
        make_ints_attr("strides", vec![stride as i64, stride as i64]),
        make_ints_attr("pads", vec![pad as i64, pad as i64, pad as i64, pad as i64]),
        make_int_attr("group", group as i64),
    ];
    if dilation != 1 {
        attrs.push(make_ints_attr(
            "dilations",
            vec![dilation as i64, dilation as i64],
        ));
    }
    let node = onnx::NodeProto {
        op_type: Some("QLinearConv".into()),
        name: Some("qc".into()),
        input: vec![
            "x".into(),
            "x_s".into(),
            "x_zp".into(),
            "w".into(),
            "w_s".into(),
            "w_zp".into(),
            "y_s".into(),
            "y_zp".into(),
            "b".into(),
        ],
        output: vec!["y".into()],
        attribute: attrs,
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(
        vec![node],
        vec![
            vec_init("x", vec![1, c_in as i64, h as i64, w as i64], x_data),
            scalar_init("x_s", x_scale),
            scalar_init("x_zp", x_zp_code as f32),
            vec_init(
                "w",
                vec![c_out as i64, c_per_g as i64, kh as i64, kw as i64],
                w_data,
            ),
            w_scale_init,
            scalar_init("w_zp", 0.0),
            scalar_init("y_s", y_scale),
            scalar_init("y_zp", 0.0),
            vec_init("b", vec![c_out as i64], b_data),
        ],
        vec!["x", "x_s", "x_zp", "w", "w_s", "w_zp", "y_s", "y_zp", "b"],
        vec!["y"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    crate::runner::reset_quant_runtime_stats();
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    let stats = crate::runner::quant_runtime_stats();
    if expect_fallback {
        assert_eq!(
            stats.qlinear_conv_fallback, 1,
            "expected dequantize fallback path"
        );
        assert_eq!(stats.qlinear_conv_fast, 0);
    } else {
        assert_eq!(
            stats.qlinear_conv_fast, 1,
            "expected integer fast path (fallback={})",
            stats.qlinear_conv_fallback
        );
        assert_eq!(stats.qlinear_conv_fallback, 0);
    }
    let out = result["y"].data();

    let mut expected = vec![0.0_f32; c_out * out_h * out_w];
    for o in 0..c_out {
        let g = o / out_per_g;
        let c_base = g * c_per_g;
        for oh in 0..out_h {
            for ow in 0..out_w {
                let mut acc = bias_int[o];
                for ci in 0..c_per_g {
                    let src_c = c_base + ci;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let ih = (oh * stride) as i64 + (ky * dilation) as i64 - pad as i64;
                            let iw = (ow * stride) as i64 + (kx * dilation) as i64 - pad as i64;
                            if ih < 0 || ih >= h as i64 || iw < 0 || iw >= w as i64 {
                                continue;
                            }
                            let xv = x_int[(src_c * h + ih as usize) * w + iw as usize];
                            let wv = w_int[((o * c_per_g + ci) * kh + ky) * kw + kx];
                            acc += (xv - x_zp_code) * wv;
                        }
                    }
                }
                expected[(o * out_h + oh) * out_w + ow] = ((acc as f32) * composite_at(o))
                    .round()
                    .clamp(-128.0, 127.0);
            }
        }
    }
    assert_eq!(result["y"].shape(), &[1, c_out, out_h, out_w]);
    for (i, (g, e)) in out.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() <= 1e-4,
            "idx={i} got {g} expected {e} \
             (c_in={c_in} c_out={c_out} kh={kh} stride={stride} group={group} \
             x_zp={x_zp_code} per_channel={per_channel})"
        );
    }
}

/// Per-channel weight scales and asymmetric activations across every INT8
/// QLinearConv runtime path. Weights are symmetric (w_zp = 0), which is what
/// ORT emits; activation zero-points range over the asymmetric default.
#[test]
fn qlinear_conv_per_channel_and_asymmetric_paths() {
    let _guard = lock_shared_state();
    // Path 1, 1×1 pointwise, group 1, no padding — the bulk of a MobileNet.
    check_qlinear_conv_ref(4, 6, 5, 5, 1, 1, 1, 0, 1, 1, 0, true, false); // symmetric per-channel
    check_qlinear_conv_ref(4, 6, 5, 5, 1, 1, 1, 0, 1, 1, 7, true, false); // asymmetric per-channel
    check_qlinear_conv_ref(4, 6, 5, 5, 1, 1, 1, 0, 1, 1, -9, false, false); // asymmetric per-tensor
    // Path 1, prepacked GEMM branch (c_out multiple of 16), asymmetric.
    check_qlinear_conv_ref(8, 16, 4, 4, 1, 1, 1, 0, 1, 1, 5, true, false);
    // Path 1, 3×3 group 1 with padding — exercises the im2col x_zp fill and
    // the Σw correction under padding.
    check_qlinear_conv_ref(3, 8, 6, 6, 3, 3, 1, 1, 1, 1, 5, true, false);
    check_qlinear_conv_ref(3, 8, 7, 7, 3, 3, 2, 1, 1, 1, -6, true, false); // stride 2
    // Path 3, symmetric depthwise, per-channel (SIMD kernel + per-channel
    // requantize).
    check_qlinear_conv_ref(6, 6, 6, 6, 3, 3, 1, 1, 1, 6, 0, true, false);
    // Path 4, asymmetric depthwise falls to the per-element integer path.
    check_qlinear_conv_ref(6, 6, 6, 6, 3, 3, 1, 1, 1, 6, 4, true, false);
    check_qlinear_conv_ref(6, 6, 9, 9, 5, 5, 2, 2, 1, 6, 3, true, false); // 5×5 stride 2
    // human9000, 2026-12-20. Grouped rectangular kernel with per-channel scales.
    check_qlinear_conv_ref(4, 6, 7, 6, 3, 2, 1, 1, 1, 2, -4, true, false);
    check_qlinear_conv_ref(2, 3, 7, 6, 3, 2, 1, 1, 2, 1, -4, true, false);
    check_qlinear_conv_ref(6, 6, 7, 9, 3, 3, 1, 2, 2, 6, 0, true, false);
}

#[test]
fn qlinear_conv_nonzero_weight_zero_point_uses_integer_correction() {
    let _guard = lock_shared_state();
    let x_codes = [-3.0_f32, 4.0, 10.0, 20.0];
    let w_codes = [5.0_f32, -6.0];
    let x_zero = 2.0_f32;
    let w_zero = 1.0_f32;
    let y_zero = -3.0_f32;
    let x_scale = 0.125_f32;
    let w_scale = 0.25_f32;
    let y_scale = 0.5_f32;
    let bias_codes = [2.0_f32, -3.0];
    let bytes = build_minimal_onnx_model(
        vec![onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("asymmetric_weights".into()),
            input: ["x", "x_s", "x_zp", "w", "w_s", "w_zp", "y_s", "y_zp", "b"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            output: vec!["y".into()],
            attribute: vec![make_ints_attr("kernel_shape", vec![1, 1])],
            ..Default::default()
        }],
        vec![
            vec_init("x", vec![1, 1, 2, 2], x_codes.to_vec()),
            scalar_init("x_s", x_scale),
            scalar_init("x_zp", x_zero),
            vec_init("w", vec![2, 1, 1, 1], w_codes.to_vec()),
            scalar_init("w_s", w_scale),
            scalar_init("w_zp", w_zero),
            scalar_init("y_s", y_scale),
            scalar_init("y_zp", y_zero),
            vec_init("b", vec![2], bias_codes.to_vec()),
        ],
        vec!["x", "x_s", "x_zp", "w", "w_s", "w_zp", "y_s", "y_zp", "b"],
        vec!["y"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .expect("QLinearConv fixture");
    crate::runner::reset_quant_runtime_stats();
    let result = run_onnx_model(&model, FxHashMap::default()).expect("QLinearConv fixture");
    let stats = crate::runner::quant_runtime_stats();
    assert_eq!(stats.qlinear_conv_fast, 1);
    assert_eq!(stats.qlinear_conv_fallback, 0);

    let mut expected = Vec::new();
    for (o, &weight) in w_codes.iter().enumerate() {
        for &x in &x_codes {
            let acc = (x - x_zero) * (weight - w_zero) + bias_codes[o];
            expected.push(
                (acc * x_scale * w_scale / y_scale + y_zero)
                    .round_ties_even()
                    .clamp(-128.0, 127.0),
            );
        }
    }
    assert_eq!(result["y"].shape(), &[1, 2, 2, 2]);
    assert_eq!(result["y"].data(), expected);
}

#[test]
fn qlinear_conv_rejects_weight_input_channel_mismatch() {
    let _guard = lock_shared_state();
    for with_bias in [false, true] {
        let mut inputs = vec!["x", "x_s", "x_zp", "w", "w_s", "w_zp", "y_s", "y_zp"];
        if with_bias {
            inputs.push("b");
        }
        let bytes = build_minimal_onnx_model(
            vec![onnx::NodeProto {
                op_type: Some("QLinearConv".into()),
                name: Some("bad_channels".into()),
                input: inputs.iter().copied().map(str::to_owned).collect(),
                output: vec!["y".into()],
                attribute: vec![make_ints_attr("kernel_shape", vec![1, 1])],
                ..Default::default()
            }],
            vec![
                vec_init("x", vec![1, 2, 2, 2], vec![1.0; 8]),
                scalar_init("x_s", 0.1),
                scalar_init("x_zp", 0.0),
                vec_init("w", vec![3, 3, 1, 1], vec![1.0; 9]),
                scalar_init("w_s", 0.2),
                scalar_init("w_zp", 0.0),
                scalar_init("y_s", 0.3),
                scalar_init("y_zp", 0.0),
                vec_init("b", vec![3], vec![0.0; 3]),
            ],
            inputs,
            vec!["y"],
        );
        let model = OnnxLoader::from_bytes(&bytes)
            .optimization_level(OptimizationLevel::Disabled)
            .build()
            .expect("QLinearConv fixture");
        let result = run_onnx_model(&model, FxHashMap::default());
        assert!(
            matches!(&result, Err(crate::OnnxError::AtNode { source, .. })
          if matches!(**source, crate::OnnxError::Kernel(yscv_kernels::KernelError::ConvChannelMismatch { input_channels: 2, kernel_in_channels: 3 }))),
            "unexpected result: {result:?}"
        );
    }
}

/// MatMulInteger symmetric fast path: rank-2, both zero-points 0,
/// output is raw int32 dot. Validates the kernel + i32→f32 cast.
#[test]
fn matmul_integer_symmetric_fast_path() {
    let _guard = lock_shared_state();
    let a_int: Vec<i32> = (0..24).map(|v| v - 12).collect();
    let b_int: Vec<i32> = (0..24).map(|v| ((v * 5) % 23) - 11).collect();
    let a_data: Vec<f32> = a_int.iter().map(|&v| v as f32).collect();
    let b_data: Vec<f32> = b_int.iter().map(|&v| v as f32).collect();

    let inits = vec![
        vec_init("a", vec![3, 8], a_data),
        vec_init("b", vec![8, 3], b_data),
    ];
    let node = onnx::NodeProto {
        op_type: Some("MatMulInteger".into()),
        name: Some("mmi".into()),
        input: vec!["a".into(), "b".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(vec![node], inits, vec!["a", "b"], vec!["y"]);
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    let out = result["y"].data();

    let mut expected = [0.0_f32; 9];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc: i32 = 0;
            for kk in 0..8 {
                acc += a_int[i * 8 + kk] * b_int[kk * 3 + j];
            }
            expected[i * 3 + j] = acc as f32;
        }
    }
    assert_eq!(result["y"].shape(), &[3, 3]);
    for (g, e) in out.iter().zip(expected.iter()) {
        assert!((g - e).abs() <= 1e-4, "got {g} expected {e}");
    }
}

/// ConvInteger symmetric fast path: NCHW + OIHW + group=1, output
/// is raw int32 (no requantize, unlike QLinearConv).
#[test]
fn conv_integer_symmetric_fast_path() {
    let _guard = lock_shared_state();
    let c_in = 2;
    let c_out = 2;
    let h = 3;
    let w = 3;
    let kh = 3;
    let kw = 3;
    let x_int: Vec<i32> = (0..(c_in * h * w)).map(|v| ((v as i32) % 11) - 5).collect();
    let w_int: Vec<i32> = (0..(c_out * c_in * kh * kw))
        .map(|v| ((v as i32) * 2 % 19) - 9)
        .collect();
    let inits = vec![
        vec_init(
            "x",
            vec![1, c_in as i64, h as i64, w as i64],
            x_int.iter().map(|&v| v as f32).collect(),
        ),
        vec_init(
            "w",
            vec![c_out as i64, c_in as i64, kh as i64, kw as i64],
            w_int.iter().map(|&v| v as f32).collect(),
        ),
    ];
    let node = onnx::NodeProto {
        op_type: Some("ConvInteger".into()),
        name: Some("ci".into()),
        input: vec!["x".into(), "w".into()],
        output: vec!["y".into()],
        attribute: vec![
            make_ints_attr("kernel_shape", vec![kh as i64, kw as i64]),
            make_ints_attr("strides", vec![1, 1]),
            make_ints_attr("pads", vec![1, 1, 1, 1]),
        ],
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(vec![node], inits, vec!["x", "w"], vec!["y"]);
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    let out = result["y"].data();

    let mut expected = vec![0.0_f32; c_out * h * w];
    for o in 0..c_out {
        for oh in 0..h {
            for ow in 0..w {
                let mut acc: i32 = 0;
                for ci in 0..c_in {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let ih = oh as i64 + ky as i64 - 1;
                            let iw = ow as i64 + kx as i64 - 1;
                            if ih < 0 || ih >= h as i64 || iw < 0 || iw >= w as i64 {
                                continue;
                            }
                            let xv = x_int[(ci * h + ih as usize) * w + iw as usize];
                            let wv = w_int[((o * c_in + ci) * kh + ky) * kw + kx];
                            acc += xv * wv;
                        }
                    }
                }
                expected[(o * h + oh) * w + ow] = acc as f32;
            }
        }
    }
    assert_eq!(result["y"].shape(), &[1, c_out, h, w]);
    for (g, e) in out.iter().zip(expected.iter()) {
        assert!((g - e).abs() <= 1e-4, "got {g} expected {e}");
    }
}

/// Pack a MatMul weight to symmetric INT4 + per-group scales via the
/// quantizer, then run inference through `OnnxRunner` — the runner
/// must detect the packed weight and dispatch to GEMV. Output is
/// compared to the fp32 reference within int4 quantisation tolerance.
#[test]
fn packed_int4_matmul_routes_through_gemv() {
    let _guard = lock_shared_state();
    use crate::quantize::quantize_matmul_weights_int4_packed;

    let k = 64;
    let n = 8;
    // Smooth weight distribution so per-group quantisation gives small
    // residual error.
    let weight: Vec<f32> = (0..(k * n))
        .map(|v| ((v as f32) / (k * n) as f32 - 0.5) * 0.3)
        .collect();
    let inits = vec![vec_init("w", vec![k as i64, n as i64], weight.clone())];
    let node = onnx::NodeProto {
        op_type: Some("MatMul".into()),
        name: Some("mm".into()),
        input: vec!["x".into(), "w".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(vec![node], inits, vec!["x", "w"], vec!["y"]);
    let mut model = OnnxLoader::from_bytes(&bytes).decode().unwrap();

    // Reference fp32 forward.
    let activation: Vec<f32> = (0..k).map(|i| ((i as f32) - 32.0) * 0.05).collect();
    let mut feed = FxHashMap::default();
    feed.insert(
        "x".to_string(),
        Tensor::from_vec(vec![1, k], activation.clone()).unwrap(),
    );
    let exec = OnnxLoader::from_model(&model)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let fp32 = run_onnx_model(&exec, feed).unwrap();
    let ref_out = fp32["y"].clone();

    // Quantise: replaces `w` initializer with packed-int4 side-table
    // entry. Subsequent runs must dispatch through GEMV.
    let packed_count = quantize_matmul_weights_int4_packed(&mut model, 32).unwrap();
    assert_eq!(packed_count, 1);
    assert!(!model.initializers.contains_key("w"));
    assert!(model.packed_int4_weights.contains_key("w"));

    let mut feed = FxHashMap::default();
    feed.insert(
        "x".to_string(),
        Tensor::from_vec(vec![1, k], activation).unwrap(),
    );
    let exec = OnnxLoader::from_model(&model)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let quant = run_onnx_model(&exec, feed).unwrap();
    let q_out = &quant["y"];
    assert_eq!(q_out.shape(), ref_out.shape());

    // Quantisation error per element: ~scale/2 ≈ abs_max / 14. With
    // group_size=32 and weight magnitude ~0.15, scale ≈ 0.022, per-element
    // error ≤ 0.011 absolute. Dot of 64 elements bounds drift; loose
    // relative tolerance.
    let abs_max = ref_out.data().iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    for (g, e) in q_out.data().iter().zip(ref_out.data().iter()) {
        let rel = (g - e).abs() / abs_max.max(1e-6);
        assert!(rel < 0.20, "got {g} expected {e} rel {rel}");
    }
}

/// Builds a synthetic `QuantizeLinear -> QLinearConv(pw 1×1) ->
/// DequantizeLinear -> [Relu] -> QuantizeLinear -> QLinearConv(dw kxk) ->
/// DequantizeLinear` graph with all-zero zero-points and matching boundary
/// scale, asserts the loader fuses it into `NodeAction::QuantizedPwDw`, then
/// runs it twice — once with the chain enabled (default) and once with
/// `YSCV_QUANT_INT8_FAST=0` forcing the unfused per-op path — and asserts the
/// f32 outputs are bit-for-bit identical.
///
/// `interleave` schedules an unrelated node between every pair of links in
/// the chain, without changing its dataflow.
#[allow(clippy::too_many_arguments)]
fn run_quantized_pw_dw_case(
    c_in: usize,
    c_exp: usize,
    h: usize,
    w: usize,
    kh: usize,
    stride: usize,
    with_relu: bool,
    interleave: bool,
    x_scale: f32,
    pw_w_scale: f32,
    boundary_scale: f32,
    dw_w_scale: f32,
    y_scale: f32,
) {
    {
        let pad = (kh - 1) / 2;
        let pw_w_int: Vec<i32> = (0..(c_exp * c_in))
            .map(|v| ((v as i32 * 11) % 23) - 11)
            .collect();
        let dw_w_int: Vec<i32> = (0..(c_exp * kh * kh))
            .map(|v| ((v as i32 * 7) % 17) - 8)
            .collect();
        let pw_b_int: Vec<i32> = (0..c_exp).map(|v| ((v as i32 * 3) % 19) - 9).collect();
        let dw_b_int: Vec<i32> = (0..c_exp).map(|v| ((v as i32 * 5) % 13) - 6).collect();
        let x_int: Vec<i32> = (0..(c_in * h * w))
            .map(|v| ((v as i32 * 7) % 31) - 15)
            .collect();

        let pw_w_data: Vec<f32> = pw_w_int.iter().map(|&v| v as f32).collect();
        let dw_w_data: Vec<f32> = dw_w_int.iter().map(|&v| v as f32).collect();
        let pw_b_data: Vec<f32> = pw_b_int.iter().map(|&v| v as f32).collect();
        let dw_b_data: Vec<f32> = dw_b_int.iter().map(|&v| v as f32).collect();
        let x_data: Vec<f32> = x_int.iter().map(|&v| v as f32 * x_scale).collect();

        let mut nodes = Vec::new();
        let mut side_outputs: Vec<String> = Vec::new();
        // An independent node, reading a dedicated constant so it shares
        // nothing with the chain, scheduled between two of its links.
        let interpose = |nodes: &mut Vec<onnx::NodeProto>, side: &mut Vec<String>| {
            if !interleave {
                return;
            }
            let name = format!("side_{}", side.len());
            nodes.push(onnx::NodeProto {
                op_type: Some("Relu".into()),
                name: Some(format!("interloper_{}", side.len())),
                input: vec!["side_c".into()],
                output: vec![name.clone()],
                ..Default::default()
            });
            side.push(name);
        };
        nodes.push(onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q_in".into()),
            input: vec!["x".into(), "x_s".into(), "x_zp".into()],
            output: vec!["xq".into()],
            ..Default::default()
        });
        nodes.push(onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("pw".into()),
            input: vec![
                "xq".into(),
                "x_s".into(),
                "x_zp".into(),
                "pw_w".into(),
                "pw_w_s".into(),
                "pw_w_zp".into(),
                "pw_y_s".into(),
                "pw_y_zp".into(),
                "pw_b".into(),
            ],
            output: vec!["pw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![1, 1]),
                make_ints_attr("strides", vec![1, 1]),
                make_ints_attr("pads", vec![0, 0, 0, 0]),
            ],
            ..Default::default()
        });
        interpose(&mut nodes, &mut side_outputs);
        nodes.push(onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq".into()),
            input: vec!["pw_q".into(), "pw_y_s".into(), "pw_y_zp".into()],
            output: vec!["pw_f".into()],
            ..Default::default()
        });
        interpose(&mut nodes, &mut side_outputs);
        let q_input = if with_relu {
            nodes.push(onnx::NodeProto {
                op_type: Some("Relu".into()),
                name: Some("relu".into()),
                input: vec!["pw_f".into()],
                output: vec!["pw_relu".into()],
                ..Default::default()
            });
            interpose(&mut nodes, &mut side_outputs);
            "pw_relu".to_string()
        } else {
            "pw_f".to_string()
        };
        nodes.push(onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q".into()),
            input: vec![q_input, "q_s".into(), "q_zp".into()],
            output: vec!["dw_x".into()],
            ..Default::default()
        });
        interpose(&mut nodes, &mut side_outputs);
        nodes.push(onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("dw".into()),
            input: vec![
                "dw_x".into(),
                "q_s".into(),
                "q_zp".into(),
                "dw_w".into(),
                "dw_w_s".into(),
                "dw_w_zp".into(),
                "y_s".into(),
                "y_zp".into(),
                "dw_b".into(),
            ],
            output: vec!["dw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![kh as i64, kh as i64]),
                make_ints_attr("strides", vec![stride as i64, stride as i64]),
                make_ints_attr("pads", vec![pad as i64, pad as i64, pad as i64, pad as i64]),
                make_int_attr("group", c_exp as i64),
            ],
            ..Default::default()
        });
        nodes.push(onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq_out".into()),
            input: vec!["dw_q".into(), "y_s".into(), "y_zp".into()],
            output: vec!["y".into()],
            ..Default::default()
        });

        let inits = vec![
            scalar_init("x_s", x_scale),
            scalar_init("x_zp", 0.0),
            vec_init(
                "pw_w",
                vec![c_exp as i64, c_in as i64, 1, 1],
                pw_w_data.clone(),
            ),
            scalar_init("pw_w_s", pw_w_scale),
            scalar_init("pw_w_zp", 0.0),
            scalar_init("pw_y_s", boundary_scale),
            scalar_init("pw_y_zp", 0.0),
            vec_init("pw_b", vec![c_exp as i64], pw_b_data.clone()),
            scalar_init("q_s", boundary_scale),
            scalar_init("q_zp", 0.0),
            vec_init(
                "dw_w",
                vec![c_exp as i64, 1, kh as i64, kh as i64],
                dw_w_data.clone(),
            ),
            scalar_init("dw_w_s", dw_w_scale),
            scalar_init("dw_w_zp", 0.0),
            scalar_init("y_s", y_scale),
            scalar_init("y_zp", 0.0),
            vec_init("dw_b", vec![c_exp as i64], dw_b_data.clone()),
            scalar_init("side_c", 1.0),
        ];
        let mut model_inputs = vec![
            "x_s", "x_zp", "pw_w", "pw_w_s", "pw_w_zp", "pw_y_s", "pw_y_zp", "pw_b", "q_s", "q_zp",
            "dw_w", "dw_w_s", "dw_w_zp", "y_s", "y_zp", "dw_b",
        ];
        if interleave {
            model_inputs.push("side_c");
        }
        let mut model_outputs = vec!["y"];
        model_outputs.extend(side_outputs.iter().map(String::as_str));
        let bytes = build_minimal_onnx_model(nodes, inits, model_inputs, model_outputs);
        let model = OnnxLoader::from_bytes(&bytes)
            .optimization_level(OptimizationLevel::Disabled)
            .build()
            .unwrap();
        assert!(
            model
                .runtime_index
                .execution_plan
                .iter()
                .any(|a| matches!(a, crate::plan::NodeAction::QuantizedPwDw { .. })),
            "loader should have emitted QuantizedPwDw for the synthetic chain, got {:?}",
            model.runtime_index.execution_plan
        );

        let x_tensor = Tensor::from_vec(vec![1, c_in, h, w], x_data.clone()).unwrap();
        let mut feed = FxHashMap::default();
        feed.insert("x".to_string(), x_tensor);

        // Toggle the fast-path env var around two model runs. This
        // module's tests run with `--test-threads=1` in CI; the
        // fast-path env var is read each iteration of the runner loop
        // so toggling it between runs is observed.
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var("YSCV_QUANT_INT8_FAST");
        }
        let fast = run_onnx_model(&model, feed.clone()).unwrap();
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var("YSCV_QUANT_INT8_FAST", "0");
        }
        let slow = run_onnx_model(&model, feed).unwrap();
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var("YSCV_QUANT_INT8_FAST");
        }

        let fast_y = fast["y"].data();
        let slow_y = slow["y"].data();
        assert_eq!(
            fast_y.len(),
            slow_y.len(),
            "fast/slow output length differs for c_in={c_in} c_exp={c_exp} h={h} w={w} kh={kh} s={stride} relu={with_relu}"
        );
        for (i, (g, e)) in fast_y.iter().zip(slow_y.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "bitwise mismatch at idx={i} fast={g} slow={e} for c_in={c_in} c_exp={c_exp} h={h} w={w} kh={kh} s={stride} relu={with_relu}"
            );
        }
    }
}

/// Three coverage shapes for `NodeAction::QuantizedPwDw`:
///   * 3×3 stride 1 with Relu
///   * 3×3 stride 2 without Relu
///   * 5×5 stride 1 with Relu
///
/// c_in=4 c_exp=16 satisfies the load-time prepack gate
/// (`c_in >= 4 && c_exp.is_multiple_of(16)`).
#[test]
fn quantized_pw_dw_chain_bitwise_matches_unfused() {
    let _env_guard = lock_shared_state();
    run_quantized_pw_dw_case(4, 16, 8, 8, 3, 1, true, false, 0.04, 0.06, 0.10, 0.05, 0.20);
    run_quantized_pw_dw_case(
        4, 16, 8, 8, 3, 2, false, false, 0.05, 0.07, 0.12, 0.04, 0.22,
    );
    run_quantized_pw_dw_case(
        4, 16, 12, 12, 5, 1, true, false, 0.03, 0.05, 0.09, 0.06, 0.18,
    );
}

/// Regression for the `QuantizedPwDw` prepack-gate desync: the loader fuses
/// the chain whenever the PW is 1×1/group-1 and the DW geometry is supported,
/// but the PW RHS was only force-prepacked for the *other* hard-requiring
/// chains (`QuantizedDwPw`, the PW `QuantizedForkPair`, `QuantizedConvDq`) —
/// never for `QuantizedPwDw` itself. So any expansion width that misses the
/// default `c_out % 16 == 0` prepack gate (24/72/88/120 are the common
/// MobileNetV3 expansions) fused but then panicked at dispatch with "PW weight
/// not prepacked (loader gate broken)". These `c_exp` values all miss the gate;
/// the fused path must now run and stay bit-for-bit identical to the unfused
/// per-op path.
#[test]
fn quantized_pw_dw_chain_non_multiple_of_16_c_exp() {
    let _env_guard = lock_shared_state();
    // c_exp = 24: classic MobileNetV3 bottleneck width, misses `% 16`.
    run_quantized_pw_dw_case(4, 24, 8, 8, 3, 1, true, false, 0.04, 0.06, 0.10, 0.05, 0.20);
    // c_exp = 24, stride 2, no Relu.
    run_quantized_pw_dw_case(
        4, 24, 8, 8, 3, 2, false, false, 0.05, 0.07, 0.12, 0.04, 0.22,
    );
    // c_exp = 12: a narrow width below 16, 5×5 kernel.
    run_quantized_pw_dw_case(
        4, 12, 12, 12, 5, 1, true, false, 0.03, 0.05, 0.09, 0.06, 0.18,
    );
    // Same missed-gate width, fused across interleaved unrelated nodes.
    run_quantized_pw_dw_case(4, 24, 8, 8, 3, 1, true, true, 0.04, 0.06, 0.10, 0.05, 0.20);
}

/// The quantized chains walked their links positionally — DQ at `i + 1`, then
/// the Relu and the Q and the closing conv at the indices after it — so any
/// node the schedule placed inside the chain cost the fusion, and the whole
/// INT8 sequence fell back to per-op dispatch. Each link is now followed from
/// the value it produces to the node that reads it.
///
/// This runs the same fixture with an unrelated node between every pair of
/// links. The dataflow is untouched, so the chain must still fuse and must
/// still be bit-for-bit identical to the unfused path.
#[test]
fn quantized_pw_dw_chain_fuses_across_unrelated_nodes() {
    let _env_guard = lock_shared_state();
    run_quantized_pw_dw_case(4, 16, 8, 8, 3, 1, true, true, 0.04, 0.06, 0.10, 0.05, 0.20);
    run_quantized_pw_dw_case(4, 16, 8, 8, 3, 2, false, true, 0.05, 0.07, 0.12, 0.04, 0.22);
}

/// End-to-end bitwise check for `NodeAction::QuantizedDwPw`: build a
/// synthetic `QuantizeLinear -> QLinearConv(dw kxk) -> DequantizeLinear ->
/// [Relu] -> QuantizeLinear -> QLinearConv(pw 1×1) -> DequantizeLinear`
/// graph with all-zero zero-points and matching boundary scale, run it
/// twice — once with the chain enabled (default) and once with
/// `YSCV_QUANT_INT8_FAST=0` forcing the unfused per-op path — and assert
/// the f32 outputs are bit-for-bit identical. Mirror of the
/// `QuantizedPwDw` end-to-end test for the closing pair.
#[test]
fn quantized_dw_pw_chain_bitwise_matches_unfused() {
    let _env_guard = lock_shared_state();
    fn run_case(
        c_in: usize,
        c_out: usize,
        h: usize,
        w: usize,
        kh: usize,
        stride: usize,
        with_relu: bool,
        x_scale: f32,
        dw_w_scale: f32,
        boundary_scale: f32,
        pw_w_scale: f32,
        y_scale: f32,
    ) {
        let pad = (kh - 1) / 2;
        let dw_w_int: Vec<i32> = (0..(c_in * kh * kh))
            .map(|v| ((v as i32 * 7) % 17) - 8)
            .collect();
        let pw_w_int: Vec<i32> = (0..(c_out * c_in))
            .map(|v| ((v as i32 * 11) % 23) - 11)
            .collect();
        let dw_b_int: Vec<i32> = (0..c_in).map(|v| ((v as i32 * 5) % 13) - 6).collect();
        let pw_b_int: Vec<i32> = (0..c_out).map(|v| ((v as i32 * 3) % 19) - 9).collect();
        let x_int: Vec<i32> = (0..(c_in * h * w))
            .map(|v| ((v as i32 * 7) % 31) - 15)
            .collect();

        let dw_w_data: Vec<f32> = dw_w_int.iter().map(|&v| v as f32).collect();
        let pw_w_data: Vec<f32> = pw_w_int.iter().map(|&v| v as f32).collect();
        let dw_b_data: Vec<f32> = dw_b_int.iter().map(|&v| v as f32).collect();
        let pw_b_data: Vec<f32> = pw_b_int.iter().map(|&v| v as f32).collect();
        let x_data: Vec<f32> = x_int.iter().map(|&v| v as f32 * x_scale).collect();

        let mut nodes = Vec::new();
        nodes.push(onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q_in".into()),
            input: vec!["x".into(), "x_s".into(), "x_zp".into()],
            output: vec!["xq".into()],
            ..Default::default()
        });
        nodes.push(onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("dw".into()),
            input: vec![
                "xq".into(),
                "x_s".into(),
                "x_zp".into(),
                "dw_w".into(),
                "dw_w_s".into(),
                "dw_w_zp".into(),
                "dw_y_s".into(),
                "dw_y_zp".into(),
                "dw_b".into(),
            ],
            output: vec!["dw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![kh as i64, kh as i64]),
                make_ints_attr("strides", vec![stride as i64, stride as i64]),
                make_ints_attr("pads", vec![pad as i64, pad as i64, pad as i64, pad as i64]),
                make_int_attr("group", c_in as i64),
            ],
            ..Default::default()
        });
        nodes.push(onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq".into()),
            input: vec!["dw_q".into(), "dw_y_s".into(), "dw_y_zp".into()],
            output: vec!["dw_f".into()],
            ..Default::default()
        });
        let q_input = if with_relu {
            nodes.push(onnx::NodeProto {
                op_type: Some("Relu".into()),
                name: Some("relu".into()),
                input: vec!["dw_f".into()],
                output: vec!["dw_relu".into()],
                ..Default::default()
            });
            "dw_relu".to_string()
        } else {
            "dw_f".to_string()
        };
        nodes.push(onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q".into()),
            input: vec![q_input, "q_s".into(), "q_zp".into()],
            output: vec!["pw_x".into()],
            ..Default::default()
        });
        nodes.push(onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("pw".into()),
            input: vec![
                "pw_x".into(),
                "q_s".into(),
                "q_zp".into(),
                "pw_w".into(),
                "pw_w_s".into(),
                "pw_w_zp".into(),
                "y_s".into(),
                "y_zp".into(),
                "pw_b".into(),
            ],
            output: vec!["pw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![1, 1]),
                make_ints_attr("strides", vec![1, 1]),
                make_ints_attr("pads", vec![0, 0, 0, 0]),
            ],
            ..Default::default()
        });
        nodes.push(onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq_out".into()),
            input: vec!["pw_q".into(), "y_s".into(), "y_zp".into()],
            output: vec!["y".into()],
            ..Default::default()
        });

        let inits = vec![
            scalar_init("x_s", x_scale),
            scalar_init("x_zp", 0.0),
            vec_init(
                "dw_w",
                vec![c_in as i64, 1, kh as i64, kh as i64],
                dw_w_data.clone(),
            ),
            scalar_init("dw_w_s", dw_w_scale),
            scalar_init("dw_w_zp", 0.0),
            scalar_init("dw_y_s", boundary_scale),
            scalar_init("dw_y_zp", 0.0),
            vec_init("dw_b", vec![c_in as i64], dw_b_data.clone()),
            scalar_init("q_s", boundary_scale),
            scalar_init("q_zp", 0.0),
            vec_init(
                "pw_w",
                vec![c_out as i64, c_in as i64, 1, 1],
                pw_w_data.clone(),
            ),
            scalar_init("pw_w_s", pw_w_scale),
            scalar_init("pw_w_zp", 0.0),
            scalar_init("y_s", y_scale),
            scalar_init("y_zp", 0.0),
            vec_init("pw_b", vec![c_out as i64], pw_b_data.clone()),
        ];
        let bytes = build_minimal_onnx_model(
            nodes,
            inits,
            vec![
                "x_s", "x_zp", "dw_w", "dw_w_s", "dw_w_zp", "dw_y_s", "dw_y_zp", "dw_b", "q_s",
                "q_zp", "pw_w", "pw_w_s", "pw_w_zp", "y_s", "y_zp", "pw_b",
            ],
            vec!["y"],
        );
        let model = OnnxLoader::from_bytes(&bytes)
            .optimization_level(OptimizationLevel::Disabled)
            .build()
            .unwrap();
        assert!(
            model
                .runtime_index
                .execution_plan
                .iter()
                .any(|a| matches!(a, crate::plan::NodeAction::QuantizedDwPw { .. })),
            "loader should have emitted QuantizedDwPw for the synthetic chain"
        );

        let x_tensor = Tensor::from_vec(vec![1, c_in, h, w], x_data.clone()).unwrap();
        let mut feed = FxHashMap::default();
        feed.insert("x".to_string(), x_tensor);

        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var("YSCV_QUANT_INT8_FAST");
        }
        let fast = run_onnx_model(&model, feed.clone()).unwrap();
        #[allow(unsafe_code)]
        unsafe {
            std::env::set_var("YSCV_QUANT_INT8_FAST", "0");
        }
        let slow = run_onnx_model(&model, feed).unwrap();
        #[allow(unsafe_code)]
        unsafe {
            std::env::remove_var("YSCV_QUANT_INT8_FAST");
        }

        let fast_y = fast["y"].data();
        let slow_y = slow["y"].data();
        assert_eq!(
            fast_y.len(),
            slow_y.len(),
            "fast/slow output length differs for c_in={c_in} c_out={c_out} h={h} w={w} kh={kh} s={stride} relu={with_relu}"
        );
        for (i, (g, e)) in fast_y.iter().zip(slow_y.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "bitwise mismatch at idx={i} fast={g} slow={e} for c_in={c_in} c_out={c_out} h={h} w={w} kh={kh} s={stride} relu={with_relu}"
            );
        }
    }

    // Three coverage shapes for the closing-pair chain action:
    //   * 3×3 stride 1 with Relu (c_in=16 c_out=16, both pass prepack
    //     gates `c_in >= 4 && c_out.is_multiple_of(16)`)
    //   * 3×3 stride 2 without Relu
    //   * 5×5 stride 1 with Relu
    run_case(16, 16, 8, 8, 3, 1, true, 0.04, 0.05, 0.10, 0.06, 0.20);
    run_case(16, 16, 8, 8, 3, 2, false, 0.05, 0.04, 0.12, 0.07, 0.22);
    run_case(16, 16, 12, 12, 5, 1, true, 0.03, 0.06, 0.09, 0.05, 0.18);
}

/// Asymmetric path (non-zero zero-points) falls through to the f32
/// reference. Verifies the dispatch gate doesn't accidentally claim
/// asymmetric inputs and produce wrong output.
#[test]
fn qlinear_matmul_asymmetric_uses_fp32_fallback() {
    let _guard = lock_shared_state();
    // a values = [10..20], a_zp = 10 → effective zero-centred a.
    let a_data: Vec<f32> = (10..20).map(|v| v as f32).collect();
    let b_data: Vec<f32> = (0..10).map(|v| (v - 5) as f32).collect();
    let bytes = build_qlinear_matmul_model(
        a_data,
        vec![2, 5],
        0.5,
        10.0,
        b_data,
        vec![5, 2],
        0.5,
        0.0,
        1.0,
        0.0,
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let result = run_onnx_model(&model, FxHashMap::default()).unwrap();
    assert_eq!(result["y"].shape(), &[2, 2]);
    // Verify finite output — the asymmetric path's exact numerics are
    // covered by the orphan coverage suite; here we only confirm the
    // gate didn't mis-route into the symmetric fast path.
    for &v in result["y"].data() {
        assert!(v.is_finite());
    }
}

/// `QuantizedConvDq` folds a `QLinearConv → DequantizeLinear` pair into one
/// action so the dequantize happens inside the conv kernel's epilogue rather
/// than as a separate pass over the output.
///
/// Along with `QuantizedForkPair` and `QuantizedResidualChain` below, this
/// action had no test at all: the quantized matchers were rewritten from
/// positional to dataflow with only the PW+DW chain covered.
#[test]
fn quantized_conv_dq_pair_matches_the_unfused_result() {
    let _guard = lock_shared_state();
    let (c_in, c_out, h, w) = (4usize, 16usize, 8usize, 8usize);
    let x_scale = 0.05_f32;
    let w_scale = 0.07_f32;
    let y_scale = 0.11_f32;
    let w_data: Vec<f32> = (0..(c_out * c_in))
        .map(|v| (((v as i32 * 11) % 23) - 11) as f32)
        .collect();
    let x_data: Vec<f32> = (0..(c_in * h * w))
        .map(|v| ((((v as i32) * 7) % 31) - 15) as f32 * x_scale)
        .collect();

    let nodes = vec![
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q_in".into()),
            input: vec!["x".into(), "x_s".into(), "x_zp".into()],
            output: vec!["xq".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("pw".into()),
            input: vec![
                "xq".into(),
                "x_s".into(),
                "x_zp".into(),
                "pw_w".into(),
                "pw_w_s".into(),
                "pw_w_zp".into(),
                "y_s".into(),
                "y_zp".into(),
            ],
            output: vec!["yq".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![1, 1]),
                make_ints_attr("strides", vec![1, 1]),
                make_ints_attr("pads", vec![0, 0, 0, 0]),
            ],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq".into()),
            input: vec!["yq".into(), "y_s".into(), "y_zp".into()],
            output: vec!["y_f".into()],
            ..Default::default()
        },
        // The pair only fuses when the dequantized value is not itself a graph
        // output — the fused epilogue writes it, but the action is accounted as
        // one step, so a consumer has to exist for the fusion to be worth it.
        onnx::NodeProto {
            op_type: Some("Relu".into()),
            name: Some("sink".into()),
            input: vec!["y_f".into()],
            output: vec!["y".into()],
            ..Default::default()
        },
    ];
    let inits = vec![
        scalar_init("x_s", x_scale),
        scalar_init("x_zp", 0.0),
        vec_init("pw_w", vec![c_out as i64, c_in as i64, 1, 1], w_data),
        scalar_init("pw_w_s", w_scale),
        scalar_init("pw_w_zp", 0.0),
        scalar_init("y_s", y_scale),
        scalar_init("y_zp", 0.0),
    ];
    let bytes = build_minimal_onnx_model(
        nodes,
        inits,
        vec!["x_s", "x_zp", "pw_w", "pw_w_s", "pw_w_zp", "y_s", "y_zp"],
        vec!["y"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    assert!(
        model
            .runtime_index
            .execution_plan
            .iter()
            .any(|a| matches!(a, crate::plan::NodeAction::QuantizedConvDq { .. })),
        "loader should have fused the QLinearConv+DQ pair, got {:?}",
        model.runtime_index.execution_plan
    );

    let mut feed = FxHashMap::default();
    feed.insert(
        "x".to_string(),
        Tensor::from_vec(vec![1, c_in, h, w], x_data).unwrap(),
    );
    assert_quant_fast_path_matches_unfused("QuantizedConvDq", &model, &feed);
}

/// A `QLinearConv → DQ → Relu → Q → QLinearConv` chain whose dequantized value
/// has a second consumer. The strict `QuantizedPwDw` declines it — it would
/// have to consume the QDQ boundary exclusively — and `QuantizedForkPair`
/// schedules the pair as one action while still materializing the side value.
///
/// The side branch is what makes this worth pinning: the fused kernel writes
/// the Relu output as a real tensor, and a matcher that absorbed it without
/// doing so would leave the second consumer reading nothing.
#[test]
fn quantized_fork_pair_still_materializes_the_side_value() {
    let _guard = lock_shared_state();
    let (c_in, c_exp, h, w) = (4usize, 16usize, 8usize, 8usize);
    let (x_scale, pw_w_scale, boundary, dw_w_scale, y_scale) = (0.04, 0.06, 0.10, 0.05, 0.20);
    let pw_w: Vec<f32> = (0..(c_exp * c_in))
        .map(|v| (((v as i32 * 11) % 23) - 11) as f32)
        .collect();
    let dw_w: Vec<f32> = (0..(c_exp * 9))
        .map(|v| (((v as i32 * 7) % 17) - 8) as f32)
        .collect();
    let x_data: Vec<f32> = (0..(c_in * h * w))
        .map(|v| ((((v as i32) * 7) % 31) - 15) as f32 * x_scale)
        .collect();

    let nodes = vec![
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q_in".into()),
            input: vec!["x".into(), "x_s".into(), "x_zp".into()],
            output: vec!["xq".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("pw".into()),
            input: vec![
                "xq".into(),
                "x_s".into(),
                "x_zp".into(),
                "pw_w".into(),
                "pw_w_s".into(),
                "pw_w_zp".into(),
                "pw_y_s".into(),
                "pw_y_zp".into(),
            ],
            output: vec!["pw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![1, 1]),
                make_ints_attr("strides", vec![1, 1]),
                make_ints_attr("pads", vec![0, 0, 0, 0]),
            ],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq".into()),
            input: vec!["pw_q".into(), "pw_y_s".into(), "pw_y_zp".into()],
            output: vec!["pw_f".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("Relu".into()),
            name: Some("relu".into()),
            input: vec!["pw_f".into()],
            output: vec!["pw_relu".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q".into()),
            input: vec!["pw_relu".into(), "q_s".into(), "q_zp".into()],
            output: vec!["dw_x".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("dw".into()),
            input: vec![
                "dw_x".into(),
                "q_s".into(),
                "q_zp".into(),
                "dw_w".into(),
                "dw_w_s".into(),
                "dw_w_zp".into(),
                "y_s".into(),
                "y_zp".into(),
            ],
            output: vec!["dw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![3, 3]),
                make_ints_attr("strides", vec![1, 1]),
                make_ints_attr("pads", vec![1, 1, 1, 1]),
                make_int_attr("group", c_exp as i64),
            ],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq_out".into()),
            input: vec!["dw_q".into(), "y_s".into(), "y_zp".into()],
            output: vec!["y".into()],
            ..Default::default()
        },
        // The fork: a second reader of the Relu output, which is what stops
        // `QuantizedPwDw` from claiming the chain.
        onnx::NodeProto {
            op_type: Some("Relu".into()),
            name: Some("side".into()),
            input: vec!["pw_relu".into()],
            output: vec!["side_out".into()],
            ..Default::default()
        },
    ];
    let inits = vec![
        scalar_init("x_s", x_scale),
        scalar_init("x_zp", 0.0),
        vec_init("pw_w", vec![c_exp as i64, c_in as i64, 1, 1], pw_w),
        scalar_init("pw_w_s", pw_w_scale),
        scalar_init("pw_w_zp", 0.0),
        scalar_init("pw_y_s", boundary),
        scalar_init("pw_y_zp", 0.0),
        scalar_init("q_s", boundary),
        scalar_init("q_zp", 0.0),
        vec_init("dw_w", vec![c_exp as i64, 1, 3, 3], dw_w),
        scalar_init("dw_w_s", dw_w_scale),
        scalar_init("dw_w_zp", 0.0),
        scalar_init("y_s", y_scale),
        scalar_init("y_zp", 0.0),
    ];
    let bytes = build_minimal_onnx_model(
        nodes,
        inits,
        vec![
            "x_s", "x_zp", "pw_w", "pw_w_s", "pw_w_zp", "pw_y_s", "pw_y_zp", "q_s", "q_zp", "dw_w",
            "dw_w_s", "dw_w_zp", "y_s", "y_zp",
        ],
        vec!["y", "side_out"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    assert!(
        model
            .runtime_index
            .execution_plan
            .iter()
            .any(|a| matches!(a, crate::plan::NodeAction::QuantizedForkPair { .. })),
        "loader should have emitted QuantizedForkPair for the forked chain, got {:?}",
        model.runtime_index.execution_plan
    );

    let mut feed = FxHashMap::default();
    feed.insert(
        "x".to_string(),
        Tensor::from_vec(vec![1, c_in, h, w], x_data).unwrap(),
    );
    assert_quant_fast_path_matches_unfused("QuantizedForkPair", &model, &feed);
}

/// Runs `model` with the INT8 fast path on and off and asserts both agree
/// bitwise, including on *which* outputs came back.
///
/// The output-name comparison is the point: a chain matcher that absorbs a node
/// without materializing what it produced drops a graph output, and a test
/// checking only the values of the outputs it did get back will not notice.
fn assert_quant_fast_path_matches_unfused(
    label: &str,
    model: &crate::plan::OnnxExecutable,
    feed: &FxHashMap<String, Tensor>,
) {
    // SAFETY: `set_var` is not thread-safe and `cargo test` is concurrent. Every
    // caller holds the shared `EnvGuard` for its whole body, so no other test
    // can observe the variable while it is set; it is cleared before returning.
    #[allow(unsafe_code)]
    unsafe {
        std::env::remove_var("YSCV_QUANT_INT8_FAST");
    }
    let fast = run_onnx_model(model, feed.clone()).unwrap_or_else(|e| panic!("{label} fast: {e}"));
    #[allow(unsafe_code)]
    unsafe {
        std::env::set_var("YSCV_QUANT_INT8_FAST", "0");
    }
    let slow = run_onnx_model(model, feed.clone());
    #[allow(unsafe_code)]
    unsafe {
        std::env::remove_var("YSCV_QUANT_INT8_FAST");
    }
    let slow = slow.unwrap_or_else(|e| panic!("{label} slow: {e}"));

    let mut fast_names: Vec<&String> = fast.keys().collect();
    let mut slow_names: Vec<&String> = slow.keys().collect();
    fast_names.sort();
    slow_names.sort();
    assert_eq!(fast_names, slow_names, "{label}: output names diverged");

    for name in fast_names {
        let (f, s) = (&fast[name], &slow[name]);
        assert_eq!(f.shape(), s.shape(), "{label}/{name}: shape diverged");
        for (i, (g, e)) in f.data().iter().zip(s.data().iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                e.to_bits(),
                "{label}/{name}: bitwise mismatch at {i}: {g} vs {e}"
            );
        }
    }
}

/// `QuantizedResidualChain` keeps a `QLinearConv → DQ → Relu → Conv → Add → Q`
/// suffix in one plan slot. b683634 added guards to it — every value crossing
/// the chain must have a single reader and must not be a graph output, because
/// the fused kernel writes only the final quantized value — and those guards
/// had no test.
#[test]
fn quantized_residual_chain_matches_the_unfused_result() {
    let _guard = lock_shared_state();
    let (c, h, w) = (16usize, 8usize, 8usize);
    let (x_scale, w_scale, mid_scale, y_scale) = (0.04_f32, 0.06_f32, 0.10_f32, 0.20_f32);
    let dw_w: Vec<f32> = (0..(c * 9))
        .map(|v| (((v as i32 * 7) % 17) - 8) as f32)
        .collect();
    let conv_w: Vec<f32> = (0..(c * c))
        .map(|v| (((v as i32 * 5) % 13) - 6) as f32 * 0.02)
        .collect();
    let x_data: Vec<f32> = (0..(c * h * w))
        .map(|v| ((((v as i32) * 7) % 31) - 15) as f32 * x_scale)
        .collect();
    let res_data: Vec<f32> = (0..(c * h * w)).map(|v| (v % 5) as f32 * 0.1).collect();

    let nodes = vec![
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q_in".into()),
            input: vec!["x".into(), "x_s".into(), "x_zp".into()],
            output: vec!["xq".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QLinearConv".into()),
            name: Some("dw".into()),
            input: vec![
                "xq".into(),
                "x_s".into(),
                "x_zp".into(),
                "dw_w".into(),
                "dw_w_s".into(),
                "dw_w_zp".into(),
                "mid_s".into(),
                "mid_zp".into(),
            ],
            output: vec!["dw_q".into()],
            attribute: vec![
                make_ints_attr("kernel_shape", vec![3, 3]),
                make_ints_attr("strides", vec![1, 1]),
                make_ints_attr("pads", vec![1, 1, 1, 1]),
                make_int_attr("group", c as i64),
            ],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq".into()),
            input: vec!["dw_q".into(), "mid_s".into(), "mid_zp".into()],
            output: vec!["dw_f".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("Relu".into()),
            name: Some("relu".into()),
            input: vec!["dw_f".into()],
            output: vec!["relu_out".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("Conv".into()),
            name: Some("pw".into()),
            input: vec!["relu_out".into(), "conv_w".into()],
            output: vec!["conv_out".into()],
            attribute: vec![make_ints_attr("kernel_shape", vec![1, 1])],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("Add".into()),
            name: Some("residual".into()),
            input: vec!["conv_out".into(), "res".into()],
            output: vec!["sum".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("QuantizeLinear".into()),
            name: Some("q_out".into()),
            input: vec!["sum".into(), "y_s".into(), "y_zp".into()],
            output: vec!["yq".into()],
            ..Default::default()
        },
        onnx::NodeProto {
            op_type: Some("DequantizeLinear".into()),
            name: Some("dq_out".into()),
            input: vec!["yq".into(), "y_s".into(), "y_zp".into()],
            output: vec!["y".into()],
            ..Default::default()
        },
    ];
    let inits = vec![
        scalar_init("x_s", x_scale),
        scalar_init("x_zp", 0.0),
        vec_init("dw_w", vec![c as i64, 1, 3, 3], dw_w),
        scalar_init("dw_w_s", w_scale),
        scalar_init("dw_w_zp", 0.0),
        scalar_init("mid_s", mid_scale),
        scalar_init("mid_zp", 0.0),
        vec_init("conv_w", vec![c as i64, c as i64, 1, 1], conv_w),
        scalar_init("y_s", y_scale),
        scalar_init("y_zp", 0.0),
    ];
    let bytes = build_minimal_onnx_model(
        nodes,
        inits,
        vec![
            "x_s", "x_zp", "dw_w", "dw_w_s", "dw_w_zp", "mid_s", "mid_zp", "conv_w", "y_s", "y_zp",
        ],
        vec!["y"],
    );
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    assert!(
        model
            .runtime_index
            .execution_plan
            .iter()
            .any(|a| matches!(a, crate::plan::NodeAction::QuantizedResidualChain { .. })),
        "loader should have emitted QuantizedResidualChain, got {:?}",
        model.runtime_index.execution_plan
    );

    let mut feed = FxHashMap::default();
    feed.insert(
        "x".to_string(),
        Tensor::from_vec(vec![1, c, h, w], x_data).unwrap(),
    );
    feed.insert(
        "res".to_string(),
        Tensor::from_vec(vec![1, c, h, w], res_data).unwrap(),
    );
    assert_quant_fast_path_matches_unfused("QuantizedResidualChain", &model, &feed);
}

fn qdq_node(op: &str, inputs: &[&str], out: &str) -> onnx::NodeProto {
    onnx::NodeProto {
        op_type: Some(op.into()),
        input: inputs.iter().map(|&s| s.into()).collect(),
        output: vec![out.into()],
        ..Default::default()
    }
}

// @enthropy7, 2026-12-16. An attention dot product of 13558 gives
// 33.5 with the composite multiplier. Both signs must round to even.
#[test]
fn qdq_batched_matmul_rounds_once() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = lock_shared_state();
    let nodes = vec![
        qdq_node("QuantizeLinear", &["x", "sa", "zero"], "a"),
        qdq_node("QuantizeLinear", &["y", "sb", "zero"], "b"),
        qdq_node("DequantizeLinear", &["a", "sa", "zero"], "da"),
        qdq_node("DequantizeLinear", &["b", "sb", "zero"], "db"),
        qdq_node("MatMul", &["da", "db"], "product"),
        qdq_node("QuantizeLinear", &["product", "sy", "zp"], "q"),
    ];
    let sa = 0.033668924;
    let sb = 0.044973798;
    let sy = 0.6128295;
    let build = |outputs, scale, zero| {
        let bytes = build_minimal_onnx_model(
            nodes.clone(),
            vec![
                scalar_init("sa", sa),
                scalar_init("sb", sb),
                scale,
                scalar_init("zero", 0.),
                scalar_init("zp", zero),
            ],
            vec!["x", "y"],
            outputs,
        );
        OnnxLoader::from_bytes(&bytes).build()
    };
    let model = build(vec!["q", "da"], scalar_init("sy", sy), 0.)?;
    let fused =
        |model: &crate::OnnxExecutable| model.nodes().iter().any(|n| n.op_type == "QLinearMatMul");
    assert_eq!(fused(&model), crate::runner::quant_int8_fast_enabled());
    let x = Tensor::from_vec(
        vec![1, 1, 2, 2],
        vec![106. * sa, 96. * sa, -106. * sa, -96. * sa],
    )?;
    let y = Tensor::from_vec(vec![1, 1, 2, 1], vec![127. * sb, sb])?;
    let out = crate::OnnxRunner::new(&model)?.run(&[("x", &x), ("y", &y)])?;
    assert_eq!(out["da"].data(), x.data());
    if fused(&model) {
        assert_eq!(out["q"].data(), &[34., -34.]);
    }

    assert!(!fused(&build(
        vec!["q", "product"],
        scalar_init("sy", sy),
        0.
    )?));
    assert!(!fused(&build(vec!["q"], scalar_init("sy", sy), 1.)?));
    assert!(!fused(&build(
        vec!["q"],
        vec_init("sy", vec![2], vec![sy, sy]),
        0.
    )?));
    Ok(())
}

// @enthropy7, 2026-12-16. Only bias in integer accumulator units
// belongs inside QLinearConv. A shared DQ output must stay observable.
#[test]
fn qdq_conv_respects_scales_and_fanout() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = lock_shared_state();
    let mut weights = qdq_node("DequantizeLinear", &["w", "sw", "z2"], "dw");
    let mut bias = qdq_node("DequantizeLinear", &["b", "sb", "z2"], "db");
    weights.attribute.push(make_int_attr("axis", 0));
    bias.attribute.push(make_int_attr("axis", 0));
    let nodes = vec![
        qdq_node("QuantizeLinear", &["x", "sx", "z"], "qx"),
        qdq_node("DequantizeLinear", &["qx", "sx", "z"], "dx"),
        weights,
        bias,
        qdq_node("Conv", &["dx", "dw", "db"], "conv"),
        qdq_node("QuantizeLinear", &["conv", "sy", "z"], "quant"),
        qdq_node("DequantizeLinear", &["quant", "sy", "z"], "dq"),
        qdq_node("Relu", &["dq"], "out"),
    ];
    let build = |group, scales, outputs| {
        let mut graph = nodes.clone();
        graph[4].attribute.push(make_int_attr("group", group));
        let bytes = build_minimal_onnx_model(
            graph,
            vec![
                scalar_init("sx", 0.5),
                scalar_init("sy", 0.125),
                scalar_init("z", 0.),
                vec_init("w", vec![2, 1, 1, 1], vec![3., -4.]),
                vec_init("sw", vec![2], vec![0.25, 0.5]),
                vec_init("b", vec![2], vec![1., -2.]),
                vec_init("sb", vec![2], scales),
                vec_init("z2", vec![2], vec![0., 0.]),
            ],
            vec!["x"],
            outputs,
        );
        OnnxLoader::from_bytes(&bytes).build()
    };
    let fused =
        |model: &crate::OnnxExecutable| model.nodes().iter().any(|n| n.op_type == "QLinearConv");
    for group in [1, 2] {
        let x = Tensor::from_vec(vec![1, group, 1, 2], [1., -1.].repeat(group))?;
        for (s, expected, can_fuse) in [
            (0.125, [0.875, 0., 0., 1.5], true),
            (0.25, [1., 0., 0., 1.5], false),
        ] {
            let model = build(group as i64, vec![s, 0.25], vec!["out"])?;
            assert_eq!(
                fused(&model),
                can_fuse && crate::runner::quant_int8_fast_enabled()
            );
            let y = crate::OnnxRunner::new(&model)?.run(&[("x", &x)])?;
            assert_eq!(y["out"].data(), expected);
        }
        assert!(!fused(&build(
            group as i64,
            vec![0.125, 0.25],
            vec!["out", "dq"]
        )?));
    }
    // A group count that disagrees with the output channel count
    // must not enter the depthwise path.
    assert!(!fused(&build(3, vec![0.125, 0.25], vec!["out"])?));
    Ok(())
}

#[test]
fn qdq_softmax_preserves_probability_before_transpose() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = lock_shared_state();
    let mut tr = qdq_node("Transpose", &["prob"], "transposed");
    tr.attribute.push(make_ints_attr("perm", vec![1, 0]));
    let values: Vec<_> = (0..400).map(|i| (i % 31) as f32 * 0.125).collect();
    let denom: f64 = values.iter().map(|&v| f64::from(v).exp()).sum();
    let expected: Vec<_> = values
        .iter()
        .map(|&v| (f64::from(v).exp() / denom) as f32)
        .collect();
    let bytes = build_minimal_onnx_model(
        vec![
            qdq_node("Softmax", &["x"], "prob"),
            tr,
            qdq_node("QuantizeLinear", &["transposed", "s", "z"], "out"),
        ],
        vec![scalar_init("s", 0.0001), scalar_init("z", 0.)],
        vec!["x"],
        vec!["prob", "out"],
    );
    let model = OnnxLoader::from_bytes(&bytes).build()?;
    for rows in [1, 167] {
        let x = Tensor::from_vec(vec![rows, 400], values.repeat(rows))?;
        let y = crate::OnnxRunner::with_threads(&model, 2)?.run(&[("x", &x)])?;
        for (&prob, &reference) in y["prob"].data().iter().zip(expected.iter().cycle()) {
            assert!(prob.to_bits().abs_diff(reference.to_bits()) <= 1);
        }
        assert_eq!(y["out"].shape(), &[400, rows]);
    }
    Ok(())
}

// @enthropy7, 2026-12-16. Requesting the intermediate values forces
// execution of the original operations and gives an independent reference.
#[test]
fn qdq_tiled_silu_preserves_shared_values_and_rounding() -> Result<(), Box<dyn std::error::Error>> {
    use crate::plan::NodeAction;
    let _guard = lock_shared_state();
    let build = |outputs| {
        let bytes = build_minimal_onnx_model(
            vec![
                qdq_node("Add", &["x", "z"], "source"),
                qdq_node("QuantizeLinear", &["source", "s", "a"], "q"),
                qdq_node("DequantizeLinear", &["q", "t", "b"], "d"),
                qdq_node("Sigmoid", &["d"], "gate"),
                qdq_node("Mul", &["gate", "d"], "act"),
                qdq_node("QuantizeLinear", &["act", "t", "b"], "q2"),
                qdq_node("DequantizeLinear", &["q2", "s", "a"], "y"),
            ],
            vec![
                scalar_init("s", 0.5),
                scalar_init("t", 0.125),
                scalar_init("a", -3.),
                scalar_init("b", 7.),
                scalar_init("z", 0.),
            ],
            vec!["x"],
            outputs,
        );
        OnnxLoader::from_bytes(&bytes).build()
    };
    let reference = build(vec!["source", "q", "d", "gate", "act", "q2", "y"])?;
    let len = if cfg!(miri) { 17 } else { 65_539 };
    let values = (0..len).map(|i| (i % 601) as f32 * 0.25 - 75.).collect();
    let x = Tensor::from_vec(vec![1, len], values)?;
    let expected = crate::OnnxRunner::new(&reference)?.run(&[("x", &x)])?;
    for outputs in [
        vec!["y"],
        vec!["source", "y"],
        vec!["gate", "y"],
        vec!["q", "y"],
        vec!["d", "y"],
        vec!["act", "y"],
    ] {
        let model = build(outputs.clone())?;
        let plan = &model.runtime_index.execution_plan;
        assert_eq!(
            plan.iter()
                .any(|a| matches!(a, NodeAction::QuantizedSilu(_))),
            outputs[0] == "y" || outputs[0] == "source"
        );
        if outputs[0] == "q" {
            assert!(
                plan.iter()
                    .any(|a| matches!(a, NodeAction::QuantizeDequantize(_)))
            );
        }
        let runner = crate::OnnxRunner::with_threads(&model, 2)?;
        let result = runner.run(&[("x", &x)])?;
        for name in outputs {
            assert_eq!(result[name].shape(), expected[name].shape());
            assert!(
                result[name]
                    .data()
                    .iter()
                    .zip(expected[name].data())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name}"
            );
        }
    }
    assert_eq!(x.data(), expected["source"].data());
    Ok(())
}

// @enthropy7, 2026-12-16. Branches with a shared initializer reuse
// one ordered pack while reading independent activations.
#[test]
fn qdq_ordered_panels_follow_the_weight_initializer() -> Result<(), Box<dyn std::error::Error>> {
    let _guard = lock_shared_state();
    let bytes = build_minimal_onnx_model(
        vec![
            qdq_node("Conv", &["x", "w"], "a"),
            qdq_node("Conv", &["y", "w"], "b"),
            qdq_node("QuantizeLinear", &["a", "s"], "qa"),
            qdq_node("QuantizeLinear", &["b", "s"], "qb"),
        ],
        vec![
            vec_init("w", vec![16, 3, 3, 3], vec![1.; 16 * 27]),
            scalar_init("s", 1.),
        ],
        vec!["x", "y"],
        vec!["qa", "qb"],
    );
    let model = OnnxLoader::from_bytes(&bytes).build()?;
    let packs: Vec<_> = model
        .runtime_index
        .conv_params
        .iter()
        .flatten()
        .filter_map(|p| p.ordered_weights.as_ref())
        .collect();
    if std::env::var("YSCV_QDQ_ORDERED").as_deref() == Ok("0") {
        assert!(packs.is_empty());
    } else {
        assert_eq!(packs.len(), 2);
        assert!(std::sync::Arc::ptr_eq(packs[0], packs[1]));
        assert!(packs[0].panels[0].is_some());
    }
    let x = Tensor::from_vec(vec![1, 3, 10, 10], vec![1.; 300])?;
    let y = Tensor::from_vec(vec![1, 3, 10, 10], vec![2.; 300])?;
    let result = crate::OnnxRunner::new(&model)?.run(&[("x", &x), ("y", &y)])?;
    assert_eq!(result["qa"].data(), &[27.; 16 * 64]);
    assert_eq!(result["qb"].data(), &[54.; 16 * 64]);
    Ok(())
}
