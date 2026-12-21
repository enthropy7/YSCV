use rustc_hash::FxHashMap;

use yscv_tensor::Tensor;

use super::{build_minimal_onnx_model, make_int_attr, make_ints_attr};
use crate::proto::onnx;
use crate::{Dim, OnnxLoader, TensorShape, graph_cost, infer_shapes};

fn tensor_proto(name: &str, shape: Vec<i64>, data: Vec<f32>) -> onnx::TensorProto {
    onnx::TensorProto {
        name: Some(name.to_string()),
        dims: shape,
        data_type: Some(1),
        float_data: data,
        ..Default::default()
    }
}

#[test]
fn infers_conv_shape_and_cost() {
    let node = onnx::NodeProto {
        op_type: Some("Conv".into()),
        name: Some("conv".into()),
        input: vec!["x".into(), "w".into()],
        output: vec!["y".into()],
        attribute: vec![
            make_ints_attr("strides", vec![2, 2]),
            make_ints_attr("pads", vec![1, 1, 1, 1]),
        ],
        ..Default::default()
    };
    let model = OnnxLoader::from_bytes(&build_minimal_onnx_model(
        vec![node],
        vec![tensor_proto(
            "w",
            vec![8, 3, 3, 3],
            vec![0.0; 8 * 3 * 3 * 3],
        )],
        vec!["x"],
        vec!["y"],
    ))
    .decode()
    .unwrap();
    let input_shapes =
        FxHashMap::from_iter([("x".to_string(), TensorShape::known(vec![1, 3, 32, 32]))]);

    let inferred = infer_shapes(&model, &input_shapes);
    assert!(
        inferred.diagnostics.is_empty(),
        "{:?}",
        inferred.diagnostics
    );
    assert_eq!(
        inferred.shapes["y"].dims,
        vec![Dim::Known(1), Dim::Known(8), Dim::Known(16), Dim::Known(16)]
    );

    let cost = graph_cost(&model, &inferred);
    assert_eq!(cost.unknown_nodes, 0);
    assert_eq!(cost.estimated_macs, 8 * 16 * 16 * 3 * 3 * 3);
}

#[test]
fn infers_reshape_and_matmul_shapes() {
    let reshape = onnx::NodeProto {
        op_type: Some("Reshape".into()),
        name: Some("reshape".into()),
        input: vec!["x".into(), "shape".into()],
        output: vec!["flat".into()],
        ..Default::default()
    };
    let matmul = onnx::NodeProto {
        op_type: Some("MatMul".into()),
        name: Some("matmul".into()),
        input: vec!["flat".into(), "w".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let model = OnnxLoader::from_bytes(&build_minimal_onnx_model(
        vec![reshape, matmul],
        vec![
            tensor_proto("shape", vec![2], vec![1.0, 48.0]),
            tensor_proto("w", vec![48, 10], vec![0.0; 48 * 10]),
        ],
        vec!["x"],
        vec!["y"],
    ))
    .decode()
    .unwrap();
    let input_shapes =
        FxHashMap::from_iter([("x".to_string(), TensorShape::known(vec![1, 3, 4, 4]))]);

    let inferred = infer_shapes(&model, &input_shapes);
    assert!(
        inferred.diagnostics.is_empty(),
        "{:?}",
        inferred.diagnostics
    );
    assert_eq!(inferred.shapes["flat"].as_known_dims(), Some(vec![1, 48]));
    assert_eq!(inferred.shapes["y"].as_known_dims(), Some(vec![1, 10]));

    let cost = graph_cost(&model, &inferred);
    assert_eq!(cost.unknown_nodes, 0);
    assert_eq!(cost.estimated_macs, 480);
}

#[test]
fn reports_unknowns_without_guessing() {
    let node = onnx::NodeProto {
        op_type: Some("Resize".into()),
        name: Some("resize".into()),
        input: vec!["x".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let model = OnnxLoader::from_bytes(&build_minimal_onnx_model(
        vec![node],
        vec![],
        vec!["x"],
        vec!["y"],
    ))
    .decode()
    .unwrap();
    let input_shapes =
        FxHashMap::from_iter([("x".to_string(), TensorShape::known(vec![1, 3, 8, 8]))]);

    let inferred = infer_shapes(&model, &input_shapes);
    assert_eq!(inferred.diagnostics.len(), 1);

    let cost = graph_cost(&model, &inferred);
    assert_eq!(cost.unknown_nodes, 1);
    assert_eq!(cost.known_nodes, 0);
}

#[test]
fn infers_shapes_from_initializer_inputs() {
    let node = onnx::NodeProto {
        op_type: Some("Relu".into()),
        name: Some("relu".into()),
        input: vec!["x".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let init = Tensor::from_vec(vec![2], vec![1.0, -1.0]).unwrap();
    let model = OnnxLoader::from_bytes(&build_minimal_onnx_model(
        vec![node],
        vec![tensor_proto("x", vec![2], init.data().to_vec())],
        vec!["x"],
        vec!["y"],
    ))
    .decode()
    .unwrap();

    let inferred = infer_shapes(&model, &FxHashMap::default());
    assert_eq!(inferred.shapes["y"].as_known_dims(), Some(vec![2]));
}

#[test]
fn global_average_pool_cost_reads_spatial_from_inferred_shape() {
    // The pooled input is an activation, never an initializer, so the cost of
    // averaging every input pixel has to come from shape inference. A [1,8,4,4]
    // input pools to [1,8,1,1]: 8 output elements each averaging 16 pixels.
    let node = onnx::NodeProto {
        op_type: Some("GlobalAveragePool".into()),
        name: Some("gap".into()),
        input: vec!["x".into()],
        output: vec!["y".into()],
        ..Default::default()
    };
    let model = OnnxLoader::from_bytes(&build_minimal_onnx_model(
        vec![node],
        vec![],
        vec!["x"],
        vec!["y"],
    ))
    .decode()
    .unwrap();
    let input_shapes =
        FxHashMap::from_iter([("x".to_string(), TensorShape::known(vec![1, 8, 4, 4]))]);

    let inferred = infer_shapes(&model, &input_shapes);
    assert!(
        inferred.diagnostics.is_empty(),
        "{:?}",
        inferred.diagnostics
    );
    assert_eq!(inferred.shapes["y"].as_known_dims(), Some(vec![1, 8, 1, 1]));

    let cost = graph_cost(&model, &inferred);
    assert_eq!(cost.unknown_nodes, 0);
    assert_eq!(cost.nodes[0].element_ops, 8 * 16);
}

// human9000, 2026-12-20. Exercise dynamic dimensions and shape diagnostics.
fn node(
    op: &str,
    name: &str,
    inputs: &[&str],
    output: &str,
    attrs: Vec<onnx::AttributeProto>,
) -> onnx::NodeProto {
    onnx::NodeProto {
        op_type: Some(op.into()),
        name: Some(name.into()),
        input: inputs.iter().map(|s| (*s).into()).collect(),
        output: vec![output.into()],
        attribute: attrs,
        ..Default::default()
    }
}

fn infer_with_inputs(
    nodes: Vec<onnx::NodeProto>,
    initializers: Vec<onnx::TensorProto>,
    input_shapes: &[(&str, Vec<Dim>)],
) -> crate::ShapeInference {
    let bytes = build_minimal_onnx_model(nodes, initializers, vec![], vec![]);
    let model = OnnxLoader::from_bytes(&bytes)
        .decode()
        .expect("decode shape graph");
    let shapes = FxHashMap::from_iter(
        input_shapes
            .iter()
            .map(|(name, dims)| ((*name).into(), TensorShape { dims: dims.clone() })),
    );
    infer_shapes(&model, &shapes)
}

#[test]
fn infers_broadcast_concat_and_transpose_with_unknown_dimensions() {
    let nodes = vec![
        node("Add", "broadcast", &["x", "bias"], "added", vec![]),
        node(
            "Concat",
            "concat",
            &["added", "other"],
            "joined",
            vec![make_int_attr("axis", -1)],
        ),
        node(
            "Transpose",
            "transpose",
            &["joined"],
            "y",
            vec![make_ints_attr("perm", vec![1, 0, 2])],
        ),
    ];
    let inferred = infer_with_inputs(
        nodes,
        vec![],
        &[
            ("x", vec![Dim::Known(2), Dim::Unknown, Dim::Known(4)]),
            ("bias", vec![Dim::Known(1), Dim::Known(3), Dim::Known(1)]),
            ("other", vec![Dim::Known(2), Dim::Known(3), Dim::Known(5)]),
        ],
    );
    assert!(
        inferred.diagnostics.is_empty(),
        "{:?}",
        inferred.diagnostics
    );
    assert_eq!(
        inferred.shapes["added"].dims,
        vec![Dim::Known(2), Dim::Unknown, Dim::Known(4)]
    );
    assert_eq!(
        inferred.shapes["joined"].dims,
        vec![Dim::Known(2), Dim::Unknown, Dim::Known(9)]
    );
    assert_eq!(
        inferred.shapes["y"].dims,
        vec![Dim::Unknown, Dim::Known(2), Dim::Known(9)]
    );
}

#[test]
fn shape_inference_reports_incompatible_broadcast_and_bad_axes() {
    let nodes = vec![
        node("Mul", "bad_broadcast", &["a", "b"], "bad", vec![]),
        node(
            "Transpose",
            "bad_perm",
            &["a"],
            "also_bad",
            vec![make_ints_attr("perm", vec![0])],
        ),
        node(
            "Flatten",
            "bad_axis",
            &["a"],
            "third",
            vec![make_int_attr("axis", 4)],
        ),
    ];
    let inferred = infer_with_inputs(
        nodes,
        vec![],
        &[
            ("a", vec![Dim::Known(2), Dim::Known(3)]),
            ("b", vec![Dim::Known(4), Dim::Known(3)]),
        ],
    );
    assert_eq!(inferred.diagnostics.len(), 3);
    assert!(matches!(
        inferred.diagnostics[0].error,
        crate::shape_infer::ShapeError::BroadcastIncompatible { left: 2, right: 4 }
    ));
    assert!(matches!(
        inferred.diagnostics[1].error,
        crate::shape_infer::ShapeError::TransposePermRankMismatch {
            input_rank: 2,
            perm_rank: 1
        }
    ));
    assert!(matches!(
        inferred.diagnostics[2].error,
        crate::shape_infer::ShapeError::AxisOutOfRange { axis: 4, rank: 2 }
    ));
    assert!(!inferred.shapes.contains_key("bad"));
}

#[test]
fn infers_conv_dilation_unknown_spatial_and_zero_extent() {
    let conv = node(
        "Conv",
        "dilated",
        &["x", "w"],
        "y",
        vec![
            make_ints_attr("strides", vec![2, 1]),
            make_ints_attr("dilations", vec![2, 1]),
            make_ints_attr("pads", vec![1, 0, 0, 0]),
        ],
    );
    for (h, w, oh, ow) in [
        (Dim::Known(2), Dim::Known(1), Dim::Known(0), Dim::Known(0)),
        (Dim::Known(10), Dim::Unknown, Dim::Known(4), Dim::Unknown),
        (Dim::Unknown, Dim::Known(6), Dim::Unknown, Dim::Known(5)),
    ] {
        let inferred = infer_with_inputs(
            vec![conv.clone()],
            vec![tensor_proto("w", vec![5, 3, 3, 2], vec![0.0; 90])],
            &[("x", vec![Dim::Unknown, Dim::Known(3), h, w])],
        );
        assert!(
            inferred.diagnostics.is_empty(),
            "{:?}",
            inferred.diagnostics
        );
        assert_eq!(
            inferred.shapes["y"].dims,
            vec![Dim::Unknown, Dim::Known(5), oh, ow]
        );
    }
}

#[test]
fn infers_reshape_flatten_and_axis_transform_edges() {
    let nodes = vec![
        node(
            "Reshape",
            "reshape_zero",
            &["x", "copy_shape"],
            "copied",
            vec![],
        ),
        node(
            "Reshape",
            "reshape_infer",
            &["x", "infer_shape"],
            "flat",
            vec![],
        ),
        node(
            "Flatten",
            "flatten_end",
            &["x"],
            "matrix",
            vec![make_int_attr("axis", 3)],
        ),
        node("Squeeze", "squeeze", &["x"], "squeezed", vec![]),
        node(
            "Unsqueeze",
            "unsqueeze",
            &["squeezed", "axes"],
            "expanded",
            vec![],
        ),
    ];
    let inferred = infer_with_inputs(
        nodes,
        vec![
            tensor_proto("copy_shape", vec![3], vec![0.0, -1.0, 2.0]),
            tensor_proto("infer_shape", vec![2], vec![-1.0, 2.0]),
            tensor_proto("axes", vec![2], vec![0.0, -1.0]),
        ],
        &[("x", vec![Dim::Known(1), Dim::Known(3), Dim::Known(4)])],
    );
    assert!(
        inferred.diagnostics.is_empty(),
        "{:?}",
        inferred.diagnostics
    );
    assert_eq!(
        inferred.shapes["copied"].dims,
        vec![Dim::Known(1), Dim::Known(6), Dim::Known(2)]
    );
    assert_eq!(
        inferred.shapes["flat"].dims,
        vec![Dim::Known(6), Dim::Known(2)]
    );
    assert_eq!(
        inferred.shapes["matrix"].dims,
        vec![Dim::Known(12), Dim::Known(1)]
    );
    assert_eq!(
        inferred.shapes["squeezed"].dims,
        vec![Dim::Known(3), Dim::Known(4)]
    );
    assert_eq!(
        inferred.shapes["expanded"].dims,
        vec![Dim::Known(1), Dim::Known(3), Dim::Known(4), Dim::Known(1)]
    );
}

#[test]
fn infers_matmul_vector_broadcast_gemm_transpose_and_pool_shapes() {
    let nodes = vec![
        node("MatMul", "vector_dot", &["v", "w"], "scalar", vec![]),
        node("MatMul", "batched", &["a", "b"], "batch", vec![]),
        node(
            "Gemm",
            "transposed",
            &["ga", "gb", "bias"],
            "gemm",
            vec![make_int_attr("transA", 1), make_int_attr("transB", 1)],
        ),
        node(
            "AveragePool",
            "pool",
            &["image"],
            "pooled",
            vec![
                make_ints_attr("kernel_shape", vec![3, 2]),
                make_ints_attr("strides", vec![2, 1]),
                make_ints_attr("pads", vec![1, 0, 0, 1]),
            ],
        ),
    ];
    let inferred = infer_with_inputs(
        nodes,
        vec![tensor_proto("bias", vec![4], vec![0.0; 4])],
        &[
            ("v", vec![Dim::Known(7)]),
            ("w", vec![Dim::Known(7)]),
            (
                "a",
                vec![Dim::Known(2), Dim::Known(1), Dim::Known(3), Dim::Known(7)],
            ),
            (
                "b",
                vec![Dim::Known(1), Dim::Known(5), Dim::Known(7), Dim::Known(4)],
            ),
            ("ga", vec![Dim::Known(7), Dim::Known(3)]),
            ("gb", vec![Dim::Known(4), Dim::Known(7)]),
            (
                "image",
                vec![Dim::Known(1), Dim::Known(3), Dim::Known(4), Dim::Known(5)],
            ),
        ],
    );
    assert!(
        inferred.diagnostics.is_empty(),
        "{:?}",
        inferred.diagnostics
    );
    assert_eq!(inferred.shapes["scalar"].dims, vec![]);
    assert_eq!(
        inferred.shapes["batch"].dims,
        vec![Dim::Known(2), Dim::Known(5), Dim::Known(3), Dim::Known(4)]
    );
    assert_eq!(
        inferred.shapes["gemm"].dims,
        vec![Dim::Known(3), Dim::Known(4)]
    );
    assert_eq!(
        inferred.shapes["pooled"].dims,
        vec![Dim::Known(1), Dim::Known(3), Dim::Known(2), Dim::Known(5)]
    );
}
