use super::*;

#[test]
fn onnx_gather_axis0_2d_multi_index() {
    // input [3, 4], indices [2] picks rows 2 and 0 → output [2, 4].
    let input = Tensor::from_vec(
        vec![3, 4],
        vec![
            0.0, 1.0, 2.0, 3.0, // row 0
            4.0, 5.0, 6.0, 7.0, // row 1
            8.0, 9.0, 10.0, 11.0, // row 2
        ],
    )
    .unwrap();
    let indices = Tensor::from_vec(vec![2], vec![2.0, 0.0]).unwrap();
    let axis = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(0),
        ..Default::default()
    };
    let out = run_single_op(
        "Gather",
        vec![("data", input), ("indices", indices)],
        vec![],
        vec![axis],
        vec!["data", "indices"],
        "y",
    );
    assert_eq!(out.shape(), &[2, 4]);
    assert_eq!(out.data(), &[8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn onnx_gather_axis1_with_2d_indices() {
    // input [2, 3], indices [[2, 0], [1, 2]] → output [2, 2, 2].
    let input = Tensor::from_vec(vec![2, 3], vec![10.0, 11.0, 12.0, 20.0, 21.0, 22.0]).unwrap();
    let indices = Tensor::from_vec(vec![2, 2], vec![2.0, 0.0, 1.0, 2.0]).unwrap();
    let axis = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(1),
        ..Default::default()
    };
    let out = run_single_op(
        "Gather",
        vec![("data", input), ("indices", indices)],
        vec![],
        vec![axis],
        vec!["data", "indices"],
        "y",
    );
    assert_eq!(out.shape(), &[2, 2, 2]);
    // row 0: [12,10,11,12], row 1: [22,20,21,22].
    assert_eq!(
        out.data(),
        &[12.0, 10.0, 11.0, 12.0, 22.0, 20.0, 21.0, 22.0]
    );
}

#[test]
fn onnx_gather_negative_indices_and_axis() {
    // axis = -1 (last), negative index wraps.
    let input = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let indices = Tensor::from_vec(vec![2], vec![-1.0, 0.0]).unwrap();
    let axis = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(-1),
        ..Default::default()
    };
    let out = run_single_op(
        "Gather",
        vec![("data", input), ("indices", indices)],
        vec![],
        vec![axis],
        vec!["data", "indices"],
        "y",
    );
    assert_eq!(out.shape(), &[2, 2]);
    assert_eq!(out.data(), &[3.0, 1.0, 6.0, 4.0]);
}

#[test]
fn onnx_gather_embedding_lookup_negative_index() {
    // axis=0, rank-1 input — embedding-table fast path, with negative idx.
    let input = Tensor::from_vec(vec![5], vec![10.0, 20.0, 30.0, 40.0, 50.0]).unwrap();
    let indices = Tensor::from_vec(vec![3], vec![-1.0, 0.0, -3.0]).unwrap();
    let axis = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(0),
        ..Default::default()
    };
    let out = run_single_op(
        "Gather",
        vec![("data", input), ("indices", indices)],
        vec![],
        vec![axis],
        vec!["data", "indices"],
        "y",
    );
    assert_eq!(out.shape(), &[3]);
    assert_eq!(out.data(), &[50.0, 10.0, 30.0]);
}

#[test]
fn onnx_gather_elements_axis0() {
    let input = Tensor::from_vec(vec![3, 2], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let indices = Tensor::from_vec(vec![2, 2], vec![2.0, 0.0, 0.0, 1.0]).unwrap();
    let axis_attr = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(0),
        ..Default::default()
    };
    let out = run_single_op(
        "GatherElements",
        vec![("data", input), ("indices", indices)],
        vec![],
        vec![axis_attr],
        vec!["data", "indices"],
        "y",
    );
    assert_eq!(out.data(), &[5.0, 2.0, 1.0, 4.0]);
}

#[test]
fn onnx_scatter_elements_axis0() {
    let input = Tensor::from_vec(vec![3, 3], vec![0.0; 9]).unwrap();
    let indices = Tensor::from_vec(vec![2, 3], vec![1.0, 0.0, 2.0, 0.0, 2.0, 1.0]).unwrap();
    let updates = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let axis_attr = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(0),
        ..Default::default()
    };
    let out = run_single_op(
        "ScatterElements",
        vec![("data", input), ("indices", indices), ("updates", updates)],
        vec![],
        vec![axis_attr],
        vec!["data", "indices", "updates"],
        "y",
    );
    assert_eq!(out.data()[0], 4.0);
    assert_eq!(out.data()[1], 2.0);
}

#[test]
fn onnx_argmax_axis0() {
    let input = Tensor::from_vec(vec![3, 2], vec![1.0, 5.0, 3.0, 2.0, 4.0, 1.0]).unwrap();
    let axis_attr = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(0),
        ..Default::default()
    };
    let keepdims_attr = onnx::AttributeProto {
        name: Some("keepdims".into()),
        r#type: Some(2),
        i: Some(0),
        ..Default::default()
    };
    let out = run_single_op(
        "ArgMax",
        vec![("data", input)],
        vec![],
        vec![axis_attr, keepdims_attr],
        vec!["data"],
        "y",
    );
    assert_eq!(out.shape(), &[2]);
    assert_eq!(out.data()[0] as usize, 2);
    assert_eq!(out.data()[1] as usize, 0);
}

#[test]
fn onnx_topk_basic() {
    let input = Tensor::from_vec(vec![1, 5], vec![1.0, 4.0, 2.0, 5.0, 3.0]).unwrap();
    let k = Tensor::from_vec(vec![1], vec![3.0]).unwrap();
    let out = run_single_op(
        "TopK",
        vec![("data", input), ("k", k)],
        vec![],
        vec![],
        vec!["data", "k"],
        "values",
    );
    assert_eq!(out.shape(), &[1, 3]);
    assert_eq!(out.data()[0], 5.0);
    assert_eq!(out.data()[1], 4.0);
    assert_eq!(out.data()[2], 3.0);
}

#[test]
fn onnx_topk_interleaves_values_and_indices_along_axis_zero() {
    let node = onnx::NodeProto {
        op_type: Some("TopK".into()),
        name: Some("topk".into()),
        input: vec!["x".into(), "k".into()],
        output: vec!["values".into(), "indices".into()],
        attribute: vec![make_int_attr("axis", 0)],
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(
        vec![node],
        vec![],
        vec!["x", "k"],
        vec!["values", "indices"],
    );
    let model = OnnxLoader::from_bytes(&bytes).build().unwrap();
    let result = run_onnx_model(
        &model,
        [
            (
                "x".to_string(),
                Tensor::from_vec(vec![3, 2], vec![5.0, 1.0, 4.0, 9.0, 4.0, 8.0]).unwrap(),
            ),
            (
                "k".to_string(),
                Tensor::from_vec(vec![1], vec![2.0]).unwrap(),
            ),
        ]
        .into_iter()
        .collect(),
    )
    .unwrap();
    assert_eq!(result["values"].shape(), &[2, 2]);
    assert_eq!(result["indices"].shape(), &[2, 2]);
    assert_eq!(result["values"].data(), &[5.0, 9.0, 4.0, 8.0]);
    assert_eq!(result["indices"].data(), &[0.0, 1.0, 1.0, 2.0]);
}

#[test]
fn onnx_arg_extrema_select_last_index() {
    for (op, sign) in [("ArgMax", 1.0), ("ArgMin", -1.0)] {
        let input = Tensor::from_vec(vec![1, 3], vec![3.0 * sign, 0.0, 3.0 * sign]).unwrap();
        let out = run_single_op(
            op,
            vec![("x", input)],
            vec![],
            vec![
                make_int_attr("axis", -1),
                make_int_attr("select_last_index", 1),
            ],
            vec!["x"],
            "y",
        );
        assert_eq!(out.data(), &[2.0]);
    }
}

#[test]
fn onnx_range() {
    let out = run_single_op(
        "Range",
        vec![
            ("start", Tensor::from_vec(vec![1], vec![0.0]).unwrap()),
            ("limit", Tensor::from_vec(vec![1], vec![5.0]).unwrap()),
            ("delta", Tensor::from_vec(vec![1], vec![1.0]).unwrap()),
        ],
        vec![],
        vec![],
        vec!["start", "limit", "delta"],
        "y",
    );
    assert_eq!(out.data().len(), 5);
    assert!((out.data()[0]).abs() < 1e-5);
    assert!((out.data()[4] - 4.0).abs() < 1e-5);
}

#[test]
fn onnx_onehot() {
    let indices = Tensor::from_vec(vec![3], vec![0.0, 1.0, 2.0]).unwrap();
    let depth = Tensor::from_vec(vec![1], vec![3.0]).unwrap();
    let values = Tensor::from_vec(vec![2], vec![0.0, 1.0]).unwrap();
    let out = run_single_op(
        "OneHot",
        vec![("i", indices), ("d", depth), ("v", values)],
        vec![],
        vec![],
        vec!["i", "d", "v"],
        "y",
    );
    assert_eq!(out.shape(), &[3, 3]);
    assert_eq!(out.data()[0], 1.0); // [0] -> [1,0,0]
    assert_eq!(out.data()[1], 0.0);
}

#[test]
fn onnx_cumsum_axis0() {
    let input = Tensor::from_vec(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let axis = Tensor::scalar(0.0);
    let out = run_single_op(
        "CumSum",
        vec![("data", input), ("axis", axis)],
        vec![],
        vec![],
        vec!["data", "axis"],
        "y",
    );
    assert_eq!(out.data(), &[1.0, 3.0, 6.0, 10.0]);
}

#[test]
fn onnx_dynamic_quantize_linear() {
    let input = Tensor::from_vec(vec![4], vec![0.0, 1.0, 2.0, 3.0]).unwrap();
    let out = run_single_op(
        "DynamicQuantizeLinear",
        vec![("x", input)],
        vec![],
        vec![],
        vec!["x"],
        "y",
    );
    assert_eq!(out.shape(), &[4]);
    for &v in out.data() {
        assert!((0.0..=255.0).contains(&v));
    }
}

/// A CPU node failure comes back tagged with the failing node exactly once:
/// `AtNode` around the op's own typed error, never `AtNode` around `AtNode`.
#[test]
fn node_error_is_tagged_with_its_node_once() {
    let input = Tensor::from_vec(vec![2, 3], vec![0.0; 6]).unwrap();
    let indices = Tensor::from_vec(vec![1], vec![0.0]).unwrap();
    let axis = onnx::AttributeProto {
        name: Some("axis".into()),
        r#type: Some(2),
        i: Some(5),
        ..Default::default()
    };
    let node = onnx::NodeProto {
        op_type: Some("Gather".into()),
        name: Some("gather0".into()),
        input: vec!["data".into(), "indices".into()],
        output: vec!["y".into()],
        attribute: vec![axis],
        ..Default::default()
    };
    let bytes = build_minimal_onnx_model(vec![node], vec![], vec!["data", "indices"], vec!["y"]);
    let model = OnnxLoader::from_bytes(&bytes)
        .optimization_level(OptimizationLevel::Disabled)
        .build()
        .unwrap();
    let mut feed = FxHashMap::default();
    feed.insert("data".to_string(), input);
    feed.insert("indices".to_string(), indices);
    let err = run_onnx_model(&model, feed).unwrap_err();
    assert!(
        matches!(
            &err,
            crate::OnnxError::AtNode { node, op_type, source }
                if node == "gather0"
                    && op_type == "Gather"
                    && matches!(
                        **source,
                        crate::OnnxError::AxisOutOfRange { op: "Gather", axis: 5, rank: 2 }
                    )
        ),
        "{err:?}"
    );
    assert_eq!(
        err.to_string(),
        "node gather0 (Gather): Gather axis 5 out of range for a rank-2 input"
    );
}
