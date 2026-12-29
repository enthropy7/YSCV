// human9000, 2026-12-20. Compare the fused plan with two independent executions.
use super::*;
use crate::plan::NodeAction;

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 11) % 29) as f32 - 14.0) / 32.0)
        .collect()
}

#[test]
fn fused_conv_pairs_match_separate_graphs() -> Result<(), Box<dyn std::error::Error>> {
    for (dw_first, channels, height, width, stride, pad) in [
        (true, 2, 4, 5, 1, 1),
        (true, 5, 7, 9, 2, 0),
        (false, 5, 7, 9, 2, 1),
        (false, 16, 33, 35, 1, 1),
    ] {
        let ci = if dw_first { channels } else { 3 };
        let input = Tensor::from_vec(vec![1, ci, height, width], values(ci * height * width, 1))?;
        let mut reference = input.clone();
        let mut nodes = Vec::new();
        let mut initializers = Vec::new();
        for (dw, src, dst, weight, bias) in [
            (dw_first, "x", "mid", "aw", "ab"),
            (!dw_first, "mid", "y", "bw", "bb"),
        ] {
            let (shape, group, k, s, p) = if dw {
                ([channels, 1, 3, 3], channels, 3, stride, pad)
            } else {
                ([if dw_first { 7 } else { channels }, ci, 1, 1], 1, 1, 1, 0)
            };
            let attrs = vec![
                make_ints_attr("kernel_shape", vec![k; 2]),
                make_ints_attr("strides", vec![s; 2]),
                make_ints_attr("pads", vec![p; 4]),
                make_int_attr("group", group as i64),
            ];
            let w = Tensor::from_vec(shape.to_vec(), values(shape.iter().product(), 2))?;
            let b = Tensor::from_vec(vec![shape[0]], values(shape[0], 3))?;
            for (name, t) in [(weight, &w), (bias, &b)] {
                initializers.push(onnx::TensorProto {
                    name: Some(name.into()),
                    dims: t.shape().iter().map(|&d| d as i64).collect(),
                    data_type: Some(1),
                    float_data: t.data().to_vec(),
                    ..Default::default()
                });
            }
            nodes.push(onnx::NodeProto {
                name: Some(dst.into()),
                op_type: Some("Conv".into()),
                input: vec![src.into(), weight.into(), bias.into()],
                output: vec![dst.into()],
                attribute: attrs.clone(),
                ..Default::default()
            });
            reference = run_single_op(
                "Conv",
                vec![(src, reference)],
                vec![(weight, w), (bias, b)],
                attrs,
                vec![src, weight, bias],
                dst,
            );
        }
        let bytes = build_minimal_onnx_model(nodes, initializers, vec!["x"], vec!["y"]);
        let model = OnnxLoader::from_bytes(&bytes)
            .optimization_level(OptimizationLevel::Disabled)
            .build()?;
        assert!(model.runtime_index.execution_plan.iter().any(|a| matches!(
            (dw_first, a),
            (true, NodeAction::FusedDwPw { .. }) | (false, NodeAction::FusedPwDw { .. })
        )));
        let actual = run_onnx_model(&model, FxHashMap::from_iter([("x".into(), input)]))?;
        assert_eq!(actual["y"].shape(), reference.shape());
        assert_eq!(
            actual["y"].data(),
            reference.data(),
            "dw_first={dw_first}, channels={channels}"
        );
    }
    Ok(())
}
