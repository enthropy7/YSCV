//! @enthropy7, 2026-12-16. Round the completed dot product once for
//! explicitly quantized activations, including batched attention.
use crate::attr::Attr;
use crate::error::OnnxError;
use crate::ir::{Changed, Graph, Node, Op, Pass, ValueId};
use crate::loader::OnnxAttribute;

pub(super) struct FuseQdq;

impl Pass for FuseQdq {
    fn name(&self) -> &'static str {
        "fuse_qdq"
    }

    fn run(&self, graph: &mut Graph) -> Result<Changed, OnnxError> {
        if !crate::runner::quant_int8_fast_enabled() {
            return Ok(false);
        }
        let mut changed = false;
        for id in graph.node_ids().collect::<Vec<_>>() {
            if let Some(node) = graph.node(id).and_then(|q| replacement(graph, q)) {
                graph.replace_node(id, vec![node]);
                changed = true;
            }
        }
        Ok(changed)
    }
}

fn scalar_quantizer(
    graph: &Graph,
    node: &Node,
    op: Op,
) -> Option<(ValueId, ValueId, ValueId, f32)> {
    if node.op != op || !node.attributes.is_empty() || node.outputs.len() != 1 {
        return None;
    }
    let [Some(data), Some(scale), Some(zero)] = node.inputs.as_slice() else {
        return None;
    };
    let &[s] = graph.constant(*scale)?.data() else {
        return None;
    };
    (s.is_finite() && s > 0. && graph.constant(*zero)?.data() == [0.])
        .then_some((*data, *scale, *zero, s))
}

fn replacement(graph: &Graph, q: &Node) -> Option<Node> {
    let (product, scale, zero, sy) = scalar_quantizer(graph, q, Op::QuantizeLinear)?;
    graph.sole_consumer(product)?;
    let producer = |v| graph.node(graph.value(v).def?);
    let mat = producer(product)?;
    if mat.op == Op::Conv {
        return conv(graph, q, mat, sy);
    }
    if mat.op != Op::MatMul || !mat.attributes.is_empty() || mat.outputs.len() != 1 {
        return None;
    }
    let [Some(a), Some(b)] = mat.inputs.as_slice() else {
        return None;
    };
    // Only the runtime quantizer guarantees signed byte values. An arbitrary
    // initializer or model input might contain unsigned values above 127.
    let activation = |v| {
        let (data, s, z, value) = scalar_quantizer(graph, producer(v)?, Op::DequantizeLinear)?;
        let (_, qs, qz, _) = scalar_quantizer(graph, producer(data)?, Op::QuantizeLinear)?;
        (qs == s && qz == z).then_some((data, s, z, value))
    };
    let (a, ascale, azero, sa) = activation(*a)?;
    let (b, bscale, bzero, sb) = activation(*b)?;
    let multiplier = sa * sb / sy;
    if !multiplier.is_finite() || multiplier <= 0. {
        return None;
    }
    // Dead-code elimination keeps both DQs alive if other users need them.
    Some(Node {
        name: q.name.clone(),
        op: Op::QLinearMatMul,
        inputs: [a, ascale, azero, b, bscale, bzero, scale, zero]
            .map(Some)
            .into(),
        outputs: q.outputs.clone(),
        attributes: Default::default(),
    })
}

// QLinearConv uses output-channel scales and adds the integer bias before
// rescaling. A bias dequantized in any other units cannot be moved inside.
fn per_channel(graph: &Graph, v: ValueId) -> Option<[ValueId; 3]> {
    let n = graph.node(graph.value(v).def?)?;
    let [Some(data), Some(scale), Some(zero)] = n.inputs.as_slice() else {
        return None;
    };
    if n.op != Op::DequantizeLinear
        || n.outputs.len() != 1
        || n.attributes.len() != 1
        || !matches!(n.attributes.get(&Attr::Axis), Some(OnnxAttribute::Int(0)))
    {
        return None;
    }
    let scales = graph.constant(*scale)?;
    let zeros = graph.constant(*zero)?;
    if scales.rank() != 1
        || zeros.shape() != scales.shape()
        || zeros.data().iter().any(|&v| v != 0.)
    {
        return None;
    }
    Some([*data, *scale, *zero])
}

fn conv(graph: &Graph, q: &Node, conv: &Node, sy: f32) -> Option<Node> {
    let [Some(x), Some(w), rest @ ..] = conv.inputs.as_slice() else {
        return None;
    };
    let [weight, ws, wz] = per_channel(graph, *w)?;
    let weights = graph.constant(weight)?;
    let &[oc, ic, kh, kw] = weights.shape() else {
        return None;
    };
    if conv.outputs.len() != 1
        || rest.len() > 1
        || !conv.attributes.iter().all(|(key, attr)| match (key, attr) {
            // @enthropy7, 2026-12-16. A multiplier-one depthwise
            // kernel has one input and one output per group. It uses
            // the same per-output scale and integer bias as dense Conv.
            (Attr::Group, OnnxAttribute::Int(g)) => {
                *g == 1 || (ic == 1 && usize::try_from(*g) == Ok(oc))
            }
            (Attr::Dilations, OnnxAttribute::Ints(d)) => d == &[1, 1],
            (Attr::Strides | Attr::KernelShape, OnnxAttribute::Ints(d)) => {
                d.len() == 2 && d.iter().all(|&v| v > 0)
            }
            (Attr::Pads, OnnxAttribute::Ints(d)) => d.len() == 4 && d.iter().all(|&v| v >= 0),
            _ => false,
        })
    {
        return None;
    }
    // Keep multi-reader boundaries in float, including Conv-Sigmoid-Mul.
    graph.sole_consumer(*x)?;
    let dq = graph.node(graph.sole_consumer(q.outputs[0])?.node)?;
    let (src, s, z, _) = scalar_quantizer(graph, dq, Op::DequantizeLinear)?;
    if src != q.outputs[0] || q.inputs[1..] != [Some(s), Some(z)] {
        return None;
    }
    graph.sole_consumer(dq.outputs[0])?;
    let input = graph.node(graph.value(*x).def?)?;
    let (data, scale, zero, sx) = scalar_quantizer(graph, input, Op::DequantizeLinear)?;
    let producer = graph.node(graph.value(data).def?)?;
    let (_, qs, qz, _) = scalar_quantizer(graph, producer, Op::QuantizeLinear)?;
    if scale != qs || zero != qz {
        return None;
    }
    let scales = graph.constant(ws)?.data();
    if weights.is_empty()
        || scales.len() != oc
        || weights.data().iter().any(|&v| v != (v as i8) as f32)
        || scales
            .iter()
            .any(|&v| !(sx * v / sy).is_normal() || v <= 0.)
    {
        return None;
    }
    // Bound the worst-case accumulation, including the bias, in i32.
    let bound = (ic * kh * kw).checked_mul(128 * 128)?;
    let room = i32::MAX.checked_sub(i32::try_from(bound).ok()?)?;
    let mut inputs = vec![
        Some(data),
        Some(scale),
        Some(zero),
        Some(weight),
        Some(ws),
        Some(wz),
        Some(s),
        Some(z),
    ];
    if let [Some(b)] = rest {
        let [bias, bs, _] = per_channel(graph, *b)?;
        let bias_values = graph.constant(bias)?;
        let bias_scales = graph.constant(bs)?.data();
        if bias_values.shape() != [oc]
            || bias_scales.len() != oc
            || bias_scales.iter().zip(scales).any(|(&b, &w)| b != sx * w)
            || bias_values
                .data()
                .iter()
                .any(|&v| v.fract() != 0. || f64::from(v.abs()) > f64::from(room))
        {
            return None;
        }
        inputs.push(Some(bias));
    }
    Some(Node {
        name: q.name.clone(),
        op: Op::QLinearConv,
        inputs,
        outputs: q.outputs.clone(),
        attributes: conv.attributes.clone(),
    })
}
