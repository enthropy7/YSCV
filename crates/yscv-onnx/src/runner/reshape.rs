use super::reduce::compute_strides;
use super::*;

pub(super) fn exec_flatten(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let out = input.reshape(flatten_shape(node, input.shape())?.to_vec())?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn flatten_shape(node: &OnnxNode, shape: &[usize]) -> Result<[usize; 2], OnnxError> {
    let axis = get_attr_int(node, Attr::Axis).unwrap_or(1);
    let axis = if axis == shape.len() as i64 {
        shape.len()
    } else {
        normalize_axis(axis, shape.len(), "Flatten")?
    };
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis..].iter().product();
    Ok([outer, inner])
}

/// Reshape using the runner's cached shape-inference result. This is used only
/// for ordinary NCHW inputs; layout-aware reshapes retain the generic path.
pub(super) fn exec_reshape_known(
    node: &OnnxNode,
    env: &mut TensorEnv,
    shape: &[usize],
) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let expected_len = shape.iter().product::<usize>();
    if input.len() != expected_len {
        return exec_reshape(node, env);
    }
    let out = input.reshape(shape.to_vec())?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_reshape(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    // Compute new_shape without cloning the shape tensor data. We iterate the
    // shape-tensor slice directly inside the borrow scope, then drop the
    // borrow before touching env mutably.
    let (total, new_shape) = {
        let input = get_tensor(env, &node.name, &node.inputs[0])?;
        let shape_tensor = get_tensor(env, &node.name, &node.inputs[1])?;
        let total = input.len();
        let in_shape = input.shape();
        let dims = shape_tensor.data();

        let mut neg_idx: Option<usize> = None;
        let mut new_shape: Vec<usize> = Vec::with_capacity(dims.len());
        for (i, &dim_f) in dims.iter().enumerate() {
            let d = dim_f as i64;
            if d == -1 {
                neg_idx = Some(i);
                new_shape.push(1);
            } else if d == 0 {
                new_shape.push(if i < in_shape.len() { in_shape[i] } else { 1 });
            } else {
                new_shape.push(d as usize);
            }
        }
        if let Some(idx) = neg_idx {
            let known: usize = new_shape
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != idx)
                .map(|(_, &d)| d)
                .product();
            new_shape[idx] = total.checked_div(known).unwrap_or(total);
        }
        (total, new_shape)
    };
    let _ = total;

    // `Tensor::reshape` is O(1) — Arc-shared storage with copy-on-write on
    // subsequent writes — so there is nothing to gain from taking the tensor
    // out of the env first.
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let out = input.reshape(new_shape)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_transpose(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input_is_nhwc = env.is_nhwc(&node.inputs[0]);
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let perm = get_attr_ints(node, Attr::Perm);

    let axes: Vec<usize> = match perm {
        Some(p) => p.iter().map(|&v| v as usize).collect(),
        None => (0..input.rank()).rev().collect(),
    };

    // ── NHWC-aware fast path for 4D tensors ──
    // When the input is physically NHWC but the model assumes NCHW, the model's
    // perm operates on NCHW indices.  Normally we'd do ensure_nchw (perm Q=[0,3,1,2])
    // then model's perm P — two physical transposes.  Instead we compose them into
    // a single effective perm C[k] = Q[P[k]].  If C is identity, no data movement
    // is needed at all.
    if input_is_nhwc && input.rank() == 4 && axes.len() == 4 {
        // Q = ensure_nchw perm: maps NHWC physical to NCHW.
        const Q: [usize; 4] = [0, 3, 1, 2];
        let composed = [Q[axes[0]], Q[axes[1]], Q[axes[2]], Q[axes[3]]];

        if composed == [0, 1, 2, 3] {
            // Identity — zero-copy: just move the tensor to the output slot.
            // The model's output shape matches the physical NHWC shape, so we
            // do NOT mark the output as NHWC (the model already expects this shape).
            if let Some(tensor) = env.remove(&node.inputs[0]) {
                env.insert(node.outputs[0].clone(), tensor);
            }
            return Ok(());
        }

        // Non-identity composed perm: apply a single permute on the physical data.
        let out = input.permute(composed.as_ref())?;
        env.insert(node.outputs[0].clone(), out);
        // If the composed perm is NCHW→NHWC, mark output as NHWC.
        if composed == [0, 2, 3, 1] {
            env.mark_nhwc(&node.outputs[0]);
        }
        return Ok(());
    }

    let input_rank = input.rank();
    let out = input.permute(&axes)?;
    env.insert(node.outputs[0].clone(), out);
    if input_rank == 4 && axes.as_slice() == [0, 2, 3, 1] {
        env.mark_nhwc(&node.outputs[0]);
    }
    Ok(())
}

pub(super) fn exec_concat(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let axis = get_attr_int(node, Attr::Axis).unwrap_or(0);

    // Check if all 4D inputs are NHWC
    let non_empty: Vec<&String> = node.inputs.iter().filter(|n| !n.is_empty()).collect();
    let all_nhwc = non_empty.iter().all(|n| env.is_nhwc(n));
    let any_4d = non_empty
        .iter()
        .any(|n| env.get(n.as_str()).is_some_and(|t| t.rank() == 4));

    let (actual_axis, is_nhwc_output) = if all_nhwc && any_4d {
        // All spatial inputs are NHWC — adjust axis
        let rank = env
            .get(non_empty[0].as_str())
            .map(|t| t.rank())
            .unwrap_or(4);
        let raw_axis = if axis < 0 {
            (rank as i64 + axis) as usize
        } else {
            axis as usize
        };
        (super::nchw_axis_to_nhwc(raw_axis), true)
    } else {
        // Mixed or all NCHW — ensure all NCHW
        for name in &non_empty {
            super::ensure_nchw(env, name)?;
        }
        let rank = env
            .get(non_empty[0].as_str())
            .map(|t| t.rank())
            .unwrap_or(4);
        let raw_axis = if axis < 0 {
            (rank as i64 + axis) as usize
        } else {
            axis as usize
        };
        (raw_axis, false)
    };

    let refs: Vec<&Tensor> = non_empty
        .iter()
        .map(|name| get_tensor(env, &node.name, name))
        .collect::<Result<Vec<_>, _>>()?;

    let out = Tensor::cat(&refs, actual_axis)?;
    env.insert(node.outputs[0].clone(), out);
    if is_nhwc_output {
        env.mark_nhwc(&node.outputs[0]);
    }
    Ok(())
}

pub(super) fn exec_unsqueeze(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;

    // ONNX >= opset 13: axes from second input tensor; older: from attribute
    let axes: Vec<i64> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
        let axes_tensor = get_tensor(env, &node.name, &node.inputs[1])?;
        axes_tensor.data().iter().map(|&v| v as i64).collect()
    } else {
        get_attr_ints(node, Attr::Axes).unwrap_or_default()
    };

    let mut shape = input.shape().to_vec();
    let mut sorted_axes: Vec<usize> = axes
        .iter()
        .map(|&a| {
            if a < 0 {
                (shape.len() as i64 + 1 + a) as usize
            } else {
                a as usize
            }
        })
        .collect();
    sorted_axes.sort();
    for &ax in &sorted_axes {
        shape.insert(ax, 1);
    }
    let out = input.reshape(shape)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_squeeze(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;

    let axes: Vec<i64> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
        let axes_tensor = get_tensor(env, &node.name, &node.inputs[1])?;
        axes_tensor.data().iter().map(|&v| v as i64).collect()
    } else {
        get_attr_ints(node, Attr::Axes).unwrap_or_default()
    };

    let mut shape = input.shape().to_vec();
    if axes.is_empty() {
        shape.retain(|&d| d != 1);
    } else {
        let mut to_remove: Vec<usize> = axes
            .iter()
            .map(|&a| {
                if a < 0 {
                    (shape.len() as i64 + a) as usize
                } else {
                    a as usize
                }
            })
            .collect();
        to_remove.sort();
        for (i, &ax) in to_remove.iter().enumerate() {
            shape.remove(ax - i);
        }
    }
    if shape.is_empty() {
        shape.push(1);
    }
    let out = input.reshape(shape)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_shape(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input_is_nhwc = env.is_nhwc(&node.inputs[0]);
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let phys_shape = input.shape();

    // If the tensor is physically NHWC, return the model's expected NCHW shape
    // without performing an expensive data permutation.
    let shape_data: Vec<f32> = if input_is_nhwc && phys_shape.len() == 4 {
        // NHWC physical [N,H,W,C] → NCHW model [N,C,H,W]
        vec![
            phys_shape[0] as f32,
            phys_shape[3] as f32,
            phys_shape[1] as f32,
            phys_shape[2] as f32,
        ]
    } else {
        phys_shape.iter().map(|&d| d as f32).collect()
    };

    let out = Tensor::from_vec(vec![shape_data.len()], shape_data)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

fn equal_split(dim: usize, num_outputs: usize) -> Vec<usize> {
    let base = dim / num_outputs;
    let rem = dim % num_outputs;
    (0..num_outputs)
        .map(|i| if i < rem { base + 1 } else { base })
        .collect()
}

#[allow(unsafe_code)]
pub(super) fn exec_split(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input_is_nhwc = env.is_nhwc(&node.inputs[0]);
    // Take ownership to avoid cloning the entire tensor.
    let input = env
        .remove(&node.inputs[0])
        .or_else(|| get_tensor(env, &node.name, &node.inputs[0]).ok().cloned())
        .ok_or_else(|| OnnxError::MissingInput {
            node: node.name.clone(),
            input: node.inputs[0].clone(),
        })?;
    let axis = get_attr_int(node, Attr::Axis).unwrap_or(0);
    let shape = input.shape();
    let rank = shape.len();
    let raw_axis = if axis < 0 {
        (rank as i64 + axis) as usize
    } else {
        axis as usize
    };
    let axis_usize = if input_is_nhwc && rank == 4 {
        super::nchw_axis_to_nhwc(raw_axis)
    } else {
        raw_axis
    };
    let dim = shape[axis_usize];
    let num_outputs = node.outputs.len();

    // Opset 13+: split sizes come from the second input tensor;
    // older opsets use the "split" attribute.
    let split_sizes: Vec<usize> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
        if let Ok(split_t) = get_tensor(env, &node.name, &node.inputs[1]) {
            split_t.data().iter().map(|&v| v as usize).collect()
        } else {
            equal_split(dim, num_outputs)
        }
    } else if let Some(s) = get_attr_ints(node, Attr::Split) {
        s.iter().map(|&v| v as usize).collect()
    } else {
        equal_split(dim, num_outputs)
    };

    let data = input.data();
    // Fast block-copy split: O(outer_size) memcpys instead of O(total_elements) coordinate lookups.
    let inner_size: usize = shape[axis_usize + 1..].iter().product::<usize>().max(1);
    let outer_size: usize = shape[..axis_usize].iter().product::<usize>().max(1);
    let axis_stride = dim * inner_size;

    let mut offset_along_axis = 0usize;
    #[allow(unsafe_code)]
    let src_ptr = data.as_ptr();
    for (out_idx, &sz) in split_sizes.iter().enumerate() {
        let block_size = sz * inner_size;
        let total = outer_size * block_size;
        let src_offset = offset_along_axis * inner_size;

        // SAFETY: each split output element is copied before the tensor is returned.
        let mut out_data = unsafe { yscv_tensor::AlignedVec::<f32>::uninitialized(total) };
        #[allow(unsafe_code)]
        unsafe {
            let dst_ptr = out_data.as_mut_ptr();
            for outer in 0..outer_size {
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(outer * axis_stride + src_offset),
                    dst_ptr.add(outer * block_size),
                    block_size,
                );
            }
        }

        let mut out_shape = shape.to_vec();
        out_shape[axis_usize] = sz;
        offset_along_axis += sz;

        if out_idx < node.outputs.len() {
            let t = Tensor::from_aligned(out_shape, out_data)?;
            env.insert(node.outputs[out_idx].clone(), t);
            if input_is_nhwc {
                env.mark_nhwc(&node.outputs[out_idx]);
            }
        }
    }
    Ok(())
}

pub(super) struct SliceBounds {
    pub starts: Vec<i64>,
    pub steps: Vec<i64>,
    pub shape: Vec<usize>,
}

pub(super) fn slice_bounds(
    shape: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Result<SliceBounds, OnnxError> {
    let bad_input = |input, reason| OnnxError::InvalidOpInput {
        op: "Slice",
        input,
        reason,
    };
    for (name, len) in [
        ("ends", ends.len()),
        ("axes", axes.map_or(starts.len(), <[i64]>::len)),
        ("steps", steps.map_or(starts.len(), <[i64]>::len)),
    ] {
        if starts.len() != len {
            return Err(bad_input(name, "must have the same length as starts"));
        }
    }

    let rank = shape.len();
    let mut bounds = SliceBounds {
        starts: vec![0; rank],
        steps: vec![1; rank],
        shape: shape.to_vec(),
    };
    let mut seen = vec![false; rank];
    for (i, (&start, &end)) in starts.iter().zip(ends).enumerate() {
        let axis = normalize_axis(axes.map_or(i as i64, |a| a[i]), rank, "Slice")?;
        if std::mem::replace(&mut seen[axis], true) {
            return Err(bad_input("axes", "must be unique"));
        }
        let step = steps.map_or(1, |s| s[i]);
        if step == 0 {
            return Err(bad_input("steps", "must be nonzero"));
        }

        let dim = i64::try_from(shape[axis])
            .map_err(|_| bad_input("data", "has an axis larger than i64::MAX"))?;
        if dim == 0 {
            continue;
        }
        let normalize = |index| if index < 0 { dim + index } else { index };
        let start = normalize(start).clamp(0, if step > 0 { dim } else { dim - 1 });
        let distance = if step > 0 {
            normalize(end).clamp(0, dim) - start
        } else {
            start - normalize(end).clamp(-1, dim - 1)
        };
        bounds.starts[axis] = start;
        bounds.steps[axis] = step;
        bounds.shape[axis] = (distance.max(0) as u64).div_ceil(step.unsigned_abs()) as usize;
    }
    Ok(bounds)
}

pub(super) fn slice_bounds_for_node(
    node: &OnnxNode,
    env: &TensorEnv,
    shape: &[usize],
) -> Result<SliceBounds, OnnxError> {
    let read = |i: usize| -> Result<Option<Vec<i64>>, OnnxError> {
        node.inputs
            .get(i)
            .filter(|name| !name.is_empty())
            .map(|name| {
                let t = get_tensor(env, &node.name, name)?;
                Ok(t.try_data()?.iter().map(|&v| v as i64).collect())
            })
            .transpose()
    };
    let required = |i, name: &str| {
        read(i)?.ok_or_else(|| OnnxError::MissingInput {
            node: node.name.clone(),
            input: name.to_string(),
        })
    };
    slice_bounds(
        shape,
        &required(1, "starts")?,
        &required(2, "ends")?,
        read(3)?.as_deref(),
        read(4)?.as_deref(),
    )
}

pub(super) fn exec_slice(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let shape = input.shape();
    let SliceBounds {
        starts,
        steps,
        shape: out_shape,
    } = slice_bounds_for_node(node, env, shape)?;
    let out_size: usize = out_shape.iter().product();
    let data = input.try_data()?;
    let in_strides = compute_strides(shape);
    let out_strides = compute_strides(&out_shape);
    let mut out_data = Vec::with_capacity(out_size);

    for flat in 0..out_size {
        let mut in_idx = 0;
        let mut r = flat;
        for d in 0..shape.len() {
            let coord = r / out_strides[d];
            r %= out_strides[d];
            let src_coord = starts[d] + coord as i64 * steps[d];
            in_idx += src_coord as usize * in_strides[d];
        }
        out_data.push(data[in_idx]);
    }

    let out = Tensor::from_vec(out_shape, out_data)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn expand_shape(in_shape: &[usize], target: &[f32]) -> Result<Vec<usize>, OnnxError> {
    let target_shape: Vec<usize> = target
        .iter()
        .map(|&dim| {
            if dim < 0.0 || dim >= usize::MAX as f32 || dim.fract() != 0.0 {
                return Err(OnnxError::InvalidOpInput {
                    op: "Expand",
                    input: "shape",
                    reason: "must contain nonnegative integer dimensions",
                });
            }
            Ok(dim as usize)
        })
        .collect::<Result<_, _>>()?;

    let rank = target_shape.len().max(in_shape.len());
    let mut out_shape = vec![1; rank];
    for (i, dim) in out_shape.iter_mut().rev().enumerate() {
        let a = in_shape.iter().rev().nth(i).copied().unwrap_or(1);
        let b = target_shape.iter().rev().nth(i).copied().unwrap_or(1);
        *dim = match (a, b) {
            (1, b) => b,
            (a, 1) => a,
            (a, b) if a == b => a,
            _ => {
                return Err(OnnxError::IncompatibleShapes {
                    op: "Expand",
                    left: in_shape.to_vec(),
                    right: target_shape,
                });
            }
        };
    }
    Ok(out_shape)
}

pub(super) fn exec_expand(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let shape_t = get_tensor(env, &node.name, &node.inputs[1])?;
    let in_shape = input.shape();
    let out_shape = expand_shape(in_shape, shape_t.try_data()?)?;
    let rank = out_shape.len();
    let mut out = Tensor::zeros(out_shape.clone())?;
    if out.is_empty() {
        env.insert(node.outputs[0].clone(), out);
        return Ok(());
    }

    let data = input.data();
    let in_strides = compute_strides(in_shape);
    let out_strides = compute_strides(&out_shape);
    let pad = rank - in_shape.len();
    for (flat, value) in out.try_data_mut()?.iter_mut().enumerate() {
        let mut src_idx = 0;
        for (d, &dim) in in_shape.iter().enumerate() {
            if dim != 1 {
                let coord = flat / out_strides[d + pad] % dim;
                src_idx += coord * in_strides[d];
            }
        }
        *value = data[src_idx];
    }
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_tile(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let repeats_t = get_tensor(env, &node.name, &node.inputs[1])?;
    let repeats: Vec<usize> = repeats_t.data().iter().map(|&v| v as usize).collect();
    let shape = input.shape();
    let rank = shape.len();

    let out_shape: Vec<usize> = shape
        .iter()
        .zip(repeats.iter())
        .map(|(&s, &r)| s * r)
        .collect();
    let out_size: usize = out_shape.iter().product();
    let data = input.data();
    let in_strides = compute_strides(shape);
    let out_strides = compute_strides(&out_shape);
    let mut out_data = Vec::with_capacity(out_size);

    for flat in 0..out_size {
        let mut src_idx = 0;
        let mut r = flat;
        for d in 0..rank {
            let coord = r / out_strides[d];
            r %= out_strides[d];
            src_idx += (coord % shape[d]) * in_strides[d];
        }
        out_data.push(data[src_idx]);
    }

    let out = Tensor::from_vec(out_shape, out_data)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_cast(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    // Passthrough for f32 -- we only support f32 tensors currently
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    env.insert(node.outputs[0].clone(), input.clone());
    Ok(())
}

pub(super) fn exec_pad(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let pads_tensor = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
        Some(get_tensor(env, &node.name, &node.inputs[1])?)
    } else {
        None
    };
    let constant_value = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
        get_tensor(env, &node.name, &node.inputs[2])?.data()[0]
    } else {
        0.0
    };

    let pads: Vec<i64> = if let Some(pt) = pads_tensor {
        pt.data().iter().map(|&v| v as i64).collect()
    } else {
        get_attr_ints(node, Attr::Pads).unwrap_or_default()
    };

    if pads.iter().all(|&p| p == 0) {
        env.insert(node.outputs[0].clone(), input.clone());
        return Ok(());
    }

    // ONNX pads format: [x1_begin, x2_begin, ..., x1_end, x2_end, ...]
    let rank = input.rank();
    let shape = input.shape();
    let mut new_shape = vec![0usize; rank];
    for i in 0..rank {
        let pad_begin = pads[i] as usize;
        let pad_end = pads[rank + i] as usize;
        new_shape[i] = shape[i] + pad_begin + pad_end;
    }
    let total: usize = new_shape.iter().product();
    let mut out_data = vec![constant_value; total];
    let in_data = input.data();

    // Copy input data into padded output
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank - 1).rev() {
        in_strides[i] = in_strides[i + 1] * shape[i + 1];
    }
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank - 1).rev() {
        out_strides[i] = out_strides[i + 1] * new_shape[i + 1];
    }

    for (flat_idx, &val) in in_data.iter().enumerate() {
        let mut remainder = flat_idx;
        let mut out_flat = 0;
        for d in 0..rank {
            let coord = remainder / in_strides[d];
            remainder %= in_strides[d];
            out_flat += (coord + pads[d] as usize) * out_strides[d];
        }
        out_data[out_flat] = val;
    }

    let out = Tensor::from_vec(new_shape, out_data)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}

pub(super) fn exec_depth_to_space(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let blocksize =
        get_attr_int(node, Attr::BlockSize).ok_or_else(|| OnnxError::MissingAttribute {
            node: node.name.clone(),
            attr: "blocksize",
        })? as usize;
    let mode = get_attr_string(node, Attr::Mode).unwrap_or_default();
    let shape = input.shape();
    if shape.len() != 4 {
        return Err(OnnxError::InvalidRank {
            op: "DepthToSpace",
            expected: 4,
            shape: shape.to_vec(),
        });
    }
    let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
    let bs2 = blocksize * blocksize;
    if c % bs2 != 0 {
        return Err(OnnxError::NotDivisible {
            op: "DepthToSpace",
            what: "channels",
            dims: vec![c],
            divisor: bs2,
        });
    }
    let new_c = c / bs2;
    let new_h = h * blocksize;
    let new_w = w * blocksize;
    let data = input.data();
    let mut out = vec![0.0f32; n * new_c * new_h * new_w];
    let dcr = mode != "CRD";

    // Restructured to eliminate per-element modulo/division.
    // Iterate over block offsets (bh, bw) and input spatial dims (ih, iw),
    // then copy contiguous channel blocks via copy_from_slice.
    for nn in 0..n {
        for bh in 0..blocksize {
            for bw in 0..blocksize {
                for ih in 0..h {
                    let oh = ih * blocksize + bh;
                    let dst_row_base = (nn * new_c) * new_h * new_w + oh * new_w;
                    for iw in 0..w {
                        let ow = iw * blocksize + bw;
                        // Copy all new_c channels at once via contiguous src slice.
                        // In DCR mode: ic = (bh*bs+bw)*new_c + oc  (contiguous in oc)
                        // In CRD mode: ic = oc*bs2 + bh*bs + bw      (stride bs2 in oc)
                        if dcr {
                            let ic_base = (bh * blocksize + bw) * new_c;
                            let src_base = (nn * c + ic_base) * h * w + ih * w + iw;
                            // Source channels ic_base..ic_base+new_c are contiguous
                            // in memory since input is NCHW and they are adjacent channels
                            // at the same spatial position — but in NCHW, channel stride
                            // is h*w, so we must gather.
                            let src_stride = h * w;
                            for oc in 0..new_c {
                                let src_idx = src_base + oc * src_stride;
                                let dst_idx = dst_row_base + oc * new_h * new_w + ow;
                                out[dst_idx] = data[src_idx];
                            }
                        } else {
                            let block_off = bh * blocksize + bw;
                            for oc in 0..new_c {
                                let ic = oc * bs2 + block_off;
                                let src_idx = ((nn * c + ic) * h + ih) * w + iw;
                                let dst_idx = dst_row_base + oc * new_h * new_w + ow;
                                out[dst_idx] = data[src_idx];
                            }
                        }
                    }
                }
            }
        }
    }

    let t = Tensor::from_vec(vec![n, new_c, new_h, new_w], out)?;
    env.insert(node.outputs[0].clone(), t);
    Ok(())
}

pub(super) fn exec_space_to_depth(node: &OnnxNode, env: &mut TensorEnv) -> Result<(), OnnxError> {
    let input = get_tensor(env, &node.name, &node.inputs[0])?;
    let blocksize =
        get_attr_int(node, Attr::BlockSize).ok_or_else(|| OnnxError::MissingAttribute {
            node: node.name.clone(),
            attr: "blocksize",
        })? as usize;
    let shape = input.shape();
    if shape.len() != 4 {
        return Err(OnnxError::InvalidRank {
            op: "SpaceToDepth",
            expected: 4,
            shape: shape.to_vec(),
        });
    }
    let (n, c, h, w) = (shape[0], shape[1], shape[2], shape[3]);
    if h % blocksize != 0 || w % blocksize != 0 {
        return Err(OnnxError::NotDivisible {
            op: "SpaceToDepth",
            what: "height/width",
            dims: vec![h, w],
            divisor: blocksize,
        });
    }
    let new_c = c * blocksize * blocksize;
    let new_h = h / blocksize;
    let new_w = w / blocksize;
    let data = input.data();
    let mut out = vec![0.0f32; n * new_c * new_h * new_w];

    // Restructured to eliminate per-element modulo/division.
    // For each (bh, bw) block offset and each input channel, copy a row of
    // new_w elements using strided access (source stride = blocksize).
    for nn in 0..n {
        for ic in 0..c {
            for bh in 0..blocksize {
                for bw in 0..blocksize {
                    let oc = (bh * blocksize + bw) * c + ic;
                    let dst_ch_base = (nn * new_c + oc) * new_h * new_w;
                    for oh in 0..new_h {
                        let ih = oh * blocksize + bh;
                        let src_row_base = ((nn * c + ic) * h + ih) * w + bw;
                        let dst_row_base = dst_ch_base + oh * new_w;
                        for ow in 0..new_w {
                            out[dst_row_base + ow] = data[src_row_base + ow * blocksize];
                        }
                    }
                }
            }
        }
    }

    let t = Tensor::from_vec(vec![n, new_c, new_h, new_w], out)?;
    env.insert(node.outputs[0].clone(), t);
    Ok(())
}

pub(super) fn exec_constant_of_shape(
    node: &OnnxNode,
    env: &mut TensorEnv,
) -> Result<(), OnnxError> {
    let shape_t = get_tensor(env, &node.name, &node.inputs[0])?;
    let shape: Vec<usize> = shape_t.data().iter().map(|&v| v as usize).collect();
    let value = get_attr_float(node, Attr::Value).unwrap_or(0.0);
    let out = Tensor::filled(shape, value)?;
    env.insert(node.outputs[0].clone(), out);
    Ok(())
}
