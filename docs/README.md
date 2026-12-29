# YSCV documentation

These guides follow `main`. If you use the last published release,
start with the [API changes](api-stability.md#migrating-from-020).

## Start with a task

<!-- human9000, 2026-12-21. Link the kernel regression register. -->

| Goal | Start here | Next |
|---|---|---|
| Try YSCV without a model file | [Quickstart](../QUICKSTART.md) | [In-memory ONNX example](../crates/yscv-onnx/README.md#run-a-model-from-memory) |
| Integrate a model into a Rust application | [Getting started](getting-started.md) | [Input names, layout, threading and outputs](onnx-inference.md) |
| Detect objects from an image | [YOLO recipe](cookbook.md#yolo-object-detection) | [Runnable source](../examples/src/yolo_detect.rs) |
| Decode video and process frames | [Video pipeline](video-pipeline.md) | [Codec coverage and limits](../crates/yscv-video/README.md) |
| Capture a camera or use a hardware codec | [Feature guide](feature-flags.md) | [Rockchip H.264 encoding](../crates/yscv-video-mpp/README.md) |
| Optimize an application | [Performance measurements](performance-benchmarks.md) | [CPU kernels](onnx-cpu-kernels.md) and [runtime settings](env-vars.md) |
| Choose an accelerator | [wgpu](gpu-backend-guide.md) or [Apple MPSGraph](mpsgraph-guide.md) | [Rockchip edge deployment](edge-deployment.md) |
| Check a suspected numerical regression | [Known kernel regressions](known-kernel-regressions.md) | [Reproduction steps](known-kernel-regressions.md#reproduce-the-failures) |
| Investigate a failure | [Troubleshooting](troubleshooting.md) | [Configuration and profiling](env-vars.md) |

## Examples and reference

The [cookbook](cookbook.md) groups code by task. The
[example index](../examples/README.md) links to source, feature requirements
and commands. See the [capability matrix](ecosystem-capability-matrix.md)
for support boundaries.

| Crate | Scope |
|---|---|
| [yscv](../crates/yscv/README.md) | Inference facade and prelude. |
| [yscv-cpu](../crates/yscv-cpu/README.md) | Cached host CPU identity and runtime feature detection shared by dispatch. |
| [yscv-tensor](../crates/yscv-tensor/README.md) | Tensor data types, shape operations, reductions and aligned storage. |
| [yscv-kernels](../crates/yscv-kernels/README.md) | CPU and GPU kernels, dispatch reports and RKNN bindings. |
| [yscv-threadpool](../crates/yscv-threadpool/README.md) | Parallel execution for kernels and inference. |
| [yscv-imgproc](../crates/yscv-imgproc/README.md) | 183 image-processing ops (blur, edges, morphology, features, color). |
| [yscv-video](../crates/yscv-video/README.md) | MP4/MKV, camera input, frame delivery and software or hardware decode. |
| [yscv-video-mpp](../crates/yscv-video-mpp/README.md) | Rockchip H.264 hardware encoding. |
| [yscv-detect](../crates/yscv-detect/README.md) | YOLOv8/v11 pipeline, NMS, heatmap decoding. |
| [yscv-onnx](../crates/yscv-onnx/README.md) | Model loading, CPU inference, quantization, generation and accelerator APIs. |

## Maintainers

- [Architecture](architecture.md) covers crate boundaries, dispatch, memory and threading.
- [Project context](../context.md) lists the current workspace and counted API surfaces.
- [Contribution guide](../CONTRIBUTING.md) and [agent instructions](../AGENTS.md) describe the checks for changes.
- [Release checklist](api-stability.md#release-checklist) covers version alignment, packaging and verification.

## Design notes

[Microarchitecture dispatch](microarch-dispatch.md) and the
[INT4 plan](int4-quant-pipeline-plan.md) include proposals and experiments.
Check the relevant crate README and tests for shipped behavior.
