# Edge deployment

## Budget the frame buffers

[`FramePipeline`](../crates/yscv-video/src/frame_pipeline.rs) preallocates
`capacity` slots of `max_frame_bytes` bytes each. A three-stage pipeline
can start with four slots. Choose a positive capacity and budget for the
largest frame that can arrive. Include row padding and all planes.

For tightly packed 8-bit frames with even dimensions, planar YUV420
and NV12 use `width × height × 3 / 2` bytes. RGB8 uses `width × height × 3`.
The table shows only the pixel buffers, in MiB (1,048,576 bytes).

| Resolution | NV12, 4 slots | NV12, 8 slots | RGB8, 4 slots | RGB8, 8 slots |
|---|---:|---:|---:|---:|
| 640 × 480 | 1.76 | 3.52 | 3.52 | 7.03 |
| 1280 × 720 | 5.27 | 10.55 | 10.55 | 21.09 |
| 1920 × 1080 | 11.87 | 23.73 | 23.73 | 47.46 |
| 3840 × 2160 | 47.46 | 94.92 | 94.92 | 189.84 |

```rust
use yscv_video::{FramePipeline, PipelineDetection};

fn main() {
    let bytes_per_slot = 1280 * 720 * 3 / 2;
    let _pipeline = FramePipeline::new(4, bytes_per_slot);
    println!("pixel buffers {} bytes", 4 * bytes_per_slot);
    println!("bytes per detection {}", std::mem::size_of::<PipelineDetection>());
}
```

Detection storage grows with each slot's vector capacity. The size of
`PipelineDetection` depends on the target because `class_id` is a `usize`.
Also budget for the camera, conversion scratch space, model weights,
activations and encoder buffers. See the [edge example](../examples/src/edge_pipeline.rs)
for the complete capture, processing and output stages.

## CPU build tuning for ARM SBCs

The CPU kernels already pick aarch64-appropriate defaults at compile time
(lane-indexed NEON FMA, a 4x16 register tile that fits the 32-register file, and
half-size 128x128 GEMM cache blocks sized for the small shared L2 on
single-cluster cores). One thing is **not** automatic and is worth doing on a
fixed target: build with the microarchitecture's instruction scheduler.

```bash
# Build for the board you're running on (in-order cores benefit the most):
RUSTFLAGS="-C target-cpu=native" cargo build --release
# Or name the core explicitly for cross-compiles, e.g.:
RUSTFLAGS="-C target-cpu=cortex-a53" cargo build --release --target aarch64-unknown-linux-gnu
```

In-order cores (Cortex-A53/A55, common on Allwinner/Rockchip SBCs) are very
sensitive to instruction ordering, and the generic `aarch64` schedule leaves
performance on the table. On an Orange Pi Zero 3 (Cortex-A53) this alone is
~4-5% on a Siamese-tracker workload. Leave it off for portable release binaries
(an A53 schedule is suboptimal on A72/A76); set it when you control the target.

## 32-bit ARM (ARMv7 / Cortex-A7)

On 32-bit ARM, the default `neon-v7` feature in `yscv-imgproc`,
`yscv-kernels` and `yscv-video` requires nightly. The
[CPU detector](../crates/yscv-cpu/src/detect_arm.rs) reads the Linux
hardware capabilities at runtime. Building the entire binary with
`+neon` can also emit NEON outside guarded kernels. Use this build
only for a known NEON-capable target with a matching cross-linker.

```bash
# Tuned ARMv7 NEON build (Cortex-A7):
RUSTFLAGS="-C target-feature=+neon -C target-cpu=cortex-a7" \
  cargo +nightly build --release --target armv7-unknown-linux-gnueabihf
```

[CI](../.github/workflows/ci.yml) checks the ARMv7 path in `yscv-imgproc`
and `yscv-kernels` using nightly and `-C target-feature=+neon`.

## Rockchip NPU acceleration

Enable `rknn` on `yscv-kernels`. The runtime library is loaded dynamically.
Start with the [single-input application](cookbook.md#rockchip-npu-rknn).
The following fragments assume an existing model and prepared inputs.

### Runtime detection

```rust
use yscv_kernels::{rknn_available, RknnBackend, ContextPool, NpuCoreMask};

if rknn_available() {
    let model = std::fs::read("yolov8n.rknn")?;
    let pool = ContextPool::new(
        &model,
        &[NpuCoreMask::Core0, NpuCoreMask::Core1, NpuCoreMask::Core2],
    )?;
    let outputs = pool.dispatch_roundrobin(&[("images", &rgb_frame)])?;
}
```

`ContextPool` creates a context per core mask and dispatches calls
round-robin. The example uses three cores on RK3588. Check the target
runtime before using core masks.

### RV1103 / RV1106 (32-bit ARM, uClibc-ng)

These parts run a single Cortex-A7 on Buildroot with uClibc-ng 1.0.31 and
ship the mini runtime `librknnmrt.so` in `/oem/usr/lib`, which `dlopen` falls
back to when `librknnrt.so` is absent. It exports the core and zero-copy API
but not matmul, custom ops or core masks; those calls return an error instead
of failing the load.

The binary has to link against the board's uClibc. Rust has that as the
tier-3 target `armv7-unknown-linux-uclibceabihf`, with no prebuilt std, so
std is rebuilt with the LuckFox crosstool-NG linker:

```bash
# arm-rockchip830-linux-uclibcgnueabihf-gcc on PATH (LuckFox SDK toolchain)
CARGO_TARGET_ARMV7_UNKNOWN_LINUX_UCLIBCEABIHF_LINKER=arm-rockchip830-linux-uclibcgnueabihf-gcc \
RUSTFLAGS="-C target-feature=+neon -C target-cpu=cortex-a7 -C relocation-model=static" \
  cargo +nightly build -Z build-std=std,panic_abort --release \
  --target armv7-unknown-linux-uclibceabihf

# on the board
LD_LIBRARY_PATH=/oem/usr/lib ./your-binary
```

The toolchain ships no PIE start files, hence the static relocation model.
uClibc folds `librt` and `libutil` into libc while std still passes
`-lrt -lutil`; if the link stops there, add `-L` to a directory holding empty
`librt.a` / `libutil.a` stubs.

### Pipelined inference

`dispatch_roundrobin` blocks until the selected context finishes.
`RknnPipelinedPool` provides separate submit and wait calls. The loop
below assumes `frames` yields prepared byte vectors and `consume` handles
each output vector. Wait for the oldest result before reusing its slot.
Drain the queue after the last input, even for a short stream.

```rust
use std::collections::VecDeque;
use yscv_kernels::{NpuCoreMask, RknnInferenceHandle, RknnPipelinedPool};

let pool = RknnPipelinedPool::new(
    &model,
    &[NpuCoreMask::Core0, NpuCoreMask::Core1, NpuCoreMask::Core2],
)?;

let mut in_flight: VecDeque<RknnInferenceHandle> = VecDeque::new();
for frame in frames {
    if in_flight.len() == pool.slot_count() {
        let oldest = in_flight.pop_front().ok_or("missing inference handle")?;
        consume(pool.wait(oldest)?);
    }
    in_flight.push_back(pool.submit(&[("images", &frame)])?);
}
while let Some(handle) = in_flight.pop_front() {
    consume(pool.wait(handle)?);
}
```

### Camera buffers and DMA-BUF

A [V4L2 frame guard](../crates/yscv-video/src/v4l2.rs) holds the dequeued
buffer until the guard is dropped. Dropping it lets the camera reuse the
memory. A saved buffer index or file descriptor alone cannot preserve the
frame. For a first integration, convert or copy the pixels into an owned
model input while the guard is live, then release the frame.

Direct sharing requires compatible pixel format, stride, dimensions and
synchronization. [`RknnBackend::wrap_fd`](../crates/yscv-kernels/src/rknn/backend.rs)
is unsafe. A device-specific integration must keep the descriptor and
mapping valid, prevent writes by the camera during the entire read and
complete all device access before requeuing. Use the copying path if
the integration cannot guarantee that lifetime.

### SRAM for hot tensors

If the runtime exposes SRAM, check `rknn.mem_size()?` for
`internal_bytes` and `sram_free_bytes`. Use `alloc_sram` and
`bind_internal_mem` only when the complete required buffer fits.
Keep bound memory alive until the context has finished using it.
Handle allocation failures even after checking the reported capacity.

### Async pipeline (overlapped execution)

After binding inputs and outputs, overlap CPU work with a device request.

```rust
let frame_id = 42;
let handle = rknn.run_async_bound(frame_id, /*deadline_ms=*/ 5)?;
// … do CPU work while NPU runs …
let outputs = rknn.wait(handle)?;
```

Call `wait` explicitly before reusing buffers. Dropping `AsyncFrame`
discards the result and emits a warning in debug builds. Its destructor
does not wait for the NPU.

### Performance profiling

Load the model with `RknnBackend::load_with_perf()` to arm the SDK's
per-op timer, then read back structured results:

```rust
let rknn = RknnBackend::load_with_perf(&bytes)?;
rknn.run(&[&rgb])?;
let perf = rknn.perf_detail()?;
for op in &perf.per_op {
    println!("{:>4}us  {}", op.duration_us, op.op_name);
}
println!("total: {}us", perf.total_us);
```

### Core allocation strategies

| Workload                                | Mask suggestion            |
|-----------------------------------------|----------------------------|
| Single stream, lowest latency           | `Core0`                    |
| Two independent streams                 | `Core0` + `Core1`          |
| Detect + ReID + classify pipeline       | one core per stage         |
| Batched throughput                      | `set_batch_core_num(3)` on a compatible runtime |

### External media buffers

`RknnBackend::wrap_mb_blk` expects a valid block from a compatible external
media runtime. Keep its owner alive throughout device access and verify
the tensor layout. [`yscv-video-mpp`](../crates/yscv-video-mpp/README.md)
provides H.264 encoding from NV12 DMA-BUF input. It does not supply a
decoder or these media block handles.

### Dynamic-shape matmul (LLM batching, attention)

`RknnMatmul` runs as an independent NPU unit (parallel to conv graph).
For LLMs where M (batch tokens) varies per call, use the dynamic variant:

```rust
use yscv_kernels::{RknnMatmul, RknnMatmulShape, RknnMatmulType};

let shapes = [
    RknnMatmulShape { m: 1,   k: 4096, n: 4096 },  // single-token decode
    RknnMatmulShape { m: 16,  k: 4096, n: 4096 },  // small batch
    RknnMatmulShape { m: 256, k: 4096, n: 4096 },  // prefill
];
let mm = RknnMatmul::new_dynamic(&shapes, RknnMatmulType::Float16MmInt4ToFloat16)?;

mm.set_shape(shapes[0])?;          // switch to M=1 for next decode step
mm.bind_a(&q_mem)?;                // bind inputs (zero-copy)
mm.bind_b(&w_mem)?;
mm.bind_c(&out_mem)?;
mm.run()?;
```

Inspect quant params at runtime (useful to verify calibration applied):

```rust
let q = mm.quant_params()?;
println!("scale[0..4] = {:?}, zp[0..4] = {:?}", &q.scale[..4.min(q.scale.len())], &q.zero_point[..4.min(q.zero_point.len())]);
```

### Custom operators with Rust callbacks

See [the callback interfaces](../crates/yscv-kernels/src/rknn/custom_op.rs)
for `CustomOpHandler`, `CustomOpContext` and `CustomOpTensor`. Register
a CPU handler using `CustomOp::cpu(name).with_handler(handler)` and
`register_custom_ops`. Retain the registration throughout inference.

Check the input and output count, element type, layout and byte sizes
before accessing buffers. Limit views to the callback lifetime and
respect the mapping and aliasing requirements of the runtime. A device
with the mini runtime may lack the required custom operator functions.

### On-device ONNX → RKNN compilation (limitations)

The [YSCV conversion helper](../crates/yscv-kernels/src/rknn/compile.rs)
accepts an optional calibration dataset. For target selection, input
normalization or per-op precision settings, convert on the host. Adapt
this example to your model and toolkit version.

```python
from rknn.api import RKNN
rknn = RKNN()
rknn.config(target_platform='rk3588', mean_values=[[0,0,0]],
            std_values=[[255,255,255]], quantized_dtype='w8a8')
rknn.load_onnx(model='yolov8n.onnx')
rknn.build(do_quantization=True, dataset='./calibration.txt')
rknn.export_rknn('./yolov8n.rknn')  # ship this to device
```

The on-device path supports two modes only:

- **fp16 conversion** — `RknnCompileConfig::default()`; no calibration:
  ```rust
  let bytes = compile_onnx_to_rknn(&onnx, &RknnCompileConfig::default())?;
  ```
- **int8 post-training quantization** — supply a calibration `.txt` file
  listing one preprocessed image path per line:
  ```rust
  let cfg = RknnCompileConfig {
      dataset_path: Some("./calibration.txt".into()),
  };
  let bytes = compile_onnx_to_rknn(&onnx, &cfg)?;
  ```

For every other configuration knob (target SoC, mean/std, asymmetric
quant, per-channel groups, op skips), compile on the host with toolkit2
and deploy the resulting `.rknn` file. Use the `cache_path` argument of
[`load_onnx_as_rknn`](../crates/yscv-kernels/src/rknn/compile.rs) to keep
a fresh `.rknn` cached locally across runs.
