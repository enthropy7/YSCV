# YSCV Cookbook

Run Cargo commands from a checkout of `main`. Rust fragments without a
`main` function assume the imports and values described in their section.

## Table of Contents

1. [Installation](#installation)
2. [Image Processing](#image-processing)
3. [ONNX Inference (CPU)](#onnx-inference-cpu)
4. [ONNX Inference (GPU / Metal)](#onnx-inference-gpu--metal)
5. [YOLO Object Detection](#yolo-object-detection)
6. [Preprocessing](#preprocessing)
7. [Video Processing](#video-processing)
8. [Cross-Compilation and Deployment](#cross-compilation-and-deployment)
9. [Feature Flags Reference](#feature-flags-reference)
10. [INT4 Quantization](#int4-quantization)
11. [LLM Text Generation](#llm-text-generation)
12. [AV1 Video Decode](#av1-video-decode)
13. [Benchmarking](#benchmarking)
14. [Edge Pipeline](#edge-pipeline)
15. [Rockchip NPU (RKNN)](#rockchip-npu-rknn)

---

## Installation

Use the crates imported by each example. For a checkout of `main`,
see [Getting started](getting-started.md) and the [feature guide](feature-flags.md).
For example, the image recipe needs only this dependency.

```toml
[dependencies]
yscv-imgproc = { git = "https://github.com/enthropy7/YSCV", branch = "main" }
```

---

## Image Processing

### Load, process, save

```rust
use yscv_imgproc::{self as imgproc, imread, imwrite, rgb_to_grayscale};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load any JPEG/PNG
    let img = imread("photo.jpg")?;
    println!("Size: {}x{}", img.shape()[1], img.shape()[0]); // WxH

    // Grayscale
    let gray = rgb_to_grayscale(&img)?;
    imwrite("gray.png", &gray)?;

    // Gaussian blur
    let blurred = imgproc::gaussian_blur_3x3(&gray)?;
    imwrite("blurred.png", &blurred)?;

    // Edge detection
    let edges = imgproc::canny(&blurred, 0.1, 0.3)?;
    imwrite("edges.png", &edges)?;

    // Binary threshold
    let binary = imgproc::threshold_binary(&gray, 0.5, 1.0)?;
    imwrite("binary.png", &binary)?;

    Ok(())
}
```

```bash
cargo run --example image_processing -- photo.jpg ./output/
```

### Resize

```rust
use yscv_imgproc::{imread, imwrite, resize_bilinear, resize_nearest};

let img = imread("photo.jpg")?;
// Both functions take height before width for a 320 × 240 image.
let small = resize_bilinear(&img, 240, 320)?;
let fast = resize_nearest(&img, 240, 320)?;
imwrite("small.png", &small)?;
```

### Morphological operations

```rust
use yscv_imgproc::{dilate_3x3, erode_3x3, rgb_to_grayscale, imread};

let img = imread("photo.jpg")?;
let gray = rgb_to_grayscale(&img)?;
let dilated = dilate_3x3(&gray)?;
let eroded = erode_3x3(&gray)?;
```

---

## ONNX Inference (CPU)

Use a model with a single input named `images`. For other signatures,
see the [ONNX guide](onnx-inference.md).

```rust
use yscv_onnx::{OnnxLoader, OnnxRunner};
use yscv_tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Step 1: Decode and compile the ONNX model
    let executable = OnnxLoader::load("model.onnx").build()?;

    // Step 2: Create input tensor (match your model's expected shape)
    let input = Tensor::from_vec(
        vec![1, 3, 640, 640],                    // [batch, channels, height, width]
        vec![0.5f32; 1 * 3 * 640 * 640],        // dummy data
    )?;

    // Step 3: Run inference
    let runner = OnnxRunner::new(&executable)?;
    let outputs = runner.run(&[("images", &input)])?;

    // Step 4: Read results
    for (name, tensor) in &outputs {
        println!("{}: shape={:?}", name, tensor.shape());
    }

    Ok(())
}
```

## ONNX Inference (GPU / Metal)

| Use case | Suggested path | Example |
|---|---|---|
| One prediction on a supported adapter | `run_onnx_model_gpu` | [One inference](gpu-backend-guide.md#one-inference) |
| Several frames on the same GPU | Reuse the device, execution plan and weight cache | [Cached inference](gpu-backend-guide.md#reuse-a-device-and-weights) |
| Single fixed-shape input with f16 | Compile and reuse a GPU plan | [Compiled plans](gpu-backend-guide.md#compiled-plans) |
| Apple Silicon | Compile MPSGraph using sample tensors | [Synchronous and pipelined inference](mpsgraph-guide.md) |

```sh
cargo run --release --features gpu --example bench_gpu -- model.onnx
cargo run --release --features metal-backend --example bench_mpsgraph -- model.onnx 50
```

The second command requires macOS. Check output parity with the CPU
reference before measuring sustained throughput.

## YOLO Object Detection

Start with a YOLOv8 ONNX export. The example also has a YOLO11 decoder.
Check the [known layout mismatch](troubleshooting.md#onnx-tensor-layout-mismatch)
if a YOLO11 model fails with optimization enabled.

### Get a model

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx    # YOLOv8 nano
yolo export model=yolo11n.pt format=onnx    # YOLO11 nano
```

### Run detection

The [YOLO example](../examples/src/yolo_detect.rs) combines
`yscv-imgproc`, `yscv-onnx` and `yscv-detect`. It applies letterboxing,
converts HWC to NCHW and maps detections to the original image size.
For shape mismatches, see [troubleshooting](troubleshooting.md#onnx-tensor-layout-mismatch).

```bash
cargo run --example yolo_detect -- yolov8n.onnx photo.jpg
```

The example selects a decoder based on output shape. Different exports
can share the same output layout.

### Check the detection contract

Verify the exported input shape and output layout, class count, label
order and whether the model already includes NMS. Compare boxes on the
same image before tuning confidence thresholds. Keep the letterbox scale
and offsets so boxes can be mapped to the original image.

## Preprocessing

For models that use ImageNet preprocessing, resize the shorter side to 256,
center-crop to 224 × 224, normalize and convert to CHW in one call.

```rust
use yscv_imgproc::{imagenet_preprocess, imread};

let image = imread("photo.jpg")?;
let chw = imagenet_preprocess(&image)?;
```

For YOLO, use `yscv_detect::letterbox_preprocess` as shown in the
[detection example](../examples/src/yolo_detect.rs).

## Video Processing

### Decode MP4 frames (H.264 / HEVC / AV1)

The reader selects a decoder from the MP4 container. Check the
[codec coverage](../crates/yscv-video/README.md) for the stream's
profile, bit depth and chroma format.

```rust
use yscv_video::Mp4VideoReader;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut reader = Mp4VideoReader::open(Path::new("video.mp4"))?;
    println!("NALs: {}, Codec: {:?}", reader.nal_count(), reader.codec());

    let mut frame_count = 0;
    while let Some(frame) = reader.next_frame()? {
        println!("Frame {}: {}x{} keyframe={}", frame_count, frame.width, frame.height, frame.keyframe);
        // frame.rgb8_data is Vec<u8> (RGB8, width * height * 3 bytes)
        frame_count += 1;
    }
    println!("Total: {frame_count} frames decoded");
    Ok(())
}
```

Measure decoding on your own file with the [decode benchmark](../examples/src/bench_video_decode.rs).

```sh
cargo run --release --example bench_video_decode -- video.mp4
```

### Camera capture

Enable [`native-camera`](feature-flags.md#camera-capture--native-camera)
and open a `CameraFrameSource` using a `CameraConfig`. For stored files,
prefer `Mp4VideoReader` so camera dependencies stay optional.

## Cross-Compilation and Deployment

Use `cargo check` to verify Rust code against a target. To link a runnable
program, install a compatible linker and any native dependencies for
the target, then build the specific application or example.

```sh
rustup target add aarch64-unknown-linux-gnu
cargo check --target aarch64-unknown-linux-gnu -p yscv
cargo build --release --target aarch64-unknown-linux-gnu --example yolo_detect
```

The example binary is under `target/aarch64-unknown-linux-gnu/release/examples/`.
Keep the target CPU generic for mixed Linux fleets. Runtime dispatch
selects available CPU instructions. Check the shared libraries on the
target, especially for BLAS, video acceleration and NPU deployments.
See [edge deployment](edge-deployment.md) for Rockchip.

## Feature Flags Reference

Set features on the [crate that provides them](feature-flags.md).
In a workspace command you can qualify a feature with its package.

```sh
cargo check -p yscv-onnx --features gpu
cargo check -p yscv-detect --features onnx
cargo check -p yscv-video-mpp --features mpp
```

## INT4 Quantization

Quantize an ONNX model's weights to INT4 for reduced memory and faster inference on LLM-style models:

```rust
use yscv_onnx::{OnnxLoader, quantize_weights_int4, save_onnx_model_to_file};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Decode the original FP32 source model
    let mut model = OnnxLoader::load("llama-7b.onnx").decode()?;
    println!("Original initializers: {}", model.initializers.len());

    // Quantize all weight tensors to INT4 (per-channel)
    // This inserts DequantizeLinear nodes automatically
    quantize_weights_int4(&mut model)?;

    // Save the quantized model
    save_onnx_model_to_file(&model, std::path::Path::new("llama-7b-int4.onnx"))?;
    println!("Quantized model saved");

    Ok(())
}
```

INT4 quantization maps each weight channel to [-8, 7] with per-channel scale and zero-point. During inference, the DequantizeLinear nodes unpack values back to f32. Typical model size reduction: 4x compared to FP32.

---

## LLM Text Generation

Use [the decoder benchmark](../apps/llm-bench/README.md) for model
preparation, tokenizer inputs and separate prefill and decode measurements.
The `generate` callback receives the token sequence and expects all logits
flattened in sequence order. A model that returns only last-token logits
needs a compatible decoding loop.

```sh
cargo run -p yscv-llm-bench --bin inspect -- model.onnx
cargo run --release -p yscv-llm-bench --bin yscv-llm-bench -- --model model.onnx --input-ids prompt.json --max-tokens 64 --warmup 2
```

Use the tokenizer for the exact model revision. For comparisons, keep the
prompt, thread count and generated-token budget fixed.

## AV1 Video Decode

The explicit software decoder supports a subset of lossless AV1 key
frames. Automatic AV1 decoding requires NVDEC. Do not assume a parsed
container implies every contained frame can be decoded. See
[video I/O](video-pipeline.md) for error handling and tested formats.

## Benchmarking

### Run all benchmarks

```bash
# CPU tensor/kernel benchmarks
cargo run -p yscv-bench --release

# YOLO CPU + GPU benchmark
cargo run --release --example bench_gpu --features gpu -- model.onnx

# Metal-native YOLO benchmark (macOS)
cargo run --release --example bench_metal_yolo --features metal-backend

# Metal conv kernel isolation
cargo run --release --example bench_metal_conv --features metal-backend

# H.264 video decode benchmark
cargo run --release --example bench_video_decode -- video.mp4

# Criterion micro-benchmarks (per crate)
cargo bench -p yscv-kernels
cargo bench -p yscv-imgproc
cargo bench -p yscv-tensor
```

### Compare against Python frameworks

```bash
python benchmarks/python/bench_tensor.py    # vs NumPy
python benchmarks/python/bench_kernels.py   # vs PyTorch
python benchmarks/python/bench_opencv.py    # vs OpenCV
```

For recorded results, metadata and measurement limitations, see
[the benchmark archive](performance-benchmarks.md).

## Edge Pipeline

Real-time camera-to-encoded-video pipeline using `FramePipeline` (lock-free ring buffer),
V4L2 capture, YUV/RGB conversion, detection overlay, telemetry OSD, and H.264 encoding.

### FramePipeline creation and usage

```rust
use yscv_video::{FramePipeline, run_pipeline, SlotMut, SlotRef};

// 4-slot ring buffer, each slot holds 320*240*3 bytes (RGB8)
let pipeline = FramePipeline::new(4, 320 * 240 * 3);

run_pipeline(
    &pipeline,
    // Stage 1: Capture
    |slot: &mut SlotMut<'_>| {
        slot.set_width(320);
        slot.set_height(240);
        slot.set_pixel_format(2); // RGB8
        // Fill slot.data_mut() with frame pixels...
        true // return false to stop
    },
    // Stage 2: Process (inference)
    |slot: &mut SlotMut<'_>| {
        // Run detection, write results to slot.detections_mut()
    },
    // Stage 3: Output (overlay + encode)
    |slot: &SlotRef<'_>| {
        let _data = slot.data();
        let _dets = slot.detections();
        // Overlay, encode, write...
    },
    100, // max frames
);
```

### V4L2 camera capture (Linux)

```rust
#[cfg(target_os = "linux")]
{
    use yscv_video::{V4l2Camera, V4l2PixelFormat};

    let mut cam = V4l2Camera::open("/dev/video0", 640, 480, V4l2PixelFormat::Yuyv)
        .expect("open camera");
    cam.start_streaming().expect("start streaming");

    // Capture a frame (zero-copy reference to mmap'd kernel buffer)
    let yuyv_data = cam.capture_frame().expect("capture frame");
    // Convert YUYV to RGB8...
}
```

### YUV to RGB conversion

```rust
use yscv_video::{yuv420_to_rgb8, yuyv_to_rgb8};

// YUV420 planar -> RGB8
let y = vec![128u8; 640 * 480];
let u = vec![128u8; 320 * 240];
let v = vec![128u8; 320 * 240];
let rgb = yuv420_to_rgb8(&y, &u, &v, 640, 480).expect("convert");

// YUYV (V4L2 camera output) -> RGB8
let yuyv = vec![128u8; 640 * 480 * 2];
let mut rgb_out = vec![0u8; 640 * 480 * 3];
yuyv_to_rgb8(&yuyv, 640, 480, &mut rgb_out).expect("convert");
```

### Detection overlay

```rust
use yscv_video::overlay_detections;

let mut frame = vec![0u8; 640 * 480 * 3]; // RGB8
let detections = vec![
    (100.0, 50.0, 80.0, 120.0, 0.95, "person"),  // x, y, w, h, confidence, label
    (300.0, 200.0, 60.0, 60.0, 0.87, "car"),
];
overlay_detections(&mut frame, 640, 480, &detections);
```

### H.264 encoding

```rust
use yscv_video::{H264Encoder, h264_encoder::rgb8_to_yuv420};

let width = 320;
let height = 240;
let mut encoder = H264Encoder::new(width as u32, height as u32, 26); // QP=26

let rgb_frame = vec![128u8; width * height * 3];
let yuv = rgb8_to_yuv420(&rgb_frame, width, height);
let nal_data = encoder.encode_frame(&yuv);
// nal_data contains Annex B NAL units (SPS + PPS + IDR slice)
assert!(nal_data.starts_with(&[0x00, 0x00, 0x00, 0x01]));
```

### MAVLink telemetry parsing

```rust
use yscv_video::{
    MavlinkParser, TelemetryData, TelemetryUpdate,
    telemetry_from_mavlink, apply_telemetry_update,
};

let mut parser = MavlinkParser::new();
let mut telemetry = TelemetryData {
    battery_voltage: 12.6,
    battery_current: 0.0,
    altitude_m: 0.0,
    speed_ms: 0.0,
    lat: 0.0,
    lon: 0.0,
    heading_deg: 0.0,
    ai_detections: 0,
};

// Feed raw bytes from a serial port
let raw_bytes: &[u8] = &[]; // from serial read
let messages = parser.feed(raw_bytes);
for msg in &messages {
    if let Some(update) = telemetry_from_mavlink(msg) {
        apply_telemetry_update(&mut telemetry, &update);
    }
}
```

On Linux, use the built-in serial port reader:

```rust
#[cfg(target_os = "linux")]
{
    use yscv_video::MavlinkSerial;

    let mut mav = MavlinkSerial::open("/dev/ttyUSB0", 115200).expect("open serial");
    let messages = mav.read_messages().expect("read");
    // Process messages...
}
```

### Telemetry OSD overlay

```rust
use yscv_video::{TelemetryData, overlay_telemetry};

let mut frame = vec![0u8; 640 * 480 * 3];
let telemetry = TelemetryData {
    battery_voltage: 12.4,
    battery_current: 1.2,
    altitude_m: 45.0,
    speed_ms: 5.3,
    lat: 55.7558,
    lon: 37.6173,
    heading_deg: 127.0,
    ai_detections: 3,
};
overlay_telemetry(&mut frame, 640, 480, &telemetry);
```

### Full pipeline example

Run the complete edge deployment example:

```bash
# Synthetic test frames (all platforms)
cargo run --example edge_pipeline

# Real V4L2 camera (Linux)
cargo run --example edge_pipeline -- --camera /dev/video0

# Save encoded H.264 output
cargo run --example edge_pipeline -- --output out.h264 --frames 300

# With MAVLink telemetry (Linux, serial port)
cargo run --example edge_pipeline -- --camera /dev/video0 --serial /dev/ttyUSB0 --output out.h264

# Custom resolution
cargo run --example edge_pipeline -- --width 640 --height 480 --frames 60
```

The pipeline runs three stages on separate OS threads with zero per-frame allocations.
Throughput depends on frame size, the detector model, and the host; the ring-buffer pipeline itself (capture + overlay + H.264 encode, excluding model inference) adds little per-frame overhead.

---

## Rockchip NPU (RKNN)

Enable `rknn` on `yscv-kernels`. This example reads a converted single-input
model and a raw 640 × 640 RGB image with three interleaved uint8 channels.
Use a model converted for this shape, layout and preprocessing. JPEG and
PNG files need decoding and resizing before this step.

```toml
[dependencies]
yscv-kernels = { git = "https://github.com/enthropy7/YSCV", branch = "main", features = ["rknn"] }
```

```rust
use yscv_kernels::{RknnBackend, rknn_available};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if !rknn_available() {
        return Err("RKNN runtime unavailable".into());
    }
    let model = std::fs::read("yolov8n.rknn")?;
    let rgb = std::fs::read("image.rgb")?;
    if rgb.len() != 640 * 640 * 3 {
        return Err("expected one 640 x 640 RGB8 image".into());
    }
    let backend = RknnBackend::load(&model)?;
    let outputs = backend.run(&[&rgb])?;
    for tensor in outputs {
        println!("{:?}", tensor.shape());
    }
    Ok(())
}
```

Check each output against the original ONNX model with the same image.
For sustained throughput, use the [bounded submit/wait loop](edge-deployment.md#pipelined-inference).
The [deployment guide](edge-deployment.md) covers buffer ownership,
memory limits, profiling, custom operators and model conversion.
