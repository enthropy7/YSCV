# yscv-detect

Object detection pipeline: YOLOv8/v11 decoding, NMS, heatmap detection, ROI pooling, and anchor generation.

The example keeps the higher-scoring box when two detections overlap.

```rust
use yscv_detect::{BoundingBox, Detection, non_max_suppression};

let bbox = BoundingBox { x1: 0.0, y1: 0.0, x2: 40.0, y2: 20.0 };
let candidates = [
    Detection { bbox, score: 0.6, class_id: 0 },
    Detection { bbox, score: 0.9, class_id: 0 },
];
let kept = non_max_suppression(&candidates, 0.5, 100);
assert_eq!(kept, vec![candidates[1]]);
```

## Features

- **YOLO decoding**: YOLOv8 and YOLOv11 output tensor parsing with letterbox preprocessing
- **NMS**: standard, soft-NMS, batched (class-aware), with early exit optimization
- **Heatmap detection**: keypoint-based detection with local maxima suppression
- **ROI ops**: ROI pooling and bilinear ROI align
- **Anchors**: multi-scale anchor generation for SSD/Faster R-CNN
- **Scratch buffers**: zero-alloc detection with reusable scratch objects

## ONNX integration

Enable `onnx` for `detect_yolov8_from_rgb` and `detect_yolov8_onnx`.
The RGB helper takes interleaved f32 values in `[0, 1]`, with height
before width. It applies letterboxing and converts the input to NCHW.
For raw model outputs, use `decode_yolov8_output` or `decode_yolov11_output`.

```sh
cargo test -p yscv-detect --features onnx
```
