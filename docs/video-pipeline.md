# Video I/O

`yscv-video` provides container readers, decoders, cameras and frame
delivery. Enable features on `yscv-video` itself. For hardware H.264
encoding from NV12 DMA-BUF on Rockchip Linux, use the independent
[`yscv-video-mpp` crate](../crates/yscv-video-mpp/README.md).

## Read an MP4 file

```rust
use std::path::Path;
use yscv_video::Mp4VideoReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut reader = Mp4VideoReader::open(Path::new("input.mp4"))?;
    println!("{:?} with {} samples", reader.codec(), reader.nal_count());
    while let Some(frame) = reader.next_frame()? {
        println!("{}x{} at {} µs", frame.width, frame.height, frame.timestamp_us);
    }
    Ok(())
}
```

`Ok(None)` signals end of stream. Propagate decoding errors separately so
a failed frame cannot be mistaken for a complete file. For each decoded
frame, `rgb8_data` contains interleaved RGB bytes. Check `bit_depth` and
`rgb16_data` before choosing a higher-precision path.

## Codec coverage

Container support, bitstream parsing and frame reconstruction are distinct.
Check the [tested codec combinations](../crates/yscv-video/README.md#capabilities)
before relying on a particular stream.

| Stream | What to verify |
|---|---|
| H.264 | Profile, interlacing, bit depth, chroma and reference structure. High 10 coverage includes progressive 4:2:0 using flat scaling lists. |
| HEVC | Review the Main and Main 10 reference cases. Other streams can exercise experimental reconstruction. |
| AV1 | Explicit software decoding covers selected lossless key frames. Automatic AV1 decoding requires NVDEC. |

## Hardware decode

Use [the platform feature table](feature-flags.md) to choose a backend.
`Mp4VideoReader::open_hw` requests hardware decoding. H.264 and HEVC can
fall back to software. For lower-level packet handling, inspect
`HwVideoDecoder::backend()` or `is_hardware()` before recording hardware
benchmark results. Include the cost of the output format the application uses.

## Cameras and frame delivery

The [camera example](feature-flags.md#camera-capture--native-camera)
shows how to open a device and read an RGB frame. Choose the frame
delivery policy based on the workload. Use sequential reads when every
frame matters. A latest-frame channel lets slower readers skip intermediate
frames. See [byte surfaces and frame delivery](../crates/yscv-video/README.md#direct-composition-and-frame-delivery)
for stride handling, independent readers and deadlines.

## Verification

```sh
cargo test --locked -p yscv-video
cargo run --release --example bench_video_decode -- input.mp4
```

The [hardware reference tests](../crates/yscv-video/README.md#tests)
require a suitable device. The [fuzz targets](../fuzz/README.md) include
H.264, HEVC and MKV parsers.
