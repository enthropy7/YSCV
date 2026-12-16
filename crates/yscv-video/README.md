# yscv-video

Decode video, read MP4/MKV containers and capture camera frames.
Software decoding runs in Rust without FFmpeg. Hardware backends use
platform libraries and drivers.

```no_run
use std::path::Path;
use yscv_video::Mp4VideoReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut reader = Mp4VideoReader::open(Path::new("video.mp4"))?;
    while let Some(frame) = reader.next_frame()? {
        println!("{}x{} at {} µs", frame.width, frame.height, frame.timestamp_us);
    }
    Ok(())
}
```

## Capabilities

| Feature | Details |
|---------|---------|
| **H.264 decode** | Reference-tested software I/P/B decoding at 8 bits and progressive High 10 |
| **HEVC decode** | Reference-tested software decoding for Main and Main 10 IDRs and selected P/B pictures |
| **AV1 decode** | Reference-tested NVDEC Main 8/10-bit on RTX 4090 and software reconstruction of monochrome and color lossless key frames |
| **MP4 parse** | Streaming moov-only reader, O(1) memory per frame |
| **MKV parse** | EBML demuxer with frame index |
| **HW decode** | VideoToolbox (macOS), VA-API (Linux), NVDEC (NVIDIA) |
| **Camera** | Live capture via Nokhwa (optional) |
| **Audio** | AAC/ALAC/Opus/Vorbis/MP3/FLAC codec detection |
| **Color** | YUV420→RGB8 with NEON/SSE2 SIMD |
| **Composition** | Checked byte surfaces: RGB8, BGRA8, little-endian RGB565; clipped rectangles; cached nearest-neighbor scaling fused with conversion |
| **Frame broadcast** | One retained frame, independent readers, shared pixel buffers, capture timestamps, bounded waits and close notification |

MP4 selects its codec, configuration and samples from the first video track.
For AV1, `open_hw` reports hardware errors and keeps hardware decoding on rewind.
Use `open` to select the software path.
Software AV1 has pixel parity tests for lossless monochrome and 4:2:0, 4:2:2,
and 4:4:4 key frames across Main, High, and Professional profiles at 8, 10,
and 12 bits. It handles 64×64 and 128×128 superblocks, regular and reduced
still-picture headers, multiple tiles, chroma-from-luma prediction,
screen-content palettes, and intra block copy. RGB output honors full or
limited range and the common BT.601, BT.709, BT.2020 non-constant luminance,
and full-range identity matrices. RGB16 preserves the native sample precision.
The software decoder reports an error for unsupported frames, including
lossy frames, inter frames, and streams with segmentation, super-resolution,
or film grain.
Tracks that change sample descriptions during playback return an error at open.
MP4 frames carry presentation timestamps in microseconds. The reader accounts
for composition offsets and the start of the first media edit. The reader returns
software HEVC and VA-API H.264 or HEVC frames in presentation order. HEVC
crops its output to the SPS conformance window. MKV video packets
come from the first numbered video track, with AAC metadata available separately.
For H.264 and HEVC, `Mp4VideoReader::open_hw` uses software if the selected
backend fails before returning a frame. When both Linux backends are enabled, it prefers an initialized
NVDEC decoder. AV1 tracks can initialize decoding from configuration OBUs in
the MP4 sample entry.

<!-- @enthropy7, 2026-12-16: describe decoder color and crop handling. -->
Software H.264 reads the signal range and matrix from the active SPS.
For 8-bit 4:2:0 and 4:2:2, the decoder selects AVX2, NEON or the baseline
implementation at runtime. All three use the same fixed-point coefficients
and process the visible pixels at the end of each row.
The default is limited range with BT.601 coefficients. RGB conversion also
supports BT.709, FCC, SMPTE 240M and BT.2020 non-constant luminance.
Other matrix codes use BT.601. The decoder applies the visible crop before
conversion. Standalone YUV conversion functions have no stream metadata and
keep their documented coefficients. High 10 stores RGB16 samples in the
upper ten bits and derives RGB8 from the high byte.

`H264Decoder::decode` accepts Annex B input and returns at most one
display-ready frame per call. If a buffer contains several pictures,
the decoder keeps additional frames for later calls. Call `flush()` at
the end of the stream to retrieve all remaining frames in display order.

Software H.264 High 10 supports progressive 4:2:0 I/P/B pictures with flat
scaling lists, equal Cb and Cr QP offsets, POC 0 or 2, and raster-ordered slices
of the same type within a picture. The decoder preserves 10-bit samples through
fractional motion compensation, weighted prediction, transforms and deblocking.
It provides RGB8 and RGB16 in display order. CABAC supports 4×4 and 8×8
transforms. CAVLC uses 4×4 transforms. Inter prediction uses short-term references.

Software HEVC has pixel parity tests for 4:2:0 Main and Main 10 IDRs with one
independent slice, 16×16 through 64×64 CTUs, split coding and transform trees,
adaptive quantization groups, and luma and chroma deblocking and SAO. The
software decoder reads WPP rows and uniform or explicit tile grids in separate
streams. The tested streams use flat scaling and include 4×4 transform skip.
Software parity tests also cover single-slice P/B pictures with short-term
reference sets from the SPS or slice header, weighted luma and chroma
prediction, and full-size, rectangular and asymmetric inter prediction units.
The MP4 reader and Annex B decoder support independent slices and dependent
segments at CTU boundaries in single-tile pictures. Independent slices share
reference lists and deblocking offsets. Dependent segments inherit the
enclosing slice header. Deblocking and SAO honor cross-slice filtering flags.
Pictures signaled as sub-layer non-reference can be used by higher temporal
sublayers. Motion compensation uses quarter-pel luma and eighth-pel chroma
interpolation. This path supports multiple short- and long-term references and
spatial, temporal, combined and zero-motion merge candidates. Open GOPs can
retain references across CRA pictures. When starting at a CRA, the reader omits
associated RASL pictures that depend on earlier pictures. The decoder returns
RGB8 with the source bit depth. Other HEVC streams still use experimental
reconstruction.

VA-API supports progressive 4:2:0 video. H.264 uses 8-bit samples, short-term
references and flat scaling matrices. HEVC Main and Main 10 support I/P/B
pictures, explicit short-term references, weighted prediction, temporal
sublayers, WPP, uniform and explicit tile grids, and dependent slice segments.
Custom scaling matrices and SPS reference sets require another backend. Main 10
reports the source bit depth and returns RGB8 converted from the P010 surface.

## Direct composition and frame delivery

`surface::SurfaceMut` borrows a caller-owned byte buffer with an explicit stride
and format. `NearestRgb8` caches sampling offsets and copies repeated rows; blits
allocate nothing. Contiguous RGB8-to-BGRA8 rows use runtime-dispatched SSSE3 or
NEON (AArch64 and ARMv7 with `neon-v7`), with a scalar fallback. Arbitrary scaling
uses a fused scalar gather; no intermediate image or worker threads are needed.
Invalid dimensions, overflow, short strides and truncated input return `VideoError`
before any pixels are written. Padding and clipped-out pixels remain untouched.

```rust
use yscv_video::surface::{NearestRgb8, SurfaceFormat, SurfaceMut};

let rgb = vec![128; 320 * 240 * 3];
let mut output = vec![0; 640 * 480 * 4];
let plan = NearestRgb8::new(320, 240, 640, 480)?; // reuse across frames
let mut surface = SurfaceMut::new(&mut output, 640, 480, 640 * 4, SurfaceFormat::Bgra8)?;
plan.blit(&rgb, &mut surface, 0, 0)?;
surface.draw_rect(10, 20, 80, 60, 2, (255, 0, 0));
# Ok::<(), yscv_video::VideoError>(())
```

`latest_frame::FrameSender<T>` publishes `Arc<T>` payloads with dimensions and a
producer-supplied `Instant`. Each subscriber independently receives the newest
unread frame; slow readers skip intermediate frames without blocking publication
on a full queue. Publishing and receiving allocate no pixel storage. Dimensions
and pixel layout are the producer's responsibility. Dropping all sender handles,
or explicitly closing the channel, wakes readers; the final unread frame can still
be received once. Timeouts retain one deadline across spurious wakeups.

```rust
use std::{sync::Arc, time::{Duration, Instant}};
use yscv_video::latest_frame::FrameSender;

let sender = FrameSender::new();
let mut preview = sender.subscribe();
let mut recorder = sender.subscribe();
sender.publish(Arc::new(vec![0u8; 320 * 240 * 3]), 320, 240, Instant::now())?;
let a = preview.recv_timeout(Duration::from_millis(100))?;
let b = recorder.recv()?;
assert!(Arc::ptr_eq(&a.data, &b.data));
sender.close();
# Ok::<(), yscv_video::latest_frame::FrameChannelError>(())
```

Run `cargo bench -p yscv-video --bench surface` for the cached-index baseline
comparison, and `--bench latest_frame` for publication to two consumers.

## Errors

Every fallible call returns `VideoError`. Its variants carry typed fields
instead of pre-rendered text, so a caller can branch on the kind of failure:

| Variant | Raised when |
|---------|-------------|
| `Truncated`, `OutOfBounds` | input ends before a NAL, OBU, JPEG segment, EBML element or MP4 box is complete |
| `Missing` | a required element never arrived (SPS before a slice, `moov` box, SOF0) |
| `Malformed`, `FieldOutOfRange { field, value }` | a syntax element is invalid or outside its spec range |
| `InvalidDimensions`, `BufferTooSmall`, `FileTooLarge` | sizes that cannot be decoded or held in memory |
| `UnsupportedCodec`, `HwDecode { backend, op, status }` | a hardware backend refused the codec or a call returned a non-zero status |
| `Io { op, path, source }` | file, device, `ioctl` or `mmap` failures, with the OS error as `source` |
| `Camera`, `CameraFallback` | `nokhwa` capture failures (feature `native-camera`) |
| `Unavailable`, `DecodePanicked`, `MavlinkCrcMismatch` | a stream or worker is not ready, a decoder panicked, a MAVLink frame failed its CRC |

## Features

The default build includes `neon-v7`. For 32-bit ARM with stable Rust,
disable default features. Enable optional features on `yscv-video` as needed.

| Task | Features |
|---|---|
| Live camera capture | `native-camera` |
| Hardware decoding | `videotoolbox`, `vaapi`, `nvdec` |
| Windows Media Foundation with software fallback | `media-foundation` |
| Rockchip raster acceleration | `rga` |
| Linux display output | `drm` |

Select a platform feature and use `Mp4VideoReader::open_hw`. The empty
`hw-decode` feature alone enables no backend. Inspect `hw_backend()` to
check which decoder opened.

Hardware H.264 encoding via Rockchip MPP is available separately in
`yscv-video-mpp` with the `mpp` feature.

## Tests

```sh
cargo test -p yscv-video
cargo test -p yscv-video --features native-camera --lib
```

Software HEVC reference checks run with the default test suite. Run the
hardware reference checks on Linux with a VA-API render node.

```sh
cargo test -p yscv-video --features vaapi --test h264_integration \
  vaapi_h264_high_b_frames_match_ffmpeg -- --ignored
cargo test -p yscv-video --features vaapi --test hevc_integration \
  vaapi_hevc_ -- --ignored
```
