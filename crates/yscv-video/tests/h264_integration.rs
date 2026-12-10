//! H.264 integration tests against committed test fixtures.
//!
//! Runs end-to-end through `Mp4VideoReader::open` → `next_frame()` against
//! pre-generated Constrained Baseline (CAVLC) clips at `tests/fixtures/h264/`.
//! The clips are encoded with deblocking disabled, so the decoder's
//! reconstruction can be compared *bit-exactly* against an ffmpeg-decoded YUV
//! reference (converted through the same YUV→RGB path the decoder uses). This
//! locks in the intra and inter (P-slice) decode paths — the issue #20
//! regression.

use std::path::PathBuf;
use yscv_video::{Mp4VideoReader, VideoCodec, parse_mp4_boxes, yuv420_to_rgb8};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/h264")
        .join(name)
}

#[test]
fn software_h264_high10_intra_matches_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // libx264 testsrc2 at 5 fps. The CABAC clip has three slices per frame;
    // the CAVLC clip uses QP 50 and 4x4 transforms. Both use deblocking.
    let cases = [
        (
            "high10_i_cabac_slices_176x142.mp4",
            [
                (0xe30c70a2d6faf3f2, 0x460ebae727748259),
                (0x38b23650922397b5, 0x960aa294d3e3b1d7),
                (0xc744a5610e78c969, 0xbe8377dd0b338ce8),
                (0xc565b114a9135c5c, 0x36d7c4c836c60b79),
            ],
        ),
        (
            "high10_i_cavlc_qp50_176x142.mp4",
            [
                (0xd123b8b4ab24f2c1, 0x09bebe189ffc278f4),
                (0x59098af4125a8b31, 0x65610f9f60d6e8db),
                (0xd7bee4e28cbb92bc, 0xd7660fe0bb3eb569),
                (0x3e8a02a6a01aea2d, 0x4c234f635e732508),
            ],
        ),
    ];
    let hash = |hash: u64, byte: u8| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    for (name, expected) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, (rgb8, rgb16)) in expected.into_iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing High 10 frame")?;
            assert_eq!((frame.width, frame.height, frame.bit_depth), (176, 142, 10));
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert!(frame.keyframe);
            let narrow = frame.rgb8_data.into_iter().fold(0xcbf29ce484222325, hash);
            let wide = frame
                .rgb16_data
                .ok_or("missing RGB16 samples")?
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .fold(0xcbf29ce484222325, hash);
            assert_eq!((narrow, wide), (rgb8, rgb16), "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "vaapi", not(feature = "nvdec")))]
#[test]
#[ignore = "requires a VA-API render node with H.264 High support"]
fn vaapi_h264_high_b_frames_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    use yscv_video::hw_decode::HwBackend;

    // testsrc2, 128x96 at 8 fps, libx264 High with bframes=2:b-adapt=0.
    // FNV-1a digests of the FFmpeg-decoded YUV after the VA-API BT.601 conversion.
    let expected = [
        0xcadf910f99e9b627,
        0x9b767fb8fc9d8077,
        0x6e585a75288ceea4,
        0xdd7674a3f26e8c72,
        0x167a3ad89b2c4aeb,
        0xbcfbd66c3b6bd5ba,
        0x921719d11cbb4309,
        0xbaded7250ca75f44,
        0x09f1fd53221f5d18,
    ];
    let mut reader = Mp4VideoReader::open_hw(&fixture("high_b_128x96.mp4"))?;
    for (index, digest) in expected.into_iter().enumerate() {
        let frame = reader.next_frame()?.ok_or("missing H.264 High frame")?;
        assert_eq!(reader.hw_backend(), HwBackend::Vaapi);
        assert_eq!((frame.width, frame.height, frame.bit_depth), (128, 96, 8));
        assert_eq!(frame.timestamp_us, index as u64 * 125_000);
        let hash = frame
            .rgb8_data
            .iter()
            .fold(0xcbf29ce484222325u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
        assert_eq!(hash, digest, "frame {index}");
    }
    assert!(reader.next_frame()?.is_none());
    Ok(())
}

/// Decodes every frame of `clip` and asserts each matches the corresponding
/// frame of the raw yuv420p reference bit-exactly (through the decoder's own
/// YUV→RGB conversion, so the comparison isolates entropy + reconstruction).
fn assert_clip_bit_exact(clip: &str, reference: &str, w: usize, h: usize, expect_frames: usize) {
    let path = fixture(clip);
    assert!(path.exists(), "fixture missing: {}", path.display());
    let ref_yuv = std::fs::read(fixture(reference)).expect("read reference yuv");
    let (cw, ch) = (w / 2, h / 2);
    let frame_bytes = w * h + 2 * cw * ch;

    let mut reader = Mp4VideoReader::open(&path).expect("open Baseline H.264 fixture");
    let mut decoded = 0usize;
    while let Ok(Some(frame)) = reader.next_frame() {
        let base = decoded * frame_bytes;
        assert!(
            base + frame_bytes <= ref_yuv.len(),
            "decoded more frames than the reference holds"
        );
        let (y, u, v) = (
            &ref_yuv[base..base + w * h],
            &ref_yuv[base + w * h..base + w * h + cw * ch],
            &ref_yuv[base + w * h + cw * ch..base + frame_bytes],
        );
        let ref_rgb = yuv420_to_rgb8(y, u, v, w, h).expect("convert reference yuv to rgb");

        assert_eq!((frame.width, frame.height), (w, h));
        assert_eq!(frame.rgb8_data.len(), ref_rgb.len(), "RGB size mismatch");
        let max_abs = frame
            .rgb8_data
            .iter()
            .zip(&ref_rgb)
            .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs())
            .max()
            .unwrap_or(0);
        assert_eq!(
            max_abs, 0,
            "frame {decoded} diverges from ffmpeg by up to {max_abs} (must be bit-exact)"
        );
        decoded += 1;
    }
    assert_eq!(
        decoded, expect_frames,
        "expected {expect_frames} decoded frames, got {decoded}"
    );
}

#[test]
fn h264_baseline_idr_decodes_bit_exact() {
    assert_clip_bit_exact(
        "idr_baseline_64x64_nodeblock.mp4",
        "idr_baseline_64x64_nodeblock.ref.yuv",
        64,
        64,
        1,
    );
}

#[test]
fn h264_baseline_pframes_decode_bit_exact() {
    // 5 frames: one IDR followed by four P-slices exercising motion
    // compensation (quarter-pel luma, 1/8-pel chroma), P_Skip and inter
    // residual against the previous reconstructed frame.
    assert_clip_bit_exact(
        "pframes_baseline_64x64_nodeblock.mp4",
        "pframes_baseline_64x64_nodeblock.ref.yuv",
        64,
        64,
        5,
    );
}

#[test]
fn mp4_uses_the_codec_of_the_first_video_track() -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;

    fn moov_range(input: &[u8]) -> Result<(usize, usize, usize), Box<dyn std::error::Error>> {
        let moov = parse_mp4_boxes(input)?
            .into_iter()
            .find(|entry| &entry.box_type == b"moov")
            .ok_or("test fixture needs a moov box")?;
        let start = usize::try_from(moov.offset)?;
        Ok((
            start,
            start + usize::from(moov.header_size),
            start + usize::try_from(moov.size)?,
        ))
    }

    let mut avc = std::fs::read(fixture("pframes_baseline_64x64_nodeblock.mp4"))?;
    let hevc = std::fs::read(fixture("../hevc/main_ionly_320x240.mp4"))?;
    let (avc_start, avc_body, avc_end) = moov_range(&avc)?;
    let (_, hevc_body, hevc_end) = moov_range(&hevc)?;
    let hevc_track = parse_mp4_boxes(&hevc[hevc_body..hevc_end])?
        .into_iter()
        .find(|entry| &entry.box_type == b"trak")
        .ok_or("HEVC fixture needs a trak box")?;
    let track_start = hevc_body + usize::try_from(hevc_track.offset)?;
    let track_end = track_start + usize::try_from(hevc_track.size)?;
    let track = &hevc[track_start..track_end];

    // Keep the first track's sample offsets valid. The second track supplies
    // HEVC metadata, and the reader should use only the H.264 samples.
    let moov_size = u32::try_from(avc_end - avc_body + track.len() + 8)?;
    avc[avc_start + 4..avc_start + 8].copy_from_slice(b"free");
    let path = std::env::temp_dir().join(format!("yscv-mp4-mixed-{}.mp4", std::process::id()));
    let mut file = std::fs::File::create_new(&path)?;
    let result: Result<_, Box<dyn std::error::Error>> = (|| {
        file.write_all(&avc)?;
        file.write_all(&moov_size.to_be_bytes())?;
        file.write_all(b"moov")?;
        file.write_all(&avc[avc_body..avc_end])?;
        file.write_all(track)?;
        drop(file);

        let mut reader = Mp4VideoReader::open(&path)?;
        let codec = reader.codec();
        let mut count = 0;
        while reader.next_frame()?.is_some() {
            count += 1;
        }
        Ok((codec, count))
    })();
    std::fs::remove_file(&path)?;
    assert_eq!(result?, (VideoCodec::H264, 5));
    Ok(())
}

#[test]
fn mp4_presentation_timestamps_survive_flush_and_seek() -> Result<(), yscv_video::VideoError> {
    let path = fixture("pframes_baseline_64x64_deblock.mp4");
    let mut reader = Mp4VideoReader::open(&path)?;
    for _ in 0..2 {
        let mut timestamps = Vec::new();
        while let Some(frame) = reader.next_frame()? {
            timestamps.push(frame.timestamp_us);
        }
        assert_eq!(timestamps, [0, 100_000, 200_000, 300_000, 400_000, 500_000]);
        reader.seek_start();
    }
    Ok(())
}

#[test]
fn h264_baseline_pframes_subpartitions_decode_bit_exact() {
    // 8 frames whose P-slices use P_8x8 / P_8x8ref0 sub-macroblock partitions
    // next to intra macroblocks — exercises sub-partition motion-vector
    // prediction and the availability-vs-intra distinction for neighbour C.
    assert_clip_bit_exact(
        "pframes_baseline_96x96_subparts.mp4",
        "pframes_baseline_96x96_subparts.ref.yuv",
        96,
        96,
        8,
    );
}

#[test]
fn h264_baseline_pframes_highqp_deblock_decode_bit_exact() {
    // High-QP (sparse) P-slices end in long trailing P_Skip runs, exercising the
    // more_rbsp_data() slice-termination and the deblocker's boundary-strength
    // metadata for those trailing macroblocks.
    assert_clip_bit_exact(
        "pframes_baseline_64x64_highqp_deblock.mp4",
        "pframes_baseline_64x64_highqp_deblock.ref.yuv",
        64,
        64,
        8,
    );
}

#[test]
fn h264_baseline_multislice_multiref_decodes_bit_exact() {
    // 8 frames encoded with three slices per picture, three reference frames,
    // adaptive per-MB QP (aq-mode=1) and non-zero deblock filter offsets
    // (deblock=1,-1): exercises first_mb_in_slice continuation with
    // slice-boundary prediction availability, the sliding-window DPB with
    // ref_idx selection, per-MB QP chroma-QP averaging in the deblocker and
    // the FilterOffsetA/B table indexing.
    assert_clip_bit_exact(
        "pframes_baseline_64x64_multislice_multiref.mp4",
        "pframes_baseline_64x64_multislice_multiref.ref.yuv",
        64,
        64,
        8,
    );
}

#[test]
fn h264_baseline_pframes_deblock_decode_bit_exact() {
    // 6 frames with the in-loop deblocking filter enabled: exercises the
    // spec deblocker (per-edge boundary strength, strong/normal luma filters,
    // chroma, per-edge QP) across I- and P-slices, with the deblocked frames
    // feeding the inter-prediction reference chain.
    assert_clip_bit_exact(
        "pframes_baseline_64x64_deblock.mp4",
        "pframes_baseline_64x64_deblock.ref.yuv",
        64,
        64,
        6,
    );
}
