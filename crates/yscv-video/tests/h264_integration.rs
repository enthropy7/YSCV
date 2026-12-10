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

#[test]
fn software_h264_high10_inter_matches_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // Progressive libx264 testsrc2, 176x142 at 5 fps, IDR every 12 pictures.
    // The pair covers CABAC and CAVLC, temporal direct, B-pyramid and multiple
    // short-term references. The CAVLC clip has two slices per picture.
    let cases: [(&str, &[(u64, u64)]); 2] = [
        (
            "high10_b_temporal_176x142.mp4",
            &[
                (0x079f16a2dbb6cf1a, 0x4c5e1f8ec331db7b),
                (0x94f5a25ed4599edb, 0x8240b07cd087fb8d),
                (0x3155812d08533b0d, 0xf8e2e42fabd52272),
                (0x12190d47e62165cf, 0x718a523ef0bee453),
                (0x81ca7ea970f11f22, 0x1834bdcdcf135b62),
                (0x5f8a69d1588ec26c, 0x1683c0a7eeab05cf),
                (0xe2a3567c05188c34, 0xb07a234504c44de6),
                (0x225e0509a20d02f3, 0x90e1b4efd8c63e68),
                (0xd3b3e166a903475f, 0x1a4b16935fcab983),
                (0x867449497f0dd33c, 0xe33548f8f7847959),
                (0x80729f0530178a09, 0x9be0796da88e3dff),
                (0x380e7b9bea8c0371, 0x0e4f261bd6254d76),
                (0x813199b2c7f7a8c7, 0x120f76ccfa1d1034),
                (0x72f841b3ff14e452, 0x9db9b3abbafedd4d),
                (0x2124f12961b23d6b, 0x61687628d32f3ff3),
                (0x1d7153c708ca2c1e, 0x9c0a79453bad2bb2),
                (0xbfb131de9a23f2cc, 0x979c2444e1d3523b),
                (0x418ad38c674d8aee, 0x3143755c9b38d198),
                (0xc5fcdcf18d781709, 0x81b2973a15f56d56),
                (0x7a8ba4e5775d4ba2, 0x79a677b8545d3678),
                (0x0726c298e664c8a8, 0x38d2eb44cb44bc09),
                (0xaa4482fce1a5e66a, 0x07499dc5bff17afb),
                (0x69e1719be1280fbe, 0x1e3572c058db189c),
            ],
        ),
        (
            "high10_b_cavlc_176x142.mp4",
            &[
                (0xc7069758de95320b, 0xe2101cd5ab4efbd1),
                (0x6f5620e03b8b80fc, 0x154da75f0ea3f7ab),
                (0x480ce945a0a57e28, 0x0afeee8c1397f4b8),
                (0xb3f0ff1ff95b093c, 0x3e0586f08471062b),
                (0xa6df94d8789eb4fd, 0x7e164c4d567a3477),
                (0xfcc0738842de38d5, 0x99d5f8c3d0b95423),
                (0xab4ac19586ba16a9, 0xef4c8866e2f14688),
                (0x0abe0c0da690b200, 0xb11941e76b51ea3a),
                (0xa473a28817784214, 0x20da1bb88d337d90),
                (0x8fc514f1fee3144f, 0xd46fc6f4b7fb38a4),
                (0xf8e328dea1fac99b, 0x2324a0352fd662d9),
                (0x4819fba2bebcb55b, 0xaae2eb6268a761ca),
                (0xeab80a905b08455d, 0x80deed0c49bcd8e4),
                (0x1b27f78a00de4efb, 0xa512c0abe258680a),
            ],
        ),
    ];
    let hash = |hash: u64, byte: u8| (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    for (name, expected) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for pass in 0..2 {
            for (index, &(rgb8, rgb16)) in expected.iter().enumerate() {
                let frame = reader.next_frame()?.ok_or("missing High 10 frame")?;
                assert_eq!((frame.width, frame.height, frame.bit_depth), (176, 142, 10));
                assert_eq!(frame.timestamp_us, index as u64 * 200_000);
                assert_eq!(frame.keyframe, index.is_multiple_of(12));
                let narrow = frame.rgb8_data.into_iter().fold(0xcbf29ce484222325, hash);
                let wide = frame
                    .rgb16_data
                    .ok_or("missing RGB16 samples")?
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .fold(0xcbf29ce484222325, hash);
                assert_eq!(
                    (narrow, wide),
                    (rgb8, rgb16),
                    "{name} pass {pass} frame {index}"
                );
            }
            assert!(reader.next_frame()?.is_none());
            reader.seek_start();
        }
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
