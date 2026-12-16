//! H.264 integration tests against committed test fixtures.
//!
//! @enthropy7, 2026-12-16: derive reference RGB from FFmpeg YUV with
//! independent limited-range BT.601 Q14 conversion. The High 10 hashes
//! use yuv420p10le, black 64, neutral 512 and coefficients 19133, 26226,
//! 6438, 13359, 33148. Shift RGB10 right two for RGB8 or left six for
//! little-endian RGB16 before hashing each frame in display order.

use std::path::PathBuf;
use yscv_video::{Mp4VideoReader, VideoCodec, parse_mp4_boxes};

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
                (0x25acee8d5f005d68, 0x731ef80a996c8064),
                (0xefb546ba087c4303, 0x85f403b7d39923bd),
                (0x93e273b35377233c, 0xeaf5b59195be9888),
                (0x825c73ca9c7c1027, 0x342cbcd4a5d845b5),
            ],
        ),
        (
            "high10_i_cavlc_qp50_176x142.mp4",
            [
                (0x33282d29b2410b0f, 0xa6ae233c26f0300f),
                (0x3e6d94002a2c3bba, 0x99e12b147d45275c),
                (0x857277a42326d291, 0x66faf9b3ea77a2eb),
                (0xc00fc02dc0e39fee, 0x2b4facb1df99f350),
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
                (0x988d74e89d56744f, 0xf5911296ba624ea3),
                (0x1d48799c667e8bcf, 0x9af0b7d0da50e51b),
                (0x90acfcc81b25eef9, 0xab41b34452f2ce05),
                (0x8c5db35b6ed9aec4, 0x047aafc8364c9f9e),
                (0x494942ccc1205681, 0x044486bae11f19d1),
                (0x9166151a08996bc7, 0xba01f878b7aebe13),
                (0x8a5ce84bc745270f, 0x1c2852a346fed5ab),
                (0xc81511bf5a3fd97b, 0x16299fdc3f108c53),
                (0x1ffcb082c42c2875, 0x3eb07b15dbe339b7),
                (0x150f2960c6764a08, 0x32135f2f20f338f2),
                (0xd9a55c10bb9f0a55, 0x873547f0f299f835),
                (0x2b4152eb2f99a9e2, 0x4fab9b697b6c6e78),
                (0x39dab252d0dc13d7, 0x148e741029f6cedd),
                (0xf2652b103bc6143e, 0x74588c19b91f82ba),
                (0x580ffe6703bfa1ee, 0x3703087821e09034),
                (0x4e383bc60441e9c0, 0x4c12a3b14c69d844),
                (0x53fe898b9072470a, 0x52bcc986c45b00fc),
                (0x9a9907e9374fba9b, 0x8bdbec5e10626431),
                (0xaf47cf21bda242db, 0x5b9dd028a707be39),
                (0x3b2cddf174975f0d, 0x449535c72465f94b),
                (0x86516b1ee9911486, 0x54d0e9905cc67788),
                (0xe0704d00ff00a997, 0xff8277cd708d7f13),
                (0xd1f5fee7de816a7d, 0xd71a093f0c703779),
            ],
        ),
        (
            "high10_b_cavlc_176x142.mp4",
            &[
                (0x2a9dd47dcd82f693, 0x2f94c47f4aadb135),
                (0x8fd09ed18dfdc329, 0xe7aa6851be51513f),
                (0xf641bea1d8722d7e, 0x37caa8387822ab90),
                (0x3463b32d58404029, 0xdfcce82dafe11451),
                (0x9af581fb352a5919, 0x8fd622cfd37f27c1),
                (0x64fa724eae545fcd, 0x1df5421998a3bee7),
                (0x27eb5a06a2a14e4c, 0xf8bb8b95bade61a2),
                (0xdd90ef2451ad3e51, 0x438fa0b75198165d),
                (0x80a54222fce11161, 0xfd3921e8dcc86765),
                (0x889a928f44a6890b, 0x16f847c067dd39f5),
                (0x155eede74cfa1183, 0x953747b44cc51e77),
                (0x108bf28f836b6007, 0x5c31c31d7bfd8e1f),
                (0x7ca09a1b8f762d0f, 0x01688f354574562b),
                (0xfbc8793a19441436, 0x9d2f90de5902387a),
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
/// frame of the raw yuv420p reference converted to limited-range BT.601 RGB.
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
        let ref_rgb: Vec<u8> = y
            .iter()
            .enumerate()
            .flat_map(|(i, &luma)| {
                let j = (i / w / 2) * cw + (i % w) / 2;
                let l = 19077 * (i32::from(luma) - 16) + 8192;
                let cb = i32::from(u[j]) - 128;
                let cr = i32::from(v[j]) - 128;
                [l + 26149 * cr, l - 6419 * cb - 13320 * cr, l + 33050 * cb]
                    .map(|v| (v >> 14).clamp(0, 255) as u8)
            })
            .collect();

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

#[test]
fn h264_visible_origin_follows_left_and_top_crop() -> Result<(), Box<dyn std::error::Error>> {
    use yscv_video::{H264Decoder, VideoDecoder, find_box};

    let path = fixture("idr_baseline_64x64_nodeblock.mp4");
    let full = Mp4VideoReader::open(&path)?
        .next_frame()?
        .ok_or("missing IDR")?;
    let bytes = std::fs::read(path)?;
    let boxes = parse_mp4_boxes(&bytes)?;
    let mdat = find_box(&boxes, b"mdat").ok_or("missing mdat")?;
    let start = usize::try_from(mdat.offset)? + usize::from(mdat.header_size);
    let mut sample = &bytes[start..usize::try_from(mdat.offset + mdat.size)?];

    // Same PPS and slice as the fixture. The SPS is from FFmpeg's
    // h264_metadata filter with a 16-pixel crop on each side.
    let mut stream = vec![
        0, 0, 1, 0x67, 0x42, 0xc0, 0x0a, 0xdc, 0x42, 0x71, 0x22, 0x44, 0x89, 0xc0, 0x44, 0, 0, 3,
        0, 4, 0, 0, 3, 0, 8, 0x3c, 0x48, 0x9e, 0, 0, 1, 0x68, 0xce, 0x0f, 0x2c, 0x80,
    ];
    while !sample.is_empty() {
        let n = u32::from_be_bytes(sample[..4].try_into()?) as usize;
        stream.extend_from_slice(&[0, 0, 1]);
        stream.extend_from_slice(&sample[4..4 + n]);
        sample = &sample[4 + n..];
    }
    let mut decoder = H264Decoder::new();
    // One Annex B buffer can contain multiple access units. Each new
    // IDR releases the preceding picture from the reorder buffer.
    let first = decoder
        .decode(&stream.repeat(4), 1234)?
        .ok_or("missing first frame")?;
    let remaining = decoder.flush()?;
    assert_eq!(remaining.len(), 3);
    for frame in std::iter::once(first).chain(remaining) {
        assert_eq!(
            (frame.width, frame.height, frame.timestamp_us),
            (32, 32, 1234)
        );
        assert_eq!(frame.rgb8_data.len(), 32 * 32 * 3);
        for (row, pixels) in frame
            .rgb8_data
            .as_chunks::<{ 32 * 3 }>()
            .0
            .iter()
            .enumerate()
        {
            let origin = ((row + 16) * full.width + 16) * 3;
            assert_eq!(pixels, &full.rgb8_data[origin..origin + 32 * 3]);
        }
    }
    Ok(())
}
