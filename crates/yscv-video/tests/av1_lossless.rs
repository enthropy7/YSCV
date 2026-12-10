use std::path::Path;

use yscv_video::{
    Av1Decoder, Av1ObuType, DecodedFrame, Mp4VideoReader, VideoDecoder, VideoError, parse_obus,
};

// The fixtures were encoded by libaom-av1 with lossless=1, palette and intrabc
// disabled, and filter intra enabled. FFmpeg/libdav1d reproduced the sources.
// The MP4 uses a reduced still-picture header and 64x64 superblocks.
// Both 10-bit streams encode the same picture in 2x2 tiles of 128x128 superblocks.
const GROUPS: &[u8] = include_bytes!("fixtures/av1/lossless_mono10_groups_258x137.obu");
const FRAME: &[u8] = include_bytes!("fixtures/av1/lossless_mono10_frame_258x137.obu");

#[test]
fn software_av1_rejects_lossy_mp4() -> Result<(), VideoError> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/av1/main_8bit_inter_176x142.mp4");
    let mut reader = Mp4VideoReader::open(&path)?;
    assert!(matches!(
        reader.next_frame(),
        Err(VideoError::Unavailable {
            what: "software AV1 reconstruction for this frame",
        })
    ));
    Ok(())
}

fn assert_luma10(frame: DecodedFrame) -> Result<(), VideoError> {
    assert_eq!((frame.width, frame.height, frame.bit_depth), (258, 137, 10));
    assert!(frame.keyframe);
    let rgb16 = frame.rgb16_data.ok_or(VideoError::Missing {
        what: "AV1 RGB16 output",
    })?;
    assert_eq!(rgb16.len(), 258 * 137 * 3);
    assert_eq!(frame.rgb8_data.len(), rgb16.len());
    let (rgb16, _) = rgb16.as_chunks::<3>();
    let (rgb8, _) = frame.rgb8_data.as_chunks::<3>();
    for (i, (rgb16, rgb8)) in rgb16.iter().zip(rgb8).enumerate() {
        let x = i % 258;
        let y = i / 258;
        let sample = (64 + x / 32 * 57 + y / 16 * 37) as u16;
        assert_eq!(*rgb16, [sample; 3], "pixel ({x}, {y})");
        assert_eq!(*rgb8, [(sample >> 2) as u8; 3], "pixel ({x}, {y})");
    }
    Ok(())
}

#[test]
fn mono8_lossless_mp4() -> Result<(), VideoError> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/av1/lossless_mono8_29x31.mp4");
    let mut reader = Mp4VideoReader::open(&path)?;
    let frame = reader.next_frame()?.ok_or(VideoError::Missing {
        what: "AV1 MP4 frame",
    })?;
    assert_eq!((frame.width, frame.height, frame.bit_depth), (29, 31, 8));
    assert!(frame.keyframe);
    assert_eq!(frame.rgb8_data.len(), 29 * 31 * 3);
    let (rgb, _) = frame.rgb8_data.as_chunks::<3>();
    for (i, rgb) in rgb.iter().enumerate() {
        let x = i % 29;
        let y = i / 29;
        let sample = (x * 5 + y * 3 + (x + y) / 5 * 19) as u8;
        assert_eq!(*rgb, [sample; 3], "pixel ({x}, {y})");
    }
    assert!(reader.next_frame()?.is_none());
    Ok(())
}

#[test]
fn mono10_lossless_frame_obu() -> Result<(), VideoError> {
    let frame = Av1Decoder::new()
        .decode_obu(FRAME, 421)?
        .ok_or(VideoError::Missing {
            what: "AV1 decoded frame",
        })?;
    assert_eq!(frame.timestamp_us, 421);
    assert_luma10(frame)
}

#[test]
fn mono10_lossless_waits_for_ordered_tile_groups() -> Result<(), VideoError> {
    let obus = parse_obus(GROUPS)?;
    let mut start = 0;
    let mut tiles = Vec::new();
    for obu in &obus {
        let end = obu.payload_offset + obu.payload_len;
        if obu.header.obu_type == Av1ObuType::TileGroup {
            tiles.push(start..end);
        }
        start = end;
    }
    let [first, second, third, fourth] = tiles.as_slice() else {
        return Err(VideoError::Malformed {
            what: "AV1 fixture tile group count",
        });
    };
    let mut decoder = Av1Decoder::new();
    assert!(decoder.decode_obu(&GROUPS[..first.start], 421)?.is_none());
    assert!(matches!(
        decoder.decode_obu(&GROUPS[second.clone()], 421),
        Err(VideoError::Malformed { .. })
    ));
    for obu in [first, second, third] {
        assert!(decoder.decode_obu(&GROUPS[obu.clone()], 421)?.is_none());
    }
    let frame = decoder
        .decode_obu(&GROUPS[fourth.clone()], 421)?
        .ok_or(VideoError::Missing {
            what: "AV1 decoded frame",
        })?;
    assert_luma10(frame)
}

#[test]
fn mono10_lossless_rejects_unfinished_tiles() -> Result<(), VideoError> {
    let obus = parse_obus(GROUPS)?;
    let [.., previous, _] = obus.as_slice() else {
        return Err(VideoError::Missing {
            what: "AV1 fixture tile groups",
        });
    };
    let missing_last = &GROUPS[..previous.payload_offset + previous.payload_len];
    let mut decoder = Av1Decoder::new();
    assert!(decoder.decode_obu(missing_last, 0)?.is_none());
    assert!(matches!(decoder.flush(), Err(VideoError::Truncated { .. })));
    let frame = decoder.decode_obu(GROUPS, 0)?.ok_or(VideoError::Missing {
        what: "AV1 decoded frame",
    })?;
    assert_luma10(frame)
}

#[test]
fn mono8_lossless_intra_block_copy() -> Result<(), VideoError> {
    // libaom-av1 with lossless=1, screen tuning, palette disabled and intrabc
    // enabled. The input texture repeats horizontally and vertically.
    let encoded = include_bytes!("fixtures/av1/lossless_intrabc_mono8.obu");
    let frame = Av1Decoder::new()
        .decode_obu(encoded, 421)?
        .ok_or(VideoError::Missing {
            what: "AV1 decoded frame",
        })?;
    assert_eq!((frame.width, frame.height, frame.bit_depth), (384, 96, 8));
    let (rgb, _) = frame.rgb8_data.as_chunks::<3>();
    assert_eq!(rgb.len(), 384 * 96);
    for (i, &pixel) in rgb.iter().enumerate() {
        let x = i % 384;
        let y = i / 384;
        let luma = (48 + ((5 * (x % 41)) ^ (7 * (y % 29))) % 160) as u8;
        assert_eq!(pixel, [luma; 3], "pixel ({x}, {y})");
    }
    Ok(())
}
