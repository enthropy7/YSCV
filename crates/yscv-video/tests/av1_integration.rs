//! AV1 hardware decoding against generated test clips.

#![cfg(target_os = "linux")]

use std::path::PathBuf;
#[cfg(feature = "nvdec")]
use yscv_video::hw_decode::HwBackend;
use yscv_video::{Mp4VideoReader, VideoError};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/av1")
        .join(name)
}

#[cfg(not(feature = "nvdec"))]
#[test]
fn av1_open_hw_requires_a_hardware_decoder() {
    let source = fixture("main_8bit_inter_176x142.mp4");
    assert!(matches!(
        Mp4VideoReader::open_hw(&source),
        Err(VideoError::UnsupportedCodec { .. })
    ));
}

#[cfg(feature = "nvdec")]
#[test]
#[ignore = "requires NVDEC with a minimum coded AV1 height of 128"]
fn nvdec_av1_unsupported_size_returns_hardware_error() -> Result<(), VideoError> {
    let mut reader = Mp4VideoReader::open_hw(&fixture("main_8bit_inter_128x96.mp4"))?;
    assert!(matches!(
        reader.next_frame(),
        Err(VideoError::HwDecode {
            backend: HwBackend::Nvdec,
            op: "cuvidCreateDecoder",
            ..
        })
    ));
    Ok(())
}

#[cfg(feature = "nvdec")]
#[test]
#[ignore = "requires an NVDEC device with AV1 Main 8-bit and 10-bit support"]
fn nvdec_av1_main_matches_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // libaom testsrc2 at 5 fps with inter prediction and cropped frame height.
    // The digests use FFmpeg's YUV samples with the decoder's BT.601 conversion.
    let cases = [
        (
            "main_8bit_inter_176x142.mp4",
            8,
            [
                0xafd12e79ae8ebda9,
                0x736e99aa4dfca90b,
                0x622a5ee853ae2a40,
                0x2af25d79047c99c3,
                0x89134bc5cfb4918c,
                0x3895c5480eec4187,
                0xdef85daaa755d279,
                0xaac5e906d7f2d739,
                0x558d717b5fa69f6e,
            ],
        ),
        (
            "main_10bit_inter_176x142.mp4",
            10,
            [
                0x1d89bce74408d215,
                0xb45a91f26fb1c116,
                0x4a2698b7398e14b9,
                0x60fd4663efebc82a,
                0xf7e89bcf80031725,
                0x716d55ebbfafe211,
                0xd8b11ad5d0df88a3,
                0x942cf358183369db,
                0x45d4860aa3a1812f,
            ],
        ),
    ];
    for (name, depth, expected) in cases {
        let mut reader = Mp4VideoReader::open_hw(&fixture(name))?;
        for pass in 0..2 {
            for (index, digest) in expected.into_iter().enumerate() {
                let frame = reader.next_frame()?.ok_or("missing AV1 frame")?;
                assert_eq!(reader.hw_backend(), HwBackend::Nvdec);
                assert_eq!(
                    (frame.width, frame.height, frame.bit_depth),
                    (176, 142, depth)
                );
                assert_eq!(frame.timestamp_us, index as u64 * 200_000);
                let actual = frame
                    .rgb8_data
                    .iter()
                    .fold(0xcbf29ce484222325u64, |hash, &byte| {
                        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                    });
                assert_eq!(actual, digest, "{name} frame {index}");
            }
            assert!(reader.next_frame()?.is_none());
            reader.seek_start();
            assert_eq!(reader.hw_backend(), HwBackend::Nvdec, "after pass {pass}");
        }
    }
    Ok(())
}
