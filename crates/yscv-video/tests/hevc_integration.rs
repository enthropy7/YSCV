//! HEVC integration tests against committed test fixtures.
//!
//! The fixtures in `tests/fixtures/hevc/` exercise the public MP4 reader.
//! Reference checks use digests generated from FFmpeg or libde265 YUV
//! samples, with the same RGB conversion as YSCV. Tests run without either
//! decoder installed.

use std::path::PathBuf;
use yscv_video::Mp4VideoReader;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/hevc")
        .join(name)
}

fn rgb_digest(rgb: &[u8]) -> u64 {
    rgb.iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

#[test]
fn software_hevc_idrs_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // testsrc2 at 5 fps, libx265 CTU and minimum CU of 16, SAO, deblocking
    // and WPP disabled. Main uses QP 16 and crops 64×48 to 62×46. Main 10
    // uses CRF 20 with AQ mode 2, and truncates 10-bit YUV to 8 bits for RGB.
    // The variable-block clips use 8×8 minimum CUs and transform hierarchy
    // depth 2. The Main 10 clip also uses 32×32 quantization groups.
    let cases: [(_, _, _, _, &[u64]); 10] = [
        ("main_idr_ctu16_62x46.mp4", 62, 46, 8, &[0x511cd7baaddaada3]),
        (
            "main10_idr_ctu16_aq_64x48.mp4",
            64,
            48,
            10,
            &[0x9f8df2fcdc0027bf, 0xf51f111472748661, 0x6807a102c7a8a9af],
        ),
        (
            "main_idr_ctu32_96x64.mp4",
            96,
            64,
            8,
            &[0x9b9513521d1e98e9, 0xe7607102af973b37, 0xb159f0d5dab92374],
        ),
        (
            "main10_idr_ctu64_aq_638x358.mp4",
            638,
            358,
            10,
            &[0x1c3b465b4b215a13, 0xe3f52a86f2351ae8, 0xaed48413652c3488],
        ),
        // SAO enabled for luma and chroma on 64×64 CTUs, with deblocking off.
        (
            "main_idr_sao_318x238.mp4",
            318,
            238,
            8,
            &[0x459107ea482d40c0, 0x3c3155b5a78acf1e, 0x1bf55b1a3651a765],
        ),
        (
            "main10_idr_sao_318x238.mp4",
            318,
            238,
            10,
            &[0xd3acb7af2d06d517, 0x3af9ccee7e85dc5c, 0x3101989b3f4d9833],
        ),
        // Main uses default deblocking offsets with SAO disabled. Main 10
        // uses signaled beta_offset_div2 +3 and tc_offset_div2 -2, both
        // filters, and 16×16 QP groups.
        (
            "main_idr_deblock_318x238.mp4",
            318,
            238,
            8,
            &[0x1e4e613fd841a3aa, 0x1dc45a56645ea5f0, 0xf06062c260ef24eb],
        ),
        (
            "main10_idr_deblock_sao_318x238.mp4",
            318,
            238,
            10,
            &[0xd9f03eb1d73660ea, 0x12a38dff84605a6b, 0x097389c246b7ab6b],
        ),
        // libx265 at CRF 20 with three WPP entry points and both filters.
        (
            "main10_idr_wpp_318x238.mp4",
            318,
            238,
            10,
            &[0x8ec4f4591e43f8d5, 0xe471412d2453862f, 0x6f219a15baef40cf],
        ),
        // Kvazaar with a single slice, explicit splits at x=384 and y=128,
        // and filtering disabled across the tile boundaries.
        (
            "main_idr_tiles_648x200.mp4",
            648,
            200,
            8,
            &[0xcb7ca8c946644ff6, 0x0176bdc1ab3611e3, 0xe63873927bda2901],
        ),
    ];
    for (name, width, height, bit_depth, digests) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, &digest) in digests.iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (width, height, bit_depth)
            );
            assert!(frame.keyframe);
            assert_eq!(frame.rgb8_data.len(), width * height * 3);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn software_hevc_inter_gops_match_references() -> Result<(), Box<dyn std::error::Error>> {
    // libx265 at QP 16, predicated on zero motion with temporal MVP, weights,
    // and subpel search disabled. The gradient and both chroma planes change
    // each frame. The Main 10 clip contains five B pictures.
    let cases = [
        (
            "main_p_zero_motion_128x96.mp4",
            128,
            96,
            8,
            [
                0x098768244e992bd6,
                0x865b916ba3aaaf36,
                0xa497d83aef74eb46,
                0xc486c9ff762de75a,
                0xb2d4be5cfad4e5d8,
                0x61f985a56de32db2,
                0x6a1659fbf975dbc0,
                0xa14270abb24c1f5e,
                0x3e9a69befe8fd9c6,
            ],
        ),
        (
            "main10_pb_zero_motion_128x96.mp4",
            128,
            96,
            10,
            [
                0xfe07abee060e89db,
                0x199819bd33ad5d67,
                0x8d2c021ff54c9579,
                0xb78bd01ba1963ccd,
                0xdac0b167b6bb116b,
                0xa60fe0c8919344d9,
                0xe3a0d3acc44b5f21,
                0x1b756fb2018b7b93,
                0x848096979a255877,
            ],
        ),
        // testsrc2 with fractional motion, deblocking, and SAO.
        (
            "main_p_motion_160x96.mp4",
            160,
            96,
            8,
            [
                0x9fde494460a99a0a,
                0xe3b9cef6f31432ae,
                0xe6d85cff03feba1f,
                0x2bda157fcd82bb20,
                0x0efa3aaac34ddd1d,
                0xeb8c3f54bcb2db1f,
                0xe14432ca7528521f,
                0xb007d74b79ac549c,
                0xfeab53f1164ab26b,
            ],
        ),
        // Luma and chroma gradients changing at different rates, with B pictures.
        (
            "main_pb_motion_128x96.mp4",
            128,
            96,
            8,
            [
                0xfa5d0312b2fefe28,
                0x1628542bca9c7a4e,
                0x4fc56cf1b466a416,
                0xf53117a0655ec109,
                0x1a8edd7c9b72d03a,
                0x2b87f31465b4ed56,
                0x8d019198893c25c7,
                0x5b7678896f442f1c,
                0x466a0d1758ac69b6,
            ],
        ),
        // libx265 at CRF 20, testsrc2, rectangular and asymmetric prediction,
        // fractional motion, unweighted P/B, one reference per list, no TMVP.
        (
            "main_pb_amp_160x96.mp4",
            160,
            96,
            8,
            [
                0x92c86c96f4b7b121,
                0x4c4a101f923a0760,
                0x8658913690147ef7,
                0xb29617c38a93add3,
                0x28ce09d614f9288c,
                0xdde146cf6e6ca087,
                0x8694f583797c3d58,
                0xe2e617341d0d2501,
                0x2cc38515203d6f5f,
            ],
        ),
        // Moving Main 10 with full-size prediction, WPP, SAO and deblocking.
        (
            "main10_pb_motion_wpp_318x238.mp4",
            318,
            238,
            10,
            [
                0x6fbe40d8737b738c,
                0x753c5367f01e5ef0,
                0x53dc454a96945392,
                0xec06b2dd0e6a0d6a,
                0x57e660f5f269e191,
                0x0b438c4df0777a6a,
                0xb034358c4a51c80b,
                0x4ab5239c961ce21a,
                0x13cb29af13820719,
            ],
        ),
        // libx265 Main 10 testsrc2, 16×16 CTUs, unweighted P/B, one reference
        // per list, SAO and deblocking. The libde265 1.1.3 reference matches
        // the Cr samples at both CTU corners where FFmpeg 9.0.2 differs.
        (
            "main10_pb_motion_ctu16_128x96.mp4",
            128,
            96,
            10,
            [
                0xae945587d7244b20,
                0xddb8e83b3bc59d1b,
                0xf0e5714fb6962cc0,
                0x4f9f665f169d277a,
                0x7231c87974569804,
                0xb2a2f33d75777323,
                0x57f47555a58ff4fe,
                0xda8a3e2397e6d9f0,
                0x473c95aaec2879a0,
            ],
        ),
        // libx265 at CRF 20, fading luma and independently changing chroma.
        // Both streams use non-default luma and chroma weights. The Main 10
        // stream has B slices with weights in both L0 and L1.
        (
            "main_p_weights_160x96.mp4",
            160,
            96,
            8,
            [
                0xa9c3823d2064eb9c,
                0x02a79d1062ebcb76,
                0x2730edcf2c6f4f77,
                0xbe8c079d63e17c67,
                0x5541990cdd28b486,
                0x40be19fa81b42692,
                0x30a58d26216cb015,
                0x0e353a44ed316401,
                0x4a9f27ec6252b6e9,
            ],
        ),
        (
            "main10_pb_weights_160x96.mp4",
            160,
            96,
            10,
            [
                0xf84529124d5d44d8,
                0xb6d8d08520e81664,
                0x166f1004121d0cd3,
                0xab5f5ac72c9a307d,
                0xc2783a038e0c5374,
                0x35aaed78a381264d,
                0xaddef4bd587c993a,
                0x59083f313084228a,
                0x4c4e18828693df4a,
            ],
        ),
    ];
    for (name, width, height, bit_depth, digests) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, digest) in digests.into_iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (width, height, bit_depth)
            );
            assert_eq!(frame.keyframe, index == 0);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn software_hevc_multiple_references_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // libx265 at CRF 20, testsrc2 with four references, five merge candidates,
    // three consecutive B pictures, B-pyramid, asymmetric partitions and
    // WPP. The second fixture enables temporal MVP and weighted prediction.
    let cases = [
        (
            "main10_pb_refs_wpp_320x240.mp4",
            [
                0xbf9afdcd1210cdb8,
                0x4aa4272d47d3ff9b,
                0x9940b79fd2e11c13,
                0x8f19ec08c8acf7ae,
                0x76f4178dac118c40,
                0xe1e441702c77bc37,
                0xbff7f242810d030c,
                0x0136ba18ada7a374,
                0x606df40c080da43f,
                0x2cf2807fcf0f935a,
                0xbcd838407dc4f6a4,
                0x6a6914e8b0bd0af6,
                0x862cdcc152f26d99,
                0xc58b30a7d2581f54,
                0x0d1def51a66c3014,
                0x236371b6688ff578,
                0xc998458d010431f8,
            ],
        ),
        (
            "main10_pb_tmvp_wpp_320x240.mp4",
            [
                0xbf9afdcd1210cdb8,
                0x604fec2c3609192b,
                0x3c19cf805e397f94,
                0xa31c6d17dd1e821e,
                0x76f4178dac118c40,
                0xf1d43cef26859f53,
                0x13ba35a4931344ab,
                0xed75f534287e6ac8,
                0x9270ffec8cfe0b49,
                0x300635e50b920aa4,
                0x0b0c1c1b646244ab,
                0x7bb89ca64d00ec11,
                0x666fdff7c1157e47,
                0x9cab35738d158653,
                0x11f4e9516a44398f,
                0xdac7780dbf965f54,
                0x013579f21ba8e90a,
            ],
        ),
    ];
    for (name, expected) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, digest) in expected.into_iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!((frame.width, frame.height, frame.bit_depth), (320, 240, 10));
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
        reader.seek_start();
        for digest in expected {
            let frame = reader
                .next_frame()?
                .ok_or("missing HEVC frame after seek")?;
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} after seek");
        }
    }
    Ok(())
}

#[test]
fn software_hevc_cra_and_leading_pictures_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // libx265 at CRF 22 uses a 10-frame open GOP and one leading RASL
    // picture at each CRA. The full stream repeats its parameter sets.
    // The second fixture starts at the first CRA and retains its RASL packet.
    let digests = [
        0xe4eef1af6248d7db,
        0x4d48276e9ade58a6,
        0x187c3017ad714030,
        0x76f7743146542f79,
        0x2b696b8cfcefc58a,
        0x9ad34054d031408d,
        0xaff4c6241a4cbc5e,
        0x5d093b3ec27225fd,
        0xd0992fb986b01051,
        0x509d8833c01b35db,
        0x5510538e0ff2dedf,
        0xf6e1f18c03ddac8c,
        0x93fd4bcc0d5e2842,
        0xf521c688effcdaf7,
        0x100428714a8d4ee4,
        0x76b4ac51adbe0a84,
        0x66555fcfd8622fc0,
        0x08a31904bbcf32a5,
        0x555676d3ad972610,
        0x6e9bbf6895fcb6c9,
        0x2ae8c61769fcd91e,
        0x742e13d1dafbf359,
        0xa31e57d2a17df9f0,
        0xa23946f001aaab9c,
        0xc3e027e86e985be4,
    ];
    for (name, start) in [
        ("main_open_gop_176x144.mp4", 0),
        ("main_cra_entry_176x144.mp4", 10),
    ] {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, &digest) in digests[start..].iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(frame.keyframe, index.is_multiple_of(10));
            assert_eq!((frame.width, frame.height, frame.bit_depth), (176, 144, 8));
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn software_hevc_sps_reference_sets_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // testsrc2 encoded by libx265. The SPS carries sets {-1} and {-1, -2},
    // with the latter predicted from the former. P slices select both SPS
    // indices and also predict a slice-local set from SPS index zero.
    let expected = [
        0xac70bb4cd32e5fd0,
        0x048396dbfa2fed2e,
        0xf768c5bd98b03ec3,
        0xea86075889337a77,
        0x87a43b62e7a38cd6,
        0x09a87c1820cd7cb2,
        0xf7449c4854973620,
    ];
    let mut reader = Mp4VideoReader::open(&fixture("main_p_sps_refs_176x144.mp4"))?;
    for (index, digest) in expected.into_iter().enumerate() {
        let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
        assert_eq!(frame.timestamp_us, index as u64 * 200_000);
        assert_eq!(rgb_digest(&frame.rgb8_data), digest, "frame {index}");
    }
    assert!(reader.next_frame()?.is_none());
    Ok(())
}

#[test]
fn software_hevc_independent_slices_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    // libx265 at CRF 22 uses three independent WPP slices, Main 10, and
    // the default reference B pictures, temporal MVP, deblocking, and SAO.
    let expected = [
        0xac7637170c77b7b5,
        0xc46103f99421b9f5,
        0xdd971a52a7635862,
        0x99b6b68c6d22d785,
        0x3bd0feff01286b09,
        0x822acf9e889a0589,
        0x26206ccb8d1161db,
        0x8e82c804a9d15b64,
    ];
    let mut reader = Mp4VideoReader::open(&fixture("main10_pb_three_slices_wpp_320x238.mp4"))?;
    for (index, digest) in expected.into_iter().enumerate() {
        let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
        assert_eq!((frame.width, frame.height, frame.bit_depth), (320, 238, 10));
        assert_eq!(frame.timestamp_us, index as u64 * 200_000);
        assert_eq!(rgb_digest(&frame.rgb8_data), digest, "frame {index}");
    }
    assert!(reader.next_frame()?.is_none());
    Ok(())
}

#[test]
fn software_hevc_slice_boundary_filters_match_hm() -> Result<(), Box<dyn std::error::Error>> {
    // Main 10 testsrc2 with two independent WPP slices. The lower slice
    // enables cross-slice filtering. Both slices use deblocking and SAO.
    // Golden RGB digests use YUV decoded by HM 16.20.
    let expected = [
        0xd3a8ec248a1b7407,
        0xee85ca653f15f3e0,
        0x5fd3ebfb253ec831,
        0x6160b59713b49dbf,
        0x9dbae7f8f1b9abc1,
        0xe3ed848af21ff2b2,
        0xc1c8fe38f29178dd,
        0xa495bdf7d2978794,
        0xa8e95c708e2bf3c7,
    ];
    let mut reader =
        Mp4VideoReader::open(&fixture("main10_pb_slice_boundary_filters_328x200.mp4"))?;
    for (index, digest) in expected.into_iter().enumerate() {
        let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
        assert_eq!((frame.width, frame.height, frame.bit_depth), (328, 200, 10));
        assert_eq!(frame.timestamp_us, index as u64 * 200_000);
        assert_eq!(rgb_digest(&frame.rgb8_data), digest, "frame {index}");
    }
    assert!(reader.next_frame()?.is_none());
    Ok(())
}

#[test]
fn software_hevc_dependent_segments_match_hm() -> Result<(), Box<dyn std::error::Error>> {
    // HM 16.20 divides Main pictures into segments of two CTUs without WPP.
    // The Main 10 stream uses two rows per segment with WPP and five temporal
    // sublayers. Higher sublayers reference pictures signaled as TSA_N.
    let cases: [(_, _, _, &[u64]); 2] = [
        (
            "main_dependent_segment_ctus_176x144.mp4",
            144,
            8,
            &[
                0x9fe0b52654c2705f,
                0x58f75b579728f38f,
                0xb53651fd2f79ea87,
                0xc18ce85dee1c8116,
                0xe7104d91aaff766f,
            ],
        ),
        (
            "main10_dependent_wpp_sublayers_176x200.mp4",
            200,
            10,
            &[
                0x14511749bdcfb31c,
                0xb63019ddfeb65f00,
                0x8d0a9ce2d6bfe277,
                0x14aafd0d1c849e97,
                0x617da605725c53a0,
                0xa341f5be074d8fc6,
                0x31d532a610d5c48e,
                0xc8b7c47c6e7bc9d7,
                0xdfe20e63876c6a4b,
            ],
        ),
    ];
    for (name, height, depth, expected) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, &digest) in expected.iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (176, height, depth)
            );
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(frame.keyframe, index == 0);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn software_hevc_independent_slice_ctus_match_hm() -> Result<(), Box<dyn std::error::Error>> {
    // HM 16.20 uses independent slices of two CTUs in pictures three CTUs wide.
    // Main tests boundaries without cross-slice filters. Main 10 uses WPP,
    // a reordered GOP, and deblocking and SAO across slice boundaries.
    let cases: [(_, _, &[u64]); 2] = [
        (
            "main_independent_slice_ctus_176x144.mp4",
            8,
            &[
                0xf43a779befe1af9f,
                0xf25045088faaf3c5,
                0x3c9cbe0ac9ab438d,
                0x97b4683f9ac5d2a1,
                0xd94025522a9c14eb,
            ],
        ),
        (
            "main10_independent_slice_ctus_wpp_176x144.mp4",
            10,
            &[
                0x08f5cfad8d261f88,
                0x5cb949442ebf23c7,
                0xa8488462bf72955f,
                0xf79c9a755742c8ba,
                0x76dd0a7c11cc7ebe,
                0x9cfc887c295b3c54,
                0x250e3a0e184a26f6,
                0x0cd2cd8a9c4e3eff,
                0x11a5b59d6a6feb33,
            ],
        ),
    ];
    for (name, depth, expected) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, &digest) in expected.iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (176, 144, depth)
            );
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(frame.keyframe, index == 0);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn software_hevc_transform_skip_matches_hm() -> Result<(), Box<dyn std::error::Error>> {
    // libx265 at CRF 17 with transform skip. A moving test pattern behind a
    // high-contrast grid exercises 4x4 residuals in Main and Main 10.
    let cases = [
        (
            "main_transform_skip_176x144.mp4",
            8,
            [
                0x00596e497af8f680,
                0xbd5f1dedb6cc568b,
                0xb036e1687d2a4c61,
                0x36058d9bed2d46b6,
                0xc51fd218fce1c8db,
                0xad407cde816515a5,
                0xfcee6a7f0e2e3a98,
                0xdec74be801448632,
            ],
        ),
        (
            "main10_transform_skip_176x144.mp4",
            10,
            [
                0xc9e106be1a26694b,
                0x75008e186168bd96,
                0x9f2350f453cffd37,
                0x2de9b0dafd293034,
                0xd1060bc84c1c9b13,
                0x9eb6c50dbb463540,
                0xa04ce1004c71d201,
                0x85cc4c78ee0e9217,
            ],
        ),
    ];
    for (name, depth, expected) in cases {
        let mut reader = Mp4VideoReader::open(&fixture(name))?;
        for (index, digest) in expected.into_iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (176, 144, depth)
            );
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn software_hevc_long_term_poc_wrap_matches_hm() -> Result<(), Box<dyn std::error::Error>> {
    // Main 10, with four-bit POC LSBs. The first P slice uses an SPS long-term
    // entry. Later slices carry explicit entries, including MSB cycles across
    // two POC wraps. Golden output comes from HM 16.20.
    let expected = [
        0xc9e106be1a26694b,
        0x75008e186168bd96,
        0x9f2350f453cffd37,
        0x2de9b0dafd293034,
        0xd1060bc84c1c9b13,
        0x9eb6c50dbb463540,
        0xa04ce1004c71d201,
        0x85cc4c78ee0e9217,
    ];
    let mut reader = Mp4VideoReader::open(&fixture("main10_long_term_poc_wrap_176x144.mp4"))?;
    for pass in 0..2 {
        for (index, digest) in expected.into_iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!((frame.width, frame.height, frame.bit_depth), (176, 144, 10));
            assert_eq!(frame.timestamp_us, index as u64 * 200_000);
            assert_eq!(
                rgb_digest(&frame.rgb8_data),
                digest,
                "pass {pass}, frame {index}"
            );
        }
        assert!(reader.next_frame()?.is_none());
        reader.seek_start();
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "vaapi", not(feature = "nvdec")))]
#[test]
#[ignore = "requires a VA-API render node with HEVC Main and Main 10 support"]
fn vaapi_hevc_main_and_main10_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>> {
    use yscv_video::hw_decode::HwBackend;

    // libx265 at 320x238 and 8 fps with B pictures. The weighted stream varies
    // luma and chroma. The WPP stream uses three temporal sublayers.
    // FNV-1a digests of the FFmpeg output converted with the same BT.601 matrix.
    let cases = [
        (
            "vaapi_main_weighted_320x238.mp4",
            8,
            [
                0xeff3a24c5fddbb42,
                0xcc14ddccf3d05dbd,
                0x89603cf7e7c55e55,
                0x28a7fde547b59044,
                0xd81ecaf62fc6e1ce,
                0x9e6ed21b3da35f66,
                0x50459160d3a98340,
                0xc469e88ed0b04431,
                0x6d53471c1968e1f7,
            ],
        ),
        (
            "vaapi_main10_320x238.mp4",
            10,
            [
                0xb404b6a7e5f34c5d,
                0x772ad9d3b5f302be,
                0x6fcd97f0c2dabf90,
                0x2f917f700612ff52,
                0x8764de4cd4168312,
                0xffab5160b273be2c,
                0x2f7f60f53b14a602,
                0xb7b7347d9a73f6dd,
                0xc270d02307b5be05,
            ],
        ),
        (
            "vaapi_main_wpp_320x238.mp4",
            8,
            [
                0x8b406b203e1efbf2,
                0x828f361ab91442cb,
                0x982d558007ae47a9,
                0x736a4b0248c1eed6,
                0xdea2364307ae3f30,
                0x9f6ce2906d4d8134,
                0x74210557c07ec3dd,
                0xce229183ef978c50,
                0x5afb4e24dbfe215f,
            ],
        ),
    ];
    for (name, bit_depth, digests) in cases {
        let mut reader = Mp4VideoReader::open_hw(&fixture(name))?;
        for (index, digest) in digests.into_iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(reader.hw_backend(), HwBackend::Vaapi);
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (320, 238, bit_depth)
            );
            assert_eq!(frame.timestamp_us, index as u64 * 125_000);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[cfg(all(target_os = "linux", feature = "vaapi", not(feature = "nvdec")))]
#[test]
#[ignore = "requires a VA-API render node with HEVC Main support"]
fn vaapi_hevc_tiles_and_dependent_segments_match_ffmpeg() -> Result<(), Box<dyn std::error::Error>>
{
    use yscv_video::hw_decode::HwBackend;

    // Kvazaar testsrc2 clips at 8 fps. The uniform grid uses one slice, the
    // explicit grid uses a slice per tile, and the WPP clip uses a dependent
    // segment per row after the first. The latter's entry points were removed
    // from the first slice header because each row is in its own NAL unit.
    let cases: [(_, _, _, &[u64]); 3] = [
        (
            "vaapi_main_tiles_uniform_520x152.mp4",
            520,
            152,
            &[
                0x4bb4b4d4c9fe461a,
                0xaa7cb79f0a2c9e56,
                0x106513c417f07dac,
                0x617711b982c054ec,
                0x23bed65d023dffa8,
                0xca8a387577f028c2,
                0x973dc11044486102,
                0x1689a84775000978,
                0xbec9bab411610cad,
            ],
        ),
        (
            "vaapi_main_tiles_explicit_648x200.mp4",
            648,
            200,
            &[
                0xae15009d399ceea2,
                0x332710404dc2d44e,
                0xb0175748219153bd,
                0xa35eb3ac8265e342,
                0x656ba5de35a27292,
                0xd7a6915c8bd68543,
                0x7ef7e6d515c6caa7,
                0xbe82c56d24d8ec95,
                0x0a75883f6997b8cf,
            ],
        ),
        (
            "vaapi_main_dependent_wpp_328x200.mp4",
            328,
            200,
            &[
                0x9723d2a03dcbd295,
                0x316ed01113027122,
                0x836ae64b1708e4b0,
                0x79bc7418bd945893,
                0xe323732984192e63,
            ],
        ),
    ];
    for (name, width, height, digests) in cases {
        let mut reader = Mp4VideoReader::open_hw(&fixture(name))?;
        for (index, &digest) in digests.iter().enumerate() {
            let frame = reader.next_frame()?.ok_or("missing HEVC frame")?;
            assert_eq!(reader.hw_backend(), HwBackend::Vaapi);
            assert_eq!(
                (frame.width, frame.height, frame.bit_depth),
                (width, height, 8)
            );
            assert_eq!(frame.timestamp_us, index as u64 * 125_000);
            assert_eq!(rgb_digest(&frame.rgb8_data), digest, "{name} frame {index}");
        }
        assert!(reader.next_frame()?.is_none());
    }
    Ok(())
}

#[test]
fn hevc_applies_the_sps_conformance_window() -> Result<(), Box<dyn std::error::Error>> {
    // testsrc2, 128x94 at 8 fps, two libx265 IDRs coded as 128x96.
    let mut reader = Mp4VideoReader::open(&fixture("main_crop_128x94.mp4"))?;
    for timestamp in [0, 125_000] {
        let frame = reader.next_frame()?.ok_or("missing cropped HEVC frame")?;
        assert_eq!((frame.width, frame.height), (128, 94));
        assert_eq!(frame.timestamp_us, timestamp);
        assert_eq!(frame.rgb8_data.len(), 128 * 94 * 3);
    }
    assert!(reader.next_frame()?.is_none());
    reader.seek_start();
    let frame = reader
        .next_frame_luma_only()?
        .ok_or("missing HEVC frame after seek")?;
    assert_eq!((frame.width, frame.height), (128, 94));
    Ok(())
}

fn assert_frame_dimensions(rgb_len: usize, width: usize, height: usize) {
    let expected = width * height * 3;
    assert_eq!(
        rgb_len, expected,
        "RGB buffer size mismatch: expected {expected} ({width}x{height}*3), got {rgb_len}"
    );
}

fn pixel_range(rgb: &[u8]) -> (u8, u8) {
    let min = rgb.iter().copied().min().unwrap_or(0);
    let max = rgb.iter().copied().max().unwrap_or(0);
    (min, max)
}

#[test]
fn hevc_main_ionly_decodes_without_panic() {
    let path = fixture("main_ionly_320x240.mp4");
    assert!(path.exists(), "fixture missing: {}", path.display());
    let mut reader = Mp4VideoReader::open(&path).expect("open Main I-only HEVC fixture");

    let mut decoded_count = 0usize;
    while let Ok(Some(frame)) = reader.next_frame() {
        assert_eq!(frame.width, 320);
        assert_eq!(frame.height, 240);
        assert_frame_dimensions(frame.rgb8_data.len(), 320, 240);
        // 8-bit Main profile should report bit_depth = 8.
        assert_eq!(
            frame.bit_depth, 8,
            "Main profile must report bit_depth=8, got {}",
            frame.bit_depth
        );
        let (min, max) = pixel_range(&frame.rgb8_data);
        assert!(
            max > min,
            "frame {decoded_count} is uniform ({min}=={max}); decoder probably failed silently"
        );
        decoded_count += 1;
    }
    assert!(
        decoded_count > 0,
        "Main I-only fixture should produce at least one decoded frame"
    );
}

#[test]
fn hevc_main_pb_decodes_without_panic() {
    // P/B frames without weighted prediction. This validates the existing
    // motion-compensation path under inter prediction.
    let path = fixture("main_pb_320x240.mp4");
    assert!(path.exists(), "fixture missing: {}", path.display());
    let mut reader = Mp4VideoReader::open(&path).expect("open Main P/B HEVC fixture");

    let mut decoded_count = 0usize;
    while let Some(frame) = reader.next_frame().expect("decode HEVC P/B frame") {
        assert_eq!(frame.width, 320);
        assert_eq!(frame.height, 240);
        assert_frame_dimensions(frame.rgb8_data.len(), 320, 240);
        assert_eq!(frame.bit_depth, 8);
        let (min, max) = pixel_range(&frame.rgb8_data);
        assert!(
            max > min,
            "P/B frame {decoded_count} is uniform; decoder may have stalled"
        );
        // The reference frame interval is 1/15 s. Container timestamps use integer microseconds.
        assert_eq!(frame.timestamp_us, decoded_count as u64 * 1_000_000 / 15);
        decoded_count += 1;
    }
    assert_eq!(decoded_count, 15);
    reader.seek_start();
    assert_eq!(
        reader
            .next_frame()
            .expect("decode after seek")
            .expect("first frame")
            .timestamp_us,
        0
    );
}

#[test]
fn hevc_main_pb_weighted_decodes_without_panic() {
    // P/B frames WITH weighted prediction (libx265 `weightp=2:weightb=1`).
    // added the slice-header full parser, L0/L1 reference list
    // construction, and the §8.5.3.3.4 weighted-prediction formulas in MC.
    // This test validates that the weighted-prediction code path runs end
    // to end without panicking and produces non-uniform output.
    let path = fixture("main_pb_weighted_320x240.mp4");
    assert!(path.exists(), "fixture missing: {}", path.display());
    let mut reader = Mp4VideoReader::open(&path).expect("open Main P/B weighted-pred HEVC fixture");

    let mut decoded_count = 0usize;
    while let Ok(Some(frame)) = reader.next_frame() {
        assert_eq!(frame.width, 320);
        assert_eq!(frame.height, 240);
        assert_frame_dimensions(frame.rgb8_data.len(), 320, 240);
        assert_eq!(frame.bit_depth, 8);
        let (min, max) = pixel_range(&frame.rgb8_data);
        assert!(
            max > min,
            "weighted-pred frame {decoded_count} is uniform; weighted MC path may be broken"
        );
        decoded_count += 1;
    }
    assert!(
        decoded_count > 0,
        "Main P/B weighted-pred fixture should produce at least one decoded frame"
    );
}

#[test]
fn hevc_main10_ionly_reports_bit_depth_10() {
    let path = fixture("main10_ionly_320x240.mp4");
    assert!(path.exists(), "fixture missing: {}", path.display());
    let mut reader = Mp4VideoReader::open(&path).expect("open Main10 I-only HEVC fixture");

    let mut decoded_count = 0usize;
    while let Ok(Some(frame)) = reader.next_frame() {
        assert_eq!(frame.width, 320);
        assert_eq!(frame.height, 240);
        assert_frame_dimensions(frame.rgb8_data.len(), 320, 240);
        // Main10 must propagate the source bit depth to the caller.
        assert_eq!(
            frame.bit_depth, 10,
            "Main10 fixture must report bit_depth=10, got {}",
            frame.bit_depth
        );
        let (min, max) = pixel_range(&frame.rgb8_data);
        assert!(
            max > min,
            "Main10 frame {decoded_count} is uniform ({min}=={max}); 10-bit pipeline broken"
        );
        decoded_count += 1;
    }
    assert!(
        decoded_count > 0,
        "Main10 I-only fixture should produce at least one decoded frame"
    );
}

// ---------------------------------------------------------------------------
// integration tests
// ---------------------------------------------------------------------------
//
// One test per fixture. Each test exercises the full
// `Mp4VideoReader::open(...) → next_frame()` path and asserts dimensions,
// RGB length, bit_depth, and that the pixel range is non-uniform. These are
// smoke tests that catch crashes and total decode failure; pixel-level
// correctness is validated by the existing per-feature unit tests in the
// hevc_decoder / hevc_syntax / hevc_filter modules.

/// Helper to drain a fixture and return (frame_count, bit_depth, min, max).
fn decode_fixture(name: &str, expected_bd: u8) -> (usize, u8, u8, u8) {
    let path = fixture(name);
    assert!(path.exists(), "fixture missing: {}", path.display());
    let mut reader = Mp4VideoReader::open(&path).unwrap_or_else(|e| panic!("open {name}: {e}"));
    let mut count = 0usize;
    let mut bd = 0u8;
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    while let Some(frame) = reader
        .next_frame()
        .unwrap_or_else(|e| panic!("next_frame {name}: {e}"))
    {
        assert_eq!(frame.width, 320, "{name} width");
        assert_eq!(frame.height, 240, "{name} height");
        assert_frame_dimensions(frame.rgb8_data.len(), 320, 240);
        assert_eq!(frame.bit_depth, expected_bd, "{name} bit_depth");
        bd = frame.bit_depth;
        let (mn, mx) = pixel_range(&frame.rgb8_data);
        if mn < min_v {
            min_v = mn;
        }
        if mx > max_v {
            max_v = mx;
        }
        count += 1;
    }
    assert!(count > 0, "{name} produced 0 frames");
    assert!(
        max_v > min_v,
        "{name} produced uniform pixel range [{min_v},{max_v}]; decoder may have stalled"
    );
    (count, bd, min_v, max_v)
}

// 4c.1 — non-4:2:0 chroma format coverage

#[test]
fn hevc_yuv422_decodes_without_panic() {
    decode_fixture("main_yuv422_320x240.mp4", 8);
}

#[test]
fn hevc_yuv444_decodes_without_panic() {
    decode_fixture("main_yuv444_320x240.mp4", 8);
}

#[test]
fn hevc_monochrome_decodes_without_panic() {
    decode_fixture("main_mono_320x240.mp4", 8);
}

// 4c.4 / 4c.5 / 4c.6 — tiles, WPP, multi-segment slices

#[test]
fn hevc_tiles_2x2_decodes_without_panic() {
    decode_fixture("main_tiles_320x240.mp4", 8);
}

#[test]
fn hevc_wpp_decodes_without_panic() {
    decode_fixture("main_wpp_320x240.mp4", 8);
}

#[test]
fn hevc_multi_slice_decodes_without_panic() {
    decode_fixture("main_slices_320x240.mp4", 8);
}

// 4c.7 / 4c.8 — ref pic list modification + long-term references

#[test]
fn hevc_ref_modification_decodes_without_panic() {
    decode_fixture("main_ref_modification_320x240.mp4", 8);
}

#[test]
fn hevc_ltrp_decodes_without_panic() {
    decode_fixture("main_ltrp_320x240.mp4", 8);
}

// 4c.9 — separate colour planes (gbrp / chroma_format_idc=3)

#[test]
fn hevc_separate_colour_plane_decodes_without_panic() {
    decode_fixture("main_scp_320x240.mp4", 8);
}

// 4c.10 / 4c.11 — HEVC Range Extensions profiles

#[test]
fn hevc_main422_10_decodes_with_bit_depth_10() {
    decode_fixture("main422_10_320x240.mp4", 10);
}

#[test]
fn hevc_main444_10_decodes_with_bit_depth_10() {
    decode_fixture("main444_10_320x240.mp4", 10);
}

#[test]
fn hevc_main422_12_decodes_with_bit_depth_12() {
    decode_fixture("main422_12_320x240.mp4", 12);
}

// — Rext coding tools test fixtures (kvazaar-generated)

#[test]
fn hevc_rext_transform_skip_decodes_without_panic() {
    decode_fixture("rext_transform_skip_320x240.mp4", 8);
}

#[test]
fn hevc_rext_rdpcm_decodes_without_panic() {
    decode_fixture("rext_rdpcm_320x240.mp4", 8);
}
