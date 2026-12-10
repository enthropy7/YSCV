//! Software AV1 decoding for supported lossless key frames.

use super::av1_obu::{
    Av1FrameHeader, Av1FrameType, Av1ObuType, Av1SequenceConfig, Av1SequenceHeader, Av1TileLayout,
    parse_frame_header_with_end, parse_obus, parse_sequence_header_with_config, split_tile_group,
};
use super::codec::{DecodedFrame, VideoCodec, VideoDecoder};
use super::error::VideoError;

struct PendingFrame {
    header: Av1FrameHeader,
    layout: Av1TileLayout,
    tiles: Vec<Vec<u8>>,
}

/// Software decoder for supported lossless monochrome and color AV1 key frames.
/// Unsupported frame syntax returns [`VideoError::Unavailable`].
pub struct Av1Decoder {
    seq_header: Option<Av1SequenceHeader>,
    seq_config: Av1SequenceConfig,
    pending: Option<PendingFrame>,
    y_buf: Vec<i16>,
    u_buf: Vec<i16>,
    v_buf: Vec<i16>,
}

impl Av1Decoder {
    /// Create a new AV1 decoder with no state.
    pub fn new() -> Self {
        Self {
            seq_header: None,
            seq_config: Av1SequenceConfig::default(),
            pending: None,
            y_buf: Vec::new(),
            u_buf: Vec::new(),
            v_buf: Vec::new(),
        }
    }

    /// Access the current sequence header, if set.
    pub const fn seq_header(&self) -> Option<&Av1SequenceHeader> {
        self.seq_header.as_ref()
    }

    /// Decode an OBU buffer. Returns a frame once all of its tiles have arrived.
    pub fn decode_obu(
        &mut self,
        data: &[u8],
        timestamp_us: u64,
    ) -> Result<Option<DecodedFrame>, VideoError> {
        let mut result = None;

        for obu in parse_obus(data)? {
            let payload = &data[obu.payload_offset..obu.payload_offset + obu.payload_len];
            let kind = obu.header.obu_type;
            if matches!(
                kind,
                Av1ObuType::SequenceHeader
                    | Av1ObuType::FrameHeader
                    | Av1ObuType::Frame
                    | Av1ObuType::TemporalDelimiter
            ) && self.pending.take().is_some()
            {
                return Err(VideoError::Truncated {
                    what: "AV1 frame tiles before next header",
                });
            }

            match kind {
                Av1ObuType::SequenceHeader => {
                    let (seq, config) = parse_sequence_header_with_config(payload)?;
                    self.seq_header = Some(seq);
                    self.seq_config = config;
                }
                Av1ObuType::FrameHeader | Av1ObuType::Frame => {
                    let seq = self.seq_header.clone().ok_or(VideoError::Missing {
                        what: "AV1 sequence header before frame",
                    })?;
                    let (header, end) =
                        parse_frame_header_with_end(payload, &seq, self.seq_config)?;
                    let layout = end.filter(|_| reconstructs_lossless(&seq, &header)).ok_or(
                        VideoError::Unavailable {
                            what: "software AV1 reconstruction for this frame",
                        },
                    )?;
                    let end = layout.header_bits;
                    if kind == Av1ObuType::FrameHeader {
                        let rest = &payload[end / 8..];
                        let stop = 1 << (7 - end % 8);
                        if rest.len() != 1 || rest[0] & (stop | (stop - 1)) != stop {
                            return Err(VideoError::Malformed {
                                what: "AV1 frame header trailing bits",
                            });
                        }
                        self.pending = Some(PendingFrame {
                            header,
                            layout,
                            tiles: Vec::new(),
                        });
                    } else {
                        if !end.is_multiple_of(8) && payload[end / 8] & (0xff >> (end % 8)) != 0 {
                            return Err(VideoError::Malformed {
                                what: "AV1 frame header byte alignment",
                            });
                        }
                        let tiles = split_tile_group(
                            &payload[end.div_ceil(8)..],
                            &header.tile_info,
                            layout.tile_bits,
                            0,
                            true,
                        )?;
                        result =
                            Some(self.decode_frame(&seq, &header, layout, &tiles, timestamp_us)?);
                    }
                }
                Av1ObuType::TileGroup => {
                    if let Some(pending) = &mut self.pending {
                        let tiles = split_tile_group(
                            payload,
                            &pending.header.tile_info,
                            pending.layout.tile_bits,
                            pending.tiles.len(),
                            false,
                        )?;
                        pending.tiles.extend(tiles.into_iter().map(<[u8]>::to_vec));
                        if pending.tiles.len() == pending.header.tile_info.tile_count as usize
                            && let Some(pending) = self.pending.take()
                        {
                            let seq = self.seq_header.clone().ok_or(VideoError::Missing {
                                what: "AV1 sequence header",
                            })?;
                            let tiles: Vec<_> = pending.tiles.iter().map(Vec::as_slice).collect();
                            result = Some(self.decode_frame(
                                &seq,
                                &pending.header,
                                pending.layout,
                                &tiles,
                                timestamp_us,
                            )?);
                        }
                    }
                }
                _ => {}
            }
        }

        Ok(result)
    }

    /// Decode a complete frame (after all tile groups have been received).
    fn decode_frame(
        &mut self,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
        layout: Av1TileLayout,
        tiles: &[&[u8]],
        timestamp_us: u64,
    ) -> Result<DecodedFrame, VideoError> {
        let width = fh.frame_width as usize;
        let height = fh.frame_height as usize;

        if width == 0 || height == 0 {
            return Err(VideoError::InvalidDimensions {
                what: "AV1 frame",
                width,
                height,
            });
        }

        let chroma_w = if seq.monochrome {
            0
        } else {
            (width + seq.subsampling_x as usize) >> seq.subsampling_x as usize
        };
        let chroma_h = if seq.monochrome {
            0
        } else {
            (height + seq.subsampling_y as usize) >> seq.subsampling_y as usize
        };

        // Resize working buffers
        let y_size = width * height;
        let uv_size = chroma_w * chroma_h;
        self.y_buf.clear();
        self.y_buf.resize(y_size, 0);
        self.u_buf.clear();
        self.u_buf.resize(uv_size, 0);
        self.v_buf.clear();
        self.v_buf.resize(uv_size, 0);

        if tiles.len() != fh.tile_info.tile_count as usize {
            return Err(VideoError::Truncated {
                what: "AV1 frame tiles",
            });
        }
        let sb_size = seq.sb_size();
        let chroma_shifts = [
            usize::from(seq.subsampling_x),
            usize::from(seq.subsampling_y),
        ];
        let options = super::av1_lossless::LosslessOptions {
            sb_size,
            bit_depth: seq.bit_depth,
            disable_cdf_update: fh.disable_cdf_update,
            edge_filter: seq.enable_intra_edge_filter,
            filter_intra: seq.enable_filter_intra,
            chroma_shifts: (!seq.monochrome).then_some(chroma_shifts),
            screen_tools: fh.allow_screen_content_tools,
            allow_intrabc: layout.allow_intrabc,
        };
        let mut tiles = tiles.iter().copied();
        let mut y = 0;
        for &rows in &fh.tile_info.tile_row_heights {
            let tile_height = (rows as usize * sb_size).min(height - y);
            let mut x = 0;
            for &cols in &fh.tile_info.tile_col_widths {
                let tile_width = (cols as usize * sb_size).min(width - x);
                let tile = tiles.next().ok_or(VideoError::Truncated {
                    what: "AV1 frame tiles",
                })?;
                let uv_offset = if seq.monochrome {
                    0
                } else {
                    (y >> chroma_shifts[1]) * chroma_w + (x >> chroma_shifts[0])
                };
                super::av1_lossless::decode_tile(
                    tile,
                    tile_width,
                    tile_height,
                    options,
                    [
                        (&mut self.y_buf[y * width + x..], width),
                        (&mut self.u_buf[uv_offset..], chroma_w),
                        (&mut self.v_buf[uv_offset..], chroma_w),
                    ],
                )?;
                x += tile_width;
            }
            y += tile_height;
        }
        if !seq.monochrome {
            let (rgb8_data, rgb16_data) = self.lossless_color_rgb(seq, width, chroma_w)?;
            return Ok(DecodedFrame {
                width,
                height,
                rgb8_data,
                rgb16_data,
                timestamp_us,
                keyframe: true,
                bit_depth: seq.bit_depth,
            });
        }
        let depth_shift = seq.bit_depth - 8;
        let display_luma = |y: i16| {
            if self.seq_config.full_range {
                y as u16
            } else {
                let low = 16 << depth_shift;
                let span = 219 << depth_shift;
                let max = (1 << seq.bit_depth) - 1;
                (((i32::from(y) - low).clamp(0, span) * max + span / 2) / span) as u16
            }
        };
        Ok(DecodedFrame {
            width,
            height,
            rgb8_data: self
                .y_buf
                .iter()
                .flat_map(|&y| [(display_luma(y) >> depth_shift) as u8; 3])
                .collect(),
            rgb16_data: (seq.bit_depth > 8).then(|| {
                self.y_buf
                    .iter()
                    .flat_map(|&y| [display_luma(y); 3])
                    .collect()
            }),
            timestamp_us,
            keyframe: true,
            bit_depth: seq.bit_depth,
        })
    }

    fn lossless_color_rgb(
        &self,
        seq: &Av1SequenceHeader,
        width: usize,
        chroma_width: usize,
    ) -> Result<(Vec<u8>, Option<Vec<u16>>), VideoError> {
        let identity = self.seq_config.matrix_coefficients == 0
            && self.seq_config.full_range
            && seq.subsampling_x == 0
            && seq.subsampling_y == 0;
        let (kr, kb) = match self.seq_config.matrix_coefficients {
            0 if identity => (0.0, 0.0),
            1 => (0.2126, 0.0722),       // BT.709
            2 | 5 | 6 => (0.299, 0.114), // Unspecified, BT.470BG, SMPTE 170M
            4 => (0.30, 0.11),           // FCC
            7 => (0.2122, 0.0865),       // SMPTE 240M
            9 => (0.2627, 0.0593),       // BT.2020 non-constant luminance
            _ => {
                return Err(VideoError::Unavailable {
                    what: "software AV1 color matrix",
                });
            }
        };
        let depth_shift = seq.bit_depth - 8;
        let max = (1 << seq.bit_depth) - 1;
        let mid = 1 << (seq.bit_depth - 1);
        let (y_offset, y_range, uv_range) = if self.seq_config.full_range {
            (0, max, max)
        } else {
            (16 << depth_shift, 219 << depth_shift, 224 << depth_shift)
        };
        let q14 =
            |gain: f64, range| (gain * f64::from(max) * 16384.0 / f64::from(range)).round() as i32;
        let kg = 1.0 - kr - kb;
        let cy = q14(1.0, y_range);
        let crv = q14(2.0 * (1.0 - kr), uv_range);
        let cbu = q14(2.0 * (1.0 - kb), uv_range);
        let cgu = q14(2.0 * kb * (1.0 - kb) / kg, uv_range);
        let cgv = q14(2.0 * kr * (1.0 - kr) / kg, uv_range);
        let mut rgb8 = Vec::with_capacity(self.y_buf.len() * 3);
        let mut rgb16 = (depth_shift != 0).then(|| Vec::with_capacity(self.y_buf.len() * 3));
        for (row, samples) in self.y_buf.chunks_exact(width).enumerate() {
            let chroma_start = (row >> seq.subsampling_y) * chroma_width;
            for (col, &luma) in samples.iter().enumerate() {
                let chroma_idx = chroma_start + (col >> seq.subsampling_x);
                let cb = self.u_buf[chroma_idx];
                let cr = self.v_buf[chroma_idx];
                let rgb = if identity {
                    [cr as u16, luma as u16, cb as u16]
                } else {
                    let y = (i32::from(luma) - y_offset) * cy;
                    let u = i32::from(cb) - mid;
                    let v = i32::from(cr) - mid;
                    [y + crv * v, y - cgu * u - cgv * v, y + cbu * u]
                        .map(|value| ((value + 8192) >> 14).clamp(0, max) as u16)
                };
                rgb8.extend(rgb.map(|value| (value >> depth_shift) as u8));
                if let Some(rgb16) = &mut rgb16 {
                    rgb16.extend(rgb);
                }
            }
        }
        Ok((rgb8, rgb16))
    }
}

fn reconstructs_lossless(seq: &Av1SequenceHeader, fh: &Av1FrameHeader) -> bool {
    !seq.film_grain_params_present
        && fh.frame_type == Av1FrameType::KeyFrame
        && fh.show_frame
        && !fh.use_superres
        && !fh.segmentation_params.enabled
        && fh.tx_mode == 0
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoDecoder for Av1Decoder {
    fn codec(&self) -> VideoCodec {
        VideoCodec::Av1
    }

    fn decode(
        &mut self,
        data: &[u8],
        timestamp_us: u64,
    ) -> Result<Option<DecodedFrame>, VideoError> {
        self.decode_obu(data, timestamp_us)
    }

    fn flush(&mut self) -> Result<Vec<DecodedFrame>, VideoError> {
        if self.pending.take().is_some() {
            return Err(VideoError::Truncated {
                what: "AV1 frame tiles",
            });
        }
        Ok(Vec::new())
    }
}

// ---------------------------------------------------------------------------
// Inverse transforms (AV1 reuses similar DCT kernels to HEVC)
// ---------------------------------------------------------------------------

/// Inverse DCT 4x4 for AV1 residual reconstruction.
///
/// The AV1 4x4 DCT uses the same butterfly structure as HEVC's 4x4 DCT,
/// so we delegate to the existing implementation.
pub fn av1_inverse_dct_4x4(coeffs: &[i32; 16], out: &mut [i32; 16]) {
    // AV1 4x4 DCT matrix (identical to HEVC for this size)
    const C: [i32; 4] = [64, 83, 36, 64];

    // Rows
    let mut tmp = [0i32; 16];
    for row in 0..4 {
        let src = &coeffs[row * 4..row * 4 + 4];
        let e0 = C[0] * src[0] + C[0] * src[2];
        let e1 = C[0] * src[0] - C[0] * src[2];
        let o0 = C[1] * src[1] + C[2] * src[3];
        let o1 = C[2] * src[1] - C[1] * src[3];
        tmp[row * 4] = (e0 + o0 + 32) >> 6;
        tmp[row * 4 + 1] = (e1 + o1 + 32) >> 6;
        tmp[row * 4 + 2] = (e1 - o1 + 32) >> 6;
        tmp[row * 4 + 3] = (e0 - o0 + 32) >> 6;
    }

    // Columns
    for col in 0..4 {
        let s0 = tmp[col];
        let s1 = tmp[4 + col];
        let s2 = tmp[8 + col];
        let s3 = tmp[12 + col];
        let e0 = C[0] * s0 + C[0] * s2;
        let e1 = C[0] * s0 - C[0] * s2;
        let o0 = C[1] * s1 + C[2] * s3;
        let o1 = C[2] * s1 - C[1] * s3;
        out[col] = (e0 + o0 + 2048) >> 12;
        out[4 + col] = (e1 + o1 + 2048) >> 12;
        out[8 + col] = (e1 - o1 + 2048) >> 12;
        out[12 + col] = (e0 - o0 + 2048) >> 12;
    }
}

/// Inverse ADST (Asymmetric Discrete Sine Transform) 4x4 for AV1.
///
/// AV1 uses ADST for intra blocks where the prediction direction suggests
/// energy concentration at one edge rather than the corner.
pub fn av1_inverse_adst_4x4(coeffs: &[i32; 16], out: &mut [i32; 16]) {
    // ADST-4 kernel constants (from AV1 spec)
    const SINPI: [i32; 5] = [0, 1321, 2482, 3344, 3803];

    let mut tmp = [0i32; 16];

    // Row transform
    for row in 0..4 {
        let s = &coeffs[row * 4..row * 4 + 4];
        let s0 = SINPI[1] * s[0];
        let s1 = SINPI[2] * s[0];
        let s2 = SINPI[3] * s[1];
        let s3 = SINPI[4] * s[2];
        let s4 = SINPI[1] * s[2];
        let s5 = SINPI[2] * s[3];
        let s6 = SINPI[4] * s[3];
        let s7 = s[0] - s[2] + s[3];

        let x0 = s0 + s3 + s5;
        let x1 = s1 - s4 - s6;
        let x2 = SINPI[3] * s7;
        let x3 = s2;

        tmp[row * 4] = (x0 + 64) >> 7;
        tmp[row * 4 + 1] = (x1 + 64) >> 7;
        tmp[row * 4 + 2] = (x2 + 64) >> 7;
        tmp[row * 4 + 3] = (x3 + 64) >> 7;
    }

    // Column transform (same ADST)
    for col in 0..4 {
        let s = [tmp[col], tmp[4 + col], tmp[8 + col], tmp[12 + col]];
        let s0 = SINPI[1] * s[0];
        let s1 = SINPI[2] * s[0];
        let s2 = SINPI[3] * s[1];
        let s3 = SINPI[4] * s[2];
        let s4 = SINPI[1] * s[2];
        let s5 = SINPI[2] * s[3];
        let s6 = SINPI[4] * s[3];
        let s7 = s[0] - s[2] + s[3];

        let x0 = s0 + s3 + s5;
        let x1 = s1 - s4 - s6;
        let x2 = SINPI[3] * s7;
        let x3 = s2;

        out[col] = (x0 + 2048) >> 12;
        out[4 + col] = (x1 + 2048) >> 12;
        out[8 + col] = (x2 + 2048) >> 12;
        out[12 + col] = (x3 + 2048) >> 12;
    }
}

// ---------------------------------------------------------------------------
// Intra prediction modes (AV1-specific)
// ---------------------------------------------------------------------------

/// AV1 intra prediction modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Av1IntraMode {
    DcPred,
    VPred,
    HPred,
    D45Pred,
    D135Pred,
    D113Pred,
    D157Pred,
    D203Pred,
    D67Pred,
    SmoothPred,
    SmoothVPred,
    SmoothHPred,
    PaethPred,
}

/// DC intra prediction: fills block with average of top+left neighbours.
pub fn av1_intra_dc(top: &[i16], left: &[i16], block_size: usize, out: &mut [i16]) {
    debug_assert!(top.len() >= block_size);
    debug_assert!(left.len() >= block_size);
    debug_assert!(out.len() >= block_size * block_size);

    let sum: i32 = top[..block_size].iter().map(|&v| v as i32).sum::<i32>()
        + left[..block_size].iter().map(|&v| v as i32).sum::<i32>();
    let dc = ((sum + block_size as i32) / (2 * block_size as i32)) as i16;
    out[..block_size * block_size]
        .iter_mut()
        .for_each(|v| *v = dc);
}

/// Vertical intra prediction: copies the top row to every row.
pub fn av1_intra_v(top: &[i16], block_size: usize, out: &mut [i16]) {
    debug_assert!(top.len() >= block_size);
    debug_assert!(out.len() >= block_size * block_size);

    for row in 0..block_size {
        out[row * block_size..(row + 1) * block_size].copy_from_slice(&top[..block_size]);
    }
}

/// Horizontal intra prediction: copies the left column to every column.
pub fn av1_intra_h(left: &[i16], block_size: usize, out: &mut [i16]) {
    debug_assert!(left.len() >= block_size);
    debug_assert!(out.len() >= block_size * block_size);

    for row in 0..block_size {
        let val = left[row];
        out[row * block_size..(row + 1) * block_size]
            .iter_mut()
            .for_each(|v| *v = val);
    }
}

/// Smooth intra prediction (AV1-specific).
///
/// Uses quadratic interpolation between top, left, top-right, and bottom-left
/// reference samples to produce a smooth gradient.
pub fn av1_intra_smooth(
    top: &[i16],
    left: &[i16],
    top_right: i16,
    bottom_left: i16,
    block_size: usize,
    out: &mut [i16],
) {
    debug_assert!(top.len() >= block_size);
    debug_assert!(left.len() >= block_size);
    debug_assert!(out.len() >= block_size * block_size);

    // AV1 smooth prediction weights (simplified: linear interpolation)
    let n = block_size;
    for y in 0..n {
        for x in 0..n {
            // Smooth V component: weighted blend of top[x] and bottom_left
            let smooth_v = ((n - 1 - y) as i32 * top[x] as i32
                + (y + 1) as i32 * bottom_left as i32
                + (n as i32 / 2))
                / n as i32;
            // Smooth H component: weighted blend of left[y] and top_right
            let smooth_h = ((n - 1 - x) as i32 * left[y] as i32
                + (x + 1) as i32 * top_right as i32
                + (n as i32 / 2))
                / n as i32;
            out[y * n + x] = ((smooth_v + smooth_h + 1) >> 1) as i16;
        }
    }
}

/// Paeth intra prediction (AV1-specific).
///
/// For each pixel, selects the reference sample (top, left, or top-left)
/// that is closest to the Paeth predictor `top + left - top_left`.
pub fn av1_intra_paeth(
    top: &[i16],
    left: &[i16],
    top_left: i16,
    block_size: usize,
    out: &mut [i16],
) {
    debug_assert!(top.len() >= block_size);
    debug_assert!(left.len() >= block_size);
    debug_assert!(out.len() >= block_size * block_size);

    for y in 0..block_size {
        for x in 0..block_size {
            let base = top[x] as i32 + left[y] as i32 - top_left as i32;
            let p_top = (base - top[x] as i32).unsigned_abs();
            let p_left = (base - left[y] as i32).unsigned_abs();
            let p_tl = (base - top_left as i32).unsigned_abs();

            out[y * block_size + x] = if p_top <= p_left && p_top <= p_tl {
                top[x]
            } else if p_left <= p_tl {
                left[y]
            } else {
                top_left
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoder_new_has_no_state() {
        let dec = Av1Decoder::new();
        assert!(dec.seq_header().is_none());
        assert!(dec.pending.is_none());
    }

    #[test]
    fn decoder_rejects_frame_without_seq_header() {
        let mut dec = Av1Decoder::new();
        // Build a minimal FrameHeader OBU
        // type=3 (FrameHeader), has_size=1: 0_0011_0_1_0 = 0x1A
        let data = [0x1A, 0x01, 0x00]; // header + size=1 + 1 byte payload
        let result = dec.decode_obu(&data, 0);
        assert!(result.is_err());
    }

    #[test]
    fn intra_dc_prediction() {
        let top = [100i16; 8];
        let left = [100i16; 8];
        let mut out = [0i16; 64];
        av1_intra_dc(&top, &left, 8, &mut out);
        // DC should be 100
        assert!(out.iter().all(|&v| v == 100));
    }

    #[test]
    fn intra_dc_asymmetric() {
        let top = [200i16; 4];
        let left = [0i16; 4];
        let mut out = [0i16; 16];
        av1_intra_dc(&top, &left, 4, &mut out);
        // DC should be (200*4 + 0*4) / 8 = 100
        assert!(out.iter().all(|&v| v == 100));
    }

    #[test]
    fn intra_v_prediction() {
        let top = [10i16, 20, 30, 40];
        let mut out = [0i16; 16];
        av1_intra_v(&top, 4, &mut out);
        for row in 0..4 {
            assert_eq!(out[row * 4], 10);
            assert_eq!(out[row * 4 + 1], 20);
            assert_eq!(out[row * 4 + 2], 30);
            assert_eq!(out[row * 4 + 3], 40);
        }
    }

    #[test]
    fn intra_h_prediction() {
        let left = [10i16, 20, 30, 40];
        let mut out = [0i16; 16];
        av1_intra_h(&left, 4, &mut out);
        for row in 0..4 {
            let expected = left[row];
            assert!(out[row * 4..row * 4 + 4].iter().all(|&v| v == expected));
        }
    }

    #[test]
    fn intra_paeth_prediction() {
        let top = [100i16, 120, 140, 160];
        let left = [100i16, 110, 120, 130];
        let top_left = 100i16;
        let mut out = [0i16; 16];
        av1_intra_paeth(&top, &left, top_left, 4, &mut out);

        // Top-left corner: paeth = top[0]+left[0]-top_left = 100
        // All three refs are 100, should pick top[0] = 100
        assert_eq!(out[0], 100);
        // Verify we get reasonable values (not zeros)
        assert!(out.iter().all(|&v| (100..=160).contains(&v)));
    }

    #[test]
    fn inverse_dct_4x4_identity() {
        // All-zero input should produce all-zero output
        let coeffs = [0i32; 16];
        let mut out = [0i32; 16];
        av1_inverse_dct_4x4(&coeffs, &mut out);
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn inverse_dct_4x4_dc_only() {
        // DC-only: coeffs[0] = 64, rest zero
        let mut coeffs = [0i32; 16];
        coeffs[0] = 64;
        let mut out = [0i32; 16];
        av1_inverse_dct_4x4(&coeffs, &mut out);
        // All output samples should be equal (DC spread evenly)
        let dc = out[0];
        assert!(out.iter().all(|&v| v == dc));
        assert!(dc > 0);
    }

    #[test]
    fn smooth_prediction_produces_gradient() {
        let top = [200i16; 4];
        let left = [50i16; 4];
        let mut out = [0i16; 16];
        av1_intra_smooth(&top, &left, 200, 50, 4, &mut out);
        // Top-left corner should be closer to average of top[0] and left[0]
        // Bottom-right should be closer to average of bottom_left and top_right
        assert!(out[0] > 100); // near top-left
        assert!(out[15] > 100); // near center of gradients
    }

    #[test]
    fn video_decoder_trait_codec() {
        let dec = Av1Decoder::new();
        assert_eq!(dec.codec(), VideoCodec::Av1);
    }

    // These synthetic fixtures were encoded by libaom-av1 with lossless=1.
    // FFmpeg/libdav1d reproduced the input planes at their native bit depth.
    fn verify_lossless_color(
        encoded: &[u8],
        width: usize,
        height: usize,
        depth: u8,
        [sx, sy]: [usize; 2],
        sample: impl Fn(usize, usize, usize) -> i16,
    ) -> Result<DecodedFrame, VideoError> {
        let mut decoder = Av1Decoder::new();
        let frame = decoder
            .decode_obu(encoded, 13)?
            .ok_or(VideoError::Missing {
                what: "AV1 color frame",
            })?;
        assert_eq!(
            (frame.width, frame.height, frame.bit_depth),
            (width, height, depth)
        );
        assert!(frame.keyframe);
        assert_eq!(frame.timestamp_us, 13);
        let chroma_width = width.div_ceil(1 << sx);
        let chroma_height = height.div_ceil(1 << sy);
        for (plane, reconstructed) in [decoder.y_buf, decoder.u_buf, decoder.v_buf]
            .into_iter()
            .enumerate()
        {
            let (w, h) = if plane == 0 {
                (width, height)
            } else {
                (chroma_width, chroma_height)
            };
            assert_eq!(reconstructed.len(), w * h);
            for (i, &actual) in reconstructed.iter().enumerate() {
                let (x, y) = (i % w, i / w);
                assert_eq!(actual, sample(plane, x, y), "plane {plane}, ({x}, {y})");
            }
        }
        Ok(frame)
    }

    #[test]
    fn lossless_yuv420_padded_edges() -> Result<(), VideoError> {
        let encoded = include_bytes!("../tests/fixtures/av1/lossless_yuv420_8.obu");
        verify_lossless_color(encoded, 120, 107, 8, [1, 1], |k, x, y| {
            (((x + y) / 5 * (19 + k) + 3 * k) & 255) as i16
        })?;
        Ok(())
    }

    #[test]
    fn lossless_yuv420_palette() -> Result<(), VideoError> {
        let encoded = include_bytes!("../tests/fixtures/av1/lossless_palette420_10.obu");
        let sample = |k, x, y| {
            let index = if k == 0 {
                (x * 5 + y * 3 + x * y / 17) % 5
            } else {
                (x * 7 + y * 5 + x * y / 13) % 5
            };
            let base = match k {
                0 => 24 + index * 29,
                1 => 44 + index * 23,
                _ => 228 - index * 27,
            };
            (base * 4 + index % 4) as i16
        };
        let frame = verify_lossless_color(encoded, 64, 48, 10, [1, 1], sample)?;
        let rgb16 = frame.rgb16_data.ok_or(VideoError::Missing {
            what: "AV1 RGB16 output",
        })?;
        let (rgb16, _) = rgb16.as_chunks::<3>();
        assert_eq!(rgb16.len(), 64 * 48);
        // BT.709 limited-range reference using a floating-point matrix.
        for (i, pixel) in rgb16.iter().enumerate() {
            let x = i % 64;
            let y = i / 64;
            let luma = (f64::from(sample(0, x, y)) - 64.0) / 876.0;
            let cb = (f64::from(sample(1, x / 2, y / 2)) - 512.0) / 896.0;
            let cr = (f64::from(sample(2, x / 2, y / 2)) - 512.0) / 896.0;
            let r = luma + 1.5748 * cr;
            let b = luma + 1.8556 * cb;
            let g = (luma - 0.2126 * r - 0.0722 * b) / 0.7152;
            for (&actual, reference) in pixel.iter().zip([r, g, b]) {
                assert!(actual.abs_diff((reference.clamp(0.0, 1.0) * 1023.0).round() as u16) <= 1);
            }
        }
        Ok(())
    }

    #[test]
    fn lossless_yuv422_12bit_superblocks() -> Result<(), VideoError> {
        let encoded = include_bytes!("../tests/fixtures/av1/lossless_yuv422_12.obu");
        verify_lossless_color(encoded, 259, 141, 12, [1, 0], |k, x, y| {
            (20 + (x / 16 + y / 8 + 2 * k) * 33) as i16
        })?;
        Ok(())
    }

    #[test]
    fn lossless_gbr444_identity() -> Result<(), VideoError> {
        let encoded = include_bytes!("../tests/fixtures/av1/lossless_gbr444_10.obu");
        let sample = |k, x, y| ((x * 39 + y * 72 + k * 115) & 1023) as i16;
        let frame = verify_lossless_color(encoded, 29, 23, 10, [0, 0], sample)?;
        let rgb16 = frame.rgb16_data.ok_or(VideoError::Missing {
            what: "AV1 RGB16 output",
        })?;
        let (rgb16, _) = rgb16.as_chunks::<3>();
        assert_eq!(rgb16.len(), 29 * 23);
        for (i, pixel) in rgb16.iter().enumerate() {
            let (x, y) = (i % 29, i / 29);
            assert_eq!(*pixel, [2, 0, 1].map(|k| sample(k, x, y) as u16));
        }
        Ok(())
    }
}
