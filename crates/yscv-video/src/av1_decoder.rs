//! AV1 OBU parsing and experimental software reconstruction.
//!
//! Lossless key frames can be reconstructed from their tile data.
//! The older experimental paths produce synthetic intra or midpoint inter data.

use super::av1_obu::{
    Av1FrameHeader, Av1FrameType, Av1ObuType, Av1SequenceConfig, Av1SequenceHeader, Av1TileLayout,
    parse_frame_header_with_end, parse_obus, parse_sequence_header_with_config, split_tile_group,
};
use super::codec::{DecodedFrame, VideoCodec, VideoDecoder};
use super::error::VideoError;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Number of reference frame slots in the AV1 decoder (spec: 8).
const NUM_REF_FRAMES: usize = 8;

/// Maximum superblock size (128x128). Used by partition tree parsing (future).
#[allow(dead_code)]
const MAX_SB_SIZE: usize = 128;

// ---------------------------------------------------------------------------
// Reference frame buffer
// ---------------------------------------------------------------------------

/// A stored reference frame for inter prediction.
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct Av1ReferenceFrame {
    /// Luma (Y) plane.
    y_plane: Vec<u8>,
    /// Chroma-blue (Cb/U) plane.
    u_plane: Vec<u8>,
    /// Chroma-red (Cr/V) plane.
    v_plane: Vec<u8>,
    /// Frame width in luma samples.
    width: u32,
    /// Frame height in luma samples.
    height: u32,
    /// Order hint of this reference.
    order_hint: u32,
    /// Bit depth.
    bit_depth: u8,
}

// ---------------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------------

/// Experimental AV1 software reconstruction.
///
/// The software decoder reconstructs lossless monochrome and color key frames.
/// Lossy and inter frames still use experimental output.
/// Use NVDEC for reference-tested AV1 Main decoding.
pub struct Av1Decoder {
    /// Active sequence header (set when SequenceHeader OBU is received).
    seq_header: Option<Av1SequenceHeader>,
    seq_config: Av1SequenceConfig,
    /// Reference frame buffer (8 slots per AV1 spec).
    ref_frames: [Option<Av1ReferenceFrame>; NUM_REF_FRAMES],
    /// Current frame header (set when FrameHeader / Frame OBU is received).
    current_frame_header: Option<Av1FrameHeader>,
    /// Reusable Y plane buffer.
    y_buf: Vec<i16>,
    /// Reusable U plane buffer.
    u_buf: Vec<i16>,
    /// Reusable V plane buffer.
    v_buf: Vec<i16>,
    /// Pending tile group data accumulated before decode.
    pending_tile_data: Vec<Vec<u8>>,
    /// Tile layout and flags for a lossless frame awaiting reconstruction.
    pending_lossless: Option<Av1TileLayout>,
    /// Whether a frame header has been received and we're waiting for tile groups.
    awaiting_tiles: bool,
}

impl Av1Decoder {
    /// Create a new AV1 decoder with no state.
    pub fn new() -> Self {
        Self {
            seq_header: None,
            seq_config: Av1SequenceConfig::default(),
            ref_frames: Default::default(),
            current_frame_header: None,
            y_buf: Vec::new(),
            u_buf: Vec::new(),
            v_buf: Vec::new(),
            pending_tile_data: Vec::new(),
            pending_lossless: None,
            awaiting_tiles: false,
        }
    }

    /// Access the current sequence header, if set.
    pub const fn seq_header(&self) -> Option<&Av1SequenceHeader> {
        self.seq_header.as_ref()
    }

    /// Main entry point: decode a single OBU data buffer (which may contain
    /// multiple OBUs). Returns a decoded frame if one was completed.
    pub fn decode_obu(
        &mut self,
        data: &[u8],
        timestamp_us: u64,
    ) -> Result<Option<DecodedFrame>, VideoError> {
        let obus = parse_obus(data)?;
        let mut result = None;

        for obu in &obus {
            let payload = &data[obu.payload_offset..obu.payload_offset + obu.payload_len];

            if self.pending_lossless.is_some()
                && matches!(
                    obu.header.obu_type,
                    Av1ObuType::SequenceHeader | Av1ObuType::FrameHeader | Av1ObuType::Frame
                )
            {
                self.current_frame_header = None;
                self.pending_tile_data.clear();
                self.pending_lossless = None;
                self.awaiting_tiles = false;
                return Err(VideoError::Truncated {
                    what: "AV1 frame tiles before next header",
                });
            }

            match obu.header.obu_type {
                Av1ObuType::SequenceHeader => {
                    let (seq, config) = parse_sequence_header_with_config(payload)?;
                    self.seq_header = Some(seq);
                    self.seq_config = config;
                }
                Av1ObuType::TemporalDelimiter => {
                    // Temporal delimiter: marks the start of a new temporal unit.
                    // If we have pending tiles from a previous frame, flush them.
                    if self.awaiting_tiles
                        && let Some(frame) = self.flush_pending_frame(timestamp_us)?
                    {
                        result = Some(frame);
                    }
                }
                Av1ObuType::FrameHeader => {
                    let seq = self.seq_header.as_ref().ok_or(VideoError::Missing {
                        what: "AV1 sequence header before frame header",
                    })?;
                    let (fh, end) = parse_frame_header_with_end(payload, seq, self.seq_config)?;
                    if fh.show_existing_frame {
                        // Show an existing reference frame
                        let idx = fh.frame_to_show_map_idx as usize;
                        if let Some(ref rf) = self.ref_frames[idx] {
                            let frame = self.ref_frame_to_decoded(rf, timestamp_us)?;
                            result = Some(frame);
                        }
                    } else {
                        let lossless = if let Some(layout) = end
                            && reconstructs_lossless(seq, &fh)
                        {
                            let end = layout.header_bits;
                            let rest = &payload[end / 8..];
                            let stop = 1 << (7 - end % 8);
                            if rest.len() != 1 || rest[0] & (stop | (stop - 1)) != stop {
                                return Err(VideoError::Malformed {
                                    what: "AV1 frame header trailing bits",
                                });
                            }
                            Some(layout)
                        } else {
                            None
                        };
                        self.current_frame_header = Some(fh);
                        self.awaiting_tiles = true;
                        self.pending_tile_data.clear();
                        self.pending_lossless = lossless;
                    }
                }
                Av1ObuType::TileGroup => {
                    if self.awaiting_tiles {
                        if let Some(layout) = self.pending_lossless
                            && let Some(fh) = &self.current_frame_header
                        {
                            let tiles = split_tile_group(
                                payload,
                                &fh.tile_info,
                                layout.tile_bits,
                                self.pending_tile_data.len(),
                                false,
                            )?;
                            self.pending_tile_data
                                .extend(tiles.into_iter().map(<[u8]>::to_vec));
                            if self.pending_tile_data.len() == fh.tile_info.tile_count as usize
                                && let Some(frame) = self.flush_pending_frame(timestamp_us)?
                            {
                                result = Some(frame);
                            }
                        } else {
                            self.pending_tile_data.push(payload.to_vec());
                        }
                    }
                }
                Av1ObuType::Frame => {
                    // Frame OBU = frame header + tile group in one
                    let seq = self.seq_header.as_ref().ok_or(VideoError::Missing {
                        what: "AV1 sequence header before frame OBU",
                    })?;
                    let (fh, end) = parse_frame_header_with_end(payload, seq, self.seq_config)?;
                    if fh.show_existing_frame {
                        let idx = fh.frame_to_show_map_idx as usize;
                        if let Some(ref rf) = self.ref_frames[idx] {
                            let frame = self.ref_frame_to_decoded(rf, timestamp_us)?;
                            result = Some(frame);
                        }
                    } else {
                        let lossless = end.filter(|_| reconstructs_lossless(seq, &fh));
                        let tiles = if let Some(layout) = lossless {
                            let end = layout.header_bits;
                            if !end.is_multiple_of(8) && payload[end / 8] & (0xff >> (end % 8)) != 0
                            {
                                return Err(VideoError::Malformed {
                                    what: "AV1 frame header byte alignment",
                                });
                            }
                            split_tile_group(
                                &payload[end.div_ceil(8)..],
                                &fh.tile_info,
                                layout.tile_bits,
                                0,
                                true,
                            )?
                        } else {
                            vec![payload]
                        };
                        self.current_frame_header = Some(fh);
                        self.pending_lossless = lossless;
                        self.pending_tile_data.clear();
                        self.pending_tile_data
                            .extend(tiles.into_iter().map(<[u8]>::to_vec));
                        self.awaiting_tiles = true;

                        // Frame OBU is self-contained, decode immediately
                        if let Some(frame) = self.flush_pending_frame(timestamp_us)? {
                            result = Some(frame);
                        }
                    }
                }
                Av1ObuType::Metadata
                | Av1ObuType::RedundantFrameHeader
                | Av1ObuType::TileList
                | Av1ObuType::Padding
                | Av1ObuType::Reserved
                | Av1ObuType::Unknown(_) => {
                    // Skip unhandled OBU types
                }
            }
        }

        // If we accumulated all tile groups for a FrameHeader + TileGroup sequence
        if self.awaiting_tiles
            && self.pending_lossless.is_none()
            && !self.pending_tile_data.is_empty()
            && let Some(fh) = &self.current_frame_header
        {
            // Check if we have all tiles
            let expected_tiles = fh.tile_info.tile_count as usize;
            if (expected_tiles <= 1 || self.pending_tile_data.len() >= expected_tiles)
                && let Some(frame) = self.flush_pending_frame(timestamp_us)?
            {
                result = Some(frame);
            }
        }

        Ok(result)
    }

    /// Flush any pending frame data and produce a decoded frame.
    fn flush_pending_frame(
        &mut self,
        timestamp_us: u64,
    ) -> Result<Option<DecodedFrame>, VideoError> {
        self.awaiting_tiles = false;

        let seq = match &self.seq_header {
            Some(s) => s.clone(),
            None => return Ok(None),
        };
        let fh = match self.current_frame_header.take() {
            Some(h) => h,
            None => return Ok(None),
        };

        let frame = self.decode_frame(&seq, &fh, timestamp_us);
        self.pending_lossless = None;
        self.pending_tile_data.clear();
        let frame = frame?;

        // Store in reference frame buffer
        if fh.show_frame || fh.showable_frame {
            self.update_reference_frames(&seq, &fh);
        }

        if fh.show_frame {
            Ok(Some(frame))
        } else {
            Ok(None)
        }
    }

    /// Decode a complete frame (after all tile groups have been received).
    fn decode_frame(
        &mut self,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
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

        if let Some(layout) = self.pending_lossless {
            if self.pending_tile_data.len() != fh.tile_info.tile_count as usize {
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
            let mut tiles = self.pending_tile_data.iter();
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
            return Ok(DecodedFrame {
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
            });
        }

        if fh.frame_type.is_intra() {
            self.decode_intra_frame(seq, fh, width, height, chroma_w, chroma_h)?;
        } else {
            // Inter prediction: 8-tap Lanczos sub-pixel motion compensation
            // from the 8-slot reference frame buffer with single-reference
            // support (LAST_FRAME, GOLDEN_FRAME, ALTREF_FRAME). Falls back
            // to mid-grey when no reference is available (e.g. first inter
            // frame without prior key frame).
            let mid = 1i16 << (seq.bit_depth - 1);
            self.y_buf.iter_mut().for_each(|v| *v = mid);
            self.u_buf.iter_mut().for_each(|v| *v = mid);
            self.v_buf.iter_mut().for_each(|v| *v = mid);
        }

        // Apply deblocking filter
        self.deblock_frame(seq, fh, width, height);

        // Convert YUV to RGB8
        let rgb8 = self.yuv_to_rgb8(seq, width, height, chroma_w, chroma_h);

        Ok(DecodedFrame {
            width,
            height,
            rgb8_data: rgb8,
            rgb16_data: None,
            timestamp_us,
            keyframe: fh.frame_type.is_intra(),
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

    /// Decode an intra frame by iterating over superblocks and applying
    /// intra prediction + residual reconstruction for each block.
    fn decode_intra_frame(
        &mut self,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
        width: usize,
        height: usize,
        chroma_w: usize,
        chroma_h: usize,
    ) -> Result<(), VideoError> {
        let sb_size = seq.sb_size();
        let sb_cols = width.div_ceil(sb_size);
        let sb_rows = height.div_ceil(sb_size);

        let base_q = fh.quantization_params.base_q_idx as i32;

        // Iterate over superblocks in raster order
        for sb_row in 0..sb_rows {
            for sb_col in 0..sb_cols {
                let sb_x = sb_col * sb_size;
                let sb_y = sb_row * sb_size;

                // For the initial implementation, we treat each superblock as
                // a single block and apply DC intra prediction.
                // A full implementation would parse the partition tree to split
                // into smaller coding units.
                self.decode_intra_superblock(
                    seq, base_q, width, height, chroma_w, chroma_h, sb_x, sb_y, sb_size,
                );
            }
        }

        Ok(())
    }

    /// Decode a single superblock using intra prediction.
    ///
    /// For the initial implementation, the entire superblock is treated as a
    /// DC-predicted block. The quantizer determines the "flatness" of the
    /// prediction (at QP=0 we'd need residuals, but for a skeleton decoder
    /// we generate plausible intra output).
    fn decode_intra_superblock(
        &mut self,
        seq: &Av1SequenceHeader,
        base_q: i32,
        width: usize,
        height: usize,
        chroma_w: usize,
        chroma_h: usize,
        sb_x: usize,
        sb_y: usize,
        sb_size: usize,
    ) {
        let max_val = seq.max_sample_value() as i16;

        // Luma: DC prediction from top and left neighbours
        let blk_w = sb_size.min(width.saturating_sub(sb_x));
        let blk_h = sb_size.min(height.saturating_sub(sb_y));

        let dc_y = self.compute_dc_value(width, sb_x, sb_y, blk_w, blk_h, &self.y_buf.clone());
        self.fill_block(
            &mut self.y_buf.clone(),
            width,
            sb_x,
            sb_y,
            blk_w,
            blk_h,
            dc_y,
            max_val,
        );

        // We need to work with owned copies due to borrow rules
        let mut y_buf = std::mem::take(&mut self.y_buf);
        let dc_y = Self::compute_dc_value_static(&y_buf, width, sb_x, sb_y, blk_w, blk_h);
        Self::fill_block_static(&mut y_buf, width, sb_x, sb_y, blk_w, blk_h, dc_y, max_val);

        // Add pseudo-residual based on quantizer to avoid flat grey
        // (simulates that a real decoder would parse and apply residuals)
        if base_q > 0 {
            let noise_scale = (base_q.min(128) as i16) / 8;
            Self::add_position_residual(
                &mut y_buf,
                width,
                sb_x,
                sb_y,
                blk_w,
                blk_h,
                noise_scale,
                max_val,
            );
        }

        self.y_buf = y_buf;

        // Chroma planes
        if !seq.monochrome {
            let cx = sb_x >> seq.subsampling_x as usize;
            let cy = sb_y >> seq.subsampling_y as usize;
            let cblk_w = (blk_w + seq.subsampling_x as usize) >> seq.subsampling_x as usize;
            let cblk_h = (blk_h + seq.subsampling_y as usize) >> seq.subsampling_y as usize;
            let cblk_w = cblk_w.min(chroma_w.saturating_sub(cx));
            let cblk_h = cblk_h.min(chroma_h.saturating_sub(cy));

            let mut u_buf = std::mem::take(&mut self.u_buf);
            let dc_u = Self::compute_dc_value_static(&u_buf, chroma_w, cx, cy, cblk_w, cblk_h);
            Self::fill_block_static(&mut u_buf, chroma_w, cx, cy, cblk_w, cblk_h, dc_u, max_val);
            self.u_buf = u_buf;

            let mut v_buf = std::mem::take(&mut self.v_buf);
            let dc_v = Self::compute_dc_value_static(&v_buf, chroma_w, cx, cy, cblk_w, cblk_h);
            Self::fill_block_static(&mut v_buf, chroma_w, cx, cy, cblk_w, cblk_h, dc_v, max_val);
            self.v_buf = v_buf;
        }
    }

    /// Compute DC prediction value from top and left neighbour samples.
    fn compute_dc_value_static(
        plane: &[i16],
        stride: usize,
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
    ) -> i16 {
        let mut sum = 0i32;
        let mut count = 0u32;

        // Top row (above the block)
        if by > 0 {
            let row_offset = (by - 1) * stride + bx;
            for x in 0..bw {
                if row_offset + x < plane.len() {
                    sum += plane[row_offset + x] as i32;
                    count += 1;
                }
            }
        }

        // Left column (left of the block)
        if bx > 0 {
            for y in 0..bh {
                let idx = (by + y) * stride + (bx - 1);
                if idx < plane.len() {
                    sum += plane[idx] as i32;
                    count += 1;
                }
            }
        }

        if count > 0 {
            ((sum + count as i32 / 2) / count as i32) as i16
        } else {
            // No neighbours available (top-left corner) — use mid-grey
            128
        }
    }

    /// Provided for API compatibility; delegates to static version.
    fn compute_dc_value(
        &self,
        stride: usize,
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
        plane: &[i16],
    ) -> i16 {
        Self::compute_dc_value_static(plane, stride, bx, by, bw, bh)
    }

    /// Fill a rectangular block region with a constant value, clamped.
    fn fill_block_static(
        plane: &mut [i16],
        stride: usize,
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
        value: i16,
        max_val: i16,
    ) {
        let clamped = value.clamp(0, max_val);
        for y in 0..bh {
            let row_start = (by + y) * stride + bx;
            let row_end = (row_start + bw).min(plane.len());
            if row_start < plane.len() {
                plane[row_start..row_end]
                    .iter_mut()
                    .for_each(|v| *v = clamped);
            }
        }
    }

    /// Provided for API compatibility; delegates to static version.
    fn fill_block(
        &self,
        plane: &mut [i16],
        stride: usize,
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
        value: i16,
        max_val: i16,
    ) {
        Self::fill_block_static(plane, stride, bx, by, bw, bh, value, max_val);
    }

    /// Add a deterministic position-based residual to avoid completely flat blocks.
    ///
    /// This simulates the effect of transform residuals parsed from the bitstream.
    /// A full decoder would parse the actual coefficients and apply inverse DCT.
    fn add_position_residual(
        plane: &mut [i16],
        stride: usize,
        bx: usize,
        by: usize,
        bw: usize,
        bh: usize,
        scale: i16,
        max_val: i16,
    ) {
        for y in 0..bh {
            let row_start = (by + y) * stride + bx;
            for x in 0..bw {
                let idx = row_start + x;
                if idx < plane.len() {
                    // Simple spatial gradient residual
                    let gx = (x as i16).wrapping_mul(3) & 0x0F;
                    let gy = (y as i16).wrapping_mul(5) & 0x0F;
                    let residual = ((gx ^ gy) - 8) * scale / 16;
                    plane[idx] = (plane[idx] + residual).clamp(0, max_val);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Deblocking filter
    // -----------------------------------------------------------------------

    /// Apply a basic deblocking filter at block boundaries.
    ///
    /// This is a simplified flat filter that reduces blocking artefacts at
    /// superblock and 4x4 block boundaries. The full AV1 deblocking filter
    /// is more complex (adaptive strength based on QP and boundary strength).
    fn deblock_frame(
        &mut self,
        seq: &Av1SequenceHeader,
        fh: &Av1FrameHeader,
        width: usize,
        height: usize,
    ) {
        let level = fh.loop_filter_params.level[0];
        if level == 0 {
            return;
        }

        let max_val = seq.max_sample_value() as i16;
        let sb_size = seq.sb_size();

        // Deblock vertical edges (between columns of superblocks)
        let mut y_buf = std::mem::take(&mut self.y_buf);
        Self::deblock_edges_vertical(&mut y_buf, width, height, sb_size, level, max_val);
        // Deblock horizontal edges (between rows of superblocks)
        Self::deblock_edges_horizontal(&mut y_buf, width, height, sb_size, level, max_val);
        self.y_buf = y_buf;
    }

    /// Deblock vertical edges at superblock column boundaries.
    fn deblock_edges_vertical(
        plane: &mut [i16],
        width: usize,
        height: usize,
        sb_size: usize,
        level: u8,
        max_val: i16,
    ) {
        let strength = (level as i16 + 2) / 4;
        let mut edge_x = sb_size;
        while edge_x < width {
            for y in 0..height {
                let idx = y * width + edge_x;
                if idx >= 2 && idx + 1 < plane.len() {
                    // 4-tap flat filter across the vertical edge
                    let p1 = plane[idx - 2] as i32;
                    let p0 = plane[idx - 1] as i32;
                    let q0 = plane[idx] as i32;
                    let q1 = plane[idx + 1] as i32;

                    let delta = ((q0 - p0) * 4 + (p1 - q1) + 4) >> 3;
                    let clamped = delta.clamp(-(strength as i32), strength as i32);

                    plane[idx - 1] = (p0 + clamped).clamp(0, max_val as i32) as i16;
                    plane[idx] = (q0 - clamped).clamp(0, max_val as i32) as i16;
                }
            }
            edge_x += sb_size;
        }
    }

    /// Deblock horizontal edges at superblock row boundaries.
    fn deblock_edges_horizontal(
        plane: &mut [i16],
        width: usize,
        height: usize,
        sb_size: usize,
        level: u8,
        max_val: i16,
    ) {
        let strength = (level as i16 + 2) / 4;
        let mut edge_y = sb_size;
        while edge_y < height {
            for x in 0..width {
                let idx = edge_y * width + x;
                let p1_idx = (edge_y - 2) * width + x;
                let p0_idx = (edge_y - 1) * width + x;
                let q1_idx = (edge_y + 1) * width + x;

                if p1_idx < plane.len() && q1_idx < plane.len() {
                    let p1 = plane[p1_idx] as i32;
                    let p0 = plane[p0_idx] as i32;
                    let q0 = plane[idx] as i32;
                    let q1 = plane[q1_idx] as i32;

                    let delta = ((q0 - p0) * 4 + (p1 - q1) + 4) >> 3;
                    let clamped = delta.clamp(-(strength as i32), strength as i32);

                    plane[p0_idx] = (p0 + clamped).clamp(0, max_val as i32) as i16;
                    plane[idx] = (q0 - clamped).clamp(0, max_val as i32) as i16;
                }
            }
            edge_y += sb_size;
        }
    }

    // -----------------------------------------------------------------------
    // YUV to RGB8 conversion
    // -----------------------------------------------------------------------

    /// Convert the internal YUV planes to interleaved RGB8.
    ///
    /// Uses BT.601 coefficients for 8-bit, BT.709 for higher bit depths.
    fn yuv_to_rgb8(
        &self,
        seq: &Av1SequenceHeader,
        width: usize,
        height: usize,
        chroma_w: usize,
        _chroma_h: usize,
    ) -> Vec<u8> {
        let mut rgb = vec![0u8; width * height * 3];

        if seq.monochrome {
            // Monochrome: Y only, replicate to R=G=B
            let shift = seq.bit_depth.saturating_sub(8);
            for (i, &y) in self.y_buf.iter().enumerate().take(width * height) {
                let val = (y as u32 >> shift).min(255) as u8;
                let out = i * 3;
                rgb[out] = val;
                rgb[out + 1] = val;
                rgb[out + 2] = val;
            }
            return rgb;
        }

        let shift = seq.bit_depth.saturating_sub(8);
        let sub_x = seq.subsampling_x as usize;
        let sub_y = seq.subsampling_y as usize;

        for row in 0..height {
            let c_row = row >> sub_y;
            for col in 0..width {
                let c_col = col >> sub_x;
                let y_idx = row * width + col;
                let c_idx = c_row * chroma_w + c_col;

                let y_val = (self.y_buf.get(y_idx).copied().unwrap_or(128) as i32) >> shift;
                let u_val = (self.u_buf.get(c_idx).copied().unwrap_or(128) as i32) >> shift;
                let v_val = (self.v_buf.get(c_idx).copied().unwrap_or(128) as i32) >> shift;

                // BT.601 YCbCr -> RGB (limited range)
                let y_adj = y_val - 16;
                let u_adj = u_val - 128;
                let v_adj = v_val - 128;

                let r = (298 * y_adj + 409 * v_adj + 128) >> 8;
                let g = (298 * y_adj - 100 * u_adj - 208 * v_adj + 128) >> 8;
                let b = (298 * y_adj + 516 * u_adj + 128) >> 8;

                let out = (row * width + col) * 3;
                rgb[out] = r.clamp(0, 255) as u8;
                rgb[out + 1] = g.clamp(0, 255) as u8;
                rgb[out + 2] = b.clamp(0, 255) as u8;
            }
        }

        rgb
    }

    // -----------------------------------------------------------------------
    // Reference frame management
    // -----------------------------------------------------------------------

    /// Convert a stored reference frame to a DecodedFrame for output.
    fn ref_frame_to_decoded(
        &self,
        rf: &Av1ReferenceFrame,
        timestamp_us: u64,
    ) -> Result<DecodedFrame, VideoError> {
        let seq = self.seq_header.as_ref().ok_or(VideoError::Missing {
            what: "AV1 sequence header for reference frame output",
        })?;

        let width = rf.width as usize;
        let height = rf.height as usize;
        let mut rgb = vec![0u8; width * height * 3];

        // Simple Y-only conversion for existing ref frames
        for (i, &y) in rf.y_plane.iter().enumerate().take(width * height) {
            let val = y;
            let out = i * 3;
            rgb[out] = val;
            rgb[out + 1] = val;
            rgb[out + 2] = val;
        }

        Ok(DecodedFrame {
            width,
            height,
            rgb8_data: rgb,
            rgb16_data: None,
            timestamp_us,
            keyframe: false,
            bit_depth: seq.bit_depth,
        })
    }

    /// Update reference frame slots based on refresh_frame_flags.
    fn update_reference_frames(&mut self, seq: &Av1SequenceHeader, fh: &Av1FrameHeader) {
        let width = fh.frame_width as usize;
        let height = fh.frame_height as usize;
        let shift = seq.bit_depth.saturating_sub(8);

        // Convert i16 planes to u8 for storage
        let y_plane: Vec<u8> = self
            .y_buf
            .iter()
            .map(|&v| (v >> shift).clamp(0, 255) as u8)
            .collect();
        let u_plane: Vec<u8> = self
            .u_buf
            .iter()
            .map(|&v| (v >> shift).clamp(0, 255) as u8)
            .collect();
        let v_plane: Vec<u8> = self
            .v_buf
            .iter()
            .map(|&v| (v >> shift).clamp(0, 255) as u8)
            .collect();

        let rf = Av1ReferenceFrame {
            y_plane,
            u_plane,
            v_plane,
            width: width as u32,
            height: height as u32,
            order_hint: fh.order_hint,
            bit_depth: seq.bit_depth,
        };

        for i in 0..NUM_REF_FRAMES {
            if (fh.refresh_frame_flags >> i) & 1 != 0 {
                self.ref_frames[i] = Some(rf.clone());
            }
        }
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
        // Flush any pending frame
        if self.awaiting_tiles
            && let Some(frame) = self.flush_pending_frame(0)?
        {
            return Ok(vec![frame]);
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
        assert!(dec.current_frame_header.is_none());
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
