//! Minimal I-frame-only H.264 Baseline encoder.
//!
//! Produces compliant Annex B NAL streams with SPS + PPS + IDR slices.
//! Uses DC intra prediction, forward DCT 4x4, CAVLC entropy coding.

// ---------------------------------------------------------------------------
// Forward quantization scale factors (H.264 spec Table 8-12)
// ---------------------------------------------------------------------------

/// Quantization multiplier factor (MF) for each qp%6 value.
/// Position-dependent: flat scaling matrix positions map to 3 groups.
/// Indices: [qp%6][position_class] where position_class is:
///   0 = positions (0,0),(2,0),(2,2),(0,2)  (MF values row A)
///   1 = positions (1,1),(1,3),(3,1),(3,3)  (MF values row B)
///   2 = all other positions                (MF values row C)
const QUANT_MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// Maps each position (0..16) in raster order to a MF class index (0, 1, or 2).
const POSITION_CLASS: [usize; 16] = [0, 2, 0, 2, 2, 1, 2, 1, 0, 2, 0, 2, 2, 1, 2, 1];

/// H.264 4x4 zigzag scan order: maps raster position to scan index.
const ZIGZAG_SCAN_4X4: [usize; 16] = {
    // From h264_transform.rs ZIGZAG_4X4 which maps scan->raster, we need raster->scan
    let zig: [(usize, usize); 16] = [
        (0, 0),
        (0, 1),
        (1, 0),
        (2, 0),
        (1, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (2, 1),
        (3, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (2, 3),
        (3, 2),
        (3, 3),
    ];
    let mut result = [0usize; 16];
    let mut i = 0;
    while i < 16 {
        let (r, c) = zig[i];
        result[r * 4 + c] = i;
        i += 1;
    }
    result
};

// ---------------------------------------------------------------------------
// Bitstream writer (MSB-first)
// ---------------------------------------------------------------------------

struct BitWriter {
    buf: Vec<u8>,
    current: u8,
    bits_in_current: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
            current: 0,
            bits_in_current: 0,
        }
    }

    fn write_bits(&mut self, value: u32, n: u8) {
        for i in (0..n).rev() {
            let bit = (value >> i) & 1;
            self.current = (self.current << 1) | bit as u8;
            self.bits_in_current += 1;
            if self.bits_in_current == 8 {
                self.buf.push(self.current);
                self.current = 0;
                self.bits_in_current = 0;
            }
        }
    }

    fn write_bit(&mut self, bit: u8) {
        self.write_bits(bit as u32, 1);
    }

    /// Write unsigned Exp-Golomb coded value (ue(v)).
    fn write_ue(&mut self, value: u32) {
        if value == 0 {
            self.write_bit(1);
            return;
        }
        let n = 32 - (value + 1).leading_zeros(); // number of bits for (value+1)
        let leading_zeros = n - 1;
        // Write `leading_zeros` zero bits
        for _ in 0..leading_zeros {
            self.write_bit(0);
        }
        // Write (value+1) in `n` bits
        self.write_bits(value + 1, n as u8);
    }

    /// Write signed Exp-Golomb coded value (se(v)).
    fn write_se(&mut self, value: i32) {
        let code = if value > 0 {
            (value as u32) * 2 - 1
        } else if value < 0 {
            ((-value) as u32) * 2
        } else {
            0
        };
        self.write_ue(code);
    }

    /// Flush remaining bits with trailing 1-bit RBSP alignment.
    fn rbsp_trailing_bits(&mut self) {
        self.write_bit(1);
        while self.bits_in_current != 0 {
            self.write_bit(0);
        }
    }

    fn into_bytes(mut self) -> Vec<u8> {
        if self.bits_in_current > 0 {
            self.current <<= 8 - self.bits_in_current;
            self.buf.push(self.current);
        }
        self.buf
    }
}

// ---------------------------------------------------------------------------
// Forward DCT 4x4
// ---------------------------------------------------------------------------

/// H.264 forward 4x4 integer DCT (core transform Cf, no post-scaling).
///
/// This is the transpose of the inverse transform butterfly from h264_transform.rs.
/// The forward transform matrix is:
///   [ 1  1  1  1 ]
///   [ 2  1 -1 -2 ]
///   [ 1 -1 -1  1 ]
///   [ 1 -2  2 -1 ]
/// (with the factor-of-2 entries using >>1 in the inverse transform)
pub fn forward_dct_4x4(block: &mut [i32; 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            forward_dct_4x4_neon(block);
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if yscv_cpu::host_cpu().features.sse2 {
            unsafe {
                forward_dct_4x4_sse2(block);
            }
            return;
        }
    }

    #[allow(unreachable_code)]
    forward_dct_4x4_scalar(block);
}

fn forward_dct_4x4_scalar(block: &mut [i32; 16]) {
    // Row transform
    for i in 0..4 {
        let base = i * 4;
        let s0 = block[base];
        let s1 = block[base + 1];
        let s2 = block[base + 2];
        let s3 = block[base + 3];

        let p0 = s0 + s3;
        let p1 = s1 + s2;
        let p2 = s1 - s2;
        let p3 = s0 - s3;

        block[base] = p0 + p1;
        block[base + 1] = (p3 << 1) + p2;
        block[base + 2] = p0 - p1;
        block[base + 3] = p3 - (p2 << 1);
    }
    // Column transform
    for j in 0..4 {
        let s0 = block[j];
        let s1 = block[4 + j];
        let s2 = block[8 + j];
        let s3 = block[12 + j];

        let p0 = s0 + s3;
        let p1 = s1 + s2;
        let p2 = s1 - s2;
        let p3 = s0 - s3;

        block[j] = p0 + p1;
        block[4 + j] = (p3 << 1) + p2;
        block[8 + j] = p0 - p1;
        block[12 + j] = p3 - (p2 << 1);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn forward_dct_4x4_neon(block: &mut [i32; 16]) {
    use std::arch::aarch64::*;

    let ptr = block.as_mut_ptr();

    // Row pass
    for i in 0..4 {
        let row = vld1q_s32(ptr.add(i * 4));
        let s0 = vgetq_lane_s32(row, 0);
        let s1 = vgetq_lane_s32(row, 1);
        let s2 = vgetq_lane_s32(row, 2);
        let s3 = vgetq_lane_s32(row, 3);
        let p0 = s0 + s3;
        let p1 = s1 + s2;
        let p2 = s1 - s2;
        let p3 = s0 - s3;
        let out = [p0 + p1, (p3 << 1) + p2, p0 - p1, p3 - (p2 << 1)];
        vst1q_s32(ptr.add(i * 4), vld1q_s32(out.as_ptr()));
    }

    // Column pass
    for j in 0..4 {
        let s0 = *ptr.add(j);
        let s1 = *ptr.add(4 + j);
        let s2 = *ptr.add(8 + j);
        let s3 = *ptr.add(12 + j);
        let p0 = s0 + s3;
        let p1 = s1 + s2;
        let p2 = s1 - s2;
        let p3 = s0 - s3;
        *ptr.add(j) = p0 + p1;
        *ptr.add(4 + j) = (p3 << 1) + p2;
        *ptr.add(8 + j) = p0 - p1;
        *ptr.add(12 + j) = p3 - (p2 << 1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn forward_dct_4x4_sse2(block: &mut [i32; 16]) {
    use std::arch::x86_64::*;

    let ptr = block.as_mut_ptr();

    // Row pass
    for i in 0..4 {
        let row = _mm_loadu_si128(ptr.add(i * 4) as *const __m128i);
        let s0 = _mm_extract_epi32::<0>(row);
        let s1 = _mm_extract_epi32::<1>(row);
        let s2 = _mm_extract_epi32::<2>(row);
        let s3 = _mm_extract_epi32::<3>(row);
        let p0 = s0 + s3;
        let p1 = s1 + s2;
        let p2 = s1 - s2;
        let p3 = s0 - s3;
        let out = _mm_set_epi32(p3 - (p2 << 1), p0 - p1, (p3 << 1) + p2, p0 + p1);
        _mm_storeu_si128(ptr.add(i * 4) as *mut __m128i, out);
    }

    // Column pass (scalar for SSE2)
    for j in 0..4 {
        let s0 = *ptr.add(j);
        let s1 = *ptr.add(4 + j);
        let s2 = *ptr.add(8 + j);
        let s3 = *ptr.add(12 + j);
        let p0 = s0 + s3;
        let p1 = s1 + s2;
        let p2 = s1 - s2;
        let p3 = s0 - s3;
        *ptr.add(j) = p0 + p1;
        *ptr.add(4 + j) = (p3 << 1) + p2;
        *ptr.add(8 + j) = p0 - p1;
        *ptr.add(12 + j) = p3 - (p2 << 1);
    }
}

// ---------------------------------------------------------------------------
// Forward quantization
// ---------------------------------------------------------------------------

/// Quantize a 4x4 block of forward-DCT coefficients.
///
/// `level = (coeff * MF[qp%6][pos] + f) >> qbits`
/// where `qbits = 15 + qp/6`, `f = (1 << qbits) / (intra ? 3 : 6)`.
fn quantize_4x4(coeffs: &mut [i32; 16], qp: u8) {
    let qp = qp.min(51);
    let qp_div6 = (qp / 6) as u32;
    let qp_mod6 = (qp % 6) as usize;
    let qbits = 15 + qp_div6;
    let f = (1i32 << qbits) / 3; // intra rounding offset

    let mf = &QUANT_MF[qp_mod6];
    for i in 0..16 {
        let class = POSITION_CLASS[i];
        let sign = if coeffs[i] < 0 { -1i32 } else { 1i32 };
        let abs_coeff = coeffs[i].abs();
        coeffs[i] = sign * ((abs_coeff * mf[class] + f) >> qbits);
    }
}

/// Dequantize a 4x4 block (inverse of quantize, for round-trip testing).
///
/// Uses the same dequant scale as h264_transform::dequant_4x4.
#[cfg(test)]
fn dequantize_4x4(coeffs: &mut [i32; 16], qp: u8) {
    let qp = qp.min(51) as i32;
    super::h264_transform::dequant_4x4(coeffs, qp);
}

// ---------------------------------------------------------------------------
// CAVLC encoding (write direction — mirrors the decode tables in cavlc.rs)
// ---------------------------------------------------------------------------

/// Encode residual coefficients in scan order, excluding DC for AC blocks.
fn cavlc_encode_block(writer: &mut BitWriter, scan: &[i32], nc: usize) -> usize {
    let mut levels = [0i32; 16];
    let mut total_coeffs = 0;
    let chroma_dc = scan.len() == 4;
    let Some(last_nonzero) = scan.iter().rposition(|&value| value != 0) else {
        write_coeff_token(writer, 0, 0, nc, chroma_dc);
        return 0;
    };

    // Collect non-zero coefficients and count zeros (reverse scan order for CAVLC)
    let mut runs = [0usize; 16];
    let mut run_count = 0usize;
    let mut total_zeros = 0usize;
    let mut current_run = 0usize;

    for &coefficient in scan[..=last_nonzero].iter().rev() {
        if coefficient != 0 {
            if total_coeffs > 0 {
                runs[run_count] = current_run;
                run_count += 1;
            }
            levels[total_coeffs] = coefficient;
            total_coeffs += 1;
            current_run = 0;
        } else {
            current_run += 1;
            total_zeros += 1;
        }
    }
    // Last run (for the last coefficient in reverse order = first non-zero)
    if total_coeffs > 0 {
        runs[run_count] = current_run;
    }

    // Count trailing ones (max 3, must be +/-1)
    let mut trailing_ones = 0usize;
    let mut t1_signs = [0u8; 3]; // 0 = positive, 1 = negative
    for i in 0..total_coeffs.min(3) {
        if levels[i] == 1 || levels[i] == -1 {
            t1_signs[trailing_ones] = if levels[i] < 0 { 1 } else { 0 };
            trailing_ones += 1;
        } else {
            break;
        }
    }

    // Write coeff_token
    write_coeff_token(writer, total_coeffs, trailing_ones, nc, chroma_dc);

    // Write trailing ones signs (in order, 1 bit each)
    for i in 0..trailing_ones {
        writer.write_bit(t1_signs[i]);
    }

    // Write remaining levels
    let mut suffix_length: u8 = if total_coeffs > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };

    for i in trailing_ones..total_coeffs {
        let level = levels[i];
        // Convert level to level_code
        let mut level_code = if level > 0 {
            (level - 1) * 2
        } else {
            -level * 2 - 1
        };

        // Adjust for first non-trailing coefficient
        if i == trailing_ones && trailing_ones < 3 {
            level_code -= 2;
        }

        // Determine level_prefix and suffix
        let (prefix, suffix_val, suffix_len) = encode_level_code(level_code as u32, suffix_length);

        // Write level_prefix as unary (prefix zeros + 1)
        for _ in 0..prefix {
            writer.write_bit(0);
        }
        writer.write_bit(1);

        // Write level_suffix
        if suffix_len > 0 {
            writer.write_bits(suffix_val, suffix_len);
        }

        // Update suffix_length
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if suffix_length < 6 && level.unsigned_abs() > (3 << (suffix_length - 1)) {
            suffix_length += 1;
        }
    }

    // Write total_zeros
    if total_coeffs < scan.len() {
        use super::cavlc::{
            CHROMA_DC_TOTAL_ZEROS_BITS, CHROMA_DC_TOTAL_ZEROS_LEN, TOTAL_ZEROS_BITS,
            TOTAL_ZEROS_LEN,
        };
        let row = total_coeffs - 1;
        let (bits, lengths): (&[u8], &[u8]) = if chroma_dc {
            (
                &CHROMA_DC_TOTAL_ZEROS_BITS[row],
                &CHROMA_DC_TOTAL_ZEROS_LEN[row],
            )
        } else {
            (&TOTAL_ZEROS_BITS[row], &TOTAL_ZEROS_LEN[row])
        };
        writer.write_bits(u32::from(bits[total_zeros]), lengths[total_zeros]);
    }

    // Write run_before for each coefficient (except last)
    let mut zeros_left = total_zeros;
    for i in 0..total_coeffs.saturating_sub(1) {
        if zeros_left == 0 {
            break;
        }
        let run = runs[i];
        let row = zeros_left.min(7) - 1;
        writer.write_bits(
            u32::from(super::cavlc::RUN_BITS[row][run]),
            super::cavlc::RUN_LEN[row][run],
        );
        zeros_left = zeros_left.saturating_sub(run);
    }

    total_coeffs
}

/// Encode level_code into (prefix, suffix_value, suffix_length).
const fn encode_level_code(level_code: u32, suffix_length: u8) -> (u32, u32, u8) {
    if suffix_length == 0 {
        if level_code < 14 {
            (level_code, 0, 0)
        } else if level_code < 30 {
            // prefix=14, suffix is (level_code - 14) in 4 bits
            (14, level_code - 14, 4)
        } else {
            // prefix=15, suffix is (level_code - 30) in 12 bits (escape)
            let suffix_bits = 12u8;
            (15, level_code - 30, suffix_bits)
        }
    } else {
        let shift = suffix_length as u32;
        let prefix = level_code >> shift;
        let suffix = level_code & ((1 << shift) - 1);
        if prefix < 15 {
            (prefix, suffix, suffix_length)
        } else {
            // Escape
            let suffix_bits = 12u8;
            (15, level_code - (15 << shift), suffix_bits)
        }
    }
}

/// Write coeff_token using the same tables as the decoder.
fn write_coeff_token(
    writer: &mut BitWriter,
    total_coeffs: usize,
    trailing_ones: usize,
    nc: usize,
    chroma_dc: bool,
) {
    use super::cavlc::{
        CHROMA_DC_COEFF_TOKEN_BITS, CHROMA_DC_COEFF_TOKEN_LEN, COEFF_TOKEN_BITS, COEFF_TOKEN_LEN,
    };
    let index = 4 * total_coeffs + trailing_ones;
    let (bits, lengths): (&[u8], &[u8]) = if chroma_dc {
        (&CHROMA_DC_COEFF_TOKEN_BITS, &CHROMA_DC_COEFF_TOKEN_LEN)
    } else {
        let row = match nc {
            0..=1 => 0,
            2..=3 => 1,
            4..=7 => 2,
            _ => 3,
        };
        (&COEFF_TOKEN_BITS[row], &COEFF_TOKEN_LEN[row])
    };
    writer.write_bits(u32::from(bits[index]), lengths[index]);
}

/// Neighbor coefficient counts for one component across macroblocks.
struct NonzeroCounts {
    above: Vec<i32>,
    left: [i32; 4],
}

impl NonzeroCounts {
    fn new(width: usize) -> Self {
        Self {
            above: vec![-1; width],
            left: [-1; 4],
        }
    }

    fn write(&mut self, writer: &mut BitWriter, scan: Option<&[i32]>, x: usize, row: usize) {
        let (left, above) = (self.left[row], self.above[x]);
        let nc = if left >= 0 && above >= 0 {
            (left + above + 1) / 2
        } else {
            left.max(above).max(0)
        } as usize;
        let count = scan.map_or(0, |scan| cavlc_encode_block(writer, scan, nc)) as i32;
        self.above[x] = count;
        self.left[row] = count;
    }
}

// ---------------------------------------------------------------------------

/// Insert emulation prevention bytes (0x00 0x00 0x03 before 0x00, 0x01, 0x02, 0x03).
fn add_emulation_prevention(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 128);
    let mut zero_count = 0u32;

    for &byte in rbsp {
        if zero_count >= 2 && byte <= 0x03 {
            out.push(0x03);
            zero_count = 0;
        }
        out.push(byte);
        if byte == 0x00 {
            zero_count += 1;
        } else {
            zero_count = 0;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// NAL unit construction
// ---------------------------------------------------------------------------

/// Write a NAL unit with start code + header + RBSP with emulation prevention.
fn write_nal_unit(output: &mut Vec<u8>, nal_ref_idc: u8, nal_type: u8, rbsp: &[u8]) {
    // Annex B start code
    output.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
    // NAL header: forbidden_zero(1) + nal_ref_idc(2) + nal_unit_type(5)
    let header = (nal_ref_idc << 5) | (nal_type & 0x1F);
    output.push(header);
    // RBSP with emulation prevention
    output.extend_from_slice(&add_emulation_prevention(rbsp));
}

// ---------------------------------------------------------------------------
// RGB8 to YUV420 conversion
// ---------------------------------------------------------------------------

/// Converts RGB8 interleaved to YUV420 planar using BT.601 coefficients.
///
/// Output layout: Y plane (width * height) + U plane (w/2 * h/2) + V plane (w/2 * h/2).
/// Width and height must be even.
/// Replicate a plane's right and bottom edges to reach `dst_w`×`dst_h`
/// (`dst >= src` in both dims). Used to pad frames up to the macroblock grid.
fn pad_plane_edge(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    debug_assert!(src_w > 0 && src_h > 0 && dst_w >= src_w && dst_h >= src_h);
    let mut dst = vec![0u8; dst_w * dst_h];
    for (y, dst_row) in dst.chunks_exact_mut(dst_w).enumerate() {
        let sy = y.min(src_h - 1);
        let src_row = &src[sy * src_w..sy * src_w + src_w];
        dst_row[..src_w].copy_from_slice(src_row);
        dst_row[src_w..].fill(src_row[src_w - 1]);
    }
    dst
}

pub fn rgb8_to_yuv420(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let y_size = width * height;
    let uv_w = width / 2;
    let uv_h = height / 2;
    let uv_size = uv_w * uv_h;
    let mut yuv = vec![0u8; y_size + uv_size * 2];

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            rgb8_to_yuv420_neon(rgb, width, height, &mut yuv);
        }
        return yuv;
    }

    #[allow(unreachable_code)]
    {
        rgb8_to_yuv420_scalar(rgb, width, height, &mut yuv);
        yuv
    }
}

fn rgb8_to_yuv420_scalar(rgb: &[u8], width: usize, height: usize, yuv: &mut [u8]) {
    let y_size = width * height;
    let uv_w = width / 2;

    // Y plane
    for y in 0..height {
        for x in 0..width {
            let idx = (y * width + x) * 3;
            let r = rgb[idx] as i32;
            let g = rgb[idx + 1] as i32;
            let b = rgb[idx + 2] as i32;
            // BT.601: Y = 0.299*R + 0.587*G + 0.114*B
            let luma = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            yuv[y * width + x] = luma.clamp(0, 255) as u8;
        }
    }

    // U and V planes (subsampled 2x2)
    for cy in 0..height / 2 {
        for cx in 0..uv_w {
            let mut r_sum = 0i32;
            let mut g_sum = 0i32;
            let mut b_sum = 0i32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = ((cy * 2 + dy) * width + cx * 2 + dx) * 3;
                    r_sum += rgb[idx] as i32;
                    g_sum += rgb[idx + 1] as i32;
                    b_sum += rgb[idx + 2] as i32;
                }
            }
            let r = r_sum >> 2;
            let g = g_sum >> 2;
            let b = b_sum >> 2;
            // BT.601: Cb = -0.169*R - 0.331*G + 0.500*B + 128
            let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            // BT.601: Cr = 0.500*R - 0.419*G - 0.081*B + 128
            let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            yuv[y_size + cy * uv_w + cx] = u.clamp(0, 255) as u8;
            yuv[y_size + uv_w * (height / 2) + cy * uv_w + cx] = v.clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn rgb8_to_yuv420_neon(rgb: &[u8], width: usize, height: usize, yuv: &mut [u8]) {
    use std::arch::aarch64::*;

    let y_size = width * height;
    let uv_w = width / 2;
    let uv_h = height / 2;

    // Y plane — process 8 pixels at a time
    let coeff_r = vdupq_n_s16(66);
    let coeff_g = vdupq_n_s16(129);
    let coeff_b = vdupq_n_s16(25);
    let offset_y = vdupq_n_s16(16);
    let round = vdupq_n_s16(128);

    for y in 0..height {
        let row_start = y * width * 3;
        let mut x = 0usize;
        while x + 8 <= width {
            let rgb_ptr = rgb.as_ptr().add(row_start + x * 3);
            let rgb_data = vld3_u8(rgb_ptr);
            let r = vreinterpretq_s16_u16(vmovl_u8(rgb_data.0));
            let g = vreinterpretq_s16_u16(vmovl_u8(rgb_data.1));
            let b = vreinterpretq_s16_u16(vmovl_u8(rgb_data.2));

            let yr = vmulq_s16(r, coeff_r);
            let yg = vmulq_s16(g, coeff_g);
            let yb = vmulq_s16(b, coeff_b);
            let ysum = vaddq_s16(vaddq_s16(yr, yg), vaddq_s16(yb, round));
            let yval = vaddq_s16(vshrq_n_s16(ysum, 8), offset_y);
            let yclamped = vqmovun_s16(yval);
            vst1_u8(yuv.as_mut_ptr().add(y * width + x), yclamped);
            x += 8;
        }
        // Scalar tail
        while x < width {
            let idx = row_start + x * 3;
            let r = rgb[idx] as i32;
            let g = rgb[idx + 1] as i32;
            let b = rgb[idx + 2] as i32;
            let luma = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            yuv[y * width + x] = luma.clamp(0, 255) as u8;
            x += 1;
        }
    }

    // U/V planes (scalar for subsampled — 2x2 blocks don't vectorize as cleanly)
    for cy in 0..uv_h {
        for cx in 0..uv_w {
            let mut r_sum = 0i32;
            let mut g_sum = 0i32;
            let mut b_sum = 0i32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = ((cy * 2 + dy) * width + cx * 2 + dx) * 3;
                    r_sum += rgb[idx] as i32;
                    g_sum += rgb[idx + 1] as i32;
                    b_sum += rgb[idx + 2] as i32;
                }
            }
            let r = r_sum >> 2;
            let g = g_sum >> 2;
            let b = b_sum >> 2;
            let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            yuv[y_size + cy * uv_w + cx] = u.clamp(0, 255) as u8;
            yuv[y_size + uv_w * uv_h + cy * uv_w + cx] = v.clamp(0, 255) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// H.264 Encoder
// ---------------------------------------------------------------------------

/// Minimal I-frame-only H.264 Baseline encoder.
///
/// Produces Annex B NAL streams. Each frame is an IDR slice with DC intra
/// prediction, forward DCT 4x4, scalar quantization, and CAVLC entropy coding.
pub struct H264Encoder {
    width: u32,
    height: u32,
    qp: u8,
    frame_num: u32,
}

impl H264Encoder {
    /// Create a new encoder. Width and height must be multiples of 16.
    pub fn new(width: u32, height: u32, qp: u8) -> Self {
        Self {
            width,
            height,
            qp: qp.min(51),
            frame_num: 0,
        }
    }

    /// Encode one frame. Input is YUV420 planar (Y + U + V).
    /// Returns Annex B NAL units (SPS + PPS on first frame, then IDR slice).
    pub fn encode_frame(&mut self, yuv420: &[u8]) -> Vec<u8> {
        let mut output = Vec::with_capacity(yuv420.len() / 4);

        // Emit SPS + PPS on every IDR (needed for random access)
        output.extend_from_slice(&self.build_sps_nal());
        output.extend_from_slice(&self.build_pps_nal());

        // Encode IDR slice
        output.extend_from_slice(&self.encode_idr_slice(yuv420));

        self.frame_num = self.frame_num.wrapping_add(1);
        output
    }

    const fn mb_width(&self) -> u32 {
        self.width.div_ceil(16)
    }

    const fn mb_height(&self) -> u32 {
        self.height.div_ceil(16)
    }

    /// Build SPS NAL unit.
    fn build_sps_nal(&self) -> Vec<u8> {
        let mut w = BitWriter::new();

        // profile_idc = 66 (Baseline)
        w.write_bits(66, 8);
        // constraint_set0_flag through constraint_set5_flag + reserved_zero_2bits
        // Set constraint_set0_flag = 1 (Baseline conformance)
        w.write_bits(0b11000000, 8);
        // level_idc = 30 (Level 3.0 — supports up to 720p at 30fps)
        w.write_bits(30, 8);
        // seq_parameter_set_id = 0
        w.write_ue(0);
        // log2_max_frame_num_minus4 = 0 (max_frame_num = 16)
        w.write_ue(0);
        // pic_order_cnt_type = 0
        w.write_ue(0);
        // log2_max_pic_order_cnt_lsb_minus4 = 0
        w.write_ue(0);
        // max_num_ref_frames = 0 (I-only)
        w.write_ue(0);
        // gaps_in_frame_num_value_allowed_flag = 0
        w.write_bit(0);
        // pic_width_in_mbs_minus1
        w.write_ue(self.mb_width() - 1);
        // pic_height_in_map_units_minus1
        w.write_ue(self.mb_height() - 1);
        // frame_mbs_only_flag = 1
        w.write_bit(1);
        // direct_8x8_inference_flag = 0 (Baseline doesn't need this)
        w.write_bit(0);
        // frame_cropping_flag = 0
        w.write_bit(0);
        // vui_parameters_present_flag = 0
        w.write_bit(0);

        w.rbsp_trailing_bits();
        let rbsp = w.into_bytes();

        let mut nal = Vec::new();
        // nal_ref_idc = 3 (highest priority), nal_unit_type = 7 (SPS)
        write_nal_unit(&mut nal, 3, 7, &rbsp);
        nal
    }

    /// Build PPS NAL unit.
    fn build_pps_nal(&self) -> Vec<u8> {
        let mut w = BitWriter::new();

        // pic_parameter_set_id = 0
        w.write_ue(0);
        // seq_parameter_set_id = 0
        w.write_ue(0);
        // entropy_coding_mode_flag = 0 (CAVLC)
        w.write_bit(0);
        // bottom_field_pic_order_in_frame_present_flag = 0
        w.write_bit(0);
        // num_slice_groups_minus1 = 0
        w.write_ue(0);
        // num_ref_idx_l0_default_active_minus1 = 0
        w.write_ue(0);
        // num_ref_idx_l1_default_active_minus1 = 0
        w.write_ue(0);
        // weighted_pred_flag = 0
        w.write_bit(0);
        // weighted_bipred_idc = 0
        w.write_bits(0, 2);
        // pic_init_qp_minus26 = (qp - 26)
        w.write_se(self.qp as i32 - 26);
        // pic_init_qs_minus26 = 0
        w.write_se(0);
        // chroma_qp_index_offset = 0
        w.write_se(0);
        // deblocking_filter_control_present_flag = 1
        w.write_bit(1);
        // constrained_intra_pred_flag = 0
        w.write_bit(0);
        // redundant_pic_cnt_present_flag = 0
        w.write_bit(0);

        w.rbsp_trailing_bits();
        let rbsp = w.into_bytes();

        let mut nal = Vec::new();
        // nal_ref_idc = 3, nal_unit_type = 8 (PPS)
        write_nal_unit(&mut nal, 3, 8, &rbsp);
        nal
    }

    /// Encode an IDR slice.
    fn encode_idr_slice(&self, yuv420: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::new();

        // Slice header
        // first_mb_in_slice = 0
        w.write_ue(0);
        // slice_type = 7 (I-slice, all MBs intra, allows other slice types)
        // Actually for IDR we use slice_type=2 (I) or 7 (SI). Use 2.
        w.write_ue(2);
        // pic_parameter_set_id = 0
        w.write_ue(0);
        // Every picture is an IDR, so both frame_num and picture order reset.
        w.write_bits(0, 4);
        w.write_ue(self.frame_num & 1); // idr_pic_id
        w.write_bits(0, 4); // pic_order_cnt_lsb
        // dec_ref_pic_marking: no_output_of_prior_pics=0, long_term_reference=0
        w.write_bit(0); // no_output_of_prior_pics_flag
        w.write_bit(0); // long_term_reference_flag
        // slice_qp_delta = 0 (use PPS QP)
        w.write_se(0);
        // deblocking_filter: disable_deblocking_filter_idc = 1 (disabled for simplicity)
        w.write_ue(1);

        let mb_w = self.mb_width() as usize;
        let mb_h = self.mb_height() as usize;
        let src_w = self.width as usize;
        let src_h = self.height as usize;
        let src_uv_w = src_w / 2;
        let src_uv_h = src_h / 2;
        let src_y = &yuv420[..src_w * src_h];
        let uv_offset = src_w * src_h;
        let src_u = &yuv420[uv_offset..uv_offset + src_uv_w * src_uv_h];
        let src_v = &yuv420[uv_offset + src_uv_w * src_uv_h..uv_offset + 2 * src_uv_w * src_uv_h];

        // Macroblock coding operates on 16-aligned dimensions; the input may not
        // be (e.g. 640x360). Pad luma/chroma to the MB grid by edge replication
        // so partial edge macroblocks read valid samples instead of overrunning
        // the buffer. The SPS already advertises the padded MB dimensions.
        let width = mb_w * 16;
        let height = mb_h * 16;
        let uv_w = width / 2;
        let uv_h = height / 2;
        let y_owned;
        let u_owned;
        let v_owned;
        let (y_plane, u_plane, v_plane): (&[u8], &[u8], &[u8]) =
            if width == src_w && height == src_h {
                (src_y, src_u, src_v)
            } else {
                y_owned = pad_plane_edge(src_y, src_w, src_h, width, height);
                u_owned = pad_plane_edge(src_u, src_uv_w, src_uv_h, uv_w, uv_h);
                v_owned = pad_plane_edge(src_v, src_uv_w, src_uv_h, uv_w, uv_h);
                (&y_owned, &u_owned, &v_owned)
            };

        let mut counts = [
            NonzeroCounts::new(mb_w * 4),
            NonzeroCounts::new(mb_w * 2),
            NonzeroCounts::new(mb_w * 2),
        ];
        for mb_y in 0..mb_h {
            for plane in &mut counts {
                plane.left.fill(-1);
            }
            for mb_x in 0..mb_w {
                self.encode_macroblock(
                    &mut w,
                    y_plane,
                    u_plane,
                    v_plane,
                    width,
                    height,
                    uv_w,
                    mb_x,
                    mb_y,
                    &mut counts,
                );
            }
        }

        w.rbsp_trailing_bits();
        let rbsp = w.into_bytes();

        let mut nal = Vec::new();
        // nal_ref_idc = 3, nal_unit_type = 5 (IDR)
        write_nal_unit(&mut nal, 3, 5, &rbsp);
        nal
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_macroblock(
        &self,
        w: &mut BitWriter,
        y_plane: &[u8],
        u_plane: &[u8],
        v_plane: &[u8],
        width: usize,
        height: usize,
        uv_w: usize,
        mb_x: usize,
        mb_y: usize,
        counts: &mut [NonzeroCounts; 3],
    ) {
        // mb_type = 0 (I_NxN for Intra_4x4 in Baseline)
        // Actually for simplicity, use Intra_16x16 with DC prediction:
        // mb_type for I-slice Intra_16x16:
        //   mb_type = 1 + (coded_block_pattern_chroma * 4 + coded_block_pattern_luma) * ...
        // This is complex. For simplicity, use I_4x4 with mb_type=0.
        w.write_ue(0); // mb_type = 0 (I_4x4)

        // Every neighbor uses DC, and an unavailable neighbor also predicts DC.
        w.write_bits(u16::MAX.into(), 16);

        // intra_chroma_pred_mode = 0 (DC)
        w.write_ue(0);

        // Encode luma 4x4 blocks (16 blocks in raster scan order within MB)
        let mut luma_nz = [0usize; 16];

        // Temporarily encode luma blocks to check coded_block_pattern
        let mut luma_blocks = [[0i32; 16]; 16];
        for blk_idx in 0..16 {
            let blk_y = blk_idx / 4;
            let blk_x = blk_idx % 4;
            let px = mb_x * 16 + blk_x * 4;
            let py = mb_y * 16 + blk_y * 4;

            // Extract 4x4 block from Y plane
            let mut block = [0i32; 16];
            for row in 0..4 {
                for col in 0..4 {
                    let sy = py + row;
                    let sx = px + col;
                    block[row * 4 + col] = if sy < height && sx < width {
                        y_plane[sy * width + sx] as i32
                    } else {
                        128
                    };
                }
            }

            // DC prediction: average of available neighbors
            let dc_pred = self.compute_dc_pred_4x4(y_plane, width, height, px, py);

            // Compute residual
            for i in 0..16 {
                block[i] -= dc_pred;
            }

            // Forward DCT
            forward_dct_4x4(&mut block);

            // Quantize
            quantize_4x4(&mut block, self.qp);

            if block.iter().any(|&c| c != 0) {
                luma_nz[blk_idx] = block.iter().filter(|&&c| c != 0).count();
            }

            luma_blocks[blk_idx] = block;
        }

        // Encode chroma blocks
        let mut chroma_blocks_u = [[0i32; 16]; 4];
        let mut chroma_blocks_v = [[0i32; 16]; 4];
        let mut any_chroma_nonzero = false;
        let uv_h = height / 2;

        for blk_idx in 0..4 {
            let blk_y = blk_idx / 2;
            let blk_x = blk_idx % 2;

            for (plane, blocks) in [
                (u_plane, &mut chroma_blocks_u),
                (v_plane, &mut chroma_blocks_v),
            ] {
                let px = mb_x * 8 + blk_x * 4;
                let py = mb_y * 8 + blk_y * 4;

                let mut block = [0i32; 16];
                for row in 0..4 {
                    for col in 0..4 {
                        let sy = py + row;
                        let sx = px + col;
                        block[row * 4 + col] = if sy < uv_h && sx < uv_w {
                            plane[sy * uv_w + sx] as i32
                        } else {
                            128
                        };
                    }
                }

                let dc_pred = 128i32; // Chroma DC prediction (simplified)
                for i in 0..16 {
                    block[i] -= dc_pred;
                }

                forward_dct_4x4(&mut block);
                quantize_4x4(&mut block, self.qp);

                if block.iter().any(|&c| c != 0) {
                    any_chroma_nonzero = true;
                }
                blocks[blk_idx] = block;
            }
        }

        // coded_block_pattern:
        // For I_4x4: coded via mb_type and explicit coded_block_pattern
        // coded_block_pattern: luma (4 bits for 8x8 groups) + chroma (2 bits)
        let mut cbp_luma = 0u32;
        for group in 0..4 {
            // Each 8x8 group contains 4 4x4 blocks
            let base_y = (group / 2) * 2;
            let base_x = (group % 2) * 2;
            let mut group_nonzero = false;
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = (base_y + dy) * 4 + base_x + dx;
                    if luma_nz[idx] > 0 {
                        group_nonzero = true;
                    }
                }
            }
            if group_nonzero {
                cbp_luma |= 1 << group;
            }
        }

        let cbp_chroma = if any_chroma_nonzero { 2u32 } else { 0 };
        let cbp = cbp_luma | (cbp_chroma << 4);

        // Encode coded_block_pattern using ME mapping (Table 9-4)
        w.write_ue(me_code_intra_4x4(cbp));

        if cbp != 0 {
            w.write_se(0); // mb_qp_delta
        }

        // H.264 codes the four 4x4 blocks of each 8x8 group consecutively.
        for group in 0..4 {
            let base_y = (group / 2) * 2;
            let base_x = (group % 2) * 2;
            for block in 0..4 {
                let y = base_y + block / 2;
                let x = base_x + block % 2;
                let mut scan = [0; 16];
                let scan = (cbp_luma & (1 << group) != 0).then(|| {
                    for (i, &coeff) in luma_blocks[y * 4 + x].iter().enumerate() {
                        scan[ZIGZAG_SCAN_4X4[i]] = coeff;
                    }
                    scan.as_slice()
                });
                counts[0].write(w, scan, mb_x * 4 + x, y);
            }
        }

        if cbp_chroma != 0 {
            for blocks in [&chroma_blocks_u, &chroma_blocks_v] {
                let dc = blocks.map(|block| block[0]);
                cavlc_encode_block(w, &dc, 0);
            }
        }
        for (plane, blocks) in counts[1..]
            .iter_mut()
            .zip([chroma_blocks_u, chroma_blocks_v])
        {
            for (block_index, coeffs) in blocks.iter().enumerate() {
                let mut scan = [0; 15];
                let scan = (cbp_chroma == 2).then(|| {
                    for (i, &coeff) in coeffs.iter().enumerate().skip(1) {
                        scan[ZIGZAG_SCAN_4X4[i] - 1] = coeff;
                    }
                    scan.as_slice()
                });
                plane.write(w, scan, mb_x * 2 + block_index % 2, block_index / 2);
            }
        }
    }

    fn compute_dc_pred_4x4(
        &self,
        y_plane: &[u8],
        width: usize,
        height: usize,
        px: usize,
        py: usize,
    ) -> i32 {
        let mut sum = 0i32;
        let mut count = 0i32;

        // Top neighbors
        if py > 0 {
            for col in 0..4 {
                let sx = px + col;
                if sx < width {
                    sum += y_plane[(py - 1) * width + sx] as i32;
                    count += 1;
                }
            }
        }

        // Left neighbors
        if px > 0 {
            for row in 0..4 {
                let sy = py + row;
                if sy < height {
                    sum += y_plane[sy * width + px - 1] as i32;
                    count += 1;
                }
            }
        }

        if count > 0 {
            (sum + count / 2) / count
        } else {
            128 // No neighbors available — use mid-gray
        }
    }
}

/// Coded block pattern ME (mapped Exp-Golomb) encoding table for Intra 4x4.
/// Maps CBP value to codeNum for ue(v) encoding (ITU-T H.264 Table 9-4).
const fn me_code_intra_4x4(cbp: u32) -> u32 {
    // Full table from spec (intra mapping)
    const TABLE: [u32; 48] = [
        // cbp -> codeNum (intra)
        3, 29, 30, 17, 31, 18, 37, 8, 32, 38, 19, 9, 20, 10, 11, 2, 16, 33, 34, 21, 35, 22, 39, 4,
        36, 40, 23, 5, 24, 6, 7, 1, 41, 42, 43, 25, 44, 26, 46, 12, 45, 47, 27, 13, 28, 14, 15, 0,
    ];

    let idx = cbp as usize;
    if idx < TABLE.len() { TABLE[idx] } else { 0 }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cavlc_residuals_round_trip_for_luma_and_chroma() {
        use super::super::cavlc::{
            BitReader, decode_cavlc_block_max, expand_cavlc_to_coefficients,
        };

        let luma = [0, -6, 2, 0, 0, 9, 0, 5, 0, 0, -2, 3, 0, 1, -1, 0];
        let chroma_dc = [0, 6, 0, -3];
        for (coeffs, nc) in [
            (luma.as_slice(), 0),
            (luma.as_slice(), 3),
            (luma.as_slice(), 6),
            (luma.as_slice(), 8),
            (&luma[1..], 5),
            (chroma_dc.as_slice(), -1),
        ] {
            let mut writer = BitWriter::new();
            cavlc_encode_block(&mut writer, coeffs, nc.max(0) as usize);
            writer.rbsp_trailing_bits();
            let bytes = writer.into_bytes();
            let result = decode_cavlc_block_max(&mut BitReader::new(&bytes), nc, coeffs.len())
                .expect("decode residual written by the encoder");
            assert_eq!(expand_cavlc_to_coefficients(&result, coeffs.len()), coeffs);
        }
    }

    #[test]
    fn forward_inverse_dct_roundtrip() {
        // The H.264 forward transform Cf and inverse transform Ci satisfy:
        // Ci * (Cf * X) = 64 * X (the inverse includes >>6 normalization).
        // So: inverse(forward(X)) = X when the forward result is treated as
        // already-dequantized input to the inverse (which divides by 64).
        //
        // Verify: forward(X) -> scale each coeff by appropriate factor -> inverse -> X
        // Simpler verification: forward produces non-trivial output, and
        // the DC coefficient (sum of all values) is preserved.
        let original = [
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 5, 15, 25, 35,
        ];
        let mut block = original;

        forward_dct_4x4(&mut block);

        // After forward DCT, values should be different from original
        assert_ne!(block, original);

        // DC coefficient (position [0,0]) = sum of all input values
        let sum: i32 = original.iter().sum();
        assert_eq!(
            block[0], sum,
            "DC coefficient should equal sum of input block"
        );

        // Verify the transform is invertible via the scaling relationship:
        // Ci * Cf = 64 * I (approximately, given integer arithmetic)
        // So inverse(forward(x))[i] = original[i] (since >>6 cancels the 64x factor)
        // But the H.264 forward butterfly doesn't include the same normalization.
        // Instead verify: if we apply forward then divide by a[i]*a[j] scale,
        // then inverse recovers the original.
        let mut scaled = block;
        // The forward transform produces Cf*X*Cf^T which is 4x the "true" DCT.
        // The inverse expects dequantized values and applies >>6.
        // So: inverse(forward(x) * 64 / (a*a)) should recover x.
        // But for practical encoder use: forward -> quantize -> dequant -> inverse.
        // Verify that path works.
        let qp = 10u8;
        quantize_4x4(&mut scaled, qp);
        dequantize_4x4(&mut scaled, qp);
        super::super::h264_transform::inverse_dct_4x4(&mut scaled);

        // With low QP the reconstruction should be close to original
        for i in 0..16 {
            assert!(
                (scaled[i] - original[i]).abs() <= 5,
                "position {i}: expected ~{}, got {} (QP={qp})",
                original[i],
                scaled[i]
            );
        }
    }

    #[test]
    fn quantize_dequantize_roundtrip() {
        let original = [
            100, -50, 30, -20, 10, -5, 3, -1, 200, -100, 80, -40, 0, 0, 0, 0,
        ];
        let qp = 20u8;

        let mut block = original;
        quantize_4x4(&mut block, qp);

        // Some coefficients should be quantized to zero
        let nonzero: usize = block.iter().filter(|&&c| c != 0).count();
        assert!(
            nonzero < 16,
            "quantization should zero out some coefficients"
        );

        // Dequantize
        let mut reconstructed = block;
        dequantize_4x4(&mut reconstructed, qp);

        // Reconstructed should have same signs as original for non-zero
        for i in 0..16 {
            if block[i] != 0 {
                assert_eq!(
                    original[i].signum(),
                    reconstructed[i].signum(),
                    "sign mismatch at position {i}"
                );
            }
        }
    }

    #[test]
    fn sps_nal_generation() {
        let enc = H264Encoder::new(320, 240, 26);
        let sps = enc.build_sps_nal();

        // Should start with Annex B start code
        assert_eq!(&sps[..4], &[0x00, 0x00, 0x00, 0x01]);

        // NAL header: forbidden=0, nal_ref_idc=3, nal_unit_type=7 (SPS)
        assert_eq!(sps[4] & 0x80, 0, "forbidden_zero_bit must be 0");
        assert_eq!((sps[4] >> 5) & 0x03, 3, "nal_ref_idc should be 3");
        assert_eq!(sps[4] & 0x1F, 7, "nal_unit_type should be 7 (SPS)");

        // profile_idc should be 66 (Baseline)
        assert_eq!(sps[5], 66);
    }

    #[test]
    fn pps_nal_generation() {
        let enc = H264Encoder::new(320, 240, 26);
        let pps = enc.build_pps_nal();

        // Should start with Annex B start code
        assert_eq!(&pps[..4], &[0x00, 0x00, 0x00, 0x01]);

        // NAL header: forbidden=0, nal_ref_idc=3, nal_unit_type=8 (PPS)
        assert_eq!(pps[4] & 0x80, 0, "forbidden_zero_bit must be 0");
        assert_eq!((pps[4] >> 5) & 0x03, 3, "nal_ref_idc should be 3");
        assert_eq!(pps[4] & 0x1F, 8, "nal_unit_type should be 8 (PPS)");
    }

    #[test]
    fn rgb8_to_yuv420_neutral_gray() {
        // Pure gray (128, 128, 128) should produce Y~128, U~128, V~128
        let w = 4;
        let h = 4;
        let rgb = vec![128u8; w * h * 3];
        let yuv = rgb8_to_yuv420(&rgb, w, h);

        let y_size = w * h;
        let uv_size = (w / 2) * (h / 2);
        assert_eq!(yuv.len(), y_size + uv_size * 2);

        // Y values should be close to 128
        for &y in &yuv[..y_size] {
            assert!(
                (y as i32 - 128).abs() <= 2,
                "Y should be ~128 for gray, got {y}"
            );
        }

        // U values should be close to 128
        for &u in &yuv[y_size..y_size + uv_size] {
            assert!(
                (u as i32 - 128).abs() <= 2,
                "U should be ~128 for gray, got {u}"
            );
        }

        // V values should be close to 128
        for &v in &yuv[y_size + uv_size..] {
            assert!(
                (v as i32 - 128).abs() <= 2,
                "V should be ~128 for gray, got {v}"
            );
        }
    }

    #[test]
    fn rgb8_to_yuv420_distinct_colors() {
        // Red and blue pixels should produce different U/V values
        let w = 2;
        let h = 2;
        // Top-left: red, others: blue
        let rgb = vec![255, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 255];
        let yuv = rgb8_to_yuv420(&rgb, w, h);

        // Y values should differ (red Y != blue Y)
        assert_ne!(
            yuv[0], yuv[1],
            "different colors should produce different Y"
        );
    }

    #[test]
    fn emulation_prevention_insertion() {
        let input = [0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02];
        let output = add_emulation_prevention(&input);
        // Should insert 0x03 before the second 0x00 and before 0x01 and 0x02
        assert!(output.len() > input.len());
        // Verify no raw 0x00 0x00 0x00/0x01/0x02 sequences remain
        for w in output.windows(3) {
            if w[0] == 0x00 && w[1] == 0x00 && w[2] <= 0x03 {
                assert_eq!(
                    w[2], 0x03,
                    "should only have emulation prevention byte (0x03)"
                );
            }
        }
    }

    #[test]
    fn encode_frame_produces_valid_annex_b() {
        let w = 16;
        let h = 16;
        let rgb = vec![128u8; w * h * 3];
        let yuv = rgb8_to_yuv420(&rgb, w, h);

        let mut enc = H264Encoder::new(w as u32, h as u32, 26);
        let data = enc.encode_frame(&yuv);

        // Should contain at least 3 start codes (SPS, PPS, IDR)
        let mut start_codes = 0;
        for i in 0..data.len().saturating_sub(3) {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
                start_codes += 1;
            }
        }
        assert!(
            start_codes >= 3,
            "should have at least 3 NAL units (SPS+PPS+IDR), found {start_codes}"
        );
    }

    #[test]
    fn bitwriter_exp_golomb() {
        let mut w = BitWriter::new();
        w.write_ue(0); // 1
        w.write_ue(1); // 010
        w.write_ue(2); // 011
        w.write_ue(3); // 00100
        w.rbsp_trailing_bits();

        let bytes = w.into_bytes();
        // Verify by reading back
        let mut r = super::super::cavlc::BitReader::new(&bytes);
        assert_eq!(r.read_ue(), Some(0));
        assert_eq!(r.read_ue(), Some(1));
        assert_eq!(r.read_ue(), Some(2));
        assert_eq!(r.read_ue(), Some(3));
    }

    #[test]
    fn zigzag_scan_is_inverse_of_unscan() {
        // Verify our ZIGZAG_SCAN_4X4 is consistent with ZIGZAG_4X4
        use super::super::h264_transform::ZIGZAG_4X4;
        for scan_idx in 0..16 {
            let (r, c) = ZIGZAG_4X4[scan_idx];
            let raster_pos = r * 4 + c;
            assert_eq!(
                ZIGZAG_SCAN_4X4[raster_pos], scan_idx,
                "zigzag scan inconsistency at scan_idx={scan_idx}, raster_pos={raster_pos}"
            );
        }
    }
}
