//! Lossless monochrome AV1 intra tiles.

#[path = "av1_lossless_cdf.rs"]
mod cdf;

use super::error::VideoError;
use crate::BitstreamReader;

const CDF_TOP: u16 = 32768;
const SCAN: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];
const MODE_CONTEXT: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
const MODE_ANGLE: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
const SMOOTH: [i32; 4] = [255, 149, 85, 64];
// AV1 block-size indices for filter intra, ordered by log2(width/4), log2(height/4).
const FILTER_BLOCK: [[usize; 4]; 4] =
    [[0, 1, 16, 22], [2, 3, 4, 18], [17, 5, 6, 7], [22, 19, 8, 9]];

// AV1 section 8.2. The range coder may look ahead through 14 implied zero bits.
struct Symbols<'a> {
    reader: BitstreamReader<'a>,
    value: u32,
    range: u32,
    remaining: i64,
    adapt: bool,
}

impl<'a> Symbols<'a> {
    fn new(tile: &'a [u8], adapt: bool) -> Result<Self, VideoError> {
        let mut reader = BitstreamReader::new(tile);
        let remaining = reader.bits_remaining() as i64 - 15;
        let bits = reader.bits_remaining().min(15) as u8;
        let value = 32767 ^ (reader.read_bits(bits)? << (15 - bits));
        Ok(Self {
            reader,
            value,
            range: 32768,
            remaining,
            adapt,
        })
    }

    fn read(&mut self, cdf: &mut [u16], adapt: bool) -> Result<usize, VideoError> {
        let count = cdf.len() - 1;
        let mut high = self.range;
        for (symbol, &prob) in cdf[..count].iter().enumerate() {
            let inverse = u32::from(CDF_TOP - prob);
            let low = (((self.range >> 8) * (inverse >> 6)) >> 1) + 4 * (count - symbol - 1) as u32;
            if self.value >= low {
                self.range = high - low;
                self.value -= low;
                let shift = 15 - self.range.ilog2();
                self.range <<= shift;
                let bits = (shift as i64).min(self.remaining.max(0)) as u8;
                let data = self.reader.read_bits(bits)? << (shift - u32::from(bits));
                self.value = (((self.value + 1) << shift) - 1) ^ data;
                self.remaining -= i64::from(shift);
                if self.remaining < -14 {
                    return Err(VideoError::Truncated {
                        what: "AV1 tile entropy data",
                    });
                }
                if self.adapt && adapt {
                    let seen = cdf[count];
                    let rate =
                        3 + u32::from(seen > 15) + u32::from(seen > 31) + count.ilog2().min(2);
                    for (i, prob) in cdf[..count - 1].iter_mut().enumerate() {
                        if i < symbol {
                            *prob -= *prob >> rate;
                        } else {
                            *prob += (CDF_TOP - *prob) >> rate;
                        }
                    }
                    cdf[count] += u16::from(seen < 32);
                }
                return Ok(symbol);
            }
            high = low;
        }
        Err(VideoError::Malformed {
            what: "AV1 tile symbol",
        })
    }

    fn bit(&mut self) -> Result<usize, VideoError> {
        self.read(&mut [16384, CDF_TOP, 0], false)
    }

    fn finish(self) -> Result<(), VideoError> {
        let lookahead = (self.remaining + 15).min(15) as usize;
        let pos = self.reader.bits_consumed() - lookahead;
        let tail = &self.reader.data[pos / 8..];
        let stop = 1 << (7 - pos % 8);
        if tail
            .first()
            .is_none_or(|&byte| byte & (stop | (stop - 1)) != stop)
            || tail[1..].iter().any(|&byte| byte != 0)
        {
            return Err(VideoError::Malformed {
                what: "AV1 tile trailing bits",
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Block {
    width: u8,
    height: u8,
    mode: u8,
    skip: bool,
}

#[derive(Clone, Copy)]
struct Prediction {
    mode: usize,
    angle: i32,
    smooth_neighbor: bool,
    filter: Option<usize>,
}

#[derive(Clone, Copy, Default)]
struct CoeffContext {
    level: u8,
    dc_sign: i8,
    decoded: bool,
}

struct IntraTile<'a> {
    symbols: Symbols<'a>,
    cols: usize,
    rows: usize,
    sb_units: usize,
    mid: i32,
    edge_filter: bool,
    filter_intra_enabled: bool,
    samples: Vec<i16>,
    blocks: Vec<Block>,
    coeffs: Vec<CoeffContext>,
    partition8: [[u16; 5]; 4],
    partition: [[[u16; 11]; 4]; 3],
    partition128: [[u16; 9]; 4],
    skip: [[u16; 3]; 3],
    y_mode: [[[u16; 14]; 5]; 5],
    angle_delta: [[u16; 8]; 8],
    filter_intra: [[u16; 3]; 22],
    filter_mode: [u16; 6],
    txb_skip: [[u16; 3]; 7],
    eob_pt: [u16; 6],
    eob_extra: [[u16; 3]; 3],
    dc_sign: [[u16; 3]; 3],
    base_eob: [[u16; 4]; 4],
    base: [[u16; 5]; 26],
    br: [[u16; 5]; 21],
}

#[derive(Clone, Copy)]
pub(super) struct LosslessOptions {
    pub(super) sb_size: usize,
    pub(super) bit_depth: u8,
    pub(super) disable_cdf_update: bool,
    pub(super) edge_filter: bool,
    pub(super) filter_intra: bool,
}

pub(super) fn decode_luma(
    data: &[u8],
    width: usize,
    height: usize,
    options: LosslessOptions,
    out: &mut [i16],
    stride: usize,
) -> Result<(), VideoError> {
    // AV1 pads frames to the next multiple of eight before partition decoding.
    let cols = width.div_ceil(8) * 2;
    let rows = height.div_ceil(8) * 2;
    let sb_units = options.sb_size / 4;
    let mut tile = IntraTile {
        symbols: Symbols::new(data, !options.disable_cdf_update)?,
        cols,
        rows,
        sb_units,
        mid: 1 << (options.bit_depth - 1),
        edge_filter: options.edge_filter,
        filter_intra_enabled: options.filter_intra,
        samples: vec![0; cols * rows * 16],
        blocks: vec![Block::default(); cols * rows],
        coeffs: vec![CoeffContext::default(); cols * rows],
        partition8: cdf::PARTITION_8,
        partition: cdf::PARTITION,
        partition128: cdf::PARTITION_128,
        skip: cdf::SKIP,
        y_mode: cdf::Y_MODE,
        angle_delta: cdf::ANGLE_DELTA,
        filter_intra: cdf::FILTER_INTRA,
        filter_mode: cdf::FILTER_MODE,
        txb_skip: cdf::TXB_SKIP,
        eob_pt: cdf::EOB_PT,
        eob_extra: cdf::EOB_EXTRA,
        dc_sign: cdf::DC_SIGN,
        base_eob: cdf::COEFF_BASE_EOB,
        base: cdf::COEFF_BASE,
        br: cdf::COEFF_BR,
    };
    for y in (0..rows).step_by(sb_units) {
        for x in (0..cols).step_by(sb_units) {
            tile.partition(x, y, sb_units)?;
        }
    }
    tile.symbols.finish()?;
    for (dst, src) in out
        .chunks_mut(stride)
        .zip(tile.samples.chunks_exact(cols * 4))
        .take(height)
    {
        dst[..width].copy_from_slice(&src[..width]);
    }
    Ok(())
}

impl IntraTile<'_> {
    fn partition(&mut self, x: usize, y: usize, size: usize) -> Result<(), VideoError> {
        if x >= self.cols || y >= self.rows {
            return Ok(());
        }
        if size == 1 {
            return self.block(x, y, 1, 1);
        }
        let half = size / 2;
        let quarter = size / 4;
        let has_cols = x + half < self.cols;
        let has_rows = y + half < self.rows;
        let idx = y * self.cols + x;
        let above = y > 0 && usize::from(self.blocks[idx - self.cols].width) < size;
        let left = x > 0 && usize::from(self.blocks[idx - 1].height) < size;
        let ctx = usize::from(above) + 2 * usize::from(left);
        let cdf: &mut [u16] = match size {
            2 => &mut self.partition8[ctx],
            32 => &mut self.partition128[ctx],
            _ => &mut self.partition[size.ilog2() as usize - 2][ctx],
        };
        let partition = match (has_cols, has_rows) {
            (true, true) => self.symbols.read(cdf, true)?,
            (false, false) => 3,
            _ => {
                let (unsplit, split_symbols) = if has_cols {
                    (1, [2, 3, 4, 6, 7, 9])
                } else {
                    (2, [1, 3, 4, 5, 6, 8])
                };
                let split: u16 = split_symbols
                    .into_iter()
                    .take(if size == 32 { 5 } else { 6 })
                    .map(|s| cdf[s] - cdf[s - 1])
                    .sum();
                if self
                    .symbols
                    .read(&mut [CDF_TOP - split, CDF_TOP, 0], false)?
                    != 0
                {
                    3
                } else {
                    unsplit
                }
            }
        };
        match partition {
            0 => self.block(x, y, size, size)?,
            1 => {
                self.block(x, y, size, half)?;
                self.block(x, y + half, size, half)?;
            }
            2 => {
                self.block(x, y, half, size)?;
                self.block(x + half, y, half, size)?;
            }
            3 => {
                for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                    self.partition(x + dx, y + dy, half)?;
                }
            }
            4 => {
                self.block(x, y, half, half)?;
                self.block(x + half, y, half, half)?;
                self.block(x, y + half, size, half)?;
            }
            5 => {
                self.block(x, y, size, half)?;
                self.block(x, y + half, half, half)?;
                self.block(x + half, y + half, half, half)?;
            }
            6 => {
                self.block(x, y, half, half)?;
                self.block(x, y + half, half, half)?;
                self.block(x + half, y, half, size)?;
            }
            7 => {
                self.block(x, y, half, size)?;
                self.block(x + half, y, half, half)?;
                self.block(x + half, y + half, half, half)?;
            }
            8 => {
                for offset in (0..size).step_by(quarter) {
                    self.block(x, y + offset, size, quarter)?;
                }
            }
            9 => {
                for offset in (0..size).step_by(quarter) {
                    self.block(x + offset, y, quarter, size)?;
                }
            }
            _ => {
                return Err(VideoError::Malformed {
                    what: "AV1 partition",
                });
            }
        }
        Ok(())
    }

    fn block(&mut self, x: usize, y: usize, width: usize, height: usize) -> Result<(), VideoError> {
        if x >= self.cols || y >= self.rows {
            return Ok(());
        }
        let idx = y * self.cols + x;
        let top = if y > 0 {
            self.blocks[idx - self.cols]
        } else {
            Block::default()
        };
        let left = if x > 0 {
            self.blocks[idx - 1]
        } else {
            Block::default()
        };
        let skip_ctx = usize::from(top.skip) + usize::from(left.skip);
        let skip = self.symbols.read(&mut self.skip[skip_ctx], true)? != 0;
        let mode = self.symbols.read(
            &mut self.y_mode[MODE_CONTEXT[usize::from(top.mode)]]
                [MODE_CONTEXT[usize::from(left.mode)]],
            true,
        )?;
        let mut angle = 0;
        if (1..=8).contains(&mode) {
            angle = MODE_ANGLE[mode - 1];
            if width * height >= 4 {
                let delta = self.symbols.read(&mut self.angle_delta[mode - 1], true)? as i32 - 3;
                angle += 3 * delta;
            }
        }
        let mut filter = None;
        if self.filter_intra_enabled && mode == 0 && width.max(height) <= 8 {
            let size = FILTER_BLOCK[width.ilog2() as usize][height.ilog2() as usize];
            let cdf = self
                .filter_intra
                .get_mut(size)
                .ok_or(VideoError::Malformed {
                    what: "AV1 filter intra block size",
                })?;
            if self.symbols.read(cdf, true)? != 0 {
                filter = Some(self.symbols.read(&mut self.filter_mode, true)?);
            }
        }
        let prediction = Prediction {
            mode,
            angle,
            smooth_neighbor: (9..=11).contains(&top.mode) || (9..=11).contains(&left.mode),
            filter,
        };
        let block = Block {
            width: width as u8,
            height: height as u8,
            mode: mode as u8,
            skip,
        };
        // Blocks larger than 64x64 visit each 64x64 chunk in raster order.
        let end_y = (y + height).min(self.rows);
        let end_x = (x + width).min(self.cols);
        for chunk_y in (y..end_y).step_by(16) {
            for chunk_x in (x..end_x).step_by(16) {
                for row in chunk_y..(chunk_y + 16).min(end_y) {
                    for col in chunk_x..(chunk_x + 16).min(end_x) {
                        let index = row * self.cols + col;
                        let pred = self.predict(col, row, prediction);
                        let (residual, mut context) = if skip {
                            ([0; 16], CoeffContext::default())
                        } else {
                            self.residual(col, row, width == 1 && height == 1)?
                        };
                        context.decoded = true;
                        self.coeffs[index] = context;
                        self.blocks[index] = block;
                        for i in 0..4 {
                            let dest = ((row * 4 + i) * self.cols + col) * 4;
                            for j in 0..4 {
                                let offset = i * 4 + j;
                                self.samples[dest + j] = (pred[offset] + residual[offset])
                                    .clamp(0, 2 * self.mid - 1)
                                    as i16;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn residual(
        &mut self,
        x: usize,
        y: usize,
        single_tx: bool,
    ) -> Result<([i32; 16], CoeffContext), VideoError> {
        let idx = y * self.cols + x;
        let top = if y == 0 {
            CoeffContext::default()
        } else {
            self.coeffs[idx - self.cols]
        };
        let left = if x == 0 {
            CoeffContext::default()
        } else {
            self.coeffs[idx - 1]
        };
        let max = top.level.max(left.level);
        let min = top.level.min(left.level);
        let ctx = if single_tx {
            0
        } else if max == 0 {
            1
        } else if min == 0 {
            2 + usize::from(max > 3)
        } else if max <= 3 {
            4
        } else if min <= 3 {
            5
        } else {
            6
        };
        if self.symbols.read(&mut self.txb_skip[ctx], true)? != 0 {
            return Ok(([0; 16], CoeffContext::default()));
        }
        let pt = self.symbols.read(&mut self.eob_pt, true)?;
        let mut eob = if pt == 0 { 1 } else { (1 << (pt - 1)) + 1 };
        if pt >= 2 {
            eob += self.symbols.read(&mut self.eob_extra[pt - 2], true)? << (pt - 2);
            for shift in (0..pt - 2).rev() {
                eob += self.symbols.bit()? << shift;
            }
        }
        let mut levels = [0i32; 16];
        for i in (0..eob).rev() {
            let pos = SCAN[i];
            let row = pos / 4;
            let col = pos % 4;
            let magnitude = |offsets: &[(usize, usize)], cap: i32| -> usize {
                offsets
                    .iter()
                    .filter(|&&(dy, dx)| row + dy < 4 && col + dx < 4)
                    .map(|&(dy, dx)| levels[(row + dy) * 4 + col + dx].min(cap) as usize)
                    .sum::<usize>()
                    .div_ceil(2)
            };
            let mut level = if i == eob - 1 {
                let ctx = usize::from(i > 0) + usize::from(i > 2) + usize::from(i > 4);
                self.symbols.read(&mut self.base_eob[ctx], true)? + 1
            } else {
                let mag = magnitude(&[(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)], 3).min(4);
                let offset = match row + col {
                    0 => 0,
                    1 => 1,
                    2 | 3 => 6,
                    _ => 21,
                };
                let ctx = if pos == 0 { 0 } else { offset + mag };
                self.symbols.read(&mut self.base[ctx], true)?
            };
            if level > 2 {
                let mag = magnitude(&[(0, 1), (1, 0), (1, 1)], 15).min(6);
                let ctx = if pos == 0 {
                    mag
                } else if row < 2 && col < 2 {
                    7 + mag
                } else {
                    14 + mag
                };
                for _ in 0..4 {
                    let extra = self.symbols.read(&mut self.br[ctx], true)?;
                    level += extra;
                    if extra < 3 {
                        break;
                    }
                }
            }
            levels[pos] = level as i32;
        }
        let sign_ctx = match (top.dc_sign + left.dc_sign).signum() {
            -1 => 1,
            1 => 2,
            _ => 0,
        };
        let mut context = CoeffContext::default();
        for &pos in &SCAN[..eob] {
            let level = &mut levels[pos];
            if *level == 0 {
                continue;
            }
            let sign = if pos == 0 {
                self.symbols.read(&mut self.dc_sign[sign_ctx], true)?
            } else {
                self.symbols.bit()?
            };
            if *level == 15 {
                let mut zeros = 0;
                while self.symbols.bit()? == 0 {
                    zeros += 1;
                    if zeros >= 20 {
                        return Err(VideoError::Malformed {
                            what: "AV1 coefficient length",
                        });
                    }
                }
                let mut value = 1;
                for _ in 0..zeros {
                    value = (value << 1) | self.symbols.bit()? as i32;
                }
                *level = (value + 14) & 0xFFFFF;
            }
            context.level = (i32::from(context.level) + *level).min(63) as u8;
            let polarity = 1 - 2 * sign as i32;
            if pos == 0 && *level != 0 {
                context.dc_sign = polarity as i8;
            }
            // All lossless 8/10-bit quantizer entries at qindex 0 equal four.
            let limit = self.mid << 8;
            *level = (*level * polarity * 4).clamp(-limit, limit - 1) >> 2;
        }
        for row in levels.as_chunks_mut::<4>().0 {
            *row = inverse_wht(*row);
        }
        for i in 0..4 {
            // Section 7.13.3 clamps the intermediate values before the column pass.
            let limit = (self.mid << 6).max(32768);
            let col = [levels[i], levels[i + 4], levels[i + 8], levels[i + 12]]
                .map(|v| v.clamp(-limit, limit - 1));
            for (j, v) in inverse_wht(col).into_iter().enumerate() {
                levels[j * 4 + i] = v;
            }
        }
        Ok((levels, context))
    }
}

fn inverse_wht([a, c, d, b]: [i32; 4]) -> [i32; 4] {
    let a = a + c;
    let d = d - b;
    let e = (a - d) >> 1;
    let b = e - b;
    let c = e - c;
    [a - b, b, c, d + c]
}

impl IntraTile<'_> {
    fn predict(&self, x: usize, y: usize, prediction: Prediction) -> [i32; 16] {
        let stride = self.cols * 4;
        let pos = y * 4 * stride + x * 4;
        let have_above = y != 0;
        let have_left = x != 0;
        let mut above = [self.mid - 1; 8];
        let mut left = [self.mid + 1; 8];
        if have_above {
            let start = pos - stride;
            let above_right = x + 1 < self.cols
                && (y.is_multiple_of(self.sb_units)
                    || (!(x + 1).is_multiple_of(self.sb_units)
                        && self.coeffs[(y - 1) * self.cols + x + 1].decoded));
            for (i, sample) in above.iter_mut().enumerate() {
                *sample = i32::from(self.samples[start + i.min(if above_right { 7 } else { 3 })]);
            }
        } else if have_left {
            above.fill(i32::from(self.samples[pos - 1]));
        }
        if have_left {
            let start = pos - 1;
            let below_left = y + 1 < self.rows
                && !(y + 1).is_multiple_of(self.sb_units)
                && (x.is_multiple_of(self.sb_units)
                    || self.coeffs[(y + 1) * self.cols + x - 1].decoded);
            for (i, sample) in left.iter_mut().enumerate() {
                *sample =
                    i32::from(self.samples[start + i.min(if below_left { 7 } else { 3 }) * stride]);
            }
        } else if have_above {
            left.fill(i32::from(self.samples[pos - stride]));
        }
        let corner = match (have_above, have_left) {
            (true, true) => i32::from(self.samples[pos - stride - 1]),
            (true, false) => above[0],
            (false, true) => left[0],
            (false, false) => self.mid,
        };
        if let Some(filter) = prediction.filter {
            let mut out = [0; 16];
            let mut neighbors = [
                corner, above[0], above[1], above[2], above[3], left[0], left[1],
            ];
            for half in 0..2 {
                for (j, taps) in cdf::FILTER_TAPS[filter].iter().enumerate() {
                    let sum: i32 = taps
                        .iter()
                        .zip(neighbors)
                        .map(|(&tap, px)| i32::from(tap) * px)
                        .sum();
                    out[half * 8 + j] = ((sum + 8) >> 4).clamp(0, 2 * self.mid - 1);
                }
                neighbors = [left[1], out[4], out[5], out[6], out[7], left[2], left[3]];
            }
            return out;
        }
        let angle = prediction.angle;
        if angle != 0 && angle != 90 && angle != 180 {
            let top = self.directional_edge(
                &above,
                corner,
                have_above,
                if angle < 90 { 8 } else { 4 },
                (angle - 90).abs(),
                prediction.smooth_neighbor,
            );
            let left = self.directional_edge(
                &left,
                corner,
                have_left,
                if angle > 180 { 8 } else { 4 },
                (angle - 180).abs(),
                prediction.smooth_neighbor,
            );
            return std::array::from_fn(|i| directional(i % 4, i / 4, angle, &top, &left));
        }
        let dc = match (have_above, have_left) {
            (true, true) => {
                (above[..4].iter().sum::<i32>() + left[..4].iter().sum::<i32>() + 4) >> 3
            }
            (true, false) => (above[..4].iter().sum::<i32>() + 2) >> 2,
            (false, true) => (left[..4].iter().sum::<i32>() + 2) >> 2,
            (false, false) => self.mid,
        };
        std::array::from_fn(|i| {
            let x = i % 4;
            let y = i / 4;
            match prediction.mode {
                0 => dc,
                1..=8 if angle == 90 => above[x],
                1..=8 => left[y],
                9 => {
                    (SMOOTH[x] * left[y]
                        + (256 - SMOOTH[x]) * above[3]
                        + SMOOTH[y] * above[x]
                        + (256 - SMOOTH[y]) * left[3]
                        + 256)
                        >> 9
                }
                10 => (SMOOTH[y] * above[x] + (256 - SMOOTH[y]) * left[3] + 128) >> 8,
                11 => (SMOOTH[x] * left[y] + (256 - SMOOTH[x]) * above[3] + 128) >> 8,
                _ => {
                    let base = left[y] + above[x] - corner;
                    let dl = (base - left[y]).abs();
                    let da = (base - above[x]).abs();
                    let dc = (base - corner).abs();
                    if dl <= da && dl <= dc {
                        left[y]
                    } else if da <= dc {
                        above[x]
                    } else {
                        corner
                    }
                }
            }
        })
    }

    fn directional_edge(
        &self,
        samples: &[i32; 8],
        corner: i32,
        available: bool,
        len: usize,
        delta: i32,
        smooth: bool,
    ) -> DirectionalEdge {
        let mut edge = DirectionalEdge {
            samples: [0; 17],
            len,
            upsampled: false,
        };
        edge.samples[1] = corner;
        edge.samples[2..2 + len].copy_from_slice(&samples[..len]);
        if !self.edge_filter || delta == 0 {
            return edge;
        }
        if delta < 40 {
            // Both edge filter types allow upsampling at TX_4X4.
            edge.upsampled = true;
            let sample = |i: usize| {
                if i < 2 {
                    corner
                } else {
                    samples[(i - 2).min(len - 1)]
                }
            };
            edge.samples[0] = corner;
            for i in 0..len {
                let sum = -sample(i) + 9 * sample(i + 1) + 9 * sample(i + 2) - sample(i + 3);
                edge.samples[2 * i + 1] = ((sum + 8) >> 4).clamp(0, 2 * self.mid - 1);
                edge.samples[2 * i + 2] = sample(i + 2);
            }
        } else if available && (smooth || delta >= 56) {
            let (side, center) = if smooth && delta >= 64 {
                (5, 6)
            } else {
                (4, 8)
            };
            for i in 0..len {
                let prev = if i == 0 { corner } else { samples[i - 1] };
                let next = samples[(i + 1).min(len - 1)];
                edge.samples[i + 2] = (side * (prev + next) + center * samples[i] + 8) >> 4;
            }
        }
        edge
    }
}

struct DirectionalEdge {
    // The corner is at index 1 without upsampling and index 0 with upsampling.
    samples: [i32; 17],
    len: usize,
    upsampled: bool,
}

impl DirectionalEdge {
    fn between(&self, idx: i32) -> i32 {
        let scale = i32::from(self.upsampled);
        let base = ((idx >> (6 - scale)) + 2).max(0) as usize;
        let last = ((self.len - 1) << scale) + 2;
        let weight = ((idx << scale) >> 1) & 31;
        let a = self.samples[base.min(last)];
        let b = self.samples[(base + 1).min(last)];
        ((32 - weight) * a + weight * b + 16) >> 5
    }
}

fn directional(
    x: usize,
    y: usize,
    angle: i32,
    above: &DirectionalEdge,
    left: &DirectionalEdge,
) -> i32 {
    let x = x as i32;
    let y = y as i32;
    let derivative = |angle: i32| i32::from(cdf::DIRECTIONAL_DERIVATIVE[angle as usize]);
    match angle {
        90 => above.samples[x as usize + 2],
        180 => left.samples[y as usize + 2],
        ..90 => above.between((x << 6) + (y + 1) * derivative(angle)),
        91..180 => {
            let idx = (x << 6) - (y + 1) * derivative(180 - angle);
            if idx >= -64 {
                above.between(idx)
            } else {
                left.between((y << 6) - (x + 1) * derivative(angle - 90))
            }
        }
        _ => left.between((y << 6) + (x + 1) * derivative(270 - angle)),
    }
}
