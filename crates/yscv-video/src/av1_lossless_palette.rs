//! AV1 screen-content palette syntax and color maps.

use super::{Symbols, cdf};
use crate::VideoError;

pub(super) type Colors = [Vec<i16>; 3];

pub(super) struct PaletteState {
    pub(super) colors: Vec<Colors>,
    y_mode: [[[u16; 3]; 3]; 7],
    uv_mode: [[u16; 3]; 2],
    size: [[[u16; 8]; 7]; 2],
    index: [[[[u16; 9]; 5]; 7]; 2],
}

impl Default for PaletteState {
    fn default() -> Self {
        Self {
            colors: vec![Colors::default()],
            y_mode: cdf::PALETTE_Y_MODE,
            uv_mode: cdf::PALETTE_UV_MODE,
            size: cdf::PALETTE_SIZE,
            index: cdf::PALETTE_INDEX,
        }
    }
}

impl PaletteState {
    pub(super) fn read_colors(
        &mut self,
        symbols: &mut Symbols<'_>,
        bit_depth: u8,
        size_ctx: usize,
        dc: [bool; 2],
        [top, left]: [usize; 2],
        above_cache_allowed: bool,
    ) -> Result<Colors, VideoError> {
        let mut colors = Colors::default();
        let top = &self.colors[top];
        let left = &self.colors[left];
        let y_ctx = usize::from(!top[0].is_empty()) + usize::from(!left[0].is_empty());
        if dc[0] && symbols.read(&mut self.y_mode[size_ctx][y_ctx], true)? != 0 {
            let size = 2 + symbols.read(&mut self.size[0][size_ctx], true)?;
            let cached_top = if above_cache_allowed {
                &top[0][..]
            } else {
                &[]
            };
            colors[0] = read_sorted_colors(symbols, bit_depth, size, true, cached_top, &left[0])?;
        }
        if dc[1] && symbols.read(&mut self.uv_mode[usize::from(!colors[0].is_empty())], true)? != 0
        {
            let size = 2 + symbols.read(&mut self.size[1][size_ctx], true)?;
            let cached_top = if above_cache_allowed {
                &top[1][..]
            } else {
                &[]
            };
            colors[1] = read_sorted_colors(symbols, bit_depth, size, false, cached_top, &left[1])?;
            colors[2].reserve_exact(size);
            let delta_encoded = symbols.bit()? != 0;
            let delta_bits = if delta_encoded {
                bit_depth - 4 + symbols.literal(2)? as u8
            } else {
                0
            };
            for i in 0..size {
                let color = if delta_encoded && i > 0 {
                    let mut delta = symbols.literal(delta_bits)? as i32;
                    if delta != 0 && symbols.bit()? != 0 {
                        delta = -delta;
                    }
                    (i32::from(colors[2][i - 1]) + delta).rem_euclid(1 << bit_depth)
                } else {
                    symbols.literal(bit_depth)? as i32
                };
                colors[2].push(color as i16);
            }
        }
        Ok(colors)
    }

    pub(super) fn read_map(
        &mut self,
        symbols: &mut Symbols<'_>,
        chroma: bool,
        size: usize,
        width: usize,
        height: usize,
    ) -> Result<Vec<u8>, VideoError> {
        let mut map = vec![0_u8; width * height];
        let bits = size.ilog2() as u8;
        let start = symbols.literal(bits)?;
        let excess = (2 << bits) - size;
        map[0] = if start < excess {
            start
        } else {
            (start << 1) - excess + symbols.bit()?
        } as u8;
        let cdfs = &mut self.index[usize::from(chroma)][size - 2];
        for diagonal in 1..width + height - 1 {
            let first_col = diagonal.saturating_sub(height - 1);
            let last_col = diagonal.min(width - 1);
            for x in (first_col..=last_col).rev() {
                let y = diagonal - x;
                let pos = y * width + x;
                let mut scores = [0; 8];
                if x > 0 {
                    scores[usize::from(map[pos - 1])] += 2;
                }
                if y > 0 {
                    scores[usize::from(map[pos - width])] += 2;
                }
                if x > 0 && y > 0 {
                    scores[usize::from(map[pos - width - 1])] += 1;
                }
                // Sort by descending score and break ties by the original color index.
                let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
                order[..size].sort_unstable_by_key(|&i| (8 - scores[i], i));
                let hash = scores[order[0]] + 2 * scores[order[1]] + 2 * scores[order[2]];
                let ctx = match hash {
                    2 => 0,
                    5 => 4,
                    6 => 3,
                    7 => 2,
                    8 => 1,
                    _ => {
                        return Err(VideoError::Malformed {
                            what: "AV1 palette index context",
                        });
                    }
                };
                let index = symbols.read(&mut cdfs[ctx][..=size], true)?;
                map[pos] = order[index] as u8;
            }
        }
        Ok(map)
    }
}

fn read_sorted_colors(
    symbols: &mut Symbols<'_>,
    bit_depth: u8,
    size: usize,
    luma: bool,
    top: &[i16],
    left: &[i16],
) -> Result<Vec<i16>, VideoError> {
    let mut cache = Vec::with_capacity(top.len() + left.len());
    cache.extend_from_slice(top);
    cache.extend_from_slice(left);
    cache.sort_unstable();
    cache.dedup();
    let mut colors = Vec::with_capacity(size);
    for color in cache {
        if colors.len() == size {
            break;
        }
        if symbols.bit()? != 0 {
            colors.push(color);
        }
    }
    if colors.len() < size {
        let mut last = symbols.literal(bit_depth)?;
        colors.push(last as i16);
        if colors.len() < size {
            let min_delta = usize::from(luma);
            let max = (1 << bit_depth) - 1;
            let mut bits = bit_depth - 3 + symbols.literal(2)? as u8;
            while colors.len() < size {
                last = (last + min_delta + symbols.literal(bits)?).min(max);
                colors.push(last as i16);
                let range = max + 1 - min_delta - last;
                bits = bits.min((usize::BITS - range.saturating_sub(1).leading_zeros()) as u8);
            }
        }
    }
    colors.sort_unstable();
    Ok(colors)
}
