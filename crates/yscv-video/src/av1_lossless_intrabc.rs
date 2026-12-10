//! Motion vector syntax and reference selection for AV1 intra block copy.

use super::{Block, Symbols, cdf};
use crate::VideoError;

pub(super) struct IntraCopy {
    pub(super) enabled: [u16; 3],
    joint: [u16; 5],
    sign: [[u16; 3]; 2],
    class: [[u16; 12]; 2],
    class_zero: [[u16; 3]; 2],
    bits: [[[u16; 3]; 10]; 2],
}

impl Default for IntraCopy {
    fn default() -> Self {
        Self {
            enabled: cdf::INTRABC,
            joint: [4096, 11264, 19328, 32768, 0],
            sign: [[16384, 32768, 0]; 2],
            class: [[
                28672, 30976, 31858, 32320, 32551, 32656, 32740, 32757, 32762, 32767, 32768, 0,
            ]; 2],
            class_zero: [[216 * 128, 32768, 0]; 2],
            bits: [[
                [136 * 128, 32768, 0],
                [140 * 128, 32768, 0],
                [148 * 128, 32768, 0],
                [160 * 128, 32768, 0],
                [176 * 128, 32768, 0],
                [192 * 128, 32768, 0],
                [224 * 128, 32768, 0],
                [234 * 128, 32768, 0],
                [234 * 128, 32768, 0],
                [240 * 128, 32768, 0],
            ]; 2],
        }
    }
}

impl IntraCopy {
    pub(super) fn displacement(
        &mut self,
        symbols: &mut Symbols<'_>,
        reference: [i32; 2],
    ) -> Result<[i16; 2], VideoError> {
        let joint = symbols.read(&mut self.joint, true)?;
        let mut displacement = [0; 2];
        for (axis, out) in displacement.iter_mut().enumerate() {
            let mut delta = 0;
            if joint & (2 >> axis) != 0 {
                let sign = symbols.read(&mut self.sign[axis], true)?;
                let class = symbols.read(&mut self.class[axis], true)?;
                let magnitude = if class == 0 {
                    1 + symbols.read(&mut self.class_zero[axis], true)?
                } else {
                    let mut magnitude = (1 << class) + 1;
                    for i in 0..class {
                        magnitude += symbols.read(&mut self.bits[axis][i], true)? << i;
                    }
                    magnitude
                } as i32;
                delta = if sign == 0 { magnitude } else { -magnitude };
            }
            *out = i16::try_from(reference[axis] + delta).map_err(|_| VideoError::Malformed {
                what: "AV1 intra block copy displacement",
            })?;
        }
        if displacement == [0, 0] {
            return Err(VideoError::Malformed {
                what: "AV1 intra block copy zero displacement",
            });
        }
        Ok(displacement)
    }
}

// Coordinates and block sizes are expressed in mi units. Displacements are in
// whole luma pixels because intra block copy always forces integer motion.
pub(super) fn reference(
    blocks: &[Block],
    [cols, rows]: [usize; 2],
    [x, y]: [usize; 2],
    [width, height]: [usize; 2],
    sb_rows: usize,
) -> [i32; 2] {
    let mut candidates = [([0; 2], false, 0); 8];
    let block = |x: isize, y: isize| {
        (x >= 0 && y >= 0 && (x as usize) < cols && (y as usize) < rows)
            .then(|| blocks[y as usize * cols + x as usize])
    };
    let mut add = |b: Block, close: bool, weight: usize| {
        if b.displacement == [0, 0] {
            return;
        }
        if let Some((mv, nearest, existing)) = candidates
            .iter_mut()
            .find(|(mv, ..)| *mv == b.displacement || *mv == [0, 0])
        {
            if *mv == [0, 0] {
                *mv = b.displacement;
                *nearest = close;
            }
            *existing += weight;
        }
    };
    let scan = |row: bool, distance: isize, add: &mut dyn FnMut(Block, bool, usize)| {
        let (size, edge) = if row {
            (width, cols - x)
        } else {
            (height, rows - y)
        };
        let close = distance == 1;
        let mut i = 0;
        while i < size.min(edge).min(16) {
            let x = x as isize;
            let y = y as isize;
            let (dx, dy) = if row {
                (
                    i as isize + if close { 0 } else { 1 - (x & 1) },
                    -distance + if close { 0 } else { y & 1 },
                )
            } else {
                (
                    -distance + if close { 0 } else { x & 1 },
                    i as isize + if close { 0 } else { 1 - (y & 1) },
                )
            };
            let Some(b) = block(x + dx, y + dy) else {
                break;
            };
            let neighbor = usize::from(if row { b.width } else { b.height });
            let step = neighbor.min(size).max(if size >= 16 {
                4
            } else if close {
                1
            } else {
                2
            });
            add(b, close, step * 2);
            i += step;
        }
    };
    scan(true, 1, &mut add);
    scan(false, 1, &mut add);
    let point = |dx, dy, close, add: &mut dyn FnMut(Block, bool, usize)| {
        if let Some(b) = block(x as isize + dx, y as isize + dy) {
            add(b, close, 4);
        }
    };
    if width.max(height) <= 16 {
        point(width as isize, -1, true, &mut add);
    }
    point(-1, -1, false, &mut add);
    scan(true, 3, &mut add);
    scan(false, 3, &mut add);
    if height > 1 {
        scan(true, 5, &mut add);
    }
    if width > 1 {
        scan(false, 5, &mut add);
    }
    // Prefer immediate neighbors. Choose the first candidate in scan order on ties.
    if let Some(&(mv, ..)) = candidates
        .iter()
        .rev()
        .filter(|(mv, ..)| *mv != [0, 0])
        .max_by_key(|&&(_, close, weight)| (close, weight))
    {
        mv.map(i32::from)
    } else if y < sb_rows {
        [0, -((sb_rows * 4 + 256) as i32)]
    } else {
        [-((sb_rows * 4) as i32), 0]
    }
}
