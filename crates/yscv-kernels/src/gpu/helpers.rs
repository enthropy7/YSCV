use yscv_tensor::Tensor;

pub(crate) const fn div_ceil(a: u32, b: u32) -> u32 {
    a.div_ceil(b)
}

pub(crate) fn same_shape_data(lhs: &Tensor, rhs: &Tensor) -> Option<usize> {
    if lhs.shape() == rhs.shape() {
        Some(lhs.data().len())
    } else {
        None
    }
}

// @enthropy7, 2026-12-16: round to nearest even and preserve binary16
// subnormals on both host transfers. Padding belongs to the allocation.
pub(super) fn pack_half(data: &[f32], capacity: usize) -> Vec<u16> {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

    let mut bits = vec![0; capacity];
    bits[..data.len()]
        .reinterpret_cast_mut::<half::f16>()
        .convert_from_f32_slice(data);
    bits
}

pub(super) fn unpack_half(data: &[u16]) -> Vec<f32> {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};

    data.reinterpret_cast::<half::f16>().to_f32_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_transfers_round_ties_and_preserve_subnormals() {
        let unit = 2f32.powi(-24);
        let tie = 2f32.powi(-11);
        let values = [
            0.,
            -0.,
            unit * 0.5,
            unit,
            -unit,
            unit * 1.5,
            1. + tie,
            1. + 3. * tie,
            65504.,
            65520.,
            f32::NEG_INFINITY,
        ];
        let packed = pack_half(&values, 12);
        assert_eq!(
            packed,
            [
                0, 0x8000, 0, 1, 0x8001, 2, 0x3c00, 0x3c02, 0x7bff, 0x7c00, 0xfc00, 0
            ]
        );
        assert_eq!(
            unpack_half(&[1, 0x8001, 0x3ff]),
            [unit, -unit, 1023. * unit]
        );
        let finite: Vec<_> = (0..=u16::MAX).filter(|v| v & 0x7c00 != 0x7c00).collect();
        assert_eq!(pack_half(&unpack_half(&finite), finite.len()), finite);
        assert!(unpack_half(&pack_half(&[f32::NAN], 1))[0].is_nan());
    }
}
