use super::super::h264_bitstream::BitstreamReader;
use super::super::h264_params::{
    remove_emulation_prevention, remove_emulation_prevention_with_mapping,
};
use super::super::hevc_decoder::{
    HevcNalUnitType, HevcPps, HevcPpsMetadata, HevcSps, HevcSpsMetadata, HevcTileRect, HevcWindow,
    align_hevc_slice_data, parse_hevc_annex_b, parse_hevc_sps_with_window, pps_tile_rects,
    read_hevc_pps,
};
use super::vaapi::{
    VA_INVALID_ID, VA_PICTURE_PARAMETER_BUFFER, VA_PROFILE_HEVC_MAIN, VA_PROFILE_HEVC_MAIN10,
    VA_SLICE_DATA_BUFFER, VA_SLICE_PARAMETER_BUFFER, VaapiDecoder,
};
use crate::{DecodedFrame, VideoError};

const MAX_REFERENCES: usize = 15;
const INVALID_REF: u8 = 0xff;
const VA_SUBSETS_PARAMETER_BUFFER: i32 = 57;
const UNSUPPORTED: VideoError = VideoError::Unavailable {
    what: "VA-API HEVC requires Main or Main 10 4:2:0 with explicit short-term references",
};

#[repr(C)]
#[derive(Clone, Copy)]
struct VaPicture {
    surface: u32,
    poc: i32,
    flags: u32,
    reserved: [u32; 4],
}

impl VaPicture {
    const INVALID: Self = Self {
        surface: VA_INVALID_ID,
        poc: 0,
        flags: 1,
        reserved: [0; 4],
    };
}

#[repr(C)]
#[derive(Default)]
struct VaPictureParameters {
    // The current and reference pictures have the same layout in libva.
    current: VaPicture,
    references: [VaPicture; MAX_REFERENCES],
    width: u16,
    height: u16,
    picture_fields: u32,
    max_dpb_minus1: u8,
    luma_depth_minus8: u8,
    chroma_depth_minus8: u8,
    pcm_luma_depth_minus1: u8,
    pcm_chroma_depth_minus1: u8,
    min_cb_log2_minus3: u8,
    diff_cb_log2: u8,
    min_tb_log2_minus2: u8,
    diff_tb_log2: u8,
    min_pcm_log2_minus3: u8,
    diff_pcm_log2: u8,
    max_transform_depth_intra: u8,
    max_transform_depth_inter: u8,
    init_qp_minus26: i8,
    qp_delta_depth: u8,
    cb_qp_offset: i8,
    cr_qp_offset: i8,
    parallel_merge_level_minus2: u8,
    num_tile_columns_minus1: u8,
    num_tile_rows_minus1: u8,
    column_width_minus1: [u16; 19],
    row_height_minus1: [u16; 21],
    slice_parsing_fields: u32,
    max_poc_lsb_log2_minus4: u8,
    num_sps_short_term_sets: u8,
    num_sps_long_term_pictures: u8,
    ref_idx_l0_default_minus1: u8,
    ref_idx_l1_default_minus1: u8,
    pps_beta_offset_div2: i8,
    pps_tc_offset_div2: i8,
    extra_slice_header_bits: u8,
    rps_bits: u32,
    reserved: [u32; 8],
}

impl Default for VaPicture {
    // libva represents unused references by a sentinel, including in an empty DPB.
    fn default() -> Self {
        Self::INVALID
    }
}

#[cfg(test)]
#[test]
fn hevc_buffers_match_libva_layout() {
    use std::mem::{offset_of, size_of};

    assert_eq!(size_of::<VaPicture>(), 28);
    assert_eq!(size_of::<VaPictureParameters>(), 604);
    assert_eq!(offset_of!(VaPictureParameters, picture_fields), 452);
    assert_eq!(offset_of!(VaPictureParameters, slice_parsing_fields), 556);
    assert_eq!(offset_of!(VaPictureParameters, rps_bits), 568);
    assert_eq!(size_of::<VaSliceParameters>(), 264);
    assert_eq!(offset_of!(VaSliceParameters, flags), 52);
    assert_eq!(offset_of!(VaSliceParameters, header_emulation_bytes), 252);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VaPredictionWeights {
    delta_luma: [i8; MAX_REFERENCES],
    luma_offset: [i8; MAX_REFERENCES],
    delta_chroma: [[i8; 2]; MAX_REFERENCES],
    chroma_offset: [[i8; 2]; MAX_REFERENCES],
}

impl VaPredictionWeights {
    fn read(
        &mut self,
        reader: &mut BitstreamReader<'_>,
        count: u8,
        chroma_denom: u8,
    ) -> Result<(), VideoError> {
        let luma_flags = reader.read_bits(count)?;
        let chroma_flags = reader.read_bits(count)?;
        for index in 0..usize::from(count) {
            let mask = 1 << (usize::from(count) - index - 1);
            if luma_flags & mask != 0 {
                self.delta_luma[index] =
                    i8::try_from(reader.read_se()?).map_err(|_| UNSUPPORTED)?;
                self.luma_offset[index] =
                    i8::try_from(reader.read_se()?).map_err(|_| UNSUPPORTED)?;
            }
            if chroma_flags & mask != 0 {
                for plane in 0..2 {
                    let delta = i8::try_from(reader.read_se()?).map_err(|_| UNSUPPORTED)?;
                    let offset = reader.read_se()?;
                    if !(-512..=511).contains(&offset) {
                        return Err(UNSUPPORTED);
                    }
                    let weight = (1 << chroma_denom) + i32::from(delta);
                    self.delta_chroma[index][plane] = delta;
                    self.chroma_offset[index][plane] =
                        (offset + 128 - ((128 * weight) >> chroma_denom)).clamp(-128, 127) as i8;
                }
            }
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VaSliceParameters {
    size: u32,
    offset: u32,
    data_flags: u32,
    header_byte_size: u32,
    segment_address: u32,
    ref_lists: [[u8; MAX_REFERENCES]; 2],
    flags: u32,
    collocated_ref_idx: u8,
    ref_idx_l0_active_minus1: u8,
    ref_idx_l1_active_minus1: u8,
    qp_delta: i8,
    cb_qp_offset: i8,
    cr_qp_offset: i8,
    beta_offset_div2: i8,
    tc_offset_div2: i8,
    luma_weight_denom: u8,
    delta_chroma_weight_denom: i8,
    weights: [VaPredictionWeights; 2],
    five_minus_max_merge_candidates: u8,
    num_entry_points: u16,
    entry_offset_to_subset: u16,
    header_emulation_bytes: u16,
    reserved: [u32; 2],
}

struct PictureSettings {
    pps: HevcPps,
    metadata: HevcPpsMetadata,
    lists_modification_present: bool,
    merge_level_minus2: u8,
    slice_header_extension_present: bool,
}

impl PictureSettings {
    fn parse(payload: &[u8]) -> Result<Self, VideoError> {
        let rbsp = remove_emulation_prevention(payload);
        let mut reader = BitstreamReader::new(&rbsp);
        let (pps, metadata) = read_hevc_pps(&mut reader)?;
        if reader.read_bit()? != 0 // pps_scaling_list_data_present_flag
            || !(-6..=6).contains(&metadata.beta_offset_div2)
            || !(-6..=6).contains(&metadata.tc_offset_div2)
        {
            return Err(UNSUPPORTED);
        }
        let lists_modification_present = reader.read_bit()? != 0;
        let merge_level_minus2 = reader.read_ue()?;
        let slice_header_extension_present = reader.read_bit()? != 0;
        if merge_level_minus2 > 4 || reader.read_bit()? != 0 {
            return Err(UNSUPPORTED);
        }
        Ok(Self {
            pps,
            metadata,
            lists_modification_present,
            merge_level_minus2: merge_level_minus2 as u8,
            slice_header_extension_present,
        })
    }
}

fn slice_tile_order(tiles: &[HevcTileRect], cols: u32, address: u32) -> Result<u32, VideoError> {
    if tiles.is_empty() {
        return Ok(address);
    }
    let (x, y) = (address % cols, address / cols);
    let mut tile_start = 0;
    for tile in tiles {
        let width = tile.col_end - tile.col_start;
        if (tile.col_start..tile.col_end).contains(&x)
            && (tile.row_start..tile.row_end).contains(&y)
        {
            return Ok(tile_start + (y - tile.row_start) * width + x - tile.col_start);
        }
        tile_start += width * (tile.row_end - tile.row_start);
    }
    Err(UNSUPPORTED)
}

#[cfg(test)]
#[test]
fn slice_addresses_follow_tile_order() -> Result<(), VideoError> {
    let tiles = [
        HevcTileRect {
            col_start: 0,
            col_end: 2,
            row_start: 0,
            row_end: 2,
        },
        HevcTileRect {
            col_start: 2,
            col_end: 5,
            row_start: 0,
            row_end: 2,
        },
    ];
    for (raster, tile_order) in [(0, 0), (5, 2), (2, 4), (7, 7), (9, 9)] {
        assert_eq!(slice_tile_order(&tiles, 5, raster)?, tile_order);
    }
    assert!(slice_tile_order(&tiles, 5, 10).is_err());
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Reference {
    poc: i32,
    used: bool,
}

struct ParsedSlice {
    poc: i32,
    slice_type: u32,
    references: Vec<Reference>,
    negative_count: usize,
    rps_bits: u32,
    entry_points: Vec<u32>,
    params: VaSliceParameters,
}

fn poc_for_lsb(previous_poc: i32, lsb: i32, max_lsb: i32) -> Result<i32, VideoError> {
    let previous_lsb = previous_poc.rem_euclid(max_lsb);
    let mut delta = lsb - previous_lsb;
    if delta <= -(max_lsb / 2) {
        delta += max_lsb;
    } else if delta > max_lsb / 2 {
        delta -= max_lsb;
    }
    previous_poc.checked_add(delta).ok_or(UNSUPPORTED)
}

fn parse_references(
    reader: &mut BitstreamReader<'_>,
    poc: i32,
) -> Result<(Vec<Reference>, usize), VideoError> {
    let negative = reader.read_ue()? as usize;
    let positive = reader.read_ue()? as usize;
    if negative > MAX_REFERENCES || positive > MAX_REFERENCES - negative {
        return Err(UNSUPPORTED);
    }
    let mut refs = Vec::with_capacity(negative + positive);
    for (count, sign) in [(negative, -1), (positive, 1)] {
        let mut previous = poc;
        for _ in 0..count {
            let delta = i32::try_from(reader.read_ue()? + 1).map_err(|_| UNSUPPORTED)?;
            previous = previous.checked_add(sign * delta).ok_or(UNSUPPORTED)?;
            refs.push(Reference {
                poc: previous,
                used: reader.read_bit()? != 0,
            });
        }
    }
    Ok((refs, negative))
}

fn read_reference_count(reader: &mut BitstreamReader<'_>) -> Result<u8, VideoError> {
    let minus1 = reader.read_ue()?;
    if minus1 >= MAX_REFERENCES as u32 {
        return Err(UNSUPPORTED);
    }
    Ok(minus1 as u8)
}

fn read_reference_list(
    reader: &mut BitstreamReader<'_>,
    list: &mut [u8],
    order: &[u8],
    mods_present: bool,
) -> Result<(), VideoError> {
    if order.is_empty() {
        return Err(UNSUPPORTED);
    }
    if mods_present && order.len() > 1 && reader.read_bit()? != 0 {
        let bits = usize::BITS - (order.len() - 1).leading_zeros();
        for entry in list {
            let index = reader.read_bits(bits as u8)? as usize;
            *entry = *order.get(index).ok_or(UNSUPPORTED)?;
        }
    } else {
        for (entry, &index) in list.iter_mut().zip(order.iter().cycle()) {
            *entry = index;
        }
    }
    Ok(())
}

fn parse_slice(
    nal: &[u8],
    sps: &HevcSps,
    sequence: &HevcSpsMetadata,
    settings: &PictureSettings,
    previous_poc: i32,
    previous_slice: Option<&ParsedSlice>,
) -> Result<ParsedSlice, VideoError> {
    let (rbsp, mapping) = remove_emulation_prevention_with_mapping(&nal[2..]);
    let mut reader = BitstreamReader::new(&rbsp);
    let kind = HevcNalUnitType::from_header(nal);
    let idr = kind.is_idr();
    let irap = idr || kind == HevcNalUnitType::CraNut;
    let pps = &settings.pps;
    let meta = &settings.metadata;

    let first = reader.read_bit()? != 0;
    if first != previous_slice.is_none() {
        return Err(UNSUPPORTED);
    }
    if irap {
        reader.read_bit()?; // no_output_of_prior_pics_flag
    }
    if reader.read_ue()? != u32::from(pps.pps_id) {
        return Err(UNSUPPORTED);
    }
    let mut params = VaSliceParameters {
        size: u32::try_from(nal.len()).map_err(|_| UNSUPPORTED)?,
        ref_lists: [[INVALID_REF; MAX_REFERENCES]; 2],
        collocated_ref_idx: INVALID_REF,
        ..Default::default()
    };
    if let Some(previous) = previous_slice {
        let dependent = pps.dependent_slice_segments_enabled && reader.read_bit()? != 0;
        let ctb = 1u32 << (sps.log2_min_cb_size + sps.log2_diff_max_min_cb_size);
        let count = sps.pic_width.div_ceil(ctb) * sps.pic_height.div_ceil(ctb);
        params.segment_address =
            reader.read_bits((u32::BITS - (count - 1).leading_zeros()) as u8)?;
        if params.segment_address == 0 || params.segment_address >= count {
            return Err(UNSUPPORTED);
        }
        if dependent {
            params = VaSliceParameters {
                size: params.size,
                segment_address: params.segment_address,
                flags: previous.params.flags | (1 << 1),
                ..previous.params
            };
            let entry_points =
                read_slice_data_header(&mut reader, &mapping, sps, settings, &mut params)?;
            return Ok(ParsedSlice {
                poc: previous.poc,
                slice_type: previous.slice_type,
                references: previous.references.clone(),
                negative_count: previous.negative_count,
                rps_bits: previous.rps_bits,
                entry_points,
                params,
            });
        }
    }
    reader.read_bits(pps.num_extra_slice_header_bits)?;
    let slice_type = reader.read_ue()?;
    if slice_type > 2 || (irap && slice_type != 2) {
        return Err(UNSUPPORTED);
    }
    if pps.output_flag_present && reader.read_bit()? == 0 {
        return Err(UNSUPPORTED);
    }

    let (mut poc, mut references, mut negative_count, mut rps_bits, mut temporal_mvp) =
        (0, Vec::new(), 0, 0, false);
    if !idr {
        let poc_lsb = reader.read_bits(sps.log2_max_pic_order_cnt)? as i32;
        poc = poc_for_lsb(previous_poc, poc_lsb, 1 << sps.log2_max_pic_order_cnt)?;
        if reader.read_bit()? != 0 {
            return Err(UNSUPPORTED);
        }
        let before = reader.bits_consumed();
        (references, negative_count) = parse_references(&mut reader, poc)?;
        rps_bits = u32::try_from(reader.bits_consumed() - before).map_err(|_| UNSUPPORTED)?;
        temporal_mvp = sequence.temporal_mvp && reader.read_bit()? != 0;
    }

    let sao_luma = sps.sample_adaptive_offset_enabled && reader.read_bit()? != 0;
    let sao_chroma = sps.sample_adaptive_offset_enabled && reader.read_bit()? != 0;

    let mut mvd_l1_zero = false;
    let mut cabac_init = false;
    let mut collocated_l0 = true;
    if slice_type < 2 {
        let mut l0 = pps.num_ref_idx_l0_default - 1;
        let mut l1 = pps.num_ref_idx_l1_default - 1;
        if reader.read_bit()? != 0 {
            l0 = read_reference_count(&mut reader)?;
            if slice_type == 0 {
                l1 = read_reference_count(&mut reader)?;
            }
        }
        params.ref_idx_l0_active_minus1 = l0;
        params.ref_idx_l1_active_minus1 = l1;

        let mut order: Vec<_> = references
            .iter()
            .enumerate()
            .filter_map(|(index, reference)| reference.used.then_some(index as u8))
            .collect();
        let split = order.partition_point(|&index| usize::from(index) < negative_count);
        read_reference_list(
            &mut reader,
            &mut params.ref_lists[0][..=usize::from(l0)],
            &order,
            settings.lists_modification_present,
        )?;
        if slice_type == 0 {
            order.rotate_left(split);
            read_reference_list(
                &mut reader,
                &mut params.ref_lists[1][..=usize::from(l1)],
                &order,
                settings.lists_modification_present,
            )?;
            mvd_l1_zero = reader.read_bit()? != 0;
        }
        cabac_init = pps.cabac_init_present && reader.read_bit()? != 0;
        if temporal_mvp {
            collocated_l0 = slice_type != 0 || reader.read_bit()? != 0;
            let max_index = if collocated_l0 { l0 } else { l1 };
            params.collocated_ref_idx = if max_index > 0 {
                let idx = read_reference_count(&mut reader)?;
                if idx > max_index {
                    return Err(UNSUPPORTED);
                }
                idx
            } else {
                0
            };
        }
        if (slice_type == 1 && pps.weighted_pred_flag)
            || (slice_type == 0 && pps.weighted_bipred_flag)
        {
            let luma = reader.read_ue()?;
            let delta = reader.read_se()?;
            let chroma = i64::from(luma) + i64::from(delta);
            if luma > 7 || !(0..=7).contains(&chroma) {
                return Err(UNSUPPORTED);
            }
            params.luma_weight_denom = luma as u8;
            params.delta_chroma_weight_denom = delta as i8;
            params.weights[0].read(&mut reader, l0 + 1, chroma as u8)?;
            if slice_type == 0 {
                params.weights[1].read(&mut reader, l1 + 1, chroma as u8)?;
            }
        }
        let merge_candidates = reader.read_ue()?;
        if merge_candidates > 4 {
            return Err(UNSUPPORTED);
        }
        params.five_minus_max_merge_candidates = merge_candidates as u8;
    }

    let qp_delta = reader.read_se()?;
    let min_qp = -6 * i64::from(sps.bit_depth_luma - 8);
    if !(min_qp..=51).contains(&(i64::from(pps.init_qp) + i64::from(qp_delta))) {
        return Err(UNSUPPORTED);
    }
    params.qp_delta = i8::try_from(qp_delta).map_err(|_| UNSUPPORTED)?;
    if meta.slice_chroma_qp_offsets_present {
        let cb = reader.read_se()?;
        let cr = reader.read_se()?;
        if !(-12..=12).contains(&cb) || !(-12..=12).contains(&cr) {
            return Err(UNSUPPORTED);
        }
        params.cb_qp_offset = cb as i8;
        params.cr_qp_offset = cr as i8;
    }
    let mut deblock_disabled = pps.deblocking_filter_disabled;
    let mut beta = meta.beta_offset_div2;
    let mut tc = meta.tc_offset_div2;
    if pps.deblocking_filter_override_enabled && reader.read_bit()? != 0 {
        deblock_disabled = reader.read_bit()? != 0;
        if !deblock_disabled {
            beta = reader.read_se()?;
            tc = reader.read_se()?;
            if !(-6..=6).contains(&beta) || !(-6..=6).contains(&tc) {
                return Err(UNSUPPORTED);
            }
        }
    }
    params.beta_offset_div2 = beta as i8;
    params.tc_offset_div2 = tc as i8;
    let loop_filter =
        if pps.loop_filter_across_slices_enabled && (sao_luma || sao_chroma || !deblock_disabled) {
            reader.read_bit()? != 0
        } else {
            pps.loop_filter_across_slices_enabled
        };
    let entry_points = read_slice_data_header(&mut reader, &mapping, sps, settings, &mut params)?;
    params.flags = (slice_type << 2)
        | (u32::from(sao_luma) << 6)
        | (u32::from(sao_chroma) << 7)
        | (u32::from(mvd_l1_zero) << 8)
        | (u32::from(cabac_init) << 9)
        | (u32::from(temporal_mvp) << 10)
        | (u32::from(deblock_disabled) << 11)
        | (u32::from(collocated_l0) << 12)
        | (u32::from(loop_filter) << 13);

    Ok(ParsedSlice {
        poc,
        slice_type,
        references,
        negative_count,
        rps_bits,
        entry_points,
        params,
    })
}

fn read_slice_data_header(
    reader: &mut BitstreamReader<'_>,
    mapping: &[usize],
    sps: &HevcSps,
    settings: &PictureSettings,
    params: &mut VaSliceParameters,
) -> Result<Vec<u32>, VideoError> {
    let pps = &settings.pps;
    let mut entry_points = Vec::new();
    let mut entry_bytes = 0u64;
    if pps.tiles_enabled || pps.entropy_coding_sync_enabled {
        let count = reader.read_ue()?;
        let ctb = 1u32 << (sps.log2_min_cb_size + sps.log2_diff_max_min_cb_size);
        let rows = if pps.entropy_coding_sync_enabled {
            sps.pic_height.div_ceil(ctb)
        } else {
            pps.num_tile_rows
        };
        if count >= rows * pps.num_tile_columns {
            return Err(UNSUPPORTED);
        }
        if count != 0 {
            let bits = reader.read_ue()? + 1;
            if bits > 32 {
                return Err(UNSUPPORTED);
            }
            for _ in 0..count {
                let offset = reader.read_bits(bits as u8)?;
                entry_bytes += u64::from(offset) + 1;
                entry_points.push(offset);
            }
        }
    }
    if settings.slice_header_extension_present {
        let extension_bytes = reader.read_ue()? as usize;
        if extension_bytes > reader.bits_remaining() / 8 {
            return Err(UNSUPPORTED);
        }
        for _ in 0..extension_bytes {
            reader.read_bits(8)?;
        }
    }
    let header_bytes = align_hevc_slice_data(reader)?;
    let encoded_bytes = *mapping.get(header_bytes).ok_or(UNSUPPORTED)?;
    if entry_bytes + encoded_bytes as u64 + 2 >= u64::from(params.size) {
        return Err(UNSUPPORTED);
    }
    params.header_byte_size = u32::try_from(header_bytes + 2).map_err(|_| UNSUPPORTED)?;
    params.header_emulation_bytes =
        u16::try_from(encoded_bytes - header_bytes).map_err(|_| UNSUPPORTED)?;
    Ok(entry_points)
}

#[derive(Default)]
pub(super) struct HevcVaapiDecoder {
    sequence: Option<(HevcSps, HevcSpsMetadata)>,
    settings: Option<PictureSettings>,
    dpb: Vec<VaPicture>,
    previous_poc: i32,
}

impl HevcVaapiDecoder {
    pub(super) fn decode(
        &mut self,
        va: &mut VaapiDecoder,
        data: &[u8],
        timestamp_us: u64,
    ) -> Result<Option<DecodedFrame>, VideoError> {
        let nals = parse_hevc_annex_b(data);
        let mut slices = Vec::new();
        for nal in &nals {
            if nal.len() < 2 {
                return Err(VideoError::Truncated {
                    what: "HEVC NAL header",
                });
            }
            let kind = HevcNalUnitType::from_header(nal);
            match kind {
                HevcNalUnitType::SpsNut => {
                    let (sps, meta) = parse_hevc_sps_with_window(&nal[2..])?;
                    if sps.chroma_format_idc != 1
                        || !matches!(sps.bit_depth_luma, 8 | 10)
                        || sps.bit_depth_chroma != sps.bit_depth_luma
                        || sps.pcm_enabled
                        || meta.scaling_list_enabled
                        || meta.uses_long_term_refs
                        || meta
                            .max_dpb_minus1
                            .iter()
                            .zip(meta.max_reorder)
                            .any(|(&dpb, reorder)| dpb > MAX_REFERENCES as u32 || reorder > dpb)
                        || !(3..=6).contains(&sps.log2_min_cb_size)
                        || sps.log2_diff_max_min_cb_size > 6 - sps.log2_min_cb_size
                        || !(2..=5).contains(&sps.log2_min_transform_size)
                        || sps.log2_diff_max_min_transform_size > 5 - sps.log2_min_transform_size
                        || sps.max_transform_hierarchy_depth_intra > 4
                        || sps.max_transform_hierarchy_depth_inter > 4
                        || !(8..=8192).contains(&sps.pic_width)
                        || !(8..=8192).contains(&sps.pic_height)
                        || !sps.pic_width.is_multiple_of(1 << sps.log2_min_cb_size)
                        || !sps.pic_height.is_multiple_of(1 << sps.log2_min_cb_size)
                    {
                        return Err(UNSUPPORTED);
                    }
                    self.sequence = Some((sps, meta));
                }
                HevcNalUnitType::PpsNut => self.settings = Some(PictureSettings::parse(&nal[2..])?),
                HevcNalUnitType::IdrWRadl
                | HevcNalUnitType::IdrNLp
                | HevcNalUnitType::CraNut
                | HevcNalUnitType::TrailN
                | HevcNalUnitType::TrailR
                | HevcNalUnitType::TsaN
                | HevcNalUnitType::TsaR
                | HevcNalUnitType::StsaN
                | HevcNalUnitType::StsaR => {
                    if nal[0] & 0x81 != 0 || !(1..=7).contains(&nal[1]) {
                        return Err(UNSUPPORTED);
                    }
                    slices.push(nal);
                }
                _ if kind.is_vcl() => return Err(UNSUPPORTED),
                _ => {}
            }
        }

        let Some(nal) = slices.first() else {
            return Ok(None);
        };
        let (sps, meta) = self.sequence.as_ref().ok_or(VideoError::Missing {
            what: "HEVC SPS before slice",
        })?;
        let settings = self.settings.as_ref().ok_or(VideoError::Missing {
            what: "HEVC PPS before slice",
        })?;
        let pps = &settings.pps;
        let min_qp = -6 * (sps.bit_depth_luma as i8 - 8);
        if pps.sps_id != sps.sps_id
            || settings.metadata.qp_delta_depth > u32::from(sps.log2_diff_max_min_cb_size)
            || !(min_qp..=51).contains(&pps.init_qp)
            || !(-12..=12).contains(&pps.cb_qp_offset)
            || !(-12..=12).contains(&pps.cr_qp_offset)
        {
            return Err(UNSUPPORTED);
        }
        let ctb = 1 << (sps.log2_min_cb_size + sps.log2_diff_max_min_cb_size);
        let (cols, rows) = (sps.pic_width.div_ceil(ctb), sps.pic_height.div_ceil(ctb));
        let tiles = if pps.tiles_enabled {
            for (count, extent, sizes) in [
                (pps.num_tile_columns, cols, &pps.tile_col_widths_ctu),
                (pps.num_tile_rows, rows, &pps.tile_row_heights_ctu),
            ] {
                if count > extent
                    || sizes.iter().copied().map(u64::from).sum::<u64>() >= u64::from(extent)
                {
                    return Err(UNSUPPORTED);
                }
            }
            pps_tile_rects(pps, cols, rows)
        } else {
            Vec::new()
        };
        let kind = HevcNalUnitType::from_header(nal);
        let idr = kind.is_idr();
        let irap = idr || kind == HevcNalUnitType::CraNut;
        let temporal_id = usize::from(nal[1] - 1);
        if temporal_id >= usize::from(sps.max_sub_layers) || (irap && temporal_id != 0) {
            return Err(UNSUPPORTED);
        }
        let is_reference = !matches!(
            kind,
            HevcNalUnitType::TrailN | HevcNalUnitType::TsaN | HevcNalUnitType::StsaN
        );
        let mut first = parse_slice(nal, sps, meta, settings, self.previous_poc, None)?;
        let mut subsets = std::mem::take(&mut first.entry_points);
        first.params.num_entry_points = subsets.len() as u16;
        let mut following_slices = Vec::with_capacity(slices.len() - 1);
        let mut last_address = 0;
        for nal in &slices[1..] {
            let previous = following_slices.last().unwrap_or(&first);
            let mut next =
                parse_slice(nal, sps, meta, settings, self.previous_poc, Some(previous))?;
            let address = slice_tile_order(&tiles, cols, next.params.segment_address)?;
            if next.poc != first.poc
                || next.slice_type != first.slice_type
                || next.references != first.references
                || address <= last_address
                || HevcNalUnitType::from_header(nal) != kind
                || usize::from(nal[1] - 1) != temporal_id
            {
                return Err(UNSUPPORTED);
            }
            last_address = address;
            next.params.entry_offset_to_subset =
                u16::try_from(subsets.len()).map_err(|_| UNSUPPORTED)?;
            next.params.num_entry_points = next.entry_points.len() as u16;
            subsets.append(&mut next.entry_points);
            following_slices.push(next);
        }
        if let Some(last) = following_slices.last_mut() {
            last.params.flags |= 1;
        } else {
            first.params.flags |= 1;
        }

        let max_dpb_minus1 = meta.max_dpb_minus1[temporal_id];
        if first.references.len() + usize::from(is_reference) > max_dpb_minus1 as usize + 1 {
            return Err(UNSUPPORTED);
        }
        let mut references = [VaPicture::INVALID; MAX_REFERENCES];
        for (index, reference) in first.references.iter().enumerate() {
            references[index] = self
                .dpb
                .iter()
                .copied()
                .find(|pic| pic.poc == reference.poc)
                .ok_or(UNSUPPORTED)?;
            references[index].flags = if !reference.used {
                0
            } else if index < first.negative_count {
                1 << 4
            } else {
                1 << 5
            };
        }

        let width = sps.pic_width as usize;
        let height = sps.pic_height as usize;
        let window = HevcWindow::new(sps, meta.window)?;
        let profile = if sps.bit_depth_luma == 10 {
            VA_PROFILE_HEVC_MAIN10
        } else {
            VA_PROFILE_HEVC_MAIN
        };
        let surface = va.available_surface(
            profile,
            (width, height),
            meta.max_dpb_minus1[usize::from(sps.max_sub_layers) - 1] as usize + 2,
            |surface| references.iter().any(|pic| pic.surface == surface),
        )?;
        let current = VaPicture {
            surface,
            poc: first.poc,
            flags: 0,
            reserved: [0; 4],
        };
        let mut picture = VaPictureParameters {
            current,
            references,
            width: width as u16,
            height: height as u16,
            picture_fields: 1
                | (u32::from(pps.transform_skip_enabled) << 5)
                | (u32::from(meta.amp_enabled) << 6)
                | (u32::from(meta.strong_intra_smoothing) << 7)
                | (u32::from(pps.sign_data_hiding_enabled) << 8)
                | (u32::from(pps.constrained_intra_pred) << 9)
                | (u32::from(pps.cu_qp_delta_enabled) << 10)
                | (u32::from(pps.weighted_pred_flag) << 11)
                | (u32::from(pps.weighted_bipred_flag) << 12)
                | (u32::from(settings.metadata.transquant_bypass_enabled) << 13)
                | (u32::from(pps.tiles_enabled) << 14)
                | (u32::from(pps.entropy_coding_sync_enabled) << 15)
                | (u32::from(pps.loop_filter_across_slices_enabled) << 16)
                | (u32::from(pps.loop_filter_across_tiles_enabled) << 17)
                | (u32::from(meta.max_reorder[temporal_id] == 0) << 19)
                | (u32::from(first.slice_type != 0) << 20),
            max_dpb_minus1: max_dpb_minus1 as u8,
            luma_depth_minus8: sps.bit_depth_luma - 8,
            chroma_depth_minus8: sps.bit_depth_chroma - 8,
            min_cb_log2_minus3: sps.log2_min_cb_size - 3,
            diff_cb_log2: sps.log2_diff_max_min_cb_size,
            min_tb_log2_minus2: sps.log2_min_transform_size - 2,
            diff_tb_log2: sps.log2_diff_max_min_transform_size,
            max_transform_depth_intra: sps.max_transform_hierarchy_depth_intra,
            max_transform_depth_inter: sps.max_transform_hierarchy_depth_inter,
            init_qp_minus26: pps.init_qp - 26,
            qp_delta_depth: settings.metadata.qp_delta_depth as u8,
            cb_qp_offset: pps.cb_qp_offset,
            cr_qp_offset: pps.cr_qp_offset,
            parallel_merge_level_minus2: settings.merge_level_minus2,
            slice_parsing_fields: u32::from(settings.lists_modification_present)
                | (u32::from(meta.temporal_mvp) << 2)
                | (u32::from(pps.cabac_init_present) << 3)
                | (u32::from(pps.output_flag_present) << 4)
                | (u32::from(pps.dependent_slice_segments_enabled) << 5)
                | (u32::from(settings.metadata.slice_chroma_qp_offsets_present) << 6)
                | (u32::from(sps.sample_adaptive_offset_enabled) << 7)
                | (u32::from(pps.deblocking_filter_override_enabled) << 8)
                | (u32::from(pps.deblocking_filter_disabled) << 9)
                | (u32::from(settings.slice_header_extension_present) << 10)
                | (u32::from(irap) << 11)
                | (u32::from(idr) << 12)
                | (u32::from(first.slice_type == 2) << 13),
            max_poc_lsb_log2_minus4: sps.log2_max_pic_order_cnt - 4,
            ref_idx_l0_default_minus1: pps.num_ref_idx_l0_default - 1,
            ref_idx_l1_default_minus1: pps.num_ref_idx_l1_default - 1,
            pps_beta_offset_div2: settings.metadata.beta_offset_div2 as i8,
            pps_tc_offset_div2: settings.metadata.tc_offset_div2 as i8,
            extra_slice_header_bits: pps.num_extra_slice_header_bits,
            rps_bits: first.rps_bits,
            ..Default::default()
        };
        if pps.tiles_enabled {
            let columns = pps.num_tile_columns as usize;
            picture.num_tile_columns_minus1 = (columns - 1) as u8;
            picture.num_tile_rows_minus1 = (pps.num_tile_rows - 1) as u8;
            for (width, tile) in picture
                .column_width_minus1
                .iter_mut()
                .zip(&tiles[..columns])
            {
                *width = (tile.col_end - tile.col_start - 1) as u16;
            }
            for (height, tile) in picture
                .row_height_minus1
                .iter_mut()
                .zip(tiles.iter().step_by(columns))
            {
                *height = (tile.row_end - tile.row_start - 1) as u16;
            }
        }
        va.render_picture(surface, 2 + 2 * slices.len(), |buffers| {
            va.create_buffer(buffers, VA_PICTURE_PARAMETER_BUFFER, &[picture])?;
            if !subsets.is_empty() {
                va.create_buffer(buffers, VA_SUBSETS_PARAMETER_BUFFER, &subsets)?;
            }
            for (nal, params) in slices.iter().zip(
                std::iter::once(first.params)
                    .chain(following_slices.into_iter().map(|slice| slice.params)),
            ) {
                va.create_buffer(buffers, VA_SLICE_PARAMETER_BUFFER, &[params])?;
                va.create_buffer(buffers, VA_SLICE_DATA_BUFFER, nal)?;
            }
            Ok(())
        })?;

        let mut rgb = va.read_pixels(surface, width, height)?;
        window.crop_rgb(&mut rgb, width);
        self.dpb.clear();
        self.dpb
            .extend_from_slice(&references[..first.references.len()]);
        if is_reference {
            self.dpb.push(current);
            if temporal_id == 0 {
                self.previous_poc = current.poc;
            }
        }
        Ok(Some(DecodedFrame {
            width: window.width,
            height: window.height,
            rgb8_data: rgb,
            rgb16_data: None,
            timestamp_us,
            keyframe: irap,
            bit_depth: sps.bit_depth_luma,
        }))
    }
}
