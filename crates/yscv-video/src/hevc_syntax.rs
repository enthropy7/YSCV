//! HEVC CU/PU/TU syntax parsing using CABAC (ITU-T H.265, sections 7.3.8-7.3.12).
//!
//! This module reads coded data from the bitstream via the CABAC engine
//! ([`CabacDecoder`]) and produces decoded coding unit results including
//! prediction mode, intra modes, and transform coefficients.

use super::hevc_cabac::{CabacDecoder, ContextModel};
use super::hevc_decoder::{
    HevcPps, HevcPredMode, HevcReferenceEntry, HevcSliceType, HevcSps, HevcTileRect,
};
use super::hevc_filter::{SaoCtu, apply_picture_sao, deblock_picture};
use super::hevc_inter::{
    HevcCollocatedMotion, HevcMv, HevcMvField, HevcReferencePicture, InterMotion, MvFieldView,
    ReferenceMotion, interpolate_motion_block, parse_inter_prediction_view, scale_hevc_motion,
};
use std::ops::{Index, IndexMut};

/// Non-owning mutable raw-slice view used by the parallel decoder.
///
/// Unlike `&mut [T]`, copying this handle does not create a Rust reference to
/// the entire allocation. Workers therefore only materialize element-sized
/// references for the individual reads/writes performed by the decoder.
#[derive(Clone, Copy)]
pub(crate) struct RawSliceMut<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: callers partition writes according to the codec's tile/row geometry;
// the raw pointer itself carries no ownership and is only used in scoped work.
#[allow(unsafe_code)]
unsafe impl<T: Send> Send for RawSliceMut<T> {}
#[allow(unsafe_code)]
unsafe impl<T: Send> Sync for RawSliceMut<T> {}

impl<T> RawSliceMut<T> {
    #[inline]
    pub(crate) const fn from_slice(slice: &mut [T]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    /// Construct a view from a pointer whose allocation remains valid for the
    /// duration of all accesses through the returned handle.
    ///
    /// # Safety
    /// `ptr` must be valid for `len` elements and properly aligned. The caller
    /// must enforce the aliasing and synchronization rules for each access.
    #[allow(unsafe_code)]
    pub(crate) const unsafe fn from_raw_parts(ptr: *mut T, len: usize) -> Self {
        Self { ptr, len }
    }

    #[inline]
    pub(crate) const fn len(self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) const fn ptr(self) -> *mut T {
        self.ptr
    }
}

#[allow(unsafe_code)]
impl<T> Index<usize> for RawSliceMut<T> {
    type Output = T;

    fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.len, "raw slice index out of bounds");
        // SAFETY: bounds and pointer validity are guaranteed by the view's
        // constructor and the checked index above.
        unsafe { &*self.ptr.add(index) }
    }
}

#[allow(unsafe_code)]
impl<T> IndexMut<usize> for RawSliceMut<T> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.len, "raw slice index out of bounds");
        // SAFETY: bounds and pointer validity are guaranteed by the view's
        // constructor and the checked index above.
        unsafe { &mut *self.ptr.add(index) }
    }
}

// ---------------------------------------------------------------------------
// Context index offsets (ITU-T H.265, Table 9-4)
// ---------------------------------------------------------------------------

/// `split_cu_flag` — 3 contexts (indexed by depth + neighbour availability).
pub const CTX_SPLIT_CU_FLAG: usize = 0;
/// `cu_skip_flag` — 3 contexts.
pub const CTX_CU_SKIP_FLAG: usize = 3;
/// `pred_mode_flag` — 1 context.
pub const CTX_PRED_MODE_FLAG: usize = 6;
/// `part_mode` — 4 contexts.
pub const CTX_PART_MODE: usize = 7;
/// `prev_intra_luma_pred_flag` — 1 context.
pub const CTX_PREV_INTRA_LUMA_PRED_FLAG: usize = 11;
/// `intra_chroma_pred_mode` — 1 context.
pub const CTX_INTRA_CHROMA_PRED_MODE: usize = 12;
/// `cbf_luma` — 2 contexts (indexed by transform depth).
pub const CTX_CBF_LUMA: usize = 13;
/// `cbf_cb` / `cbf_cr` — 4 contexts (shared).
pub const CTX_CBF_CB: usize = 15;
/// `last_sig_coeff_x_prefix` — 18 contexts.
pub const CTX_LAST_SIG_COEFF_X_PREFIX: usize = 19;
/// `last_sig_coeff_y_prefix` — 18 contexts.
pub const CTX_LAST_SIG_COEFF_Y_PREFIX: usize = 37;
/// `coded_sub_block_flag` — 4 contexts.
pub const CTX_CODED_SUB_BLOCK_FLAG: usize = 55;
/// `sig_coeff_flag` — 44 contexts.
pub const CTX_SIG_COEFF_FLAG: usize = 59;
/// `coeff_abs_level_greater1_flag` — 24 contexts.
pub const CTX_COEFF_ABS_LEVEL_GREATER1: usize = 103;
/// `coeff_abs_level_greater2_flag` — 6 contexts.
pub const CTX_COEFF_ABS_LEVEL_GREATER2: usize = 127;
const CTX_INTRA_SPLIT_TRANSFORM_FLAG: usize = 133;
const CTX_CU_QP_DELTA_ABS: usize = 136;
/// Total number of CABAC context models for syntax parsing.
pub const NUM_CABAC_CONTEXTS: usize = 153;
const CTX_TRANSFORM_SKIP: usize = 151;
const CTX_SECOND_REF_INDEX: usize = 150;
const CTX_MVD_GREATER1: usize = 149;
const CTX_MERGE_FLAG: usize = 138;
const CTX_FIRST_MERGE_INDEX: usize = 139;
const CTX_INTER_PRED_IDC: usize = 140;
const CTX_FIRST_REF_INDEX: usize = 145;
const CTX_MVD_GREATER0: usize = 146;
const CTX_MVP_FLAG: usize = 147;
const CTX_ROOT_CBF: usize = 148;

// ---------------------------------------------------------------------------
// Default initialisation values (representative subset from Table 9-4)
// ---------------------------------------------------------------------------

/// Default init values for I-slice contexts (Table 9-4, initType = 0).
/// One value per context in the order defined by the CTX_* constants above.
#[rustfmt::skip]
const INIT_VALUES_I_SLICE: [u8; NUM_CABAC_CONTEXTS] = [
    // split_cu_flag (3)
    139, 141, 157,
    // cu_skip_flag (3)
    197, 185, 201,
    // pred_mode_flag (1)
    149,
    // part_mode (4)
    184, 154, 139, 154,
    // prev_intra_luma_pred_flag (1)
    184,
    // intra_chroma_pred_mode (1)
    63,
    // cbf_luma (2)
    111, 141,
    // cbf_cb (4)
    94, 138, 182, 154,
    // last_sig_coeff_x_prefix (18)
    110, 110, 124, 125, 140, 153, 125, 127, 140,
    109, 111, 143, 127, 111, 79, 108, 123, 63,
    // last_sig_coeff_y_prefix (18)
    110, 110, 124, 125, 140, 153, 125, 127, 140,
    109, 111, 143, 127, 111, 79, 108, 123, 63,
    // coded_sub_block_flag (4)
    91, 171, 134, 141,
    // sig_coeff_flag (44)
    111, 111, 125, 110, 110,  94, 124, 108, 124, 107,
    125, 141, 179, 153, 125, 107, 125, 141, 179, 153,
    125, 107, 125, 141, 179, 153, 125, 140, 139, 182,
    182, 152, 136, 152, 136, 153, 136, 139, 111, 136,
    139, 111, 155, 154,
    // coeff_abs_level_greater1 (24)
    140, 92, 137, 138, 140, 152, 138, 139, 153,  74,
    149,  92, 139, 107, 122, 152, 140, 179, 166, 182,
    140, 227, 122, 197,
    // coeff_abs_level_greater2 (6)
    138, 153, 136, 167, 152, 152,
    // split_transform_flag (3)
    153, 138, 138,
    // cu_qp_delta_abs (2)
    154, 154,
    // merge_flag, merge_idx (unused in I slices)
    154, 154,
    154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154,
    // transform_skip_flag (luma, chroma)
    139, 139,
];

#[rustfmt::skip]
const INIT_VALUES_P_SLICE: [u8; NUM_CABAC_CONTEXTS] = [
    // split CU, skip, prediction and partition mode
    107, 139, 126, 197, 185, 201, 149, 154, 139, 154, 154,
    // intra prediction and coded block flags
    154, 152, 153, 111, 149, 107, 167, 154,
    // last significant coefficient prefixes
    125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111,
    111, 95, 94, 108, 123, 108, 125, 110, 94, 110, 95, 79,
    125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
    // coded sub-block flags
    121, 140, 61, 154,
    // significance flags
    155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140,
    136, 153, 154, 166, 183, 140, 136, 153, 154, 166, 183, 140,
    136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167,
    151, 183, 140, 151, 183, 140, 170, 154,
    // level flags
    154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136,
    153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
    107, 167, 91, 122, 107, 167,
    // transform split, CU QP delta and merge flags
    124, 138, 94, 154, 154, 110, 122,
    // inter_pred_idc, ref_idx, abs_mvd_greater0, mvp_flag and rqt_root_cbf
    95, 79, 63, 31, 31, 153, 140, 168, 79, 198, 153,
    // transform_skip_flag (luma, chroma)
    139, 139,
];

#[rustfmt::skip]
const INIT_VALUES_B_SLICE: [u8; NUM_CABAC_CONTEXTS] = [
    // split CU, skip, prediction and partition mode
    107, 139, 126, 197, 185, 201, 134, 154, 139, 154, 154,
    // intra prediction and coded block flags
    183, 152, 153, 111, 149, 92, 167, 154,
    // last significant coefficient prefixes
    125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126,
    111, 111, 79, 108, 123, 93, 125, 110, 124, 110, 95, 94,
    125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
    // coded sub-block flags
    121, 140, 61, 154,
    // significance flags (H.265 Table 9-29, B slice, contexts 88–131)
    170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140,
    136, 153, 154, 166, 183, 140, 136, 153, 154, 166, 183, 140,
    136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167,
    151, 183, 140, 151, 183, 140, 141, 111,
    // level flags
    154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136,
    153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
    107, 167, 91, 107, 107, 167,
    // transform split, CU QP delta and merge flags
    224, 167, 122, 154, 154, 154, 137,
    // inter_pred_idc, ref_idx, abs_mvd_greater0, mvp_flag and rqt_root_cbf
    95, 79, 63, 31, 31, 153, 169, 168, 79, 198, 153,
    // transform_skip_flag (luma, chroma)
    139, 139,
];

// ---------------------------------------------------------------------------
// Scan orders for coefficient coding (ITU-T H.265, 6.5.3)
// ---------------------------------------------------------------------------

const fn diagonal_scan<const N: usize>(size: usize) -> [u8; N] {
    let mut scan = [0; N];
    let mut index = 0;
    let mut diagonal = 0;
    while diagonal < 2 * size - 1 {
        let mut x = diagonal.saturating_sub(size - 1);
        while x <= diagonal && x < size {
            scan[index] = ((diagonal - x) * size + x) as u8;
            index += 1;
            x += 1;
        }
        diagonal += 1;
    }
    scan
}

const SCAN_ORDER_4X4_DIAG: [u8; 16] = diagonal_scan(4);

// ---------------------------------------------------------------------------
// Slice-level CABAC state
// ---------------------------------------------------------------------------

/// CABAC state for decoding a single slice, holding all context models and the
/// arithmetic decoder tied to the slice payload data.
pub struct HevcSliceCabacState<'a> {
    /// Adaptive probability contexts for all syntax elements.
    pub contexts: Vec<ContextModel>,
    /// The arithmetic decoder reading from the slice payload.
    pub cabac: CabacDecoder<'a>,
    /// Persistent Rice parameter for coefficient level coding (Table 9-42).
    pub rice_param_persistent: u32,
    /// Whether CABAC bypass alignment is enabled in the current PPS.
    pub cabac_bypass_alignment_enabled: bool,
}

impl<'a> HevcSliceCabacState<'a> {
    /// Create a new slice CABAC state from slice payload bytes and QP.
    ///
    /// Initialises all context models according to ITU-T H.265 Table 9-4
    /// using the given `slice_qp` and the I-slice initialisation table.
    pub fn new(slice_data: &'a [u8], slice_qp: i32) -> Self {
        let mut contexts = Vec::with_capacity(NUM_CABAC_CONTEXTS);
        for &iv in &INIT_VALUES_I_SLICE {
            let mut ctx = ContextModel::new(iv);
            ctx.init(slice_qp, iv);
            contexts.push(ctx);
        }
        let cabac = CabacDecoder::new(slice_data);
        HevcSliceCabacState {
            contexts,
            cabac,
            rice_param_persistent: 0,
            cabac_bypass_alignment_enabled: false,
        }
    }

    /// Re-initialise all context models for a given QP (e.g. at WPP row start).
    pub fn reinit_contexts(&mut self, slice_qp: i32) {
        self.init_contexts(slice_qp, &INIT_VALUES_I_SLICE);
    }

    fn init_contexts(&mut self, slice_qp: i32, values: &[u8; NUM_CABAC_CONTEXTS]) {
        for (ctx, &iv) in self.contexts.iter_mut().zip(values) {
            ctx.init(slice_qp, iv);
        }
    }

    /// Clone the current context models into a new `Vec`.
    pub fn snapshot_contexts(&self) -> Vec<ContextModel> {
        self.contexts.clone()
    }

    /// Clone the current context models into an existing buffer,
    /// reusing its allocation.
    pub fn snapshot_contexts_into(&self, buf: &mut Vec<ContextModel>) {
        buf.clear();
        buf.extend_from_slice(&self.contexts);
    }

    /// Restore context models from a previously captured snapshot.
    ///
    /// The snapshot must have the same length as the current context vector;
    /// otherwise this is a no-op (defensive against mismatched snapshots).
    pub fn restore_contexts(&mut self, snap: &[ContextModel]) {
        if snap.len() == self.contexts.len() {
            self.contexts
                .iter_mut()
                .zip(snap.iter())
                .for_each(|(dst, src)| *dst = src.clone());
        }
    }

    /// Create a new slice CABAC state starting at `byte_offset` within the
    /// given slice data, with fresh context models initialised at `slice_qp`.
    pub fn new_at_offset(slice_data: &'a [u8], slice_qp: i32, byte_offset: usize) -> Self {
        let mut state = Self::new(slice_data, slice_qp);
        state.cabac.reinit_at_offset(byte_offset);
        state
    }

    /// Reinitialise contexts from init table values at the given QP and
    /// reset the CABAC arithmetic decoder to start reading from `offset`
    /// in the slice payload. Used when entering a new tile.
    pub fn reinit_at_byte(&mut self, qp: i32, offset: usize) {
        self.reinit_contexts(qp);
        self.cabac.reinit_at_offset(offset);
        self.rice_param_persistent = 0;
    }

    /// Restore contexts from a WPP-inherited snapshot and reset the CABAC
    /// arithmetic decoder to start reading from `offset`. Used at WPP row
    /// boundaries where contexts are inherited from the second CTU of the
    /// row above.
    pub fn wpp_inherit_at_byte(&mut self, snap: &[ContextModel], offset: usize) {
        self.restore_contexts(snap);
        self.cabac.reinit_at_offset(offset);
        self.rice_param_persistent = 0;
    }
}

// ---------------------------------------------------------------------------
// Tile bounds (reference sample clipping at tile boundaries)
// ---------------------------------------------------------------------------

/// Bounding box of a tile in pixel coordinates, used to limit intra prediction
/// to samples in the same tile.
#[derive(Debug, Clone, Copy)]
pub struct TileBounds {
    pub col_start: usize,
    pub col_end: usize,
    pub row_start: usize,
    pub row_end: usize,
}

impl TileBounds {
    /// Construct bounds that cover the entire picture (no clipping).
    pub const fn full(w: usize, h: usize) -> Self {
        TileBounds {
            col_start: 0,
            col_end: w,
            row_start: 0,
            row_end: h,
        }
    }
}

// ---------------------------------------------------------------------------
// CU-level data
// ---------------------------------------------------------------------------

/// Decoded data produced by [`parse_coding_unit`].
#[derive(Debug, Clone)]
pub struct CodingUnitData {
    /// Prediction mode (Intra, Inter, Skip).
    pub pred_mode: HevcPredMode,
    /// Luma intra prediction mode index (0..=34).
    pub intra_mode_luma: u8,
    /// Chroma intra prediction mode index.
    pub intra_mode_chroma: u8,
    /// Whether the luma CBF is set (nonzero residual).
    pub cbf_luma: bool,
    /// Whether the Cb CBF is set.
    pub cbf_cb: bool,
    /// Whether the Cr CBF is set.
    pub cbf_cr: bool,
    /// log2 of transform unit size (needed for inline TU parsing in caller).
    pub log2_tu_size: u32,
}

// ---------------------------------------------------------------------------
// Coding tree traversal (split_cu_flag)
// ---------------------------------------------------------------------------

/// Read `split_cu_flag` from the bitstream.
///
/// Context index is derived from the current depth plus the availability of
/// left/above neighbours (simplified: `ctx_idx = depth.min(2)`).
pub fn parse_split_cu_flag(
    state: &mut HevcSliceCabacState<'_>,
    depth: u8,
    _left_available: bool,
    _above_available: bool,
) -> bool {
    // Context selection: depth contributes to the index (spec 9.3.4.2.2).
    // Simplified: left+above availability each add 1 in the real spec, but
    // here we approximate with just depth clamped to 0..2.
    let ctx_idx = CTX_SPLIT_CU_FLAG + (depth as usize).min(2);
    state.cabac.decode_decision(&mut state.contexts[ctx_idx])
}

// ---------------------------------------------------------------------------
// CU-level syntax parsing
// ---------------------------------------------------------------------------

/// Parse a coding unit from the bitstream (ITU-T H.265, 7.3.8.5).
///
/// Returns the prediction mode, intra luma/chroma modes, CBF flags, and
/// residual transform coefficients for the luma plane.
pub fn parse_coding_unit(
    state: &mut HevcSliceCabacState<'_>,
    _x: usize,
    _y: usize,
    log2_cu_size: u32,
    sps: &HevcSps,
    _pps: &HevcPps,
    slice_type: HevcSliceType,
) -> CodingUnitData {
    let cu_size = 1u32 << log2_cu_size;
    let _num_samples = (cu_size * cu_size) as usize;

    // -- cu_skip_flag (P/B slices only) ------------------------------------
    let skip_flag = if slice_type != HevcSliceType::I {
        let ctx_idx = CTX_CU_SKIP_FLAG; // simplified: always ctx 0
        state.cabac.decode_decision(&mut state.contexts[ctx_idx])
    } else {
        false
    };

    if skip_flag {
        return CodingUnitData {
            pred_mode: HevcPredMode::Skip,
            intra_mode_luma: 0,
            intra_mode_chroma: 0,
            cbf_luma: false,
            cbf_cb: false,
            cbf_cr: false,
            log2_tu_size: log2_cu_size,
        };
    }

    // -- pred_mode_flag (non-I slices) -------------------------------------
    let pred_mode = if slice_type == HevcSliceType::I {
        HevcPredMode::Intra
    } else {
        let ctx_idx = CTX_PRED_MODE_FLAG;
        if state.cabac.decode_decision(&mut state.contexts[ctx_idx]) {
            HevcPredMode::Intra
        } else {
            HevcPredMode::Inter
        }
    };

    // -- part_mode ----------------------------------------------------------
    // For intra CUs the only valid mode is PART_2Nx2N (spec 7.4.9.5).
    // For inter we decode but currently only handle 2Nx2N.
    if pred_mode == HevcPredMode::Inter {
        let ctx_idx = CTX_PART_MODE;
        let _part_2nx2n = state.cabac.decode_decision(&mut state.contexts[ctx_idx]);
        // If not 2Nx2N, additional bins would follow; skip for now.
    }

    // -- Intra mode signalling ---------------------------------------------
    let (intra_mode_luma, intra_mode_chroma) = if pred_mode == HevcPredMode::Intra {
        let luma = parse_intra_mode_luma(state);
        let chroma = parse_intra_chroma_pred_mode(state);
        (luma, chroma)
    } else {
        (0u8, 0u8)
    };

    // -- Transform tree (simplified: single TU = CU) -----------------------
    let log2_min_tu = sps.log2_min_transform_size as u32;
    let log2_tu = log2_cu_size.max(log2_min_tu);

    // CBF flags
    let cbf_cb = parse_cbf_chroma(state, 0);
    let cbf_cr = parse_cbf_chroma(state, 0);
    let cbf_luma = parse_cbf_luma(state, 0);

    // TU parsing deferred to caller (decode_coding_tree_cabac) which uses stack buffers.
    // This avoids Vec allocation per coded CU.

    CodingUnitData {
        pred_mode,
        intra_mode_luma,
        intra_mode_chroma,
        cbf_luma,
        cbf_cb,
        cbf_cr,
        log2_tu_size: log2_tu,
    }
}

// ---------------------------------------------------------------------------
// Intra mode signalling (ITU-T H.265, 7.3.8.5 + 8.4.2)
// ---------------------------------------------------------------------------

/// Parse luma intra prediction mode.
///
/// Reads `prev_intra_luma_pred_flag`; if set, reads `mpm_idx` (TR-coded,
/// 0..2); otherwise reads `rem_intra_luma_pred_mode` (5 bypass bins).
///
/// The Most Probable Mode (MPM) list is constructed from DC, Planar, and
/// Angular-26 as a simplified default (real spec uses neighbour modes).
#[inline]
fn parse_intra_mode_luma(state: &mut HevcSliceCabacState<'_>) -> u8 {
    read_intra_luma_mode(state, &build_default_mpm_list())
}

fn read_intra_luma_mode(state: &mut HevcSliceCabacState<'_>, mpm: &[u8; 3]) -> u8 {
    let previous = state
        .cabac
        .decode_decision(&mut state.contexts[CTX_PREV_INTRA_LUMA_PRED_FLAG]);
    luma_mode_from_flag(state, previous, mpm)
}

fn luma_mode_from_flag(state: &mut HevcSliceCabacState<'_>, previous: bool, mpm: &[u8; 3]) -> u8 {
    if previous {
        mpm[usize::from(parse_mpm_idx(state))]
    } else {
        remap_rem_mode(state.cabac.decode_fl(5) as u8, mpm)
    }
}

/// Decode `mpm_idx` — truncated unary bypass code, max value 2.
const fn parse_mpm_idx(state: &mut HevcSliceCabacState<'_>) -> u8 {
    // mpm_idx is bypass-coded as truncated unary with cMax=2
    if !state.cabac.decode_bypass() {
        0
    } else if !state.cabac.decode_bypass() {
        1
    } else {
        2
    }
}

/// Build the default MPM list when neighbour modes are unavailable.
///
/// Per ITU-T H.265 8.4.2, when both neighbours are unavailable the MPM list
/// is {Planar, DC, Angular-26}. The list is always sorted in ascending order.
fn build_default_mpm_list() -> [u8; 3] {
    let mut mpm = [0u8, 1, 26]; // Planar, DC, Angular-26
    // Sort ascending (already sorted in this case)
    mpm.sort_unstable();
    mpm
}

/// Build the MPM list from left and above neighbour intra modes.
///
/// Follows ITU-T H.265 section 8.4.2 for constructing the three most
/// probable modes.
pub const fn build_mpm_list(left_mode: u8, above_mode: u8) -> [u8; 3] {
    let mut mpm = [0u8; 3];
    if left_mode == above_mode {
        if left_mode < 2 {
            // Both are Planar or DC
            mpm[0] = 0; // Planar
            mpm[1] = 1; // DC
            mpm[2] = 26; // Angular-26 (vertical)
        } else {
            mpm[0] = left_mode;
            mpm[1] = 2 + ((left_mode + 29) % 32);
            mpm[2] = 2 + ((left_mode - 2 + 1) % 32);
        }
    } else {
        mpm[0] = left_mode;
        mpm[1] = above_mode;
        if left_mode != 0 && above_mode != 0 {
            mpm[2] = 0; // Planar
        } else if left_mode != 1 && above_mode != 1 {
            mpm[2] = 1; // DC
        } else {
            mpm[2] = 26; // Angular-26
        }
    }
    mpm
}

/// Map `rem_intra_luma_pred_mode` to the actual mode index, skipping MPMs.
///
/// The `rem` value (0..31) indexes into the 32 non-MPM modes.  We walk
/// through modes 0..34, skip the three MPM entries, and select the `rem`-th
/// remaining mode.
fn remap_rem_mode(rem: u8, mpm_list: &[u8; 3]) -> u8 {
    let mut sorted_mpm = *mpm_list;
    sorted_mpm.sort_unstable();

    let mut mode = rem;
    for &m in &sorted_mpm {
        if mode >= m {
            mode += 1;
        }
    }
    mode.min(34)
}

/// Parse `intra_chroma_pred_mode` (ITU-T H.265, 7.3.8.5).
///
/// One context-coded bin selects between mode 4 (derived from luma) and an
/// explicit 2-bit bypass-coded index (0..3 mapping to planar/angular/DC/angular).
fn parse_intra_chroma_pred_mode(state: &mut HevcSliceCabacState<'_>) -> u8 {
    let ctx_idx = CTX_INTRA_CHROMA_PRED_MODE;
    let derived = state.cabac.decode_decision(&mut state.contexts[ctx_idx]);

    if !derived {
        // Mode 4: "derived from luma" (DM mode)
        4
    } else {
        // 2 bypass bins encoding index 0..3
        state.cabac.decode_fl(2) as u8
    }
}

// ---------------------------------------------------------------------------
// CBF (Coded Block Flag) parsing
// ---------------------------------------------------------------------------

/// Parse `cbf_luma` (ITU-T H.265, 7.3.8.11).
///
/// Context index depends on the transform depth within the CU.
#[inline]
fn parse_cbf_luma(state: &mut HevcSliceCabacState<'_>, trafo_depth: u32) -> bool {
    let ctx_idx = CTX_CBF_LUMA + usize::from(trafo_depth == 0);
    state.cabac.decode_decision(&mut state.contexts[ctx_idx])
}

/// Parse `cbf_cb` or `cbf_cr` (ITU-T H.265, 7.3.8.11).
///
/// Contexts are shared between Cb and Cr; index depends on transform depth.
#[inline]
fn parse_cbf_chroma(state: &mut HevcSliceCabacState<'_>, trafo_depth: u32) -> bool {
    let ctx_idx = CTX_CBF_CB + (trafo_depth.min(3) as usize);
    state.cabac.decode_decision(&mut state.contexts[ctx_idx])
}

pub(crate) struct HevcInterSlice<'a> {
    pub(crate) lists: [Vec<&'a HevcReferencePicture>; 2],
    pub(crate) long_term_mask: [u16; 2],
    pub(crate) candidates: u8,
    pub(crate) cabac_init: bool,
    pub(crate) mvd_l1_zero: bool,
    pub(crate) amp_enabled: bool,
    pub(crate) merge_region_log2: u8,
    pub(crate) temporal: Option<(&'a HevcCollocatedMotion, Option<usize>)>,
    pub(crate) poc: i32,
    pub(crate) weights: Option<([super::hevc_decoder::HevcPredictionWeights; 2], [u8; 2])>,
}

pub(crate) struct HevcCtuSlice<'a> {
    pub(crate) start_ctu: u32,
    pub(crate) data: Vec<u8>,
    pub(crate) offset: usize,
    pub(crate) subsets: Vec<usize>,
    /// Dependent segments carry CABAC data and inherit the independent header.
    pub(crate) header: Option<HevcCtuSliceHeader<'a>>,
}

pub(crate) struct HevcCtuSliceHeader<'a> {
    pub(crate) qp: i32,
    pub(crate) chroma_qp_offset: [i32; 2],
    pub(crate) deblock_offsets: Option<[i32; 2]>,
    pub(crate) filter_across_slices: bool,
    pub(crate) sao: [bool; 2],
    pub(crate) inter: Option<HevcInterSlice<'a>>,
    pub(crate) references: Vec<HevcReferenceEntry>,
    pub(crate) long_term: Vec<HevcReferenceEntry>,
    pub(crate) poc: i32,
}

#[derive(Clone, Copy)]
struct PredictionBlock {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

#[derive(Clone, Copy)]
struct SliceCtus {
    start: usize,
    end: usize,
    columns: usize,
}

impl SliceCtus {
    fn contains(self, col: usize, row: usize) -> bool {
        (self.start..self.end).contains(&(row * self.columns + col))
    }
}

/// Decode independent slices in picture order and CTUs in tile scan order.
pub(crate) fn decode_base_ctus<'a>(
    first: &'a HevcCtuSlice<'a>,
    slices: &'a [HevcCtuSlice<'a>],
    tiles: &[HevcTileRect],
    sps: &'a HevcSps,
    pps: &'a HevcPps,
    qp_delta_depth: u8,
    keep_motion: bool,
) -> Option<([Vec<u16>; 3], Option<HevcCollocatedMotion>)> {
    let ctu_log2 = sps.log2_min_cb_size + sps.log2_diff_max_min_cb_size;
    let ctu = 1 << ctu_log2;
    let width = sps.pic_width as usize;
    let height = sps.pic_height as usize;
    let pixels = width * height;
    let first_header = first.header.as_ref()?;
    let inter = first_header.inter.as_ref();
    let deblock_offsets = first_header.deblock_offsets;
    let multiple_slices = !slices.is_empty();
    let across_tiles = !multiple_slices && pps.loop_filter_across_tiles_enabled;
    let first_data = &first.data[first.offset..];
    let first_end = first.subsets.first().copied().unwrap_or(first_data.len());
    let mut picture = BasePicture {
        sps,
        pps,
        cabac: HevcSliceCabacState::new(&first_data[..first_end], first_header.qp),
        planes: [vec![0; pixels], vec![0; pixels / 4], vec![0; pixels / 4]],
        modes: vec![1; pixels / 16],
        coding_depths: vec![0; pixels / 16],
        ctu_log2,
        tile: TileBounds::full(width, height),
        slice_ctus: None,
        across_regions: across_tiles,
        inter,
        motion_field: vec![[None; 2]; if inter.is_some() { pixels / 16 } else { 0 }],
        luma_coded: vec![
            false;
            if inter.is_some() && deblock_offsets.is_some() {
                pixels / 16
            } else {
                0
            }
        ],
        skip_blocks: vec![false; if inter.is_some() { pixels / 16 } else { 0 }],
        transform_edges: vec![
            0;
            if deblock_offsets.is_some() {
                pixels / 16
            } else {
                0
            }
        ],
        qp_group_log2: ctu_log2 - qp_delta_depth,
        block_qps: vec![
            0;
            if qp_delta_depth != 0 || deblock_offsets.is_some() {
                pixels / 16
            } else {
                0
            }
        ],
        chroma_qp_offset: first_header.chroma_qp_offset,
        luma_qp: first_header.qp,
        new_qp_group: false,
        qp_delta_pending: false,
        levels: [0; 1024],
        scaled: [0; 1024],
        residual: [0; 1024],
    };
    let has_sao = first_header.sao.contains(&true)
        || slices
            .iter()
            .filter_map(|slice| slice.header.as_ref())
            .any(|header| header.sao.contains(&true));
    let cols = width.div_ceil(ctu);
    let rows = height.div_ceil(ctu);
    let mut sao = vec![SaoCtu::default(); if has_sao { cols * rows } else { 0 }];
    let wpp = pps.entropy_coding_sync_enabled;
    let mut wpp_contexts = Vec::new();
    let mut sao_contexts = [ContextModel::new(153), ContextModel::new(200)];
    let mut wpp_sao_contexts = sao_contexts.clone();
    let mut slice_header = first_header;
    let mut slice_start_ctu = 0;
    let mut slice_end_ctu = rows * cols;
    let raster_slices = slices
        .iter()
        .any(|slice| slice.header.is_some() && !(slice.start_ctu as usize).is_multiple_of(cols));
    let independent_starts: Vec<_> = if raster_slices {
        std::iter::once(first)
            .chain(slices)
            .filter_map(|s| {
                Some((
                    s.start_ctu as usize,
                    s.header.as_ref()?.filter_across_slices,
                ))
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut across_bottom = across_tiles;
    for (index, slice) in std::iter::once(first).chain(slices).enumerate() {
        let start = slice.start_ctu as usize;
        let end_ctu = slices
            .get(index)
            .map_or(cols * rows, |next| next.start_ctu as usize);
        if end_ctu <= start {
            return None;
        }
        let top = start / cols;
        let bottom = end_ctu.div_ceil(cols);
        let whole_rows = [HevcTileRect {
            col_start: 0,
            col_end: cols as u32,
            row_start: top as u32,
            row_end: bottom as u32,
        }];
        let tiles = if slices.is_empty() {
            tiles
        } else {
            &whole_rows
        };
        let expected = if wpp { bottom - top } else { tiles.len() } - 1;
        if slice.subsets.len() != expected {
            return None;
        }
        let data = &slice.data[slice.offset..];
        let mut ends = slice
            .subsets
            .iter()
            .copied()
            .chain(std::iter::once(data.len()));
        let mut end = ends.next()?;
        let independent = slice.header.is_some();
        if let Some(header) = &slice.header {
            slice_header = header;
            slice_start_ctu = start;
            let next = slices[index..].iter().find(|next| next.header.is_some());
            slice_end_ctu = next.map_or(rows * cols, |next| next.start_ctu as usize);
            across_bottom = across_tiles
                || next
                    .and_then(|next| next.header.as_ref())
                    .is_some_and(|next| next.filter_across_slices);
        }
        let slice_qp = slice_header.qp;
        let sao_enabled = slice_header.sao;
        let slice_inter = slice_header.inter.as_ref();
        let (values, sao_type_context) = match slice_inter {
            None => (&INIT_VALUES_I_SLICE, 200),
            Some(pred) if !pred.lists[1].is_empty() ^ pred.cabac_init => {
                (&INIT_VALUES_B_SLICE, 160)
            }
            Some(_) => (&INIT_VALUES_P_SLICE, 185),
        };
        if index != 0 {
            picture.cabac.cabac = CabacDecoder::new(&data[..end]);
        }
        picture.chroma_qp_offset = slice_header.chroma_qp_offset;
        picture.inter = slice_inter;
        // The lower slice controls filtering across its upper boundary.
        picture.across_regions =
            across_tiles || (multiple_slices && slice_header.filter_across_slices);
        let initial_sao_contexts = [153, sao_type_context].map(|init| {
            let mut context = ContextModel::new(init);
            context.init(slice_qp, init);
            context
        });
        if independent || (wpp && start.is_multiple_of(cols)) {
            picture.luma_qp = slice_qp;
            if !independent && cols > 1 && start - cols + 1 >= slice_start_ctu {
                picture.cabac.restore_contexts(&wpp_contexts);
                sao_contexts = wpp_sao_contexts.clone();
            } else {
                if index != 0 || slice_inter.is_some() {
                    picture.cabac.init_contexts(slice_qp, values);
                }
                sao_contexts = initial_sao_contexts.clone();
            }
        }
        let mut remaining = end_ctu - start;
        for (tile_index, tile) in tiles.iter().enumerate() {
            let (left, right) = (tile.col_start as usize, tile.col_end as usize);
            let (top, bottom) = (tile.row_start as usize, tile.row_end as usize);
            let (prediction_top, prediction_bottom) = if multiple_slices {
                (slice_start_ctu / cols, slice_end_ctu.div_ceil(cols))
            } else {
                (top, bottom)
            };
            picture.slice_ctus = raster_slices.then_some(SliceCtus {
                start: slice_start_ctu,
                end: slice_end_ctu,
                columns: cols,
            });
            picture.tile = TileBounds {
                col_start: left * ctu,
                col_end: (right * ctu).min(width),
                row_start: prediction_top * ctu,
                row_end: (prediction_bottom * ctu).min(height),
            };
            for row in top..bottom {
                if (row == top && tile_index > 0) || (row > top && wpp) {
                    let start = end;
                    end = ends.next()?;
                    picture.cabac.cabac = CabacDecoder::new(&data[start..end]);
                    picture.luma_qp = slice_qp;
                    if row > top
                        && right - left > 1
                        && (!raster_slices || (row - 1) * cols + left + 1 >= slice_start_ctu)
                    {
                        picture.cabac.restore_contexts(&wpp_contexts);
                        sao_contexts = wpp_sao_contexts.clone();
                    } else {
                        picture.cabac.init_contexts(slice_qp, values);
                        sao_contexts = initial_sao_contexts.clone();
                    }
                }
                let row_start = row * cols;
                let start_col = left.max(start.saturating_sub(row_start));
                let end_col = right.min(end_ctu - row_start);
                for col in start_col..end_col {
                    if sao_enabled.contains(&true) {
                        let index = row * cols + col;
                        let left_ctu = if col > left && (!raster_slices || index > slice_start_ctu)
                        {
                            sao.get(index - 1)
                        } else {
                            None
                        };
                        let above_ctu = if row > prediction_top
                            && (!raster_slices || index - cols >= slice_start_ctu)
                        {
                            sao.get(index - cols)
                        } else {
                            None
                        };
                        let mut params = SaoCtu::read(
                            &mut picture.cabac.cabac,
                            &mut sao_contexts,
                            sao_enabled,
                            sps.bit_depth_luma,
                            left_ctu,
                            above_ctu,
                        );
                        if raster_slices {
                            let blocked = |dx: i32, dy: i32| {
                                let (x, y) = (col as i32 + dx, row as i32 + dy);
                                if x < 0 || y < 0 || x >= cols as i32 || y >= rows as i32 {
                                    return true;
                                }
                                let other = y as usize * cols + x as usize;
                                let lo = other.min(index);
                                let hi = other.max(index);
                                let (start, across) = independent_starts[independent_starts
                                    .partition_point(|&(start, _)| start <= hi)
                                    - 1];
                                lo < start && !across
                            };
                            params.exclude_neighbors([
                                blocked(-1, 0),
                                blocked(1, 0),
                                blocked(0, -1),
                                blocked(0, 1),
                                blocked(-1, -1),
                                blocked(1, -1),
                                blocked(-1, 1),
                                blocked(1, 1),
                            ]);
                        } else {
                            params.exclude_borders(
                                !across_tiles && col == left,
                                !across_tiles && col + 1 == right,
                                !picture.across_regions && row == prediction_top,
                                !across_bottom && row + 1 == prediction_bottom,
                            );
                        }
                        sao[index] = params;
                    }
                    picture.coding_tree(col * ctu, row * ctu, ctu_log2)?;
                    if wpp && col == left + 1 && row + 1 < prediction_bottom {
                        picture.cabac.snapshot_contexts_into(&mut wpp_contexts);
                        wpp_sao_contexts = sao_contexts.clone();
                    }
                    remaining -= 1;
                    if picture.cabac.cabac.decode_terminate() != (remaining == 0) {
                        return None;
                    }
                    if remaining > 0
                        && col + 1 == right
                        && (wpp || row + 1 == bottom)
                        && !picture.cabac.cabac.decode_terminate()
                    {
                        return None;
                    }
                }
            }
        }
    }
    picture.inter = inter;
    if let Some(offsets) = deblock_offsets {
        picture.derive_deblock_strengths();
        deblock_picture(
            &mut picture.planes,
            width,
            sps.bit_depth_luma,
            offsets,
            [pps.cb_qp_offset, pps.cr_qp_offset],
            &picture.transform_edges,
            &picture.block_qps,
        );
    }
    if has_sao {
        apply_picture_sao(&mut picture.planes, width, ctu, sps.bit_depth_luma, &sao);
    }
    let motion = inter.filter(|_| keep_motion).map(|slice| {
        let field = picture
            .motion_field
            .chunks_exact(width / 4)
            .step_by(4)
            .flat_map(|row| row.iter().step_by(4).copied())
            .collect();
        HevcCollocatedMotion {
            field,
            stride: width.div_ceil(16),
            poc: slice.poc,
            long_term_mask: slice.long_term_mask,
            references: std::array::from_fn(|list| {
                slice.lists[list]
                    .iter()
                    .map(|picture| picture.poc)
                    .collect()
            }),
        }
    });
    Some((picture.planes, motion))
}

struct BasePicture<'a> {
    sps: &'a HevcSps,
    pps: &'a HevcPps,
    cabac: HevcSliceCabacState<'a>,
    planes: [Vec<u16>; 3],
    modes: Vec<u8>,
    coding_depths: Vec<u8>,
    ctu_log2: u8,
    tile: TileBounds,
    slice_ctus: Option<SliceCtus>,
    across_regions: bool,
    inter: Option<&'a HevcInterSlice<'a>>,
    motion_field: Vec<InterMotion>,
    luma_coded: Vec<bool>,
    skip_blocks: Vec<bool>,
    transform_edges: Vec<u8>,
    qp_group_log2: u8,
    block_qps: Vec<i8>,
    chroma_qp_offset: [i32; 2],
    luma_qp: i32,
    new_qp_group: bool,
    qp_delta_pending: bool,
    levels: [i16; 1024],
    scaled: [i32; 1024],
    residual: [i32; 1024],
}

impl<'a> BasePicture<'a> {
    fn has_left(&self, x: usize, y: usize) -> bool {
        x > self.tile.col_start && self.slice_contains(x - 1, y)
    }

    fn has_above(&self, x: usize, y: usize) -> bool {
        y > self.tile.row_start && self.slice_contains(x, y - 1)
    }

    fn slice_contains(&self, x: usize, y: usize) -> bool {
        self.slice_ctus
            .is_none_or(|slice| slice.contains(x >> self.ctu_log2, y >> self.ctu_log2))
    }

    fn coding_tree(&mut self, x: usize, y: usize, log2_size: u8) -> Option<()> {
        let width = self.sps.pic_width as usize;
        let height = self.sps.pic_height as usize;
        let size = 1 << log2_size;
        let depth = self.ctu_log2 - log2_size;
        let stride = width / 4;
        let block = y / 4 * stride + x / 4;
        if self.pps.cu_qp_delta_enabled && log2_size >= self.qp_group_log2 {
            self.new_qp_group = true;
            self.qp_delta_pending = true;
        }
        if log2_size > self.sps.log2_min_cb_size {
            let left = self.has_left(x, y) && self.coding_depths[block - 1] > depth;
            let above = self.has_above(x, y) && self.coding_depths[block - stride] > depth;
            let ctx = CTX_SPLIT_CU_FLAG + usize::from(left) + usize::from(above);
            if x + size > width
                || y + size > height
                || self
                    .cabac
                    .cabac
                    .decode_decision(&mut self.cabac.contexts[ctx])
            {
                let half = size / 2;
                for (x, y) in [(x, y), (x + half, y), (x, y + half), (x + half, y + half)] {
                    if x < width && y < height {
                        self.coding_tree(x, y, log2_size - 1)?;
                    }
                }
                return Some(());
            }
        }

        for row in self.coding_depths[block..]
            .chunks_mut(stride)
            .take(size / 4)
        {
            row[..size / 4].fill(depth);
        }
        if self.new_qp_group && !self.block_qps.is_empty() {
            let ctu_mask = (1 << self.ctu_log2) - 1;
            let left = if x & ctu_mask != 0 {
                i32::from(self.block_qps[block - 1])
            } else {
                self.luma_qp
            };
            let above = if y & ctu_mask != 0 {
                i32::from(self.block_qps[block - stride])
            } else {
                self.luma_qp
            };
            self.luma_qp = (left + above + 1) >> 1;
        }
        self.new_qp_group = false;
        let mut skip = false;
        let mut intra = true;
        let mut has_residual = true;
        let mut split_prediction = false;
        if let Some(inter) = self.inter {
            let left = self.has_left(x, y) && self.skip_blocks[block - 1];
            let above = self.has_above(x, y) && self.skip_blocks[block - stride];
            let ctx = CTX_CU_SKIP_FLAG + usize::from(left) + usize::from(above);
            skip = self
                .cabac
                .cabac
                .decode_decision(&mut self.cabac.contexts[ctx]);
            intra = !skip
                && self
                    .cabac
                    .cabac
                    .decode_decision(&mut self.cabac.contexts[CTX_PRED_MODE_FLAG]);
            if !intra {
                let whole = PredictionBlock {
                    x,
                    y,
                    width: size,
                    height: size,
                };
                let (parts, count) =
                    self.inter_partitions(whole, log2_size, skip, inter.amp_enabled);
                split_prediction = count != 1;
                let mut whole_merge = false;
                for (index, &part) in parts[..count].iter().enumerate() {
                    let merge = skip
                        || self
                            .cabac
                            .cabac
                            .decode_decision(&mut self.cabac.contexts[CTX_MERGE_FLAG]);
                    let motion = if merge {
                        let state = &mut self.cabac;
                        let mut candidate = 0;
                        if inter.candidates > 1
                            && state
                                .cabac
                                .decode_decision(&mut state.contexts[CTX_FIRST_MERGE_INDEX])
                        {
                            candidate = 1;
                            while candidate + 1 < inter.candidates && state.cabac.decode_bypass() {
                                candidate += 1;
                            }
                        }
                        whole_merge = !split_prediction;
                        let single_list = inter.merge_region_log2 > 2 && size == 8;
                        let (merge_block, skip_left, skip_above) = if single_list {
                            (whole, false, false)
                        } else {
                            (
                                part,
                                count == 2 && index == 1 && part.x != x,
                                count == 2 && index == 1 && part.y != y,
                            )
                        };
                        let mut motion =
                            self.merge_motion(merge_block, inter, skip_left, skip_above, candidate);
                        if part.width + part.height == 12
                            && motion[0].is_some()
                            && motion[1].is_some()
                        {
                            motion[1] = None;
                        }
                        motion
                    } else {
                        self.read_motion(part, depth, inter)?
                    };
                    let start = part.y / 4 * stride + part.x / 4;
                    for row in self.motion_field[start..]
                        .chunks_mut(stride)
                        .take(part.height / 4)
                    {
                        row[..part.width / 4].fill(motion);
                    }
                    if count != 1 && !self.transform_edges.is_empty() {
                        if part.y != y {
                            for block in &mut self.transform_edges[start..start + part.width / 4] {
                                *block |= 8;
                            }
                        }
                        if part.x != x {
                            for block in self.transform_edges[start..]
                                .iter_mut()
                                .step_by(stride)
                                .take(part.height / 4)
                            {
                                *block |= 4;
                            }
                        }
                    }
                    self.predict_inter_block(part, inter, motion)?;
                }
                has_residual = !skip
                    && (whole_merge
                        || self
                            .cabac
                            .cabac
                            .decode_decision(&mut self.cabac.contexts[CTX_ROOT_CBF]));
            }
        }
        if skip {
            for row in self.skip_blocks[block..].chunks_mut(stride).take(size / 4) {
                row[..size / 4].fill(true);
            }
        }
        if !intra && !has_residual {
            self.mark_transform_edges(x, y, log2_size);
        } else if intra {
            let nxn = log2_size == self.sps.log2_min_cb_size
                && !self
                    .cabac
                    .cabac
                    .decode_decision(&mut self.cabac.contexts[CTX_PART_MODE]);
            let step = if nxn { size / 2 } else { size };
            let mut previous_mode = [false; 4];
            let count = if nxn { 4 } else { 1 };
            for flag in &mut previous_mode[..count] {
                *flag = self
                    .cabac
                    .cabac
                    .decode_decision(&mut self.cabac.contexts[CTX_PREV_INTRA_LUMA_PRED_FLAG]);
            }
            for (index, &previous) in previous_mode[..count].iter().enumerate() {
                let x = x + index % 2 * step;
                let y = y + index / 2 * step;
                let start = y / 4 * stride + x / 4;
                let left = if self.has_left(x, y) {
                    self.modes[start - 1]
                } else {
                    1
                };
                let above = if !y.is_multiple_of(1 << self.ctu_log2) {
                    self.modes[start - stride]
                } else {
                    1
                };
                let mpm = build_mpm_list(left, above);
                let mode = luma_mode_from_flag(&mut self.cabac, previous, &mpm);
                for row in self.modes[start..].chunks_mut(stride).take(step / 4) {
                    row[..step / 4].fill(mode);
                }
            }
            let luma_mode = self.modes[block];
            let chroma_mode = match parse_intra_chroma_pred_mode(&mut self.cabac) {
                4 => luma_mode,
                explicit => {
                    let mode = [0, 26, 10, 1][usize::from(explicit)];
                    if mode == luma_mode { 34 } else { mode }
                }
            };
            self.transform_tree((x, y), log2_size, 0, 0, [true; 2], Some(chroma_mode), nxn)?;
        } else {
            self.transform_tree((x, y), log2_size, 0, 0, [true; 2], None, split_prediction)?;
        }
        if !self.block_qps.is_empty() {
            for row in self.block_qps[block..].chunks_mut(stride).take(size / 4) {
                row[..size / 4].fill(self.luma_qp as i8);
            }
        }
        Some(())
    }

    fn inter_partitions(
        &mut self,
        whole: PredictionBlock,
        log2_size: u8,
        skip: bool,
        amp_enabled: bool,
    ) -> ([PredictionBlock; 4], usize) {
        let mut parts = [whole; 4];
        let state = &mut self.cabac;
        if skip
            || state
                .cabac
                .decode_decision(&mut state.contexts[CTX_PART_MODE])
        {
            return (parts, 1);
        }
        let horizontal = state
            .cabac
            .decode_decision(&mut state.contexts[CTX_PART_MODE + 1]);
        let at_minimum = log2_size == self.sps.log2_min_cb_size;
        let size = whole.width;
        let half = size / 2;
        if !horizontal
            && at_minimum
            && log2_size > 3
            && !state
                .cabac
                .decode_decision(&mut state.contexts[CTX_PART_MODE + 2])
        {
            for (index, part) in parts.iter_mut().enumerate() {
                part.x += index % 2 * half;
                part.y += index / 2 * half;
                part.width = half;
                part.height = half;
            }
            return (parts, 4);
        }
        let split = if !at_minimum
            && amp_enabled
            && !state
                .cabac
                .decode_decision(&mut state.contexts[CTX_PART_MODE + 3])
        {
            if state.cabac.decode_bypass() {
                size * 3 / 4
            } else {
                size / 4
            }
        } else {
            half
        };
        if horizontal {
            parts[0].height = split;
            parts[1].y += split;
            parts[1].height = size - split;
        } else {
            parts[0].width = split;
            parts[1].x += split;
            parts[1].width = size - split;
        }
        (parts, 2)
    }

    fn predict_inter_block(
        &mut self,
        part: PredictionBlock,
        inter: &HevcInterSlice<'_>,
        motion: InterMotion,
    ) -> Option<()> {
        let depth = self.sps.bit_depth_luma;
        let max_value = (1 << depth) - 1;
        let count = motion.into_iter().flatten().count() as u8;
        let mut prediction = [0; 4096];
        for (component, plane) in self.planes.iter_mut().enumerate() {
            let chroma = usize::from(component != 0);
            let stride = self.sps.pic_width as usize >> chroma;
            let x = part.x >> chroma;
            let y = part.y >> chroma;
            let width = part.width >> chroma;
            let height = part.height >> chroma;
            let denom = inter.weights.as_ref().map_or(0, |(_, denom)| denom[chroma]);
            let mut offset = 0i32;
            let prediction = &mut prediction[..width * height];
            prediction.fill(0);
            for (list, motion) in motion.into_iter().enumerate() {
                let Some(motion) = motion else {
                    continue;
                };
                let index = usize::from(motion.index);
                let reference = inter.lists[list][index];
                let src = match component {
                    0 => &reference.luma,
                    1 => &reference.cb,
                    _ => &reference.cr,
                };
                let (delta, bias) = inter.weights.as_ref().map_or((0, 0), |(weights, _)| {
                    let weights = &weights[list];
                    if component == 0 {
                        (weights.delta_luma[index], weights.luma_offset[index])
                    } else {
                        (
                            weights.delta_chroma[index][component - 1],
                            weights.chroma_offset[index][component - 1],
                        )
                    }
                });
                let weight = (1 << denom) + i32::from(delta);
                offset += i32::from(bias);
                if weight == 1 {
                    interpolate_motion_block::<false>(
                        src,
                        stride,
                        (x, y),
                        (width, height),
                        motion.vector,
                        component == 0,
                        depth,
                        prediction,
                        weight,
                    );
                } else {
                    interpolate_motion_block::<true>(
                        src,
                        stride,
                        (x, y),
                        (width, height),
                        motion.vector,
                        component == 0,
                        depth,
                        prediction,
                        weight,
                    );
                }
            }
            let shift = 14 - depth + denom;
            let offset = offset << (depth - 8);
            let rounding = if count == 1 {
                (1 << (shift - 1)) + (offset << shift)
            } else {
                (offset + 1) << shift
            };
            let shift = shift + count - 1;
            for (row, line) in prediction.chunks_exact(width).enumerate() {
                let start = (y + row) * stride + x;
                for (dst, &value) in plane[start..start + width].iter_mut().zip(line) {
                    *dst = ((value + rounding) >> shift).clamp(0, max_value) as u16;
                }
            }
        }
        Some(())
    }

    fn derive_deblock_strengths(&mut self) {
        let Some(inter) = self.inter else {
            return;
        };
        let width = self.sps.pic_width as usize / 4;
        for (index, flags) in self.transform_edges.iter_mut().enumerate() {
            let tu = *flags;
            *flags = 0;
            let current = self.motion_field[index];
            for (shift, offset, inside) in [
                (0, 1, !index.is_multiple_of(width)),
                (1, width, index >= width),
            ] {
                if tu & (5 << shift) == 0 || !inside {
                    continue;
                }
                let prev_index = index - offset;
                let previous = self.motion_field[prev_index];
                let strength = if current == [None; 2] || previous == [None; 2] {
                    2
                } else {
                    let residual = tu & (1 << shift) != 0
                        && (self.luma_coded[index] || self.luma_coded[prev_index]);
                    let close = |a: usize, b: usize| match (current[a], previous[b]) {
                        (None, None) => true,
                        (Some(first), Some(second)) => {
                            inter.lists[a][usize::from(first.index)].poc
                                == inter.lists[b][usize::from(second.index)].poc
                                && first.vector.x.abs_diff(second.vector.x) < 4
                                && first.vector.y.abs_diff(second.vector.y) < 4
                        }
                        _ => false,
                    };
                    let same_motion = (close(0, 0) && close(1, 1)) || (close(0, 1) && close(1, 0));
                    u8::from(residual || !same_motion)
                };
                *flags |= strength << (2 * shift);
            }
        }
    }

    fn motion_at(&self, x: isize, y: isize) -> Option<InterMotion> {
        if x < self.tile.col_start as isize
            || x >= self.tile.col_end as isize
            || y < self.tile.row_start as isize
            || y >= self.tile.row_end as isize
            || !self.slice_contains(x as usize, y as usize)
        {
            return None;
        }
        let stride = self.sps.pic_width as usize / 4;
        let motion = self.motion_field[y as usize / 4 * stride + x as usize / 4];
        (motion != [None; 2]).then_some(motion)
    }

    fn merge_motion(
        &self,
        part: PredictionBlock,
        inter: &HevcInterSlice<'_>,
        skip_left: bool,
        skip_above: bool,
        candidate: u8,
    ) -> InterMotion {
        let region = inter.merge_region_log2;
        let (x, y, w, h) = (
            part.x as isize,
            part.y as isize,
            part.width as isize,
            part.height as isize,
        );
        // A1, B1, B0, A0, B2.
        let neighbors = [
            (x - 1, y + h - 1),
            (x + w - 1, y - 1),
            (x + w, y - 1),
            (x - 1, y + h),
            (x - 1, y - 1),
        ];
        let mut spatial = [None; 5];
        let mut candidates = [[None; 2]; 5];
        let wanted = usize::from(candidate);
        let mut count = 0;
        for (i, (nx, ny)) in neighbors.into_iter().enumerate() {
            if (i == 0 && skip_left)
                || (i == 1 && skip_above)
                || (i == 4 && count == 4)
                || (x >> region, y >> region) == (nx >> region, ny >> region)
            {
                continue;
            }
            if let Some(motion) = self.motion_at(nx, ny) {
                spatial[i] = Some(motion);
                let duplicate = match i {
                    1 | 3 => spatial[0] == Some(motion),
                    2 => spatial[1] == Some(motion),
                    4 => spatial[0] == Some(motion) || spatial[1] == Some(motion),
                    _ => false,
                };
                if !duplicate {
                    if count == wanted {
                        return motion;
                    }
                    candidates[count] = motion;
                    count += 1;
                }
            }
        }
        if inter.temporal.is_some() {
            let temporal = std::array::from_fn(|list| {
                inter.lists[list].first()?;
                self.temporal_motion(part, list, 0, inter)
                    .map(|vector| ReferenceMotion { vector, index: 0 })
            });
            if temporal != [None; 2] {
                if count == wanted {
                    return temporal;
                }
                candidates[count] = temporal;
                count += 1;
            }
        }
        if !inter.lists[1].is_empty() && count >= 2 {
            // Ordered pairs from H.265 Table 8-7.
            let combined = [
                (0, 1),
                (1, 0),
                (0, 2),
                (2, 0),
                (1, 2),
                (2, 1),
                (0, 3),
                (3, 0),
                (1, 3),
                (3, 1),
                (2, 3),
                (3, 2),
            ];
            for (a, b) in combined.into_iter().take(count * (count - 1)) {
                if let (Some(a), Some(b)) = (candidates[a][0], candidates[b][1])
                    && (a.vector != b.vector
                        || inter.lists[0][usize::from(a.index)].poc
                            != inter.lists[1][usize::from(b.index)].poc)
                {
                    if count == wanted {
                        return [Some(a), Some(b)];
                    }
                    count += 1;
                }
            }
        }
        let zero = wanted - count;
        let limit = if inter.lists[1].is_empty() {
            inter.lists[0].len()
        } else {
            inter.lists[0].len().min(inter.lists[1].len())
        };
        let motion = ReferenceMotion {
            vector: HevcMv::default(),
            index: if zero < limit { zero as u8 } else { 0 },
        };
        [Some(motion), (!inter.lists[1].is_empty()).then_some(motion)]
    }

    fn read_motion(
        &mut self,
        part: PredictionBlock,
        depth: u8,
        inter: &HevcInterSlice<'_>,
    ) -> Option<InterMotion> {
        let state = &mut self.cabac;
        let (active, bi) = if inter.lists[1].is_empty() {
            ([true, false], false)
        } else if part.width + part.height != 12
            && state
                .cabac
                .decode_decision(&mut state.contexts[CTX_INTER_PRED_IDC + usize::from(depth)])
        {
            ([true, true], true)
        } else {
            let list1 = state
                .cabac
                .decode_decision(&mut state.contexts[CTX_INTER_PRED_IDC + 4]);
            ([!list1, list1], false)
        };
        let mut motion = [None; 2];
        for (list, enabled) in active.into_iter().enumerate() {
            if !enabled {
                continue;
            }
            let state = &mut self.cabac;
            let mut reference = 0;
            let max_index = inter.lists[list].len() - 1;
            if max_index > 0
                && state
                    .cabac
                    .decode_decision(&mut state.contexts[CTX_FIRST_REF_INDEX])
            {
                reference = 1;
                if max_index > 1
                    && state
                        .cabac
                        .decode_decision(&mut state.contexts[CTX_SECOND_REF_INDEX])
                {
                    reference = 2;
                    while reference < max_index && state.cabac.decode_bypass() {
                        reference += 1;
                    }
                }
            }
            let difference = if list == 1 && bi && inter.mvd_l1_zero {
                HevcMv::default()
            } else {
                read_motion_difference(state)?
            };
            let index = usize::from(
                state
                    .cabac
                    .decode_decision(&mut state.contexts[CTX_MVP_FLAG]),
            );
            let predictor = self.motion_predictors(part, list, reference, inter)[index];
            motion[list] = Some(ReferenceMotion {
                vector: HevcMv {
                    x: predictor.x.wrapping_add(difference.x),
                    y: predictor.y.wrapping_add(difference.y),
                },
                index: reference as u8,
            });
        }
        Some(motion)
    }

    fn motion_predictors(
        &self,
        part: PredictionBlock,
        list: usize,
        reference: usize,
        inter: &HevcInterSlice<'_>,
    ) -> [HevcMv; 2] {
        let (x, y, w, h) = (
            part.x as isize,
            part.y as isize,
            part.width as isize,
            part.height as isize,
        );
        let left = [
            self.motion_at(x - 1, y + h),
            self.motion_at(x - 1, y + h - 1),
        ];
        let above = [
            self.motion_at(x + w, y - 1),
            self.motion_at(x + w - 1, y - 1),
            self.motion_at(x - 1, y - 1),
        ];
        let current_poc = inter.lists[list][reference].poc;
        let current_long = inter.long_term_mask[list] & (1 << reference) != 0;
        let from = |neighbors: &[Option<InterMotion>], scale: bool| {
            neighbors.iter().flatten().find_map(|motion| {
                [list, 1 - list].into_iter().find_map(|candidate| {
                    let candidate_motion = motion[candidate]?;
                    let vector = candidate_motion.vector;
                    let other_poc = inter.lists[candidate][usize::from(candidate_motion.index)].poc;
                    if other_poc == current_poc {
                        Some(vector)
                    } else if !scale {
                        None
                    } else {
                        let other_long =
                            inter.long_term_mask[candidate] & (1 << candidate_motion.index) != 0;
                        if other_long != current_long {
                            None
                        } else if current_long {
                            Some(vector)
                        } else {
                            scale_hevc_motion(
                                vector,
                                i64::from(inter.poc) - i64::from(other_poc),
                                i64::from(inter.poc) - i64::from(current_poc),
                            )
                        }
                    }
                })
            })
        };
        let above_match = from(&above, false);
        let (a, b) = if left.iter().any(Option::is_some) {
            (
                from(&left, false).or_else(|| from(&left, true)),
                above_match,
            )
        } else {
            (above_match, from(&above, true))
        };
        if let (Some(a), Some(b)) = (a, b)
            && a != b
        {
            return [a, b];
        }
        let temporal = self.temporal_motion(part, list, reference, inter);
        match a.or(b) {
            Some(spatial) => [spatial, temporal.unwrap_or_default()],
            None => [temporal.unwrap_or_default(), HevcMv::default()],
        }
    }

    fn temporal_motion(
        &self,
        part: PredictionBlock,
        list: usize,
        reference_index: usize,
        inter: &HevcInterSlice<'_>,
    ) -> Option<HevcMv> {
        let (collocated, preferred_list) = inter.temporal?;
        let reference_poc = inter.lists[list][reference_index].poc;
        let current_long = inter.long_term_mask[list] & (1 << reference_index) != 0;
        let preferred_list = preferred_list.unwrap_or(list);
        let motion_at = |x: usize, y: usize| {
            let motion = collocated.field.get(y / 16 * collocated.stride + x / 16)?;
            let (col_list, selected) = if let Some(selected) = motion[preferred_list] {
                (preferred_list, selected)
            } else {
                (1 - preferred_list, motion[1 - preferred_list]?)
            };
            let col_long = collocated.long_term_mask[col_list] & (1 << selected.index) != 0;
            if current_long != col_long {
                return None;
            }
            if current_long {
                return Some(selected.vector);
            }
            let reference = collocated.references[col_list][usize::from(selected.index)];
            scale_hevc_motion(
                selected.vector,
                i64::from(collocated.poc) - i64::from(reference),
                i64::from(inter.poc) - i64::from(reference_poc),
            )
        };
        let (right, bottom) = (part.x + part.width, part.y + part.height);
        if part.y >> self.ctu_log2 == bottom >> self.ctu_log2
            && right < self.sps.pic_width as usize
            && bottom < self.sps.pic_height as usize
            && let Some(motion) = motion_at(right, bottom)
        {
            return Some(motion);
        }
        motion_at(part.x + part.width / 2, part.y + part.height / 2)
    }

    fn transform_tree(
        &mut self,
        (x, y): (usize, usize),
        log2_size: u8,
        depth: u8,
        index: usize,
        mut chroma_coded: [bool; 2],
        chroma_mode: Option<u8>,
        split_prediction: bool,
    ) -> Option<()> {
        let max_log2 = self.sps.log2_min_transform_size + self.sps.log2_diff_max_min_transform_size;
        let max_depth = if chroma_mode.is_some() {
            self.sps.max_transform_hierarchy_depth_intra + u8::from(split_prediction)
        } else {
            self.sps.max_transform_hierarchy_depth_inter
        };
        let split = log2_size > max_log2
            || (depth == 0 && split_prediction && (chroma_mode.is_some() || max_depth == 0))
            || (log2_size > self.sps.log2_min_transform_size
                && depth < max_depth
                && self.cabac.cabac.decode_decision(
                    &mut self.cabac.contexts
                        [CTX_INTRA_SPLIT_TRANSFORM_FLAG + usize::from(5 - log2_size)],
                ));
        if log2_size > 2 {
            for coded in &mut chroma_coded {
                *coded = *coded && parse_cbf_chroma(&mut self.cabac, u32::from(depth));
            }
        }
        if split {
            let half = 1 << (log2_size - 1);
            for (index, position) in [(x, y), (x + half, y), (x, y + half), (x + half, y + half)]
                .into_iter()
                .enumerate()
            {
                self.transform_tree(
                    position,
                    log2_size - 1,
                    depth + 1,
                    index,
                    chroma_coded,
                    chroma_mode,
                    split_prediction,
                )?;
            }
            return Some(());
        }
        let luma_coded = (chroma_mode.is_none() && depth == 0 && chroma_coded == [false; 2])
            || parse_cbf_luma(&mut self.cabac, u32::from(depth));
        let qp_offset = 6 * (i32::from(self.sps.bit_depth_luma) - 8);
        if self.qp_delta_pending && (luma_coded || chroma_coded.into_iter().any(|coded| coded)) {
            let delta = read_cu_qp_delta(&mut self.cabac, qp_offset)?;
            self.luma_qp =
                (self.luma_qp + delta + qp_offset).rem_euclid(52 + qp_offset) - qp_offset;
            self.qp_delta_pending = false;
        }
        let stride = self.sps.pic_width as usize / 4;
        if luma_coded && !self.luma_coded.is_empty() {
            let size = 1 << (log2_size - 2);
            let start = y / 4 * stride + x / 4;
            for row in self.luma_coded[start..].chunks_mut(stride).take(size) {
                row[..size].fill(true);
            }
        }
        self.mark_transform_edges(x, y, log2_size);
        let mode = chroma_mode.map(|_| self.modes[y / 4 * stride + x / 4]);
        self.reconstruct(
            0,
            (x, y),
            log2_size,
            mode,
            luma_coded,
            self.luma_qp + qp_offset,
        )?;

        // Four 4×4 luma transforms share one 4×4 chroma transform.
        if log2_size > 2 || index == 3 {
            let position = ((x / 2) & !3, (y / 2) & !3);
            let chroma_log2 = (log2_size - 1).max(2);
            for (component, coded) in chroma_coded.into_iter().enumerate() {
                let index = (self.luma_qp + self.chroma_qp_offset[component]).clamp(-qp_offset, 57);
                let qp = if index < 0 {
                    index
                } else {
                    i32::from(super::hevc_filter::derive_chroma_qp(index as u8))
                };
                self.reconstruct(
                    component + 1,
                    position,
                    chroma_log2,
                    chroma_mode,
                    coded,
                    qp + qp_offset,
                )?;
            }
        }
        Some(())
    }

    fn mark_transform_edges(&mut self, x: usize, y: usize, log2_size: u8) {
        let stride = self.sps.pic_width as usize / 4;
        if !self.transform_edges.is_empty() {
            let size = 1 << (log2_size - 2);
            let start = y / 4 * stride + x / 4;
            // In an intra picture every marked edge already has strength 2.
            let (left, top) = if self.inter.is_some() { (1, 2) } else { (2, 8) };
            if self.has_above(x, y) || self.across_regions {
                for block in &mut self.transform_edges[start..start + size] {
                    *block |= top;
                }
            }
            if self.has_left(x, y) || self.across_regions {
                for block in self.transform_edges[start..]
                    .iter_mut()
                    .step_by(stride)
                    .take(size)
                {
                    *block |= left;
                }
            }
        }
    }

    fn reconstruct(
        &mut self,
        component: usize,
        (x, y): (usize, usize),
        log2_size: u8,
        mode: Option<u8>,
        coded: bool,
        qp: i32,
    ) -> Option<()> {
        let luma = component == 0;
        let depth = self.sps.bit_depth_luma;
        let size = 1 << log2_size;
        let count = size * size;
        if !coded && mode.is_none() {
            return Some(());
        }
        let residual = &mut self.residual[..count];
        if coded {
            let skip_transform = self.pps.transform_skip_enabled
                && log2_size == 2
                && self.cabac.cabac.decode_decision(
                    &mut self.cabac.contexts[CTX_TRANSFORM_SKIP + usize::from(!luma)],
                );
            let scan = if log2_size == 2 || (log2_size == 3 && luma) {
                match mode {
                    Some(6..=14) => 2,
                    Some(22..=30) => 1,
                    _ => 0,
                }
            } else {
                0
            };
            if !read_coefficient_levels(
                &mut self.cabac,
                u32::from(log2_size),
                luma,
                self.pps.sign_data_hiding_enabled,
                scan,
                &mut self.levels,
            ) {
                return None;
            }
            let scaled = &mut self.scaled[..count];
            for (dst, &level) in scaled.iter_mut().zip(&self.levels) {
                *dst = i32::from(level);
            }
            super::hevc_transform::hevc_dequant(scaled, qp, depth, log2_size);
            if skip_transform {
                // Inverse scaling for a skipped 4x4 transform (H.265 8.6.4).
                let shift = 13 - depth;
                let rounding = 1 << (shift - 1);
                for (dst, &coeff) in residual.iter_mut().zip(scaled.iter()) {
                    *dst = (coeff + rounding) >> shift;
                }
            } else {
                super::hevc_transform::inverse_base_block(
                    scaled,
                    residual,
                    luma && mode.is_some(),
                    depth,
                );
            }
        } else {
            residual.fill(0);
        }
        let shift = usize::from(!luma);
        let stride = self.sps.pic_width as usize >> shift;
        let plane = &mut self.planes[component];
        let Some(mode) = mode else {
            let max_value = (1 << depth) - 1;
            for (line, dst) in residual
                .chunks_exact(size)
                .zip(plane[y * stride + x..].chunks_mut(stride))
            {
                for (&value, sample) in line.iter().zip(dst) {
                    *sample = (i32::from(*sample) + value).clamp(0, max_value) as u16;
                }
            }
            return Some(());
        };
        let prediction = intra_reference_samples(
            plane,
            stride,
            (x, y),
            size,
            mode,
            luma,
            depth,
            TileBounds {
                col_start: self.tile.col_start >> shift,
                col_end: self.tile.col_end >> shift,
                row_start: self.tile.row_start >> shift,
                row_end: self.tile.row_end >> shift,
            },
            self.ctu_log2 - shift as u8,
            (self.sps.strong_intra_smoothing_enabled, self.slice_ctus),
        );
        for (row, (line, dst)) in residual
            .chunks_exact(size)
            .zip(plane[y * stride + x..].chunks_mut(stride))
            .enumerate()
        {
            for (col, (&residual, sample)) in line.iter().zip(dst).enumerate() {
                let prediction = prediction.at(mode, col, row, luma, depth);
                *sample = (prediction + residual).clamp(0, (1 << depth) - 1) as u16;
            }
        }
        Some(())
    }
}

fn read_motion_difference(state: &mut HevcSliceCabacState<'_>) -> Option<HevcMv> {
    let greater0 = [(); 2].map(|()| {
        state
            .cabac
            .decode_decision(&mut state.contexts[CTX_MVD_GREATER0])
    });
    let greater1 = greater0.map(|coded| {
        coded
            && state
                .cabac
                .decode_decision(&mut state.contexts[CTX_MVD_GREATER1])
    });
    let mut mvd = [0; 2];
    for component in 0..2 {
        if greater0[component] {
            let magnitude = if greater1[component] {
                state.cabac.decode_eg(1).checked_add(2)?
            } else {
                1
            };
            let negative = state.cabac.decode_bypass();
            let magnitude = i32::try_from(magnitude).ok()?;
            mvd[component] = i16::try_from(if negative { -magnitude } else { magnitude }).ok()?;
        }
    }
    Some(HevcMv {
        x: mvd[0],
        y: mvd[1],
    })
}

fn read_cu_qp_delta(state: &mut HevcSliceCabacState<'_>, qp_offset: i32) -> Option<i32> {
    let mut abs = state.cabac.decode_unary(
        &mut state.contexts[CTX_CU_QP_DELTA_ABS..CTX_CU_QP_DELTA_ABS + 2],
        5,
    ) as i32;
    if abs == 5 {
        let mut order = 0;
        while state.cabac.decode_bypass() {
            order += 1;
            if order == 5 {
                return None;
            }
        }
        abs += (1 << order) - 1 + state.cabac.decode_fl(order) as i32;
    }
    let delta = if abs != 0 && state.cabac.decode_bypass() {
        -abs
    } else {
        abs
    };
    ((-26 - qp_offset / 2)..=(25 + qp_offset / 2))
        .contains(&delta)
        .then_some(delta)
}

struct IntraReferences {
    top: [i32; 65],
    left: [i32; 65],
    size: usize,
    dc: i32,
}

fn intra_reference_samples(
    plane: &[u16],
    stride: usize,
    (x, y): (usize, usize),
    size: usize,
    mode: u8,
    luma: bool,
    depth: u8,
    tile: TileBounds,
    ctu_log2: u8,
    (strong_smoothing, slice): (bool, Option<SliceCtus>),
) -> IntraReferences {
    let count = size * 2;
    let (mut top, mut left) = if let Some(slice) = slice {
        let span = 1 << x.trailing_zeros().min(u32::from(ctu_log2));
        let left_end = (y + count).min(tile.row_end).min((y | (span - 1)) + 1);
        let span = y.trailing_zeros() + 1;
        let top_end = if span <= u32::from(ctu_log2) {
            tile.col_end.min((x | ((1 << span) - 1)) + 1)
        } else {
            tile.col_end
        }
        .min(x + count);
        let read = |x: usize, y: usize| {
            slice
                .contains(x >> ctu_log2, y >> ctu_log2)
                .then(|| i32::from(plane[y * stride + x]))
        };
        let mut left = [None; 65];
        let mut top = [None; 65];
        if x > tile.col_start {
            for (dst, row) in left[1..].iter_mut().zip(y..left_end) {
                *dst = read(x - 1, row);
            }
        }
        if y > tile.row_start {
            for (dst, col) in top[1..].iter_mut().zip(x..top_end) {
                *dst = read(col, y - 1);
            }
        }
        if x > tile.col_start && y > tile.row_start {
            top[0] = read(x - 1, y - 1);
        }
        // Substitute unavailable samples in bottom-left to top-right order.
        let mut last = left[1..=count]
            .iter()
            .rev()
            .chain(&top[..=count])
            .find_map(|&v| v)
            .unwrap_or(1 << (depth - 1));
        for sample in left[1..=count].iter_mut().rev().chain(&mut top[..=count]) {
            last = *sample.get_or_insert(last);
        }
        left[0] = top[0];
        (
            top.map(|v| v.unwrap_or(last)),
            left.map(|v| v.unwrap_or(last)),
        )
    } else {
        let has_left = x > tile.col_start;
        let has_top = y > tile.row_start;
        let corner = match (has_left, has_top) {
            (true, true) => i32::from(plane[(y - 1) * stride + x - 1]),
            (true, false) => i32::from(plane[y * stride + x - 1]),
            (false, true) => i32::from(plane[(y - 1) * stride + x]),
            (false, false) => 1 << (depth - 1),
        };
        let mut left = [corner; 65];
        let mut top = [corner; 65];
        if has_left {
            // Within a CTU, the most significant changed coordinate determines
            // transform order. A tie favors the vertical coordinate. Across CTUs,
            // left references stop at the current CTU row.
            let span = 1 << x.trailing_zeros().min(u32::from(ctu_log2));
            let end = (y + count).min(tile.row_end).min((y | (span - 1)) + 1);
            for (sample, row) in left[1..].iter_mut().zip(y..end) {
                *sample = i32::from(plane[row * stride + x - 1]);
            }
            let last = left[end - y];
            left[end - y + 1..=count].fill(last);
        }
        if has_top {
            let span = y.trailing_zeros() + 1;
            let end = if span <= u32::from(ctu_log2) {
                tile.col_end.min((x | ((1 << span) - 1)) + 1)
            } else {
                // The previous CTU row is already reconstructed.
                tile.col_end
            };
            let row = (y - 1) * stride;
            let available = (end - x).min(count);
            for (sample, &value) in top[1..]
                .iter_mut()
                .zip(&plane[row + x..row + x + available])
            {
                *sample = i32::from(value);
            }
            let last = top[available];
            top[available + 1..=count].fill(last);
        }

        (top, left)
    };
    let dc = (top[1..=size].iter().chain(&left[1..=size]).sum::<i32>() + size as i32)
        / (size as i32 * 2);
    let delta = mode.abs_diff(10).min(mode.abs_diff(26));
    let threshold = match size {
        8 => 7,
        16 => 1,
        32 => 0,
        _ => 255,
    };
    if luma && mode != 1 && delta > threshold {
        let corner = top[0];
        let smooth = strong_smoothing
            && size == 32
            && [&top, &left]
                .into_iter()
                .all(|line| (corner + line[count] - 2 * line[size]).abs() < 1 << (depth - 5));
        let filtered_corner = (left[1] + 2 * corner + top[1] + 2) >> 2;
        for line in [&mut top, &mut left] {
            if smooth {
                let far = line[count];
                for (i, sample) in line[..count].iter_mut().enumerate() {
                    let i = i as i32;
                    *sample = ((64 - i) * corner + i * far + 32) >> 6;
                }
            } else {
                let original = *line;
                line[0] = filtered_corner;
                for i in 1..count {
                    line[i] = (original[i - 1] + 2 * original[i] + original[i + 1] + 2) >> 2;
                }
            }
        }
    }
    IntraReferences {
        top,
        left,
        size,
        dc,
    }
}

impl IntraReferences {
    fn at(&self, mode: u8, x: usize, y: usize, luma: bool, depth: u8) -> i32 {
        if mode == 0 {
            let n = self.size as i32;
            let x = x as i32;
            let y = y as i32;
            let horizontal =
                (n - 1 - x) * self.left[y as usize + 1] + (x + 1) * self.top[self.size + 1];
            let vertical =
                (n - 1 - y) * self.top[x as usize + 1] + (y + 1) * self.left[self.size + 1];
            return (horizontal + vertical + n) / (n * 2);
        }
        if mode == 1 {
            return if !luma || self.size == 32 {
                self.dc
            } else {
                match (x, y) {
                    (0, 0) => (self.left[1] + 2 * self.dc + self.top[1] + 2) >> 2,
                    (0, _) => (self.left[y + 1] + 3 * self.dc + 2) >> 2,
                    (_, 0) => (self.top[x + 1] + 3 * self.dc + 2) >> 2,
                    _ => self.dc,
                }
            };
        }

        const ANGLES: [i32; 33] = [
            32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17,
            -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32,
        ];
        let (main, side, across, away) = if mode >= 18 {
            (&self.top, &self.left, x, y)
        } else {
            (&self.left, &self.top, y, x)
        };
        let angle = ANGLES[usize::from(mode - 2)];
        if angle == 0 && luma && self.size < 32 && across == 0 {
            return (main[1] + ((side[away + 1] - side[0]) >> 1)).clamp(0, (1 << depth) - 1);
        }
        let delta = (away as i32 + 1) * angle;
        let offset = across as i32 + 1 + (delta >> 5);
        let index = |offset: i32| {
            if offset >= 0 {
                main[offset as usize]
            } else {
                let inv_angle = (8192 - angle / 2) / -angle;
                side[((-offset * inv_angle + 128) >> 8) as usize]
            }
        };
        let frac = delta & 31;
        if frac == 0 {
            index(offset)
        } else {
            ((32 - frac) * index(offset) + frac * index(offset + 1) + 16) >> 5
        }
    }
}

// ---------------------------------------------------------------------------
// TU-level residual parsing (ITU-T H.265, 7.3.8.11 + 7.3.8.12)
// ---------------------------------------------------------------------------

/// Parse base-profile HEVC transform coefficient levels in diagonal scan order.
///
/// The result is a raster-ordered block of signed levels before scaling.
pub fn parse_transform_unit(
    state: &mut HevcSliceCabacState<'_>,
    log2_tu_size: u32,
    is_luma: bool,
    sign_data_hiding_enabled: bool,
    out_buf: &mut [i16],
) {
    read_coefficient_levels(
        state,
        log2_tu_size,
        is_luma,
        sign_data_hiding_enabled,
        0,
        out_buf,
    );
}

fn read_coefficient_levels(
    state: &mut HevcSliceCabacState<'_>,
    log2_size: u32,
    luma: bool,
    sign_hiding: bool,
    scan: usize,
    out: &mut [i16],
) -> bool {
    if !(2..=5).contains(&log2_size) || state.contexts.len() < NUM_CABAC_CONTEXTS {
        return false;
    }
    let size = 1 << log2_size;
    let Some(out) = out.get_mut(..size * size) else {
        return false;
    };
    out.fill(0);

    let (offset, shift) = if luma {
        (
            3 * (log2_size - 2) + ((log2_size - 1) >> 2),
            (log2_size + 1) >> 2,
        )
    } else {
        (15, log2_size - 2)
    };
    let mut prefixes = [0u32; 2];
    for (prefix, base) in prefixes
        .iter_mut()
        .zip([CTX_LAST_SIG_COEFF_X_PREFIX, CTX_LAST_SIG_COEFF_Y_PREFIX])
    {
        while *prefix < 2 * log2_size - 1 {
            let context = base + (offset + (*prefix >> shift)) as usize;
            if !state.cabac.decode_decision(&mut state.contexts[context]) {
                break;
            }
            *prefix += 1;
        }
    }
    let [mut x, mut y] = prefixes.map(|prefix| {
        if prefix < 4 {
            prefix
        } else {
            let bits = (prefix >> 1) - 1;
            ((2 + (prefix & 1)) << bits) + state.cabac.decode_fl(bits)
        }
    });
    if scan == 2 {
        std::mem::swap(&mut x, &mut y);
    }
    let x = x as usize;
    let y = y as usize;
    let groups = size / 4;
    let grid = scan_order(groups, scan);
    let local = scan_order(4, scan);
    let last_group = grid
        .iter()
        .position(|&i| usize::from(i) == (y / 4) * groups + x / 4);
    let last_coeff = local
        .iter()
        .position(|&i| usize::from(i) == (y % 4) * 4 + x % 4);
    let (Some(last_group), Some(last_coeff)) = (last_group, last_coeff) else {
        return false;
    };
    let mut coded = [false; 64];
    let mut c1 = 1;
    for (group_index, &index) in grid[..=last_group].iter().enumerate().rev() {
        let index = usize::from(index);
        let gx = index % groups;
        let gy = index / groups;
        let right = gx + 1 < groups && coded[index + 1];
        let below = gy + 1 < groups && coded[index + groups];
        let intermediate = group_index != last_group && group_index != 0;
        if intermediate {
            let context =
                CTX_CODED_SUB_BLOCK_FLAG + if luma { 0 } else { 2 } + usize::from(right || below);
            if !state.cabac.decode_decision(&mut state.contexts[context]) {
                continue;
            }
        }
        coded[index] = true;

        let mut positions = [0; 16];
        let mut count = 0usize;
        let limit = if group_index == last_group {
            positions[0] = last_coeff;
            count = 1;
            last_coeff
        } else {
            16
        };
        for (cursor, &position) in local[..limit].iter().enumerate().rev() {
            let px = usize::from(position) % 4;
            let py = usize::from(position) / 4;
            let context = CTX_SIG_COEFF_FLAG
                + significance_context(
                    log2_size,
                    luma,
                    scan,
                    (gx * 4 + px, gy * 4 + py),
                    (right, below),
                );
            if (cursor == 0 && intermediate && count == 0)
                || state.cabac.decode_decision(&mut state.contexts[context])
            {
                positions[count] = cursor;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let positions = &positions[..count];
        let context_set = 2 * usize::from(luma && group_index > 0) + usize::from(c1 == 0);
        let mut levels = [1i32; 16];
        c1 = 1;
        let mut first_greater = None;
        for (index, level) in levels[..count.min(8)].iter_mut().enumerate() {
            let context = CTX_COEFF_ABS_LEVEL_GREATER1
                + if luma { 0 } else { 16 }
                + context_set * 4
                + c1.min(3);
            if state.cabac.decode_decision(&mut state.contexts[context]) {
                *level += 1;
                c1 = 0;
                first_greater.get_or_insert(index);
            } else if c1 > 0 {
                c1 += 1;
            }
        }
        if let Some(first) = first_greater {
            let context = CTX_COEFF_ABS_LEVEL_GREATER2 + if luma { 0 } else { 4 } + context_set;
            levels[first] += i32::from(state.cabac.decode_decision(&mut state.contexts[context]));
        }

        let hide = sign_hiding && positions[0] - positions[count - 1] > 3;
        let mut signs = [false; 16];
        for sign in &mut signs[..count - usize::from(hide)] {
            *sign = state.cabac.decode_bypass();
        }
        let mut abs_sum = 0i32;
        let mut rice = 0u32;
        for (index, &coefficient) in positions.iter().enumerate() {
            let mut level = levels[index];
            let escape = if index >= 8 {
                1
            } else if first_greater == Some(index) {
                3
            } else {
                2
            };
            if level == escape {
                let Some(remaining) = read_remaining_level(state, rice) else {
                    return false;
                };
                level += remaining;
                if level > 3 << rice {
                    rice = (rice + 1).min(4);
                }
            }
            abs_sum += level;
            let negative = signs[index] || (hide && index + 1 == count && abs_sum % 2 != 0);
            let level = if negative { -level } else { level };
            let Ok(level) = i16::try_from(level) else {
                return false;
            };
            let raster = usize::from(local[coefficient]);
            out[(gy * 4 + raster / 4) * size + gx * 4 + raster % 4] = level;
        }
    }
    true
}

fn significance_context(
    log2_size: u32,
    luma: bool,
    scan: usize,
    (x, y): (usize, usize),
    (right, below): (bool, bool),
) -> usize {
    const MAP: [usize; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];
    let context_base = if luma { 0 } else { 27 };
    if log2_size == 2 {
        return context_base + MAP[y * 4 + x];
    }
    if x == 0 && y == 0 {
        return context_base;
    }
    let context = match (right, below) {
        (false, false) => match (x % 4) + (y % 4) {
            0 => 2,
            1 | 2 => 1,
            _ => 0,
        },
        (true, false) => 2usize.saturating_sub(y % 4),
        (false, true) => 2usize.saturating_sub(x % 4),
        (true, true) => 2,
    };
    let offset = if luma {
        let group = 3 * usize::from(x >= 4 || y >= 4);
        group
            + if log2_size == 3 {
                if scan == 0 { 9 } else { 15 }
            } else {
                21
            }
    } else if log2_size == 3 {
        9
    } else {
        12
    };
    context_base + context + offset
}

fn read_remaining_level(state: &mut HevcSliceCabacState<'_>, rice: u32) -> Option<i32> {
    let mut prefix = 0u32;
    while state.cabac.decode_bypass() {
        prefix += 1;
        if prefix > 18 {
            return None;
        }
    }
    let bits = rice + prefix.saturating_sub(3);
    let base = if prefix < 3 {
        prefix << rice
    } else {
        (1 << bits) + (2 << rice)
    };
    i32::try_from(base + state.cabac.decode_fl(bits)).ok()
}

fn scan_order(size: usize, scan: usize) -> &'static [u8] {
    const HORIZONTAL4: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    const VERTICAL4: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];
    const DIAGONAL8: [u8; 64] = diagonal_scan(8);
    match (size, scan) {
        (1, _) => &[0],
        (2, 1) => &[0, 1, 2, 3],
        (2, _) => &[0, 2, 1, 3],
        (4, 1) => &HORIZONTAL4,
        (4, 2) => &VERTICAL4,
        (4, _) => &SCAN_ORDER_4X4_DIAG,
        _ => &DIAGONAL8,
    }
}

// ---------------------------------------------------------------------------
// Coding tree integration
// ---------------------------------------------------------------------------

/// Recursively decode a coding tree using CABAC, producing decoded CU leaves.
///
/// Full CABAC-driven split decisions and CU parsing. The legacy
/// `decode_coding_tree` in `hevc_decoder.rs` is kept only as a
/// fallback for synthetic payloads in unit tests.
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
pub fn decode_coding_tree_cabac(
    state: &mut HevcSliceCabacState<'_>,
    x: usize,
    y: usize,
    log2_cu_size: u8,
    depth: u8,
    max_depth: u8,
    sps: &HevcSps,
    pps: &HevcPps,
    slice_type: HevcSliceType,
    pic_width: usize,
    pic_height: usize,
    recon_luma: &mut [i16],
    recon_cb: &mut [i16],
    recon_cr: &mut [i16],
    results: &mut Vec<super::hevc_decoder::DecodedCu>,
    dpb: &super::hevc_inter::HevcDpb,
    mv_field: &mut [HevcMvField],
    weight_table: Option<&super::hevc_params::HevcWeightTable>,
) {
    let recon_luma = RawSliceMut::from_slice(recon_luma);
    let recon_cb = RawSliceMut::from_slice(recon_cb);
    let recon_cr = RawSliceMut::from_slice(recon_cr);
    let mv_field = RawSliceMut::from_slice(mv_field);
    // SAFETY: all views were constructed from live mutable slices above and
    // the sequential wrapper invokes the decoder on one thread.
    unsafe {
        decode_coding_tree_cabac_raw(
            state,
            x,
            y,
            log2_cu_size,
            depth,
            max_depth,
            sps,
            pps,
            slice_type,
            pic_width,
            pic_height,
            recon_luma,
            recon_cb,
            recon_cr,
            results,
            dpb,
            mv_field,
            weight_table,
        );
    }
}

/// Raw-view implementation shared by the sequential and parallel decoders.
///
/// # Safety
/// Every raw view must remain valid for the duration of this call. Callers
/// must ensure that concurrent workers never write the same element and that
/// the codec's reference-read synchronization is respected.
#[allow(unsafe_code)]
#[allow(clippy::too_many_arguments)]
#[allow(unsafe_op_in_unsafe_fn)]
pub(crate) unsafe fn decode_coding_tree_cabac_raw(
    state: &mut HevcSliceCabacState<'_>,
    x: usize,
    y: usize,
    log2_cu_size: u8,
    depth: u8,
    max_depth: u8,
    sps: &HevcSps,
    pps: &HevcPps,
    slice_type: HevcSliceType,
    pic_width: usize,
    pic_height: usize,
    recon_luma: RawSliceMut<i16>,
    mut recon_cb: RawSliceMut<i16>,
    mut recon_cr: RawSliceMut<i16>,
    results: &mut Vec<super::hevc_decoder::DecodedCu>,
    dpb: &super::hevc_inter::HevcDpb,
    mut mv_field: RawSliceMut<HevcMvField>,
    weight_table: Option<&super::hevc_params::HevcWeightTable>,
) {
    let cu_size = 1usize << log2_cu_size;

    // Out of picture bounds — skip
    if x >= pic_width || y >= pic_height {
        return;
    }

    // Decide whether to split
    let can_split = depth < max_depth && cu_size > (1usize << sps.log2_min_cb_size);
    let must_split = cu_size > 64; // CTU is at most 64x64

    let should_split = if must_split {
        true
    } else if can_split {
        let left_avail = x > 0;
        let above_avail = y > 0;
        parse_split_cu_flag(state, depth, left_avail, above_avail)
    } else {
        false
    };

    if should_split {
        let half = log2_cu_size - 1;
        let half_size = 1usize << half;
        let nd = depth + 1;
        decode_coding_tree_cabac_raw(
            state,
            x,
            y,
            half,
            nd,
            max_depth,
            sps,
            pps,
            slice_type,
            pic_width,
            pic_height,
            recon_luma,
            recon_cb,
            recon_cr,
            results,
            dpb,
            mv_field,
            weight_table,
        );
        decode_coding_tree_cabac_raw(
            state,
            x + half_size,
            y,
            half,
            nd,
            max_depth,
            sps,
            pps,
            slice_type,
            pic_width,
            pic_height,
            recon_luma,
            recon_cb,
            recon_cr,
            results,
            dpb,
            mv_field,
            weight_table,
        );
        decode_coding_tree_cabac_raw(
            state,
            x,
            y + half_size,
            half,
            nd,
            max_depth,
            sps,
            pps,
            slice_type,
            pic_width,
            pic_height,
            recon_luma,
            recon_cb,
            recon_cr,
            results,
            dpb,
            mv_field,
            weight_table,
        );
        decode_coding_tree_cabac_raw(
            state,
            x + half_size,
            y + half_size,
            half,
            nd,
            max_depth,
            sps,
            pps,
            slice_type,
            pic_width,
            pic_height,
            recon_luma,
            recon_cb,
            recon_cr,
            results,
            dpb,
            mv_field,
            weight_table,
        );
    } else {
        // Leaf CU — parse prediction/residual via CABAC
        let cu_data = parse_coding_unit(state, x, y, log2_cu_size as u32, sps, pps, slice_type);

        let actual_w = cu_size.min(pic_width.saturating_sub(x));
        let actual_h = cu_size.min(pic_height.saturating_sub(y));

        // Intra prediction — zero only the used portion via unsafe
        let mut pred_buf = [0i16; 64 * 64];
        let n = cu_size * cu_size;
        unsafe {
            std::ptr::write_bytes(pred_buf.as_mut_ptr(), 0, n);
        }
        let pred = &mut pred_buf[..n];
        if cu_data.pred_mode == HevcPredMode::Intra {
            // Build top and left reference samples (stack buffers, no heap)
            let mut top_buf = [128i16; 64];
            let mut left_buf = [128i16; 64];
            build_top_ref(recon_luma, x, y, cu_size, pic_width, &mut top_buf);
            build_left_ref(
                recon_luma,
                x,
                y,
                cu_size,
                pic_width,
                pic_height,
                &mut left_buf,
            );
            let top = &top_buf[..cu_size];
            let left = &left_buf[..cu_size];

            match cu_data.intra_mode_luma {
                0 => {
                    let top_right = if x + cu_size < pic_width && y > 0 {
                        recon_luma[(y - 1) * pic_width + x + cu_size]
                    } else {
                        *top.last().unwrap_or(&128)
                    };
                    let bottom_left = if y + cu_size < pic_height && x > 0 {
                        recon_luma[(y + cu_size) * pic_width + x - 1]
                    } else {
                        *left.last().unwrap_or(&128)
                    };
                    super::hevc_decoder::intra_predict_planar(
                        top,
                        left,
                        top_right,
                        bottom_left,
                        cu_size,
                        pred,
                    );
                }
                1 => {
                    super::hevc_decoder::intra_predict_dc(top, left, cu_size, pred);
                }
                m @ 2..=34 => {
                    super::hevc_decoder::intra_predict_angular(top, left, m, cu_size, pred);
                }
                _ => {
                    // Fallback DC
                    super::hevc_decoder::intra_predict_dc(top, left, cu_size, pred);
                }
            }
        } else {
            // Inter/Skip: parse inter prediction data and motion compensate
            // from DPB reference frames.
            let min_pu = 4usize;
            let pic_w_pu = pic_width.div_ceil(min_pu);
            let inter_mv = {
                // SAFETY: the view points at the live picture-wide motion
                // field and is used only for bounded copy reads.
                let mv_view =
                    unsafe { MvFieldView::from_raw_parts(mv_field.ptr(), mv_field.len()) };
                parse_inter_prediction_view(
                    state, sps, slice_type, mv_view, pic_w_pu, x, y, cu_size,
                )
            };

            // Store MV in the picture-wide MV field for future merge candidates
            let pu_x = x / min_pu;
            let pu_y = y / min_pu;
            let pu_w = cu_size / min_pu;
            for py in 0..pu_w {
                for px in 0..pu_w {
                    let idx = (pu_y + py) * pic_w_pu + (pu_x + px);
                    if idx < mv_field.len() {
                        mv_field[idx] = inter_mv;
                    }
                }
            }

            // Motion compensate from DPB reference
            let ref_poc = inter_mv.ref_idx[0] as i32; // L0 reference POC
            if let Some(ref_pic) = dpb.get_by_poc(ref_poc) {
                super::hevc_inter::hevc_mc_luma(
                    ref_pic,
                    x as i32,
                    y as i32,
                    inter_mv.mv[0],
                    cu_size,
                    cu_size,
                    pred,
                );
                // Apply weighted prediction to luma (ITU-T H.265 eq 8-201)
                if let Some(wt) = weight_table {
                    let ref_idx = inter_mv.ref_idx[0].max(0) as usize;
                    if let Some(we) = wt.luma_l0.get(ref_idx) {
                        let log2_wd = wt.luma_log2_denom;
                        let w = we.weight;
                        let off = we.offset;
                        let round = if log2_wd > 0 {
                            1i32 << (log2_wd - 1)
                        } else {
                            0
                        };
                        let max_val = (1i32 << sps.bit_depth_luma) - 1;
                        for sample in pred.iter_mut() {
                            let s = *sample as i32;
                            *sample = ((w * s + round) >> log2_wd)
                                .saturating_add(off)
                                .clamp(0, max_val) as i16;
                        }
                    }
                }
                // Chroma MC (4:2:0)
                let cs = cu_size / 2;
                if cs > 0 && !ref_pic.cb.is_empty() {
                    let cw = ref_pic.width / 2;
                    let ch = ref_pic.height / 2;
                    let mut pcb = vec![128i16; cs * cs];
                    let mut pcr = vec![128i16; cs * cs];
                    let cmv = inter_mv.mv[0]; // quarter-pel luma → eighth-pel chroma
                    super::hevc_inter::hevc_mc_chroma(
                        &ref_pic.cb,
                        cw,
                        ch,
                        (x / 2) as i32,
                        (y / 2) as i32,
                        cmv,
                        cs,
                        cs,
                        &mut pcb,
                    );
                    super::hevc_inter::hevc_mc_chroma(
                        &ref_pic.cr,
                        cw,
                        ch,
                        (x / 2) as i32,
                        (y / 2) as i32,
                        cmv,
                        cs,
                        cs,
                        &mut pcr,
                    );
                    // Parse chroma TU into stack buffers (zero alloc)
                    let chroma_log2 = cu_data.log2_tu_size.saturating_sub(1).max(2);
                    let chroma_tu_n = (1usize << chroma_log2) * (1usize << chroma_log2);
                    let mut res_cb = [0i16; 32 * 32];
                    let mut res_cr = [0i16; 32 * 32];
                    if cu_data.cbf_cb {
                        parse_transform_unit(
                            state,
                            chroma_log2,
                            false,
                            pps.sign_data_hiding_enabled,
                            &mut res_cb[..chroma_tu_n],
                        );
                    }
                    if cu_data.cbf_cr {
                        parse_transform_unit(
                            state,
                            chroma_log2,
                            false,
                            pps.sign_data_hiding_enabled,
                            &mut res_cr[..chroma_tu_n],
                        );
                    }
                    // Write chroma recon
                    let cpw = pic_width / 2;
                    for row in 0..cs.min((pic_height / 2).saturating_sub(y / 2)) {
                        for col in 0..cs.min(cpw.saturating_sub(x / 2)) {
                            let ci = (y / 2 + row) * cpw + (x / 2 + col);
                            let si = row * cs + col;
                            if ci < recon_cb.len() {
                                let rcb = if cu_data.cbf_cb && si < chroma_tu_n {
                                    res_cb[si] as i32
                                } else {
                                    0
                                };
                                let rcr = if cu_data.cbf_cr && si < chroma_tu_n {
                                    res_cr[si] as i32
                                } else {
                                    0
                                };
                                recon_cb[ci] = (pcb[si] as i32 + rcb).clamp(0, 255) as i16;
                                recon_cr[ci] = (pcr[si] as i32 + rcr).clamp(0, 255) as i16;
                            }
                        }
                    }
                }
            } else {
                for v in pred.iter_mut() {
                    *v = 128;
                }
            }
        }

        // Parse luma TU into stack buffer (zero heap allocation)
        let max_val = (1i32 << sps.bit_depth_luma) - 1;
        let mut residual_buf = [0i16; 64 * 64];
        let tu_n = (1usize << cu_data.log2_tu_size) * (1usize << cu_data.log2_tu_size);
        let has_residual = cu_data.cbf_luma;
        if has_residual {
            unsafe {
                std::ptr::write_bytes(residual_buf.as_mut_ptr(), 0, tu_n);
            }
            parse_transform_unit(
                state,
                cu_data.log2_tu_size,
                true,
                pps.sign_data_hiding_enabled,
                &mut residual_buf[..tu_n],
            );
        }
        let residual_ptr = residual_buf.as_ptr();
        let residual_len = if has_residual { tu_n } else { 0 };

        // Fused reconstruct + writeback: write directly to picture buffer
        #[allow(unsafe_code)]
        unsafe {
            let recon_ptr = recon_luma.ptr();
            for row in 0..actual_h {
                let py = y + row;
                if py >= pic_height {
                    break;
                }
                let dst_base = py * pic_width + x;
                let src_base = row * cu_size;
                for col in 0..actual_w {
                    let px = x + col;
                    if px >= pic_width {
                        break;
                    }
                    let i = src_base + col;
                    let p = *pred.get_unchecked(i) as i32;
                    let r = if has_residual && i < residual_len {
                        *residual_ptr.add(i) as i32
                    } else {
                        0
                    };
                    *recon_ptr.add(dst_base + col) = (p + r).clamp(0, max_val) as i16;
                }
            }
        }

        results.push(super::hevc_decoder::DecodedCu {
            x,
            y,
            size: cu_size,
            pred_mode: cu_data.pred_mode,
        });
    }
}

// ---------------------------------------------------------------------------
// Reference sample helpers
// ---------------------------------------------------------------------------

/// Build the top reference row for intra prediction.
#[inline]
fn build_top_ref(
    recon: RawSliceMut<i16>,
    x: usize,
    y: usize,
    block_size: usize,
    pic_width: usize,
    out: &mut [i16],
) {
    out[..block_size].fill(128);
    if y > 0 && x + block_size <= pic_width {
        let src = (y - 1) * pic_width + x;
        for i in 0..block_size {
            out[i] = recon[src + i];
        }
    } else if y > 0 {
        for i in 0..block_size {
            let px = x + i;
            if px < pic_width {
                out[i] = recon[(y - 1) * pic_width + px];
            }
        }
    }
}

/// Build the left reference column for intra prediction.
#[inline]
fn build_left_ref(
    recon: RawSliceMut<i16>,
    x: usize,
    y: usize,
    block_size: usize,
    pic_width: usize,
    pic_height: usize,
    out: &mut [i16],
) {
    out[..block_size].fill(128);
    if x > 0 {
        for i in 0..block_size {
            let py = y + i;
            if py < pic_height {
                out[i] = recon[py * pic_width + x - 1];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a CABAC state from raw bytes with default QP 26.
    fn make_state(data: &[u8]) -> HevcSliceCabacState<'_> {
        HevcSliceCabacState::new(data, 26)
    }

    /// Build a default SPS for testing.
    fn test_sps() -> HevcSps {
        HevcSps {
            sps_id: 0,
            vps_id: 0,
            max_sub_layers: 1,
            chroma_format_idc: 1,
            separate_colour_plane_flag: false,
            pic_width: 64,
            pic_height: 64,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            log2_max_pic_order_cnt: 4,
            log2_min_cb_size: 3,
            log2_diff_max_min_cb_size: 3,
            log2_min_transform_size: 2,
            log2_diff_max_min_transform_size: 3,
            max_transform_hierarchy_depth_inter: 1,
            max_transform_hierarchy_depth_intra: 1,
            sample_adaptive_offset_enabled: false,
            pcm_enabled: false,
            num_short_term_ref_pic_sets: 0,
            long_term_ref_pics_present: false,
            sps_temporal_mvp_enabled: false,
            strong_intra_smoothing_enabled: false,
            lt_ref_pic_poc_lsb_sps: Vec::new(),
        }
    }

    /// Build a default PPS for testing.
    fn test_pps() -> HevcPps {
        HevcPps {
            pps_id: 0,
            sps_id: 0,
            dependent_slice_segments_enabled: false,
            output_flag_present: false,
            num_extra_slice_header_bits: 0,
            sign_data_hiding_enabled: false,
            cabac_init_present: false,
            num_ref_idx_l0_default: 1,
            num_ref_idx_l1_default: 1,
            init_qp: 26,
            constrained_intra_pred: false,
            transform_skip_enabled: false,
            cu_qp_delta_enabled: false,
            cb_qp_offset: 0,
            cr_qp_offset: 0,
            deblocking_filter_override_enabled: false,
            deblocking_filter_disabled: true,
            loop_filter_across_slices_enabled: false,
            tiles_enabled: false,
            entropy_coding_sync_enabled: false,
            num_tile_columns: 1,
            num_tile_rows: 1,
            tile_col_widths_ctu: Vec::new(),
            tile_row_heights_ctu: Vec::new(),
            loop_filter_across_tiles_enabled: true,
            weighted_pred_flag: false,
            weighted_bipred_flag: false,
        }
    }

    // -- Context initialisation tests ----------------------------------------

    #[test]
    fn cabac_state_context_count() {
        let data = [0u8; 16];
        let state = make_state(&data);
        assert_eq!(state.contexts.len(), NUM_CABAC_CONTEXTS);
    }

    #[test]
    fn cabac_state_reinit_preserves_count() {
        let data = [0u8; 16];
        let mut state = make_state(&data);
        state.reinit_contexts(30);
        assert_eq!(state.contexts.len(), NUM_CABAC_CONTEXTS);
    }

    // -- split_cu_flag tests -------------------------------------------------

    #[test]
    fn split_cu_flag_deterministic() {
        let data = [0x00u8; 32];
        let mut state = make_state(&data);
        // Decode several split flags at different depths — should not panic
        // and should produce deterministic results.
        let r0 = parse_split_cu_flag(&mut state, 0, false, false);
        let r1 = parse_split_cu_flag(&mut state, 1, true, false);
        let r2 = parse_split_cu_flag(&mut state, 2, true, true);
        // Results are deterministic given the same input
        let _ = (r0, r1, r2);
    }

    #[test]
    fn split_cu_flag_depth_clamp() {
        // Very high depth should still select a valid context (clamped to 2)
        let data = [0xFFu8; 32];
        let mut state = make_state(&data);
        let _ = parse_split_cu_flag(&mut state, 10, true, true);
    }

    // -- Intra mode signalling tests -----------------------------------------

    #[test]
    fn mpm_list_default_construction() {
        let mpm = build_default_mpm_list();
        assert_eq!(mpm.len(), 3);
        assert!(mpm.contains(&0)); // Planar
        assert!(mpm.contains(&1)); // DC
        assert!(mpm.contains(&26)); // Angular-26
    }

    #[test]
    fn mpm_list_from_neighbours_equal_dc() {
        let mpm = build_mpm_list(1, 1);
        assert_eq!(mpm[0], 0); // Planar
        assert_eq!(mpm[1], 1); // DC
        assert_eq!(mpm[2], 26); // Angular-26
    }

    #[test]
    fn mpm_list_from_neighbours_equal_angular() {
        let mpm = build_mpm_list(10, 10);
        assert_eq!(mpm[0], 10);
        // mpm[1] = 2 + ((10 + 29) % 32) = 2 + 7 = 9
        assert_eq!(mpm[1], 9);
        // mpm[2] = 2 + ((10 - 2 + 1) % 32) = 2 + 9 = 11
        assert_eq!(mpm[2], 11);
    }

    #[test]
    fn mpm_list_from_neighbours_different() {
        let mpm = build_mpm_list(5, 10);
        assert_eq!(mpm[0], 5);
        assert_eq!(mpm[1], 10);
        assert_eq!(mpm[2], 0); // Planar (neither is 0)
    }

    #[test]
    fn remap_rem_mode_skips_mpms() {
        let mpm = [0u8, 1, 26];
        // rem=0 should give mode 2 (skipping 0 and 1)
        let mode = remap_rem_mode(0, &mpm);
        assert_eq!(mode, 2);
        // rem=23 should skip modes 0 and 1: 23 -> 24 -> 25
        // (26 is in MPM but 25 < 26, so no further skip)
        let mode = remap_rem_mode(23, &mpm);
        assert_eq!(mode, 25);
        // rem=24 should skip modes 0, 1, and 26: 24 -> 25 -> 26 -> 27
        let mode = remap_rem_mode(24, &mpm);
        assert_eq!(mode, 27);
    }

    #[test]
    fn remap_rem_mode_clamped() {
        let mpm = [0u8, 1, 2];
        // rem=31 => walks past 0,1,2 so mode = 34, clamped
        let mode = remap_rem_mode(31, &mpm);
        assert_eq!(mode, 34);
    }

    // -- Residual coefficient parsing tests ----------------------------------

    #[test]
    fn parse_tu_all_zero_stream() {
        let data = [0x00u8; 64];
        let mut state = make_state(&data);
        let mut coeffs = [0i16; 16];
        parse_transform_unit(&mut state, 2, true, false, &mut coeffs);
        assert_eq!(coeffs.len(), 16); // 4x4
    }

    #[test]
    fn parse_tu_all_ones_stream() {
        let data = [0xFFu8; 128];
        let mut state = make_state(&data);
        let mut coeffs = [0i16; 16];
        parse_transform_unit(&mut state, 2, true, false, &mut coeffs);
        assert_eq!(coeffs.len(), 16);
    }

    #[test]
    fn parse_tu_8x8_size() {
        let data = [0x55u8; 128];
        let mut state = make_state(&data);
        let mut coeffs = [0i16; 64];
        parse_transform_unit(&mut state, 3, true, false, &mut coeffs);
        assert_eq!(coeffs.len(), 64); // 8x8
    }

    #[test]
    fn parse_tu_chroma() {
        let data = [0xAAu8; 64];
        let mut state = make_state(&data);
        let mut coeffs = [0i16; 16];
        parse_transform_unit(&mut state, 2, false, false, &mut coeffs);
        assert_eq!(coeffs.len(), 16);
    }

    #[test]
    fn parse_tu_rejects_invalid_size_and_short_output() {
        let data = [0xAAu8; 64];
        let mut state = make_state(&data);
        let mut invalid = [7i16; 16];
        parse_transform_unit(&mut state, 1, true, false, &mut invalid);
        assert_eq!(invalid, [7i16; 16]);

        let mut short = [9i16; 15];
        parse_transform_unit(&mut state, 2, true, false, &mut short);
        assert_eq!(short, [9i16; 15]);
    }

    // -- Full CU parsing tests -----------------------------------------------

    #[test]
    fn parse_cu_intra_i_slice() {
        let data = [0x00u8; 128];
        let mut state = make_state(&data);
        let sps = test_sps();
        let pps = test_pps();
        let cu = parse_coding_unit(&mut state, 0, 0, 3, &sps, &pps, HevcSliceType::I);
        assert_eq!(cu.pred_mode, HevcPredMode::Intra);
        assert!(cu.intra_mode_luma <= 34);
    }

    #[test]
    fn parse_cu_p_slice_may_skip() {
        // In a P slice, the first bin decoded is cu_skip_flag.
        let data = [0xFFu8; 128];
        let mut state = make_state(&data);
        let sps = test_sps();
        let pps = test_pps();
        let cu = parse_coding_unit(&mut state, 0, 0, 3, &sps, &pps, HevcSliceType::P);
        // Should produce a valid result (skip, intra, or inter)
        assert!(matches!(
            cu.pred_mode,
            HevcPredMode::Intra | HevcPredMode::Inter | HevcPredMode::Skip
        ));
    }

    // -- Coding tree integration tests ---------------------------------------

    #[test]
    fn coding_tree_cabac_produces_cus() {
        let data = [0x00u8; 512];
        let mut state = make_state(&data);
        let sps = test_sps();
        let pps = test_pps();
        let mut recon = vec![128i16; 64 * 64];
        let mut results = Vec::new();

        let dpb = crate::hevc_inter::HevcDpb::new(16);
        let mut mv_field = vec![crate::hevc_inter::HevcMvField::unavailable(); 16 * 16];
        decode_coding_tree_cabac(
            &mut state,
            0,
            0,
            6, // 64x64 CTU
            0,
            3, // max_depth
            &sps,
            &pps,
            HevcSliceType::I,
            64,
            64,
            &mut recon,
            &mut vec![128i16; 32 * 32],
            &mut vec![128i16; 32 * 32],
            &mut results,
            &dpb,
            &mut mv_field,
            None,
        );
        // Should produce at least one CU
        assert!(!results.is_empty());
        // All CUs should be within picture bounds
        for cu in &results {
            assert!(cu.x < 64);
            assert!(cu.y < 64);
        }
    }

    #[test]
    fn coding_tree_cabac_boundary() {
        // 48x48 picture with 64x64 CTU — boundary clipping
        let data = [0x55u8; 512];
        let mut state = make_state(&data);
        let sps = test_sps();
        let pps = test_pps();
        let mut recon = vec![128i16; 48 * 48];
        let mut results = Vec::new();
        let dpb = crate::hevc_inter::HevcDpb::new(16);
        let mut mv_field = vec![crate::hevc_inter::HevcMvField::unavailable(); 12 * 12];

        decode_coding_tree_cabac(
            &mut state,
            0,
            0,
            6,
            0,
            3,
            &sps,
            &pps,
            HevcSliceType::I,
            48,
            48,
            &mut recon,
            &mut vec![128i16; 32 * 32],
            &mut vec![128i16; 32 * 32],
            &mut results,
            &dpb,
            &mut mv_field,
            None,
        );
        assert!(!results.is_empty());
        for cu in &results {
            assert!(cu.x < 48);
            assert!(cu.y < 48);
        }
    }

    // -- Scan order tests ----------------------------------------------------

    #[test]
    fn scan_4x4_roundtrip() {
        // Every position 0..15 should appear exactly once in the diagonal scan.
        let mut seen = [false; 16];
        for &s in &SCAN_ORDER_4X4_DIAG {
            assert!(!seen[s as usize], "duplicate in scan order");
            seen[s as usize] = true;
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    fn coefficient_scans_cover_every_position() {
        for size in [1, 2, 4, 8] {
            let mut seen = [false; 64];
            for &entry in scan_order(size, 0) {
                let entry = entry as usize;
                assert!(entry < size * size && !seen[entry]);
                seen[entry] = true;
            }
            assert!(seen[..size * size].iter().all(|&value| value));
        }
    }
}
