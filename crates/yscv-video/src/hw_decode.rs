//! Hardware-accelerated video decode backends.
//!
//! Each backend is gated behind a feature flag and platform check:
//! - `videotoolbox` — macOS/iOS: Apple VideoToolbox (H.264/HEVC)
//! - `vaapi` — Linux: VA-API (Intel/AMD GPU)
//! - `nvdec` — Linux/Windows: NVIDIA NVDEC (CUDA)
//! - `media-foundation` — Windows: Media Foundation
//!
//! All backends use raw FFI to system libraries — no external crate dependencies.
//! Use [`HwVideoDecoder::new`] for automatic backend selection. H.264 and HEVC
//! can fall back to software.
//!
//! # Safety contract for unsafe code in this module
//!
//! All unsafe blocks fall into these categories:
//!
//! 1. **Platform FFI calls** — VideoToolbox / VA-API / NVDEC / Media Foundation APIs.
//!    Safety: handles are validated non-null before use; error codes are checked
//!    after each call; resources are cleaned up in `Drop`.
//!
//! 2. **Callback pointer dereferences** — `refcon` / `user_data` cast back from
//!    `*mut c_void` inside platform callbacks. Safety: the pointed-to value is
//!    pinned in a `Box` that outlives the session, so the pointer is valid for
//!    the lifetime of the decoder.
//!
//! 3. **SIMD intrinsics** (NEON / SSE2) — color-space conversion (NV12/BGRA to RGB).
//!    Safety: ISA availability is guaranteed by `cfg(target_arch)` or
//!    `#[target_feature(enable)]`; pointer arithmetic stays within
//!    `stride * height` and `w * h * 3` bounds enforced by the containing loop.
//!
//! 4. **Raw pointer reads** from GPU-mapped pixel buffers.
//!    Safety: the buffer is locked (`CVPixelBufferLockBaseAddress` / `vaMapBuffer`)
//!    before access and unlocked after; dimensions come from the same API that
//!    provided the pointer.

use crate::{DecodedFrame, VideoCodec, VideoDecoder, VideoError};

// ---------------------------------------------------------------------------
// Backend enum + detection
// ---------------------------------------------------------------------------

/// Detected hardware decode backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HwBackend {
    VideoToolbox,
    Vaapi,
    Nvdec,
    MediaFoundation,
    Software,
}

impl std::fmt::Display for HwBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VideoToolbox => write!(f, "VideoToolbox"),
            Self::Vaapi => write!(f, "VA-API"),
            Self::Nvdec => write!(f, "NVDEC"),
            Self::MediaFoundation => write!(f, "MediaFoundation"),
            Self::Software => write!(f, "Software"),
        }
    }
}

/// Detect the best available hardware decode backend.
#[allow(unreachable_code)]
pub const fn detect_hw_backend() -> HwBackend {
    #[cfg(all(target_os = "macos", feature = "videotoolbox"))]
    {
        return HwBackend::VideoToolbox;
    }
    #[cfg(all(target_os = "linux", feature = "vaapi"))]
    {
        return HwBackend::Vaapi;
    }
    #[cfg(feature = "nvdec")]
    {
        return HwBackend::Nvdec;
    }
    #[cfg(all(target_os = "windows", feature = "media-foundation"))]
    {
        return HwBackend::MediaFoundation;
    }
    HwBackend::Software
}

// ═══════════════════════════════════════════════════════════════════════════
// VideoToolbox backend (macOS/iOS)
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(all(target_os = "macos", feature = "videotoolbox"))]
#[allow(
    unsafe_code,
    unsafe_op_in_unsafe_fn,
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    improper_ctypes_definitions
)]
pub mod videotoolbox {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;

    // --- Raw FFI bindings to CoreMedia / VideoToolbox frameworks ---

    type OSStatus = i32;
    type CFAllocatorRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CMFormatDescriptionRef = *const c_void;
    type CMSampleBufferRef = *const c_void;
    type CMBlockBufferRef = *const c_void;
    type CVPixelBufferRef = *const c_void;
    type VTDecompressionSessionRef = *const c_void;
    type CMVideoCodecType = u32;
    type CFStringRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CMItemCount = isize;
    type CMTime = [u8; 24]; // opaque, we pass zeros

    const kCMVideoCodecType_H264: CMVideoCodecType = 0x61766331; // 'avc1'
    const kCMVideoCodecType_HEVC: CMVideoCodecType = 0x68766331; // 'hvc1'
    // NV12 video-range: VT always delivers this reliably (Y:16-235, UV:16-240)
    const kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange: u32 = 0x34323076; // '420v'
    const kCVPixelFormatType_32BGRA: u32 = 0x42475241; // 'BGRA'

    #[repr(C)]
    struct VTDecompressionOutputCallbackRecord {
        callback: extern "C" fn(
            *mut c_void,      // decompressionOutputRefCon
            *mut c_void,      // sourceFrameRefCon
            OSStatus,         // status
            u32,              // infoFlags
            CVPixelBufferRef, // imageBuffer
            CMTime,           // presentationTimeStamp
            CMTime,           // presentationDuration
        ),
        refcon: *mut c_void,
    }

    #[allow(clippy::duplicated_attributes)]
    #[link(name = "VideoToolbox", kind = "framework")]
    #[link(name = "CoreMedia", kind = "framework")]
    #[link(name = "CoreVideo", kind = "framework")]
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
            allocator: CFAllocatorRef,
            parameter_set_count: usize,
            parameter_set_pointers: *const *const u8,
            parameter_set_sizes: *const usize,
            nal_unit_header_length: i32,
            format_description_out: *mut CMFormatDescriptionRef,
        ) -> OSStatus;

        fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
            allocator: CFAllocatorRef,
            parameter_set_count: usize,
            parameter_set_pointers: *const *const u8,
            parameter_set_sizes: *const usize,
            nal_unit_header_length: i32,
            extensions: CFDictionaryRef,
            format_description_out: *mut CMFormatDescriptionRef,
        ) -> OSStatus;

        fn VTDecompressionSessionCreate(
            allocator: CFAllocatorRef,
            video_format_description: CMFormatDescriptionRef,
            video_decoder_specification: CFDictionaryRef,
            destination_image_buffer_attributes: CFDictionaryRef,
            output_callback: *const VTDecompressionOutputCallbackRecord,
            decompression_session_out: *mut VTDecompressionSessionRef,
        ) -> OSStatus;

        fn VTDecompressionSessionDecodeFrame(
            session: VTDecompressionSessionRef,
            sample_buffer: CMSampleBufferRef,
            decode_flags: u32,
            source_frame_refcon: *mut c_void,
            info_flags_out: *mut u32,
        ) -> OSStatus;

        fn VTDecompressionSessionWaitForAsynchronousFrames(
            session: VTDecompressionSessionRef,
        ) -> OSStatus;

        fn VTDecompressionSessionInvalidate(session: VTDecompressionSessionRef);

        fn CMBlockBufferCreateWithMemoryBlock(
            allocator: CFAllocatorRef,
            memory_block: *const c_void,
            block_length: usize,
            block_allocator: CFAllocatorRef,
            custom_block_source: *const c_void,
            offset_to_data: usize,
            data_length: usize,
            flags: u32,
            block_buffer_out: *mut CMBlockBufferRef,
        ) -> OSStatus;

        fn CMBlockBufferReplaceDataBytes(
            source_bytes: *const c_void,
            destination_buffer: CMBlockBufferRef,
            offset_into_destination: usize,
            data_length: usize,
        ) -> OSStatus;

        fn CMSampleBufferCreateReady(
            allocator: CFAllocatorRef,
            data_buffer: CMBlockBufferRef,
            format_description: CMFormatDescriptionRef,
            num_samples: CMItemCount,
            num_sample_timing_entries: CMItemCount,
            sample_timing_array: *const c_void,
            num_sample_size_entries: CMItemCount,
            sample_size_array: *const usize,
            sample_buffer_out: *mut CMSampleBufferRef,
        ) -> OSStatus;

        fn CVPixelBufferLockBaseAddress(
            pixel_buffer: CVPixelBufferRef,
            lock_flags: u64,
        ) -> OSStatus;

        fn CVPixelBufferUnlockBaseAddress(
            pixel_buffer: CVPixelBufferRef,
            lock_flags: u64,
        ) -> OSStatus;

        fn CVPixelBufferGetBaseAddress(pixel_buffer: CVPixelBufferRef) -> *const u8;
        fn CVPixelBufferGetBaseAddressOfPlane(
            pixel_buffer: CVPixelBufferRef,
            plane: usize,
        ) -> *const u8;
        fn CVPixelBufferGetBytesPerRow(pixel_buffer: CVPixelBufferRef) -> usize;
        fn CVPixelBufferGetBytesPerRowOfPlane(
            pixel_buffer: CVPixelBufferRef,
            plane: usize,
        ) -> usize;
        fn CVPixelBufferGetWidth(pixel_buffer: CVPixelBufferRef) -> usize;
        fn CVPixelBufferGetWidthOfPlane(pixel_buffer: CVPixelBufferRef, plane: usize) -> usize;
        fn CVPixelBufferGetHeight(pixel_buffer: CVPixelBufferRef) -> usize;
        fn CVPixelBufferGetHeightOfPlane(pixel_buffer: CVPixelBufferRef, plane: usize) -> usize;
        fn CVPixelBufferGetPlaneCount(pixel_buffer: CVPixelBufferRef) -> usize;

        fn CFRelease(cf: *const c_void);

        fn CFDictionaryCreateMutable(
            allocator: CFAllocatorRef,
            capacity: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *mut c_void;

        fn CFDictionarySetValue(dict: *mut c_void, key: *const c_void, value: *const c_void);

        fn CFNumberCreate(
            allocator: CFAllocatorRef,
            the_type: isize,
            value_ptr: *const c_void,
        ) -> *const c_void;

        static kCFAllocatorDefault: CFAllocatorRef;
        static kCFTypeDictionaryKeyCallBacks: c_void;
        static kCFTypeDictionaryValueCallBacks: c_void;
        static kCVPixelBufferPixelFormatTypeKey: CFStringRef;
    }

    /// Decoded frame storage for callback.
    struct CallbackState {
        frames: Vec<DecodedFrame>,
    }

    extern "C" fn decode_callback(
        refcon: *mut c_void,
        _source: *mut c_void,
        status: OSStatus,
        _flags: u32,
        image_buffer: CVPixelBufferRef,
        _pts: CMTime,
        _dur: CMTime,
    ) {
        if status != 0 || image_buffer.is_null() {
            return;
        }
        // SAFETY: (category 2 + 4) refcon points to a Box<CallbackState> pinned for
        // the session lifetime; image_buffer is non-null and locked before pixel access.
        unsafe {
            let state = &mut *(refcon as *mut CallbackState);

            CVPixelBufferLockBaseAddress(image_buffer, 1); // read-only
            let w = CVPixelBufferGetWidth(image_buffer);
            let h = CVPixelBufferGetHeight(image_buffer);
            let planes = CVPixelBufferGetPlaneCount(image_buffer);

            let rgb = if planes >= 2 {
                // NV12 → RGB via NEON SIMD
                let y_ptr = CVPixelBufferGetBaseAddressOfPlane(image_buffer, 0);
                let y_stride = CVPixelBufferGetBytesPerRowOfPlane(image_buffer, 0);
                let uv_ptr = CVPixelBufferGetBaseAddressOfPlane(image_buffer, 1);
                let uv_stride = CVPixelBufferGetBytesPerRowOfPlane(image_buffer, 1);
                let mut rgb_out = vec![0u8; w * h * 3];
                nv12_bt601_to_rgb(y_ptr, y_stride, uv_ptr, uv_stride, w, h, &mut rgb_out);
                rgb_out
            } else {
                // BGRA fallback
                let base = CVPixelBufferGetBaseAddress(image_buffer);
                let stride = CVPixelBufferGetBytesPerRow(image_buffer);
                let mut out = vec![0u8; w * h * 3];
                bgra_to_rgb(base, stride, w, h, &mut out);
                out
            };
            CVPixelBufferUnlockBaseAddress(image_buffer, 1);

            state.frames.push(DecodedFrame {
                width: w,
                height: h,
                rgb8_data: rgb,
                timestamp_us: 0,
                keyframe: false,
                bit_depth: 8,
                rgb16_data: None,
            });
        }
    }

    /// Apple VideoToolbox hardware decoder.
    pub struct VideoToolboxDecoder {
        codec: VideoCodec,
        session: VTDecompressionSessionRef,
        format_desc: CMFormatDescriptionRef,
        state: Box<CallbackState>,
        sps: Vec<u8>,
        pps: Vec<u8>,
        vps: Vec<u8>,
        initialized: bool,
    }

    impl VideoToolboxDecoder {
        pub fn new(codec: VideoCodec) -> Result<Self, VideoError> {
            Ok(VideoToolboxDecoder {
                codec,
                session: ptr::null(),
                format_desc: ptr::null(),
                state: Box::new(CallbackState { frames: Vec::new() }),
                sps: Vec::new(),
                pps: Vec::new(),
                vps: Vec::new(),
                initialized: false,
            })
        }

        unsafe fn create_session(&mut self) -> Result<(), VideoError> {
            // Create format description from parameter sets
            self.format_desc = match self.codec {
                VideoCodec::H264 => {
                    let ptrs = [self.sps.as_ptr(), self.pps.as_ptr()];
                    let sizes = [self.sps.len(), self.pps.len()];
                    let mut fmt: CMFormatDescriptionRef = ptr::null();
                    let status = CMVideoFormatDescriptionCreateFromH264ParameterSets(
                        kCFAllocatorDefault,
                        2,
                        ptrs.as_ptr(),
                        sizes.as_ptr(),
                        4,
                        &mut fmt,
                    );
                    if status != 0 {
                        return Err(VideoError::HwDecode {
                            backend: HwBackend::VideoToolbox,
                            op: "CMVideoFormatDescriptionCreateFromH264ParameterSets",
                            status,
                        });
                    }
                    fmt
                }
                VideoCodec::H265 => {
                    let ptrs = [self.vps.as_ptr(), self.sps.as_ptr(), self.pps.as_ptr()];
                    let sizes = [self.vps.len(), self.sps.len(), self.pps.len()];
                    let mut fmt: CMFormatDescriptionRef = ptr::null();
                    let status = CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                        kCFAllocatorDefault,
                        3,
                        ptrs.as_ptr(),
                        sizes.as_ptr(),
                        4,
                        ptr::null(),
                        &mut fmt,
                    );
                    if status != 0 {
                        return Err(VideoError::HwDecode {
                            backend: HwBackend::VideoToolbox,
                            op: "CMVideoFormatDescriptionCreateFromHEVCParameterSets",
                            status,
                        });
                    }
                    fmt
                }
                _ => {
                    return Err(VideoError::UnsupportedCodec {
                        backend: HwBackend::VideoToolbox,
                        codec: self.codec,
                    });
                }
            };

            // Pixel buffer attributes: request BGRA output
            let attrs = CFDictionaryCreateMutable(
                kCFAllocatorDefault,
                1,
                &kCFTypeDictionaryKeyCallBacks,
                &kCFTypeDictionaryValueCallBacks,
            );
            // NV12 output — direct from decoder, no GPU color conversion overhead.
            // CPU-side NEON NV12→RGB is faster than VT's GPU BGRA scaler on Apple Silicon.
            let pixel_fmt = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
            let fmt_num = CFNumberCreate(
                kCFAllocatorDefault,
                9, // kCFNumberSInt32Type
                &pixel_fmt as *const u32 as *const c_void,
            );
            CFDictionarySetValue(attrs, kCVPixelBufferPixelFormatTypeKey, fmt_num);

            let callback = VTDecompressionOutputCallbackRecord {
                callback: decode_callback,
                refcon: &mut *self.state as *mut CallbackState as *mut c_void,
            };

            let mut session: VTDecompressionSessionRef = ptr::null();
            let status = VTDecompressionSessionCreate(
                kCFAllocatorDefault,
                self.format_desc,
                ptr::null(),
                attrs as *const c_void,
                &callback,
                &mut session,
            );
            CFRelease(fmt_num);
            CFRelease(attrs as *const c_void);

            if status != 0 {
                return Err(VideoError::HwDecode {
                    backend: HwBackend::VideoToolbox,
                    op: "VTDecompressionSessionCreate",
                    status,
                });
            }
            self.session = session;
            self.initialized = true;
            Ok(())
        }

        fn extract_parameter_sets(&mut self, data: &[u8]) {
            // Parse Annex B NAL units and extract SPS/PPS/VPS
            let nals = crate::parse_annex_b(data);
            for nal in &nals {
                if nal.data.is_empty() {
                    continue;
                }
                match self.codec {
                    VideoCodec::H264 => {
                        let nal_type = nal.data[0] & 0x1F;
                        match nal_type {
                            7 => self.sps = nal.data.clone(), // SPS
                            8 => self.pps = nal.data.clone(), // PPS
                            _ => {}
                        }
                    }
                    VideoCodec::H265 => {
                        let nal_type = (nal.data[0] >> 1) & 0x3F;
                        match nal_type {
                            32 => self.vps = nal.data.clone(), // VPS
                            33 => self.sps = nal.data.clone(), // SPS
                            34 => self.pps = nal.data.clone(), // PPS
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    impl VideoDecoder for VideoToolboxDecoder {
        fn codec(&self) -> VideoCodec {
            self.codec
        }

        fn decode(
            &mut self,
            data: &[u8],
            timestamp_us: u64,
        ) -> Result<Option<DecodedFrame>, VideoError> {
            self.extract_parameter_sets(data);

            // Initialize session once we have parameter sets
            if !self.initialized {
                let has_params = match self.codec {
                    VideoCodec::H264 => !self.sps.is_empty() && !self.pps.is_empty(),
                    VideoCodec::H265 => {
                        !self.vps.is_empty() && !self.sps.is_empty() && !self.pps.is_empty()
                    }
                    _ => false,
                };
                if !has_params {
                    return Ok(None); // Need more data
                }
                // SAFETY: (category 1) SPS/PPS/VPS validated non-empty above; FFI calls
                // check OSStatus return codes.
                unsafe {
                    self.create_session()?;
                }
            }

            // Build single AVCC buffer from all non-param NALs in this AU.
            // One CMBlockBuffer + one DecodeFrame call per AU eliminates per-NAL FFI overhead.
            let nals = crate::parse_annex_b(data);
            let mut avcc_buf = Vec::new();
            for nal in &nals {
                if nal.data.is_empty() {
                    continue;
                }
                let is_param = match self.codec {
                    VideoCodec::H264 => matches!(nal.data[0] & 0x1F, 7 | 8),
                    VideoCodec::H265 => matches!((nal.data[0] >> 1) & 0x3F, 32..=34),
                    _ => false,
                };
                if is_param {
                    continue;
                }
                let nal_len = nal.data.len() as u32;
                avcc_buf.extend_from_slice(&nal_len.to_be_bytes());
                avcc_buf.extend_from_slice(&nal.data);
            }

            if !avcc_buf.is_empty() {
                // SAFETY: (category 1) VT session is initialized; block buffer and sample
                // buffer are checked for non-null and OSStatus == 0 before use; CFRelease
                // is called on all created CF objects.
                unsafe {
                    let mut block_buf: CMBlockBufferRef = ptr::null();
                    let mut status = CMBlockBufferCreateWithMemoryBlock(
                        kCFAllocatorDefault,
                        ptr::null(),
                        avcc_buf.len(),
                        ptr::null(),
                        ptr::null(),
                        0,
                        avcc_buf.len(),
                        0,
                        &mut block_buf,
                    );
                    if status == 0 && !block_buf.is_null() {
                        status = CMBlockBufferReplaceDataBytes(
                            avcc_buf.as_ptr() as *const c_void,
                            block_buf,
                            0,
                            avcc_buf.len(),
                        );
                        if status == 0 {
                            let sample_size = avcc_buf.len();
                            let mut sample_buf: CMSampleBufferRef = ptr::null();
                            status = CMSampleBufferCreateReady(
                                kCFAllocatorDefault,
                                block_buf,
                                self.format_desc,
                                1,
                                0,
                                ptr::null(),
                                1,
                                &sample_size,
                                &mut sample_buf,
                            );
                            if status == 0 && !sample_buf.is_null() {
                                let mut info_flags: u32 = 0;
                                let _ = VTDecompressionSessionDecodeFrame(
                                    self.session,
                                    sample_buf,
                                    1, // async decode — VT pipelines decode while we prepare next AU
                                    ptr::null_mut(),
                                    &mut info_flags,
                                );
                                CFRelease(sample_buf);
                            }
                        }
                        CFRelease(block_buf);
                    }
                }
            }

            // Wait for async frames
            if self.initialized {
                // SAFETY: (category 1) session handle validated during create_session.
                unsafe {
                    VTDecompressionSessionWaitForAsynchronousFrames(self.session);
                }
            }

            // Return last decoded frame
            let mut frame = self.state.frames.pop();
            if let Some(ref mut f) = frame {
                f.timestamp_us = timestamp_us;
            }
            Ok(frame)
        }

        fn flush(&mut self) -> Result<Vec<DecodedFrame>, VideoError> {
            if self.initialized {
                // SAFETY: (category 1) session handle validated during create_session.
                unsafe {
                    VTDecompressionSessionWaitForAsynchronousFrames(self.session);
                }
            }
            Ok(std::mem::take(&mut self.state.frames))
        }
    }

    impl Drop for VideoToolboxDecoder {
        fn drop(&mut self) {
            if self.initialized {
                // SAFETY: (category 1) session/format_desc were successfully created
                // (self.initialized guards); invalidate + release is the documented
                // teardown sequence.
                unsafe {
                    VTDecompressionSessionInvalidate(self.session);
                    if !self.format_desc.is_null() {
                        CFRelease(self.format_desc);
                    }
                }
            }
        }
    }

    // Safety: VT session is used single-threaded via &mut self
    unsafe impl Send for VideoToolboxDecoder {}

    /// Convert BGRA (from VT GPU output) to RGB8.
    /// NEON: deinterleave 16 pixels at a time via vld4/vst3.
    unsafe fn bgra_to_rgb(bgra_ptr: *const u8, stride: usize, w: usize, h: usize, rgb: &mut [u8]) {
        for row in 0..h {
            let src = bgra_ptr.add(row * stride);
            let dst = &mut rgb[row * w * 3..(row + 1) * w * 3];
            let mut col = 0usize;

            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                // Process 16 pixels per iteration: load 16×BGRA, store 16×RGB
                while col + 16 <= w {
                    let bgra = vld4q_u8(src.add(col * 4));
                    // bgra.0=B, bgra.1=G, bgra.2=R, bgra.3=A
                    let out = uint8x16x3_t(bgra.2, bgra.1, bgra.0);
                    vst3q_u8(dst.as_mut_ptr().add(col * 3), out);
                    col += 16;
                }
            }

            // Scalar tail
            while col < w {
                let s = src.add(col * 4);
                let d = col * 3;
                dst[d] = *s.add(2); // R
                dst[d + 1] = *s.add(1); // G
                dst[d + 2] = *s; // B
                col += 1;
            }
        }
    }

    /// Convert NV12 BT.601 limited range to RGB8.
    /// Uses NEON SIMD on aarch64, scalar fallback otherwise.
    #[allow(clippy::too_many_arguments)]
    unsafe fn nv12_bt601_to_rgb(
        y_ptr: *const u8,
        y_stride: usize,
        uv_ptr: *const u8,
        uv_stride: usize,
        w: usize,
        h: usize,
        rgb: &mut [u8],
    ) {
        #[cfg(target_arch = "aarch64")]
        {
            nv12_bt601_to_rgb_neon(y_ptr, y_stride, uv_ptr, uv_stride, w, h, rgb);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            nv12_bt601_to_rgb_sse2(y_ptr, y_stride, uv_ptr, uv_stride, w, h, rgb);
            return;
        }
        #[allow(unreachable_code)]
        nv12_bt601_to_rgb_scalar(y_ptr, y_stride, uv_ptr, uv_stride, w, h, rgb);
    }

    /// NEON-accelerated NV12 BT.601 → RGB8.
    /// Processes 8 pixels per iteration using i32 widening multiply to avoid
    /// the i16 overflow that occurs with the half-scale approach when bright
    /// luma meets saturated chroma (e.g. 149*(Y-16) + 204*(Cr-128) > 32767).
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn nv12_bt601_to_rgb_neon(
        y_ptr: *const u8,
        y_stride: usize,
        uv_ptr: *const u8,
        uv_stride: usize,
        w: usize,
        h: usize,
        rgb: &mut [u8],
    ) {
        use std::arch::aarch64::*;

        let v16 = vdupq_n_s16(16);
        let v128 = vdupq_n_s16(128);
        let c298 = vdup_n_s16(298);
        let c409 = vdup_n_s16(409);
        let c100 = vdup_n_s16(100);
        let c208 = vdup_n_s16(208);
        let c516 = vdup_n_s16(516);
        let half = vdupq_n_s32(128);
        let zero16 = vdupq_n_s16(0);

        for row in 0..h {
            let y_row = y_ptr.add(row * y_stride);
            let uv_row = uv_ptr.add((row / 2) * uv_stride);
            let dst_row = &mut rgb[row * w * 3..(row + 1) * w * 3];
            let mut col = 0usize;

            while col + 8 <= w {
                let y8 = vld1_u8(y_row.add(col));
                let y16 = vreinterpretq_s16_u16(vmovl_u8(y8));
                let y_adj = vsubq_s16(y16, v16);

                let uv8 = vld1_u8(uv_row.add((col / 2) * 2));
                let uv16 = vreinterpretq_s16_u16(vmovl_u8(uv8));
                let cb4 = vuzp1q_s16(uv16, uv16);
                let cr4 = vuzp2q_s16(uv16, uv16);
                let cb = vzip1q_s16(cb4, cb4);
                let cr = vzip1q_s16(cr4, cr4);
                let cb_adj = vsubq_s16(cb, v128);
                let cr_adj = vsubq_s16(cr, v128);

                // Low 4 pixels — widening multiply i16×i16 → i32
                let y_lo = vget_low_s16(y_adj);
                let cb_lo = vget_low_s16(cb_adj);
                let cr_lo = vget_low_s16(cr_adj);
                let c_lo = vmull_s16(c298, y_lo);
                let r_lo = vshrq_n_s32(vaddq_s32(vaddq_s32(c_lo, vmull_s16(c409, cr_lo)), half), 8);
                let g_lo = vshrq_n_s32(
                    vaddq_s32(
                        vsubq_s32(
                            vsubq_s32(c_lo, vmull_s16(c208, cr_lo)),
                            vmull_s16(c100, cb_lo),
                        ),
                        half,
                    ),
                    8,
                );
                let b_lo = vshrq_n_s32(vaddq_s32(vaddq_s32(c_lo, vmull_s16(c516, cb_lo)), half), 8);

                // High 4 pixels
                let y_hi = vget_high_s16(y_adj);
                let cb_hi = vget_high_s16(cb_adj);
                let cr_hi = vget_high_s16(cr_adj);
                let c_hi = vmull_s16(c298, y_hi);
                let r_hi = vshrq_n_s32(vaddq_s32(vaddq_s32(c_hi, vmull_s16(c409, cr_hi)), half), 8);
                let g_hi = vshrq_n_s32(
                    vaddq_s32(
                        vsubq_s32(
                            vsubq_s32(c_hi, vmull_s16(c208, cr_hi)),
                            vmull_s16(c100, cb_hi),
                        ),
                        half,
                    ),
                    8,
                );
                let b_hi = vshrq_n_s32(vaddq_s32(vaddq_s32(c_hi, vmull_s16(c516, cb_hi)), half), 8);

                // Narrow i32 → i16, clamp [0,255], narrow i16 → u8
                let r16 = vcombine_s16(vmovn_s32(r_lo), vmovn_s32(r_hi));
                let g16 = vcombine_s16(vmovn_s32(g_lo), vmovn_s32(g_hi));
                let b16 = vcombine_s16(vmovn_s32(b_lo), vmovn_s32(b_hi));
                let r8 = vqmovun_s16(vmaxq_s16(r16, zero16));
                let g8 = vqmovun_s16(vmaxq_s16(g16, zero16));
                let b8 = vqmovun_s16(vmaxq_s16(b16, zero16));

                vst3_u8(dst_row.as_mut_ptr().add(col * 3), uint8x8x3_t(r8, g8, b8));
                col += 8;
            }

            while col < w {
                let y_val = *y_row.add(col) as i32;
                let cb_val = *uv_row.add((col / 2) * 2) as i32;
                let cr_val = *uv_row.add((col / 2) * 2 + 1) as i32;
                let c = 298 * (y_val - 16);
                let r = (c + 409 * (cr_val - 128) + 128) >> 8;
                let g = (c - 208 * (cr_val - 128) - 100 * (cb_val - 128) + 128) >> 8;
                let b = (c + 516 * (cb_val - 128) + 128) >> 8;
                let dst = col * 3;
                dst_row[dst] = r.clamp(0, 255) as u8;
                dst_row[dst + 1] = g.clamp(0, 255) as u8;
                dst_row[dst + 2] = b.clamp(0, 255) as u8;
                col += 1;
            }
        }
    }

    /// SSE2-accelerated NV12 BT.601 limited range → RGB8.
    /// Processes 8 pixels per iteration using int16 arithmetic.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse2")]
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn nv12_bt601_to_rgb_sse2(
        y_ptr: *const u8,
        y_stride: usize,
        uv_ptr: *const u8,
        uv_stride: usize,
        w: usize,
        h: usize,
        rgb: &mut [u8],
    ) {
        use std::arch::x86_64::*;

        // BT.601 limited range half-scale coefficients (same as NEON path)
        let c149 = _mm_set1_epi16(149); // 298/2
        let c204 = _mm_set1_epi16(204); // 409/2
        let c50 = _mm_set1_epi16(50); // 100/2
        let c104 = _mm_set1_epi16(104); // 208/2
        let c258 = _mm_set1_epi16(258u16 as i16); // 516/2
        let v16 = _mm_set1_epi16(16);
        let v128 = _mm_set1_epi16(128);
        let half = _mm_set1_epi16(64); // 128/2
        let zero = _mm_setzero_si128();

        for row in 0..h {
            let y_row = y_ptr.add(row * y_stride);
            let uv_row = uv_ptr.add((row / 2) * uv_stride);
            let dst_row = &mut rgb[row * w * 3..(row + 1) * w * 3];
            let mut col = 0usize;

            while col + 8 <= w {
                // Load 8 Y values → i16
                let y8 = _mm_loadl_epi64(y_row.add(col) as *const __m128i);
                let y16 = _mm_unpacklo_epi8(y8, zero);
                let y_adj = _mm_sub_epi16(y16, v16); // Y - 16

                // Load 8 UV bytes (4 interleaved Cb,Cr pairs), deinterleave + duplicate
                let mut cb_buf = [0u8; 8];
                let mut cr_buf = [0u8; 8];
                for i in 0..4 {
                    cb_buf[i * 2] = *uv_row.add((col / 2 + i) * 2);
                    cb_buf[i * 2 + 1] = *uv_row.add((col / 2 + i) * 2);
                    cr_buf[i * 2] = *uv_row.add((col / 2 + i) * 2 + 1);
                    cr_buf[i * 2 + 1] = *uv_row.add((col / 2 + i) * 2 + 1);
                }
                let cb8 = _mm_loadl_epi64(cb_buf.as_ptr() as *const __m128i);
                let cr8 = _mm_loadl_epi64(cr_buf.as_ptr() as *const __m128i);
                let cb_adj = _mm_sub_epi16(_mm_unpacklo_epi8(cb8, zero), v128);
                let cr_adj = _mm_sub_epi16(_mm_unpacklo_epi8(cr8, zero), v128);

                // BT.601 half-scale: c = 149*(Y-16), >>7 at the end
                let c_val = _mm_mullo_epi16(c149, y_adj);
                // R = (c + 204*(Cr-128) + 64) >> 7
                let r16 = _mm_srai_epi16::<7>(_mm_add_epi16(
                    _mm_add_epi16(c_val, _mm_mullo_epi16(c204, cr_adj)),
                    half,
                ));
                // G = (c - 104*(Cr-128) - 50*(Cb-128) + 64) >> 7
                let g16 = _mm_srai_epi16::<7>(_mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_sub_epi16(c_val, _mm_mullo_epi16(c104, cr_adj)),
                        _mm_mullo_epi16(c50, cb_adj),
                    ),
                    half,
                ));
                // B = (c + 258*(Cb-128) + 64) >> 7
                let b16 = _mm_srai_epi16::<7>(_mm_add_epi16(
                    _mm_add_epi16(c_val, _mm_mullo_epi16(c258, cb_adj)),
                    half,
                ));

                // Clamp to [0,255] and pack to u8
                let r_u8 = _mm_packus_epi16(_mm_max_epi16(r16, zero), zero);
                let g_u8 = _mm_packus_epi16(_mm_max_epi16(g16, zero), zero);
                let b_u8 = _mm_packus_epi16(_mm_max_epi16(b16, zero), zero);

                // Manual RGB interleave (SSE2 has no vst3)
                let mut rgb_buf = [0u8; 24];
                let mut r_arr = [0u8; 8];
                let mut g_arr = [0u8; 8];
                let mut b_arr = [0u8; 8];
                _mm_storel_epi64(r_arr.as_mut_ptr() as *mut __m128i, r_u8);
                _mm_storel_epi64(g_arr.as_mut_ptr() as *mut __m128i, g_u8);
                _mm_storel_epi64(b_arr.as_mut_ptr() as *mut __m128i, b_u8);
                for i in 0..8 {
                    rgb_buf[i * 3] = r_arr[i];
                    rgb_buf[i * 3 + 1] = g_arr[i];
                    rgb_buf[i * 3 + 2] = b_arr[i];
                }
                std::ptr::copy_nonoverlapping(
                    rgb_buf.as_ptr(),
                    dst_row.as_mut_ptr().add(col * 3),
                    24,
                );

                col += 8;
            }

            // Scalar tail
            while col < w {
                let y_val = *y_row.add(col) as i32;
                let cb_val = *uv_row.add((col / 2) * 2) as i32;
                let cr_val = *uv_row.add((col / 2) * 2 + 1) as i32;
                let c = 298 * (y_val - 16);
                let r = (c + 409 * (cr_val - 128) + 128) >> 8;
                let g = (c - 208 * (cr_val - 128) - 100 * (cb_val - 128) + 128) >> 8;
                let b = (c + 516 * (cb_val - 128) + 128) >> 8;
                let dst = col * 3;
                dst_row[dst] = r.clamp(0, 255) as u8;
                dst_row[dst + 1] = g.clamp(0, 255) as u8;
                dst_row[dst + 2] = b.clamp(0, 255) as u8;
                col += 1;
            }
        }
    }

    /// Scalar fallback NV12 BT.601 → RGB8.
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn nv12_bt601_to_rgb_scalar(
        y_ptr: *const u8,
        y_stride: usize,
        uv_ptr: *const u8,
        uv_stride: usize,
        w: usize,
        h: usize,
        rgb: &mut [u8],
    ) {
        for row in 0..h {
            let y_row = y_ptr.add(row * y_stride);
            let uv_row = uv_ptr.add((row / 2) * uv_stride);
            for col in 0..w {
                let y_val = *y_row.add(col) as i32;
                let cb_val = *uv_row.add((col / 2) * 2) as i32;
                let cr_val = *uv_row.add((col / 2) * 2 + 1) as i32;
                let c = 298 * (y_val - 16);
                let r = (c + 409 * (cr_val - 128) + 128) >> 8;
                let g = (c - 208 * (cr_val - 128) - 100 * (cb_val - 128) + 128) >> 8;
                let b = (c + 516 * (cb_val - 128) + 128) >> 8;
                let dst = (row * w + col) * 3;
                rgb[dst] = r.clamp(0, 255) as u8;
                rgb[dst + 1] = g.clamp(0, 255) as u8;
                rgb[dst + 2] = b.clamp(0, 255) as u8;
            }
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// VA-API backend (Linux)
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(all(target_os = "linux", feature = "vaapi"))]
#[path = "vaapi_hevc.rs"]
mod vaapi_hevc;

#[cfg(all(target_os = "linux", feature = "vaapi"))]
#[allow(unsafe_code, non_camel_case_types)]
pub mod vaapi {
    use super::super::h264_bitstream::BitstreamReader;
    use super::super::h264_params::{
        H264RefMarking, Pps, SliceHeader, Sps, WeightEntry, parse_pps_with_constraints,
        parse_slice_header_with_marking, parse_sps, remove_emulation_prevention,
    };
    use super::*;
    use std::ffi::c_void;
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::ptr;

    // --- Raw FFI to libva ---
    type VADisplay = *mut c_void;
    type VAStatus = i32;
    type VAConfigID = u32;
    type VAContextID = u32;
    type VASurfaceID = u32;
    type VABufferID = u32;
    type VAProfile = i32;
    type VAEntrypoint = i32;

    const VA_PROFILE_H264_MAIN: VAProfile = 6;
    const VA_PROFILE_H264_HIGH: VAProfile = 7;
    const VA_PROFILE_H264_CONSTRAINED_BASELINE: VAProfile = 13;
    pub(super) const VA_PROFILE_HEVC_MAIN: VAProfile = 17;
    pub(super) const VA_PROFILE_HEVC_MAIN10: VAProfile = 18;
    const VA_ENTRYPOINT_VLD: VAEntrypoint = 1;
    const VA_STATUS_SUCCESS: VAStatus = 0;
    pub(super) const VA_INVALID_ID: u32 = u32::MAX;
    const VA_PROGRESSIVE: i32 = 1;
    const VA_RT_FORMAT_YUV420: u32 = 1;
    const VA_RT_FORMAT_YUV420_10: u32 = 0x100;
    pub(super) const VA_PICTURE_PARAMETER_BUFFER: i32 = 0;
    const VA_IQ_MATRIX_BUFFER: i32 = 1;
    pub(super) const VA_SLICE_PARAMETER_BUFFER: i32 = 4;
    pub(super) const VA_SLICE_DATA_BUFFER: i32 = 5;
    const VA_PICTURE_H264_INVALID: u32 = 1;
    const VA_PICTURE_H264_SHORT_TERM_REFERENCE: u32 = 8;
    const VA_FOURCC_NV12: u32 = u32::from_le_bytes(*b"NV12");
    const VA_FOURCC_P010: u32 = u32::from_le_bytes(*b"P010");

    #[link(name = "va")]
    unsafe extern "C" {
        fn vaInitialize(dpy: VADisplay, major: *mut i32, minor: *mut i32) -> VAStatus;
        fn vaTerminate(dpy: VADisplay) -> VAStatus;
        fn vaCreateConfig(
            dpy: VADisplay,
            profile: VAProfile,
            entrypoint: VAEntrypoint,
            attrib_list: *const c_void,
            num_attribs: i32,
            config_id: *mut VAConfigID,
        ) -> VAStatus;
        fn vaCreateSurfaces(
            dpy: VADisplay,
            format: u32,
            width: u32,
            height: u32,
            surfaces: *mut VASurfaceID,
            num_surfaces: u32,
            attrib_list: *const c_void,
            num_attribs: u32,
        ) -> VAStatus;
        fn vaCreateContext(
            dpy: VADisplay,
            config_id: VAConfigID,
            picture_width: i32,
            picture_height: i32,
            flag: i32,
            render_targets: *mut VASurfaceID,
            num_render_targets: i32,
            context: *mut VAContextID,
        ) -> VAStatus;
        fn vaBeginPicture(
            dpy: VADisplay,
            context: VAContextID,
            render_target: VASurfaceID,
        ) -> VAStatus;
        fn vaCreateBuffer(
            dpy: VADisplay,
            context: VAContextID,
            buf_type: i32,
            size: u32,
            num_elements: u32,
            data: *const c_void,
            buf_id: *mut VABufferID,
        ) -> VAStatus;
        fn vaRenderPicture(
            dpy: VADisplay,
            context: VAContextID,
            buffers: *mut VABufferID,
            num_buffers: i32,
        ) -> VAStatus;
        fn vaEndPicture(dpy: VADisplay, context: VAContextID) -> VAStatus;
        fn vaSyncSurface(dpy: VADisplay, render_target: VASurfaceID) -> VAStatus;
        fn vaDeriveImage(dpy: VADisplay, surface: VASurfaceID, image: *mut VAImage) -> VAStatus;
        fn vaCreateImage(
            dpy: VADisplay,
            format: *mut VAImageFormat,
            width: i32,
            height: i32,
            image: *mut VAImage,
        ) -> VAStatus;
        fn vaGetImage(
            dpy: VADisplay,
            surface: VASurfaceID,
            x: i32,
            y: i32,
            width: u32,
            height: u32,
            image: u32,
        ) -> VAStatus;
        fn vaMapBuffer(dpy: VADisplay, buf_id: VABufferID, pbuf: *mut *mut c_void) -> VAStatus;
        fn vaUnmapBuffer(dpy: VADisplay, buf_id: VABufferID) -> VAStatus;
        fn vaDestroyImage(dpy: VADisplay, image_id: u32) -> VAStatus;
        fn vaDestroyBuffer(dpy: VADisplay, buf_id: VABufferID) -> VAStatus;
        fn vaDestroySurfaces(
            dpy: VADisplay,
            surfaces: *mut VASurfaceID,
            num_surfaces: i32,
        ) -> VAStatus;
        fn vaDestroyConfig(dpy: VADisplay, config_id: VAConfigID) -> VAStatus;
        fn vaDestroyContext(dpy: VADisplay, context: VAContextID) -> VAStatus;
    }

    /// VA image descriptor returned by vaDeriveImage.
    #[repr(C)]
    struct VAImage {
        image_id: u32,
        format: VAImageFormat,
        buf: VABufferID,
        width: u16,
        height: u16,
        data_size: u32,
        num_planes: u32,
        pitches: [u32; 3],
        offsets: [u32; 3],
        num_palette_entries: i32,
        entry_bytes: i32,
        component_order: [i8; 4],
        reserved: [u32; 4],
    }

    #[repr(C)]
    struct VAImageFormat {
        fourcc: u32,
        byte_order: u32,
        bits_per_pixel: u32,
        depth: u32,
        red_mask: u32,
        green_mask: u32,
        blue_mask: u32,
        alpha_mask: u32,
        reserved: [u32; 4],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VAPictureH264 {
        picture_id: VASurfaceID,
        frame_idx: u32,
        flags: u32,
        top_field_order_cnt: i32,
        bottom_field_order_cnt: i32,
        reserved: [u32; 4],
    }

    impl VAPictureH264 {
        const INVALID: Self = Self {
            picture_id: VA_INVALID_ID,
            frame_idx: 0,
            flags: VA_PICTURE_H264_INVALID,
            top_field_order_cnt: 0,
            bottom_field_order_cnt: 0,
            reserved: [0; 4],
        };

        fn poc(self) -> i32 {
            self.top_field_order_cnt.min(self.bottom_field_order_cnt)
        }
    }

    #[repr(C)]
    struct VAPictureParameterBufferH264 {
        current: VAPictureH264,
        references: [VAPictureH264; 16],
        width_in_mbs_minus1: u16,
        height_in_mbs_minus1: u16,
        luma_depth_minus8: u8,
        chroma_depth_minus8: u8,
        num_ref_frames: u8,
        seq_fields: u32,
        num_slice_groups_minus1: u8,
        slice_group_map_type: u8,
        slice_group_change_rate_minus1: u16,
        pic_init_qp_minus26: i8,
        pic_init_qs_minus26: i8,
        chroma_qp_index_offset: i8,
        second_chroma_qp_index_offset: i8,
        pic_fields: u32,
        frame_num: u16,
        reserved: [u32; 8],
    }

    #[repr(C)]
    struct VAIQMatrixBufferH264 {
        scaling_list_4x4: [[u8; 16]; 6],
        scaling_list_8x8: [[u8; 64]; 2],
        reserved: [u32; 4],
    }

    #[repr(C)]
    struct VASliceParameterBufferH264 {
        slice_data_size: u32,
        slice_data_offset: u32,
        slice_data_flag: u32,
        slice_data_bit_offset: u16,
        first_mb_in_slice: u16,
        slice_type: u8,
        direct_spatial_mv_pred_flag: u8,
        num_ref_idx_l0_active_minus1: u8,
        num_ref_idx_l1_active_minus1: u8,
        cabac_init_idc: u8,
        slice_qp_delta: i8,
        disable_deblocking_filter_idc: u8,
        slice_alpha_c0_offset_div2: i8,
        slice_beta_offset_div2: i8,
        ref_pic_list0: [VAPictureH264; 32],
        ref_pic_list1: [VAPictureH264; 32],
        luma_log2_weight_denom: u8,
        chroma_log2_weight_denom: u8,
        luma_weight_l0_flag: u8,
        luma_weight_l0: [i16; 32],
        luma_offset_l0: [i16; 32],
        chroma_weight_l0_flag: u8,
        chroma_weight_l0: [[i16; 2]; 32],
        chroma_offset_l0: [[i16; 2]; 32],
        luma_weight_l1_flag: u8,
        luma_weight_l1: [i16; 32],
        luma_offset_l1: [i16; 32],
        chroma_weight_l1_flag: u8,
        chroma_weight_l1: [[i16; 2]; 32],
        chroma_offset_l1: [[i16; 2]; 32],
        reserved: [u32; 4],
    }

    #[link(name = "va-drm")]
    unsafe extern "C" {
        fn vaGetDisplayDRM(fd: i32) -> VADisplay;
    }

    fn va_status(status: VAStatus, op: &'static str) -> Result<(), VideoError> {
        if status != VA_STATUS_SUCCESS {
            return Err(VideoError::HwDecode {
                backend: HwBackend::Vaapi,
                op,
                status,
            });
        }
        Ok(())
    }

    const UNSUPPORTED_H264: VideoError = VideoError::Unavailable {
        what: "VA-API H.264 requires progressive 8-bit 4:2:0 with short-term references and flat scaling matrices",
    };

    fn h264_poc(
        sps: &Sps,
        header: &SliceHeader,
        previous: Option<VAPictureH264>,
        is_reference: bool,
    ) -> Result<(i32, i32), VideoError> {
        if sps.pic_order_cnt_type == 0 {
            let max_lsb = 1i32 << sps.log2_max_pic_order_cnt_lsb;
            let prev_poc = previous.map_or(0, |pic| pic.top_field_order_cnt);
            let prev_lsb = prev_poc.rem_euclid(max_lsb);
            let lsb = header.poc_lsb as i32;
            let delta = if prev_lsb - lsb >= max_lsb / 2 {
                lsb - prev_lsb + max_lsb
            } else if lsb - prev_lsb > max_lsb / 2 {
                lsb - prev_lsb - max_lsb
            } else {
                lsb - prev_lsb
            };
            let top = prev_poc.checked_add(delta).ok_or(UNSUPPORTED_H264)?;
            let bottom = top
                .checked_add(header.delta_poc_bottom)
                .ok_or(UNSUPPORTED_H264)?;
            Ok((top, bottom))
        } else {
            let max_frame_num = 1i64 << sps.log2_max_frame_num;
            let frame_num_offset = previous.map_or(0, |pic| {
                i64::from(pic.top_field_order_cnt).div_euclid(2 * max_frame_num) * max_frame_num
                    + i64::from(pic.frame_idx > header.frame_num) * max_frame_num
            });
            let poc =
                2 * (frame_num_offset + i64::from(header.frame_num)) - i64::from(!is_reference);
            let poc = i32::try_from(poc).map_err(|_| UNSUPPORTED_H264)?;
            Ok((poc, poc))
        }
    }

    fn fill_reference_list(
        target: &mut [VAPictureH264; 32],
        mut list: Vec<VAPictureH264>,
        dpb: &[VAPictureH264],
        modifications: &[(u32, u32)],
        len: usize,
        frame_num: u32,
        max_frame_num: u32,
    ) -> Result<(), VideoError> {
        let target = target.get_mut(..len).ok_or(UNSUPPORTED_H264)?;
        let mut predicted = i64::from(frame_num);
        let max_frame_num = i64::from(max_frame_num);
        for (index, &(op, delta)) in modifications.iter().enumerate() {
            let difference = i64::from(delta) + 1;
            if op > 1 || index >= len || index > list.len() || difference > max_frame_num {
                return Err(UNSUPPORTED_H264);
            }
            predicted = (predicted + if op == 0 { -difference } else { difference })
                .rem_euclid(max_frame_num);
            let picture = dpb
                .iter()
                .copied()
                .find(|pic| i64::from(pic.frame_idx) == predicted)
                .ok_or(UNSUPPORTED_H264)?;
            list.insert(index, picture);
            if let Some(duplicate) = list[index + 1..]
                .iter()
                .position(|pic| pic.picture_id == picture.picture_id)
            {
                list.remove(index + 1 + duplicate);
            }
        }
        target.copy_from_slice(list.get(..len).ok_or(UNSUPPORTED_H264)?);
        Ok(())
    }

    fn weights_to_va<const N: usize>(
        entries: &[[WeightEntry; N]],
        weights: &mut [[i16; N]],
        offsets: &mut [[i16; N]],
        denom: u32,
    ) -> Result<u8, VideoError> {
        let mut has_weight = false;
        for ((entry, weight), offset) in entries.iter().zip(weights).zip(offsets) {
            for ((entry, weight), offset) in entry.iter().zip(weight).zip(offset) {
                *weight = i16::try_from(entry.weight).map_err(|_| UNSUPPORTED_H264)?;
                *offset = i16::try_from(entry.offset).map_err(|_| UNSUPPORTED_H264)?;
                has_weight |= entry.weight != 1 << denom || entry.offset != 0;
            }
        }
        Ok(u8::from(has_weight))
    }

    /// VA-API decoder for supported progressive H.264 and HEVC pictures.
    /// Each decode call takes one Annex B access unit and returns its picture in decode order.
    pub struct VaapiDecoder {
        display: VADisplay,
        config: VAConfigID,
        profile: VAProfile,
        context: VAContextID,
        surfaces: Vec<VASurfaceID>,
        coded_size: (usize, usize),
        sps: Option<Sps>,
        pps: Option<(Pps, bool, i8)>,
        references: Vec<VAPictureH264>,
        hevc: super::vaapi_hevc::HevcVaapiDecoder,
        _render_node: File,
    }

    impl VaapiDecoder {
        pub fn new(codec: VideoCodec) -> Result<Self, VideoError> {
            let profile = match codec {
                VideoCodec::H264 => VA_PROFILE_H264_CONSTRAINED_BASELINE,
                VideoCodec::H265 => VA_PROFILE_HEVC_MAIN,
                _ => {
                    return Err(VideoError::UnsupportedCodec {
                        backend: HwBackend::Vaapi,
                        codec,
                    });
                }
            };
            let render_node = OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/dri/renderD128")
                .map_err(|source| VideoError::Io {
                    op: "open VA-API render node",
                    path: Some("/dev/dri/renderD128".into()),
                    source: std::sync::Arc::new(source),
                })?;
            let mut config = VA_INVALID_ID;
            // SAFETY: render_node stays open until after VA teardown, and
            // both calls use writable storage for outputs.
            let display = unsafe {
                let display = vaGetDisplayDRM(render_node.as_raw_fd());
                if display.is_null() {
                    return Err(VideoError::Unavailable {
                        what: "VA-API display",
                    });
                }
                let (mut major, mut minor) = (0, 0);
                va_status(
                    vaInitialize(display, &mut major, &mut minor),
                    "vaInitialize",
                )?;
                let status = vaCreateConfig(
                    display,
                    profile,
                    VA_ENTRYPOINT_VLD,
                    ptr::null(),
                    0,
                    &mut config,
                );
                if let Err(err) = va_status(status, "vaCreateConfig") {
                    vaTerminate(display);
                    return Err(err);
                }
                display
            };
            Ok(Self {
                display,
                config,
                profile,
                context: VA_INVALID_ID,
                surfaces: Vec::new(),
                coded_size: (0, 0),
                sps: None,
                pps: None,
                references: Vec::new(),
                hevc: super::vaapi_hevc::HevcVaapiDecoder::default(),
                _render_node: render_node,
            })
        }

        fn create_surfaces(
            &mut self,
            profile: VAProfile,
            width: usize,
            height: usize,
            surface_count: usize,
        ) -> Result<(), VideoError> {
            let mut surfaces = vec![VA_INVALID_ID; surface_count];
            let mut context = VA_INVALID_ID;
            // SAFETY: display/config are owned by self, surfaces has
            // surface_count entries, and surfaces are destroyed on failure.
            unsafe {
                if self.profile != profile {
                    let mut config = VA_INVALID_ID;
                    va_status(
                        vaCreateConfig(
                            self.display,
                            profile,
                            VA_ENTRYPOINT_VLD,
                            ptr::null(),
                            0,
                            &mut config,
                        ),
                        "vaCreateConfig",
                    )?;
                    vaDestroyConfig(self.display, self.config);
                    self.config = config;
                    self.profile = profile;
                }
                va_status(
                    vaCreateSurfaces(
                        self.display,
                        if profile == VA_PROFILE_HEVC_MAIN10 {
                            VA_RT_FORMAT_YUV420_10
                        } else {
                            VA_RT_FORMAT_YUV420
                        },
                        width as u32,
                        height as u32,
                        surfaces.as_mut_ptr(),
                        surfaces.len() as u32,
                        ptr::null(),
                        0,
                    ),
                    "vaCreateSurfaces",
                )?;
                let status = vaCreateContext(
                    self.display,
                    self.config,
                    width as i32,
                    height as i32,
                    VA_PROGRESSIVE,
                    surfaces.as_mut_ptr(),
                    surfaces.len() as i32,
                    &mut context,
                );
                if let Err(err) = va_status(status, "vaCreateContext") {
                    vaDestroySurfaces(self.display, surfaces.as_mut_ptr(), surfaces.len() as i32);
                    return Err(err);
                }
            }
            self.surfaces = surfaces;
            self.context = context;
            self.coded_size = (width, height);
            Ok(())
        }

        pub(super) fn available_surface(
            &mut self,
            profile: VAProfile,
            size: (usize, usize),
            count: usize,
            is_used: impl Fn(VASurfaceID) -> bool,
        ) -> Result<VASurfaceID, VideoError> {
            let unavailable = VideoError::Unavailable {
                what: "VA-API surface configuration",
            };
            if self.context == VA_INVALID_ID {
                self.create_surfaces(profile, size.0, size.1, count)?;
            } else if self.coded_size != size
                || self.profile != profile
                || self.surfaces.len() < count
            {
                return Err(unavailable);
            }
            self.surfaces
                .iter()
                .copied()
                .find(|&surface| !is_used(surface))
                .ok_or(unavailable)
        }

        pub(super) fn create_buffer<T>(
            &self,
            buffers: &mut Vec<VABufferID>,
            kind: i32,
            data: &[T],
        ) -> Result<(), VideoError> {
            let data_size = u32::try_from(std::mem::size_of_val(data)).map_err(|_| {
                VideoError::Unavailable {
                    what: "VA-API buffer size",
                }
            })?;
            let mut buffer = VA_INVALID_ID;
            // SAFETY: data remains live during upload, and buffer points to
            // writable storage for the returned handle.
            unsafe {
                va_status(
                    vaCreateBuffer(
                        self.display,
                        self.context,
                        kind,
                        data_size,
                        1,
                        data.as_ptr().cast(),
                        &mut buffer,
                    ),
                    "vaCreateBuffer",
                )?;
            }
            buffers.push(buffer);
            Ok(())
        }

        pub(super) fn render_picture(
            &self,
            surface: VASurfaceID,
            capacity: usize,
            upload: impl FnOnce(&mut Vec<VABufferID>) -> Result<(), VideoError>,
        ) -> Result<(), VideoError> {
            // SAFETY: display, context, and surface are live handles owned by self.
            let status = unsafe { vaBeginPicture(self.display, self.context, surface) };
            va_status(status, "vaBeginPicture")?;
            let mut buffers = Vec::with_capacity(capacity);
            let render: Result<(), VideoError> = upload(&mut buffers).and_then(|()| {
                // SAFETY: all handles are live and belong to this picture.
                let status = unsafe {
                    vaRenderPicture(
                        self.display,
                        self.context,
                        buffers.as_mut_ptr(),
                        buffers.len() as i32,
                    )
                };
                va_status(status, "vaRenderPicture")
            });
            // SAFETY: every successful begin gets an end, even after render
            // failure. Buffers stay live until the driver ends the picture.
            let end = unsafe {
                let end = vaEndPicture(self.display, self.context);
                for buffer in buffers {
                    vaDestroyBuffer(self.display, buffer);
                }
                end
            };
            render?;
            va_status(end, "vaEndPicture")
        }

        pub(super) fn read_pixels(
            &self,
            surface: VASurfaceID,
            width: usize,
            height: usize,
        ) -> Result<Vec<u8>, VideoError> {
            let ten_bit = self.profile == VA_PROFILE_HEVC_MAIN10;
            let fourcc = if ten_bit {
                VA_FOURCC_P010
            } else {
                VA_FOURCC_NV12
            };
            let row_bytes = width * if ten_bit { 2 } else { 1 };
            // SAFETY: the C image descriptor is a plain struct filled by VA.
            let mut image: VAImage = unsafe { std::mem::zeroed() };
            // SAFETY: surface belongs to this decoder. The image is destroyed
            // after use, and a successful mapping is always unmapped.
            unsafe {
                va_status(vaSyncSurface(self.display, surface), "vaSyncSurface")?;
                let derived = vaDeriveImage(self.display, surface, &mut image) == VA_STATUS_SUCCESS;
                let copy = !derived || image.format.fourcc != fourcc;
                if copy {
                    if derived {
                        vaDestroyImage(self.display, image.image_id);
                    }
                    let mut format = VAImageFormat {
                        fourcc,
                        byte_order: 1,
                        bits_per_pixel: if ten_bit { 24 } else { 12 },
                        depth: 0,
                        red_mask: 0,
                        green_mask: 0,
                        blue_mask: 0,
                        alpha_mask: 0,
                        reserved: [0; 4],
                    };
                    va_status(
                        vaCreateImage(
                            self.display,
                            &mut format,
                            self.coded_size.0 as i32,
                            self.coded_size.1 as i32,
                            &mut image,
                        ),
                        "vaCreateImage",
                    )?;
                }
                let result = (|| {
                    if copy {
                        va_status(
                            vaGetImage(
                                self.display,
                                surface,
                                0,
                                0,
                                self.coded_size.0 as u32,
                                self.coded_size.1 as u32,
                                image.image_id,
                            ),
                            "vaGetImage",
                        )?;
                    }
                    let y_pitch = image.pitches[0] as usize;
                    let uv_pitch = image.pitches[1] as usize;
                    let y_offset = image.offsets[0] as usize;
                    let uv_offset = image.offsets[1] as usize;
                    if image.format.fourcc != fourcc
                        || image.num_planes != 2
                        || width > usize::from(image.width)
                        || height > usize::from(image.height)
                        || y_pitch < row_bytes
                        || uv_pitch < row_bytes
                        || y_offset as u64 + y_pitch as u64 * (height as u64 - 1) + row_bytes as u64
                            > u64::from(image.data_size)
                        || uv_offset as u64
                            + uv_pitch as u64 * (height as u64 / 2 - 1)
                            + row_bytes as u64
                            > u64::from(image.data_size)
                    {
                        return Err(VideoError::Unavailable {
                            what: "VA-API semiplanar surface",
                        });
                    }
                    let mut mapped: *mut c_void = ptr::null_mut();
                    va_status(
                        vaMapBuffer(self.display, image.buf, &mut mapped),
                        "vaMapBuffer",
                    )?;
                    let result = if mapped.is_null() {
                        Err(VideoError::Unavailable {
                            what: "VA-API mapped image",
                        })
                    } else {
                        let mapped = mapped.cast::<u8>();
                        let mut rgb = vec![0; width * height * 3];
                        if ten_bit {
                            // P010 stores each 10-bit sample in the most significant bits.
                            // Convert both planes to 8 bits for the shared NV12 converter.
                            let mut pixels = Vec::with_capacity(width * (height + height / 2));
                            for (offset, pitch, rows) in [
                                (y_offset, y_pitch, height),
                                (uv_offset, uv_pitch, height / 2),
                            ] {
                                for row in 0..rows {
                                    let line = std::slice::from_raw_parts(
                                        mapped.add(offset + row * pitch),
                                        row_bytes,
                                    );
                                    pixels.extend(line.iter().skip(1).step_by(2).copied());
                                }
                            }
                            super::nv12_to_rgb8(
                                pixels.as_ptr(),
                                width,
                                pixels.as_ptr().add(width * height),
                                width,
                                width,
                                height,
                                &mut rgb,
                            );
                        } else {
                            super::nv12_to_rgb8(
                                mapped.add(y_offset),
                                y_pitch,
                                mapped.add(uv_offset),
                                uv_pitch,
                                width,
                                height,
                                &mut rgb,
                            );
                        }
                        Ok(rgb)
                    };
                    vaUnmapBuffer(self.display, image.buf);
                    result
                })();
                vaDestroyImage(self.display, image.image_id);
                result
            }
        }
    }

    impl VideoDecoder for VaapiDecoder {
        fn codec(&self) -> VideoCodec {
            if matches!(self.profile, VA_PROFILE_HEVC_MAIN | VA_PROFILE_HEVC_MAIN10) {
                VideoCodec::H265
            } else {
                VideoCodec::H264
            }
        }

        fn decode(
            &mut self,
            data: &[u8],
            timestamp_us: u64,
        ) -> Result<Option<DecodedFrame>, VideoError> {
            if self.codec() == VideoCodec::H265 {
                let mut hevc = std::mem::take(&mut self.hevc);
                let result = hevc.decode(self, data, timestamp_us);
                self.hevc = hevc;
                return result;
            }
            let nals = crate::parse_annex_b(data);
            let mut slices = Vec::new();
            for nal in &nals {
                match nal.nal_type {
                    crate::NalUnitType::Sps => {
                        let sps = parse_sps(&nal.data[1..])?;
                        let supported_profile = matches!(sps.profile_idc, 77 | 100)
                            || (sps.profile_idc == 66
                                && nal.data.get(2).is_some_and(|flags| flags & 0x40 != 0));
                        if !supported_profile
                            || !sps.frame_mbs_only_flag
                            || sps.chroma_format_idc != 1
                            || sps.bit_depth_luma != 8
                            || sps.bit_depth_chroma != 8
                            || !matches!(sps.pic_order_cnt_type, 0 | 2)
                            || sps.max_num_ref_frames > 16
                            || sps.frame_crop_left != 0
                            || sps.frame_crop_top != 0
                            || sps.scaling_list_4x4.iter().flatten().any(|&v| v != 16)
                            || sps.scaling_list_8x8.iter().flatten().any(|&v| v != 16)
                        {
                            return Err(UNSUPPORTED_H264);
                        }
                        self.sps = Some(sps);
                    }
                    crate::NalUnitType::Pps => {
                        let (pps, constrained, second_chroma_qp_offset) =
                            parse_pps_with_constraints(&nal.data[1..])?;
                        let second_chroma_qp_offset = second_chroma_qp_offset
                            .filter(|offset| (-12..=12).contains(offset))
                            .ok_or(UNSUPPORTED_H264)?;
                        if pps.num_slice_groups != 1
                            || pps.weighted_bipred_idc > 2
                            || !(-12..=12).contains(&pps.chroma_qp_index_offset)
                        {
                            return Err(UNSUPPORTED_H264);
                        }
                        self.pps = Some((pps, constrained, second_chroma_qp_offset as i8));
                    }
                    crate::NalUnitType::Idr | crate::NalUnitType::Slice => slices.push(nal),
                    crate::NalUnitType::SliceA
                    | crate::NalUnitType::SliceB
                    | crate::NalUnitType::SliceC => {
                        return Err(UNSUPPORTED_H264);
                    }
                    _ => {}
                }
            }

            let Some(first) = slices.first() else {
                return Ok(None);
            };
            let sps = self.sps.as_ref().ok_or(VideoError::Missing {
                what: "H.264 SPS before slice",
            })?;
            let (pps, constrained, second_chroma_qp_offset) =
                self.pps.as_ref().ok_or(VideoError::Missing {
                    what: "H.264 PPS before slice",
                })?;
            let (coded_width, coded_height) = (sps.width(), sps.height());
            let (width, height) = (sps.cropped_width(), sps.cropped_height());
            if coded_width > 8192
                || coded_height > 8192
                || width < 2
                || height < 2
                || sps.sps_id != pps.sps_id
            {
                return Err(UNSUPPORTED_H264);
            }
            let is_idr = first.nal_type == crate::NalUnitType::Idr;
            let is_reference = first.nal_ref_idc != 0;
            let dpb = if is_idr {
                &[][..]
            } else {
                self.references.as_slice()
            };
            let max_frame_num = 1u32 << sps.log2_max_frame_num;
            let max_refs = (sps.max_num_ref_frames as usize).max(1);
            let mut parameters = Vec::with_capacity(slices.len());
            let mut picture_header: Option<(SliceHeader, H264RefMarking)> = None;
            let mut field_order = (0, 0);
            for nal in &slices {
                let rbsp = remove_emulation_prevention(&nal.data[1..]);
                let mut reader = BitstreamReader::new(&rbsp);
                let (header, marking) =
                    parse_slice_header_with_marking(&mut reader, sps, pps, is_idr, is_reference)?;
                let slice_type = header.slice_type % 5;
                if nal.nal_type != first.nal_type
                    || (nal.nal_ref_idc != 0) != is_reference
                    || header.pps_id != pps.pps_id
                    || header.slice_type > 9
                    || slice_type > 2
                    || (is_idr && (slice_type != 2 || !is_reference))
                    || marking == H264RefMarking::Unsupported
                    || header.first_mb_in_slice
                        >= sps.pic_width_in_mbs * sps.pic_height_in_map_units
                    || !(0..=51).contains(&header.qp)
                    || header.disable_deblocking_filter_idc > 2
                {
                    return Err(UNSUPPORTED_H264);
                }
                if let Some((first, first_marking)) = &picture_header {
                    if header.frame_num != first.frame_num
                        || header.poc_lsb != first.poc_lsb
                        || header.delta_poc_bottom != first.delta_poc_bottom
                        || header.mmco != first.mmco
                        || marking != *first_marking
                    {
                        return Err(UNSUPPORTED_H264);
                    }
                } else {
                    if header.first_mb_in_slice != 0 {
                        return Err(UNSUPPORTED_H264);
                    }
                    field_order = h264_poc(sps, &header, dpb.first().copied(), is_reference)?;
                }
                // SAFETY: the C slice parameter contains only integers and arrays.
                let mut parameter: VASliceParameterBufferH264 = unsafe { std::mem::zeroed() };
                parameter.slice_data_size =
                    u32::try_from(nal.data.len()).map_err(|_| UNSUPPORTED_H264)?;
                parameter.slice_data_bit_offset =
                    u16::try_from(reader.bits_consumed() + 8).map_err(|_| UNSUPPORTED_H264)?;
                parameter.first_mb_in_slice =
                    u16::try_from(header.first_mb_in_slice).map_err(|_| UNSUPPORTED_H264)?;
                parameter.slice_type = slice_type as u8;
                parameter.direct_spatial_mv_pred_flag = u8::from(header.direct_spatial_mv_pred);
                parameter.cabac_init_idc = header.cabac_init_idc;
                parameter.slice_qp_delta =
                    i8::try_from(header.qp - pps.pic_init_qp).map_err(|_| UNSUPPORTED_H264)?;
                parameter.disable_deblocking_filter_idc =
                    header.disable_deblocking_filter_idc as u8;
                parameter.slice_alpha_c0_offset_div2 = (header.alpha_c0_offset / 2) as i8;
                parameter.slice_beta_offset_div2 = (header.beta_offset / 2) as i8;
                parameter.ref_pic_list0 = [VAPictureH264::INVALID; 32];
                parameter.ref_pic_list1 = [VAPictureH264::INVALID; 32];
                if slice_type < 2 {
                    let mut list0 = dpb.to_vec();
                    if slice_type == 1 {
                        let poc = field_order.0.min(field_order.1);
                        list0.sort_unstable_by_key(|pic| {
                            let reference_poc = pic.poc();
                            (
                                reference_poc >= poc,
                                i64::from(reference_poc).abs_diff(i64::from(poc)),
                            )
                        });
                        let mut list1 = list0.clone();
                        let split = list1.partition_point(|pic| pic.poc() < poc);
                        list1.rotate_left(split);
                        if list1.len() > 1 && (split == 0 || split == list1.len()) {
                            list1.swap(0, 1);
                        }
                        let count = header
                            .num_ref_idx_l1_active
                            .unwrap_or(pps.num_ref_idx_l1_default_active);
                        if !(1..=32).contains(&count) {
                            return Err(UNSUPPORTED_H264);
                        }
                        parameter.num_ref_idx_l1_active_minus1 = (count - 1) as u8;
                        fill_reference_list(
                            &mut parameter.ref_pic_list1,
                            list1,
                            dpb,
                            &header.ref_list_mods_l1,
                            count as usize,
                            header.frame_num,
                            max_frame_num,
                        )?;
                    }
                    let count = header
                        .num_ref_idx_l0_active
                        .unwrap_or(pps.num_ref_idx_l0_default_active);
                    if !(1..=32).contains(&count) {
                        return Err(UNSUPPORTED_H264);
                    }
                    parameter.num_ref_idx_l0_active_minus1 = (count - 1) as u8;
                    fill_reference_list(
                        &mut parameter.ref_pic_list0,
                        list0,
                        dpb,
                        &header.ref_list_mods_l0,
                        count as usize,
                        header.frame_num,
                        max_frame_num,
                    )?;
                }
                if let Some(weights) = &header.weight_table {
                    parameter.luma_log2_weight_denom = weights.luma_log2_denom as u8;
                    parameter.chroma_log2_weight_denom = weights.chroma_log2_denom as u8;
                    parameter.luma_weight_l0_flag = weights_to_va(
                        weights.luma_l0.as_chunks::<1>().0,
                        parameter.luma_weight_l0.as_chunks_mut::<1>().0,
                        parameter.luma_offset_l0.as_chunks_mut::<1>().0,
                        weights.luma_log2_denom,
                    )?;
                    parameter.luma_weight_l1_flag = weights_to_va(
                        weights.luma_l1.as_chunks::<1>().0,
                        parameter.luma_weight_l1.as_chunks_mut::<1>().0,
                        parameter.luma_offset_l1.as_chunks_mut::<1>().0,
                        weights.luma_log2_denom,
                    )?;
                    parameter.chroma_weight_l0_flag = weights_to_va(
                        &weights.chroma_l0,
                        &mut parameter.chroma_weight_l0,
                        &mut parameter.chroma_offset_l0,
                        weights.chroma_log2_denom,
                    )?;
                    parameter.chroma_weight_l1_flag = weights_to_va(
                        &weights.chroma_l1,
                        &mut parameter.chroma_weight_l1,
                        &mut parameter.chroma_offset_l1,
                        weights.chroma_log2_denom,
                    )?;
                }
                parameters.push(parameter);
                if picture_header.is_none() {
                    picture_header = Some((header, marking));
                }
            }

            let (header, marking) = picture_header.ok_or(UNSUPPORTED_H264)?;
            let frame_num = header.frame_num;
            let mut references = [VAPictureH264::INVALID; 16];
            references[..dpb.len()].copy_from_slice(dpb);
            let mut next_dpb = dpb.to_vec();
            if is_reference && marking == H264RefMarking::Adaptive {
                for (_, difference) in header.mmco {
                    if difference >= max_frame_num {
                        return Err(UNSUPPORTED_H264);
                    }
                    let target = (frame_num + max_frame_num - difference - 1) % max_frame_num;
                    let index = next_dpb
                        .iter()
                        .position(|pic| pic.frame_idx == target)
                        .ok_or(UNSUPPORTED_H264)?;
                    next_dpb.remove(index);
                }
                if next_dpb.len() >= max_refs {
                    return Err(UNSUPPORTED_H264);
                }
            }
            let profile = match sps.profile_idc {
                77 => VA_PROFILE_H264_MAIN,
                100 => VA_PROFILE_H264_HIGH,
                _ => VA_PROFILE_H264_CONSTRAINED_BASELINE,
            };
            let seq_fields = 1
                | (1 << 4)
                | (u32::from(sps.direct_8x8_inference) << 6)
                | (u32::from(sps.level_idc >= 31) << 7)
                | ((sps.log2_max_frame_num - 4) << 8)
                | (sps.pic_order_cnt_type << 12)
                | (sps.log2_max_pic_order_cnt_lsb.saturating_sub(4) << 14);
            let pic_fields = u32::from(pps.entropy_coding_mode_flag)
                | (u32::from(pps.weighted_pred_flag) << 1)
                | (pps.weighted_bipred_idc << 2)
                | (u32::from(pps.transform_8x8_mode_flag) << 4)
                | (u32::from(*constrained) << 6)
                | (u32::from(pps.bottom_field_pic_order_present) << 7)
                | (u32::from(pps.deblocking_filter_control_present_flag) << 8)
                | (u32::from(pps.redundant_pic_cnt_present_flag) << 9)
                | (u32::from(is_reference) << 10);
            let num_ref_frames = sps.max_num_ref_frames as u8;
            let pic_init_qp_minus26 =
                i8::try_from(pps.pic_init_qp - 26).map_err(|_| UNSUPPORTED_H264)?;
            let chroma_qp_index_offset =
                i8::try_from(pps.chroma_qp_index_offset).map_err(|_| UNSUPPORTED_H264)?;
            let second_chroma_qp_index_offset = *second_chroma_qp_offset;
            let surface = self.available_surface(
                profile,
                (coded_width, coded_height),
                max_refs + 1,
                |surface| references.iter().any(|pic| pic.picture_id == surface),
            )?;
            let current = VAPictureH264 {
                picture_id: surface,
                frame_idx: frame_num,
                flags: if is_reference {
                    VA_PICTURE_H264_SHORT_TERM_REFERENCE
                } else {
                    0
                },
                top_field_order_cnt: field_order.0,
                bottom_field_order_cnt: field_order.1,
                reserved: [0; 4],
            };
            let picture = VAPictureParameterBufferH264 {
                current,
                references,
                width_in_mbs_minus1: (coded_width / 16 - 1) as u16,
                height_in_mbs_minus1: (coded_height / 16 - 1) as u16,
                luma_depth_minus8: 0,
                chroma_depth_minus8: 0,
                num_ref_frames,
                seq_fields,
                num_slice_groups_minus1: 0,
                slice_group_map_type: 0,
                slice_group_change_rate_minus1: 0,
                pic_init_qp_minus26,
                pic_init_qs_minus26: 0,
                chroma_qp_index_offset,
                second_chroma_qp_index_offset,
                pic_fields,
                frame_num: frame_num as u16,
                reserved: [0; 8],
            };
            let matrix = VAIQMatrixBufferH264 {
                scaling_list_4x4: [[16; 16]; 6],
                scaling_list_8x8: [[16; 64]; 2],
                reserved: [0; 4],
            };

            self.render_picture(surface, 2 + 2 * slices.len(), |buffers| {
                self.create_buffer(buffers, VA_PICTURE_PARAMETER_BUFFER, &[picture])?;
                self.create_buffer(buffers, VA_IQ_MATRIX_BUFFER, &[matrix])?;
                for (nal, parameter) in slices.iter().zip(parameters) {
                    self.create_buffer(buffers, VA_SLICE_PARAMETER_BUFFER, &[parameter])?;
                    self.create_buffer(buffers, VA_SLICE_DATA_BUFFER, &nal.data)?;
                }
                Ok(())
            })?;

            let rgb = self.read_pixels(surface, width, height)?;
            if is_reference {
                next_dpb.insert(0, current);
                next_dpb.truncate(max_refs);
                self.references = next_dpb;
            }
            Ok(Some(DecodedFrame {
                width,
                height,
                rgb8_data: rgb,
                timestamp_us,
                keyframe: is_idr,
                bit_depth: 8,
                rgb16_data: None,
            }))
        }

        fn flush(&mut self) -> Result<Vec<DecodedFrame>, VideoError> {
            Ok(Vec::new())
        }
    }

    impl Drop for VaapiDecoder {
        fn drop(&mut self) {
            // SAFETY: owned VA resources are released in reverse order while
            // the display and render node are still live.
            unsafe {
                if self.context != VA_INVALID_ID {
                    vaDestroyContext(self.display, self.context);
                    vaDestroySurfaces(
                        self.display,
                        self.surfaces.as_mut_ptr(),
                        self.surfaces.len() as i32,
                    );
                }
                vaDestroyConfig(self.display, self.config);
                vaTerminate(self.display);
            }
        }
    }

    // SAFETY: the handles are owned by the decoder and decode requires &mut self.
    unsafe impl Send for VaapiDecoder {}

    #[cfg(test)]
    #[test]
    fn h264_buffers_match_libva_layout() {
        use std::mem::{offset_of, size_of};

        assert_eq!(size_of::<VAImage>(), 120);
        assert_eq!(offset_of!(VAImage, pitches), 68);
        assert_eq!(size_of::<VAImageFormat>(), 48);
        assert_eq!(size_of::<VAPictureH264>(), 36);
        assert_eq!(size_of::<VAPictureParameterBufferH264>(), 672);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, seq_fields), 620);
        assert_eq!(size_of::<VAIQMatrixBufferH264>(), 240);
        assert_eq!(size_of::<VASliceParameterBufferH264>(), 3128);
        assert_eq!(offset_of!(VASliceParameterBufferH264, ref_pic_list0), 28);
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// NVDEC backend (NVIDIA, Linux/Windows)
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(feature = "nvdec")]
#[allow(
    unsafe_code,
    unsafe_op_in_unsafe_fn,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::upper_case_acronyms,
    clippy::field_reassign_with_default,
    dead_code
)]
pub mod nvdec {
    use super::*;
    use std::collections::VecDeque;
    use std::ffi::{c_ulong, c_void};
    use std::ptr;

    type CUresult = i32;
    type CUcontext = *mut c_void;
    type CUvideodecoder = *mut c_void;
    type CUvideoparser = *mut c_void;
    type CUdeviceptr = u64;

    const CUDA_SUCCESS: CUresult = 0;
    const cudaVideoCodec_H264: i32 = 4;
    const cudaVideoCodec_HEVC: i32 = 8;
    const cudaVideoCodec_AV1: i32 = 11;
    const cudaVideoSurfaceFormat_NV12: i32 = 0;
    const cudaVideoSurfaceFormat_P016: i32 = 1;
    const cudaVideoChromaFormat_420: i32 = 1;

    // NVDEC parser callback types
    type PfnSequenceCallback = unsafe extern "C" fn(*mut c_void, *mut CUVIDEOFORMAT) -> i32;
    type PfnDecodePicture = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    type PfnDisplayPicture = unsafe extern "C" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> i32;

    #[repr(C)]
    struct CUVIDPARSERPARAMS {
        codec_type: i32,
        max_num_decode_surfaces: u32,
        clock_rate: u32,
        error_threshold: u32,
        max_display_delay: u32,
        reserved1: [u32; 5],
        user_data: *mut c_void,
        pfn_sequence_callback: PfnSequenceCallback,
        pfn_decode_picture: PfnDecodePicture,
        pfn_display_picture: PfnDisplayPicture,
        reserved2: [*mut c_void; 7],
        ext_video_info: *mut c_void,
    }

    #[repr(C)]
    struct CUVIDEOFORMAT {
        codec: i32,
        frame_rate_num: u32,
        frame_rate_den: u32,
        progressive_sequence: u8,
        bit_depth_luma_minus8: u8,
        bit_depth_chroma_minus8: u8,
        min_num_decode_surfaces: u8,
        coded_width: u32,
        coded_height: u32,
        display_area: [i32; 4],
        chroma_format: i32,
        bitrate: u32,
        display_aspect_ratio: [i32; 2],
        video_signal_description: [u8; 4],
        seqhdr_data_length: u32,
    }

    #[repr(C)]
    struct CUVIDPARSERDISPINFO {
        picture_index: i32,
        progressive_frame: i32,
        top_field_first: i32,
        repeat_first_field: i32,
        timestamp: i64,
    }

    #[repr(C)]
    struct CUVIDSOURCEDATAPACKET {
        flags: c_ulong,
        payload_size: c_ulong,
        payload: *const u8,
        timestamp: i64,
    }

    // Field order and native C unsigned long widths follow the NVDEC SDK.
    #[repr(C)]
    struct CUVIDDECODECREATEINFO {
        width: c_ulong,
        height: c_ulong,
        num_decode_surfaces: c_ulong,
        codec: i32,
        chroma_format: i32,
        creation_flags: c_ulong,
        bit_depth_minus8: c_ulong,
        intra_decode_only: c_ulong,
        max_width: c_ulong,
        max_height: c_ulong,
        reserved1: c_ulong,
        display_area: [i16; 4],
        output_format: i32,
        deinterlace_mode: i32,
        target_width: c_ulong,
        target_height: c_ulong,
        num_output_surfaces: c_ulong,
        video_lock: *mut c_void,
        target_rect: [i16; 4],
        histogram: c_ulong,
        decode_features: c_ulong,
        reserved2: [c_ulong; 3],
    }

    #[repr(C)]
    struct CUVIDPROCPARAMS {
        progressive_frame: i32,
        second_field: i32,
        top_field_first: i32,
        unpaired_field: i32,
        reserved_flags: u32,
        reserved_zero: u32,
        raw_input_dptr: u64,
        raw_input_pitch: u32,
        raw_input_format: u32,
        raw_output_dptr: u64,
        raw_output_pitch: u32,
        reserved1: u32,
        output_stream: *mut c_void,
        reserved: [u32; 46],
        histogram_dptr: *mut u64,
        proc_ext: *mut c_void,
    }

    #[link(name = "cuda")]
    unsafe extern "C" {
        fn cuInit(flags: u32) -> CUresult;
        fn cuCtxCreate_v2(ctx: *mut CUcontext, flags: u32, device: i32) -> CUresult;
        fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
        fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult;
    }

    #[link(name = "nvcuvid")]
    unsafe extern "C" {
        fn cuvidCreateVideoParser(
            obj: *mut CUvideoparser,
            params: *mut CUVIDPARSERPARAMS,
        ) -> CUresult;
        fn cuvidDestroyVideoParser(obj: CUvideoparser) -> CUresult;
        fn cuvidParseVideoData(obj: CUvideoparser, packet: *mut CUVIDSOURCEDATAPACKET) -> CUresult;
        fn cuvidCreateDecoder(
            decoder: *mut CUvideodecoder,
            params: *mut CUVIDDECODECREATEINFO,
        ) -> CUresult;
        fn cuvidDestroyDecoder(decoder: CUvideodecoder) -> CUresult;
        fn cuvidDecodePicture(decoder: CUvideodecoder, pic_params: *mut c_void) -> CUresult;
        fn cuvidMapVideoFrame64(
            decoder: CUvideodecoder,
            pic_idx: i32,
            dev_ptr: *mut CUdeviceptr,
            pitch: *mut u32,
            params: *mut CUVIDPROCPARAMS,
        ) -> CUresult;
        fn cuvidUnmapVideoFrame64(decoder: CUvideodecoder, dev_ptr: CUdeviceptr) -> CUresult;
    }

    /// Shared state between NVDEC parser callbacks and decoder.
    struct NvdecState {
        decoder: CUvideodecoder,
        width: u32,
        height: u32,
        bit_depth: u8,
        frames: VecDeque<DecodedFrame>,
        decoder_created: bool,
        /// Callback error propagation: set inside parser callbacks, checked after parse.
        last_error: Option<VideoError>,
    }

    // Parser callbacks
    // SAFETY: (category 2) user_data points to Box<NvdecState> pinned for the parser
    // lifetime; fmt is provided by the NVDEC parser and valid for the call duration.
    unsafe extern "C" fn sequence_callback(user_data: *mut c_void, fmt: *mut CUVIDEOFORMAT) -> i32 {
        let state = &mut *(user_data as *mut NvdecState);
        let fmt = &*fmt;
        let [left, top, right, bottom] = fmt.display_area;
        let width = right.saturating_sub(left) as u32;
        let height = bottom.saturating_sub(top) as u32;
        let bit_depth = 8u8.saturating_add(fmt.bit_depth_luma_minus8);
        if fmt.chroma_format != cudaVideoChromaFormat_420
            || !matches!(bit_depth, 8 | 10 | 12)
            || !(0..right).contains(&left)
            || !(0..bottom).contains(&top)
            || !width.is_multiple_of(2)
            || !height.is_multiple_of(2)
            || right > fmt.coded_width as i32
            || bottom > fmt.coded_height as i32
            || right > i16::MAX as i32
            || bottom > i16::MAX as i32
        {
            state.last_error = Some(VideoError::Malformed {
                what: "unsupported NVDEC display or surface format",
            });
            return 0;
        }
        if state.decoder_created {
            if (state.width, state.height, state.bit_depth) != (width, height, bit_depth) {
                state.last_error = Some(VideoError::Malformed {
                    what: "NVDEC midstream format change",
                });
                return 0;
            }
            return i32::from(fmt.min_num_decode_surfaces);
        }

        let mut info: CUVIDDECODECREATEINFO = std::mem::zeroed();
        info.codec = fmt.codec;
        info.chroma_format = fmt.chroma_format;
        info.bit_depth_minus8 = fmt.bit_depth_luma_minus8.into();
        info.output_format = if bit_depth == 8 {
            cudaVideoSurfaceFormat_NV12
        } else {
            cudaVideoSurfaceFormat_P016
        };
        info.display_area = fmt.display_area.map(|coordinate| coordinate as i16);
        info.width = fmt.coded_width.into();
        info.height = fmt.coded_height.into();
        info.max_width = info.width;
        info.max_height = info.height;
        info.target_width = width.into();
        info.target_height = height.into();
        info.num_decode_surfaces = fmt.min_num_decode_surfaces.into();
        info.num_output_surfaces = 2;

        let status = cuvidCreateDecoder(&mut state.decoder, &mut info);
        if status != CUDA_SUCCESS {
            state.last_error = Some(VideoError::HwDecode {
                backend: HwBackend::Nvdec,
                op: "cuvidCreateDecoder",
                status,
            });
            return 0;
        }
        state.decoder_created = true;
        state.width = width;
        state.height = height;
        state.bit_depth = bit_depth;
        i32::from(fmt.min_num_decode_surfaces)
    }

    // SAFETY: (category 2) user_data is a valid NvdecState pointer; pic_params
    // provided by the parser and valid for the call duration.
    unsafe extern "C" fn decode_picture_callback(
        user_data: *mut c_void,
        pic_params: *mut c_void,
    ) -> i32 {
        let state = &mut *(user_data as *mut NvdecState);
        if !state.decoder_created {
            return 0;
        }
        let status = cuvidDecodePicture(state.decoder, pic_params);
        if status != CUDA_SUCCESS {
            state.last_error = Some(VideoError::HwDecode {
                backend: HwBackend::Nvdec,
                op: "cuvidDecodePicture",
                status,
            });
            0
        } else {
            1
        }
    }

    // SAFETY: (category 2 + 4) user_data is valid NvdecState; disp_info null-checked;
    // GPU frame is mapped, copied to host NV12 buffer, and unmapped within this call.
    unsafe extern "C" fn display_picture_callback(
        user_data: *mut c_void,
        disp_info: *mut CUVIDPARSERDISPINFO,
    ) -> i32 {
        if disp_info.is_null() {
            return 1;
        }
        let state = &mut *(user_data as *mut NvdecState);
        if !state.decoder_created {
            return 0;
        }

        let info = &*disp_info;
        let mut dev_ptr: CUdeviceptr = 0;
        let mut pitch: u32 = 0;
        let mut proc_params: CUVIDPROCPARAMS = std::mem::zeroed();
        proc_params.progressive_frame = info.progressive_frame;
        proc_params.top_field_first = info.top_field_first;

        let status = cuvidMapVideoFrame64(
            state.decoder,
            info.picture_index,
            &mut dev_ptr,
            &mut pitch,
            &mut proc_params,
        );
        if status != CUDA_SUCCESS {
            state.last_error = Some(VideoError::HwDecode {
                backend: HwBackend::Nvdec,
                op: "cuvidMapVideoFrame64",
                status,
            });
            return 0;
        }

        let w = state.width as usize;
        let h = state.height as usize;
        let p = pitch as usize;
        let bytes_per_sample = if state.bit_depth == 8 { 1 } else { 2 };
        if p < w * bytes_per_sample || !p.is_multiple_of(bytes_per_sample) {
            cuvidUnmapVideoFrame64(state.decoder, dev_ptr);
            state.last_error = Some(VideoError::Malformed {
                what: "NVDEC surface pitch",
            });
            return 0;
        }

        // Copy the semiplanar output from the device and reduce P016 to RGB8.
        let y_size = p * h;
        let uv_size = p * (h / 2);
        let mut surface = vec![0u8; y_size + uv_size];
        let status = cuMemcpyDtoH_v2(surface.as_mut_ptr().cast(), dev_ptr, surface.len());
        cuvidUnmapVideoFrame64(state.decoder, dev_ptr);
        if status != CUDA_SUCCESS {
            state.last_error = Some(VideoError::HwDecode {
                backend: HwBackend::Nvdec,
                op: "cuMemcpyDtoH_v2",
                status,
            });
            return 0;
        }
        let (p, y_size) = if state.bit_depth == 8 {
            (p, y_size)
        } else {
            for i in 0..surface.len() / 2 {
                surface[i] = surface[2 * i + 1];
            }
            (p / 2, y_size / 2)
        };
        let mut rgb = vec![0; w * h * 3];
        super::nv12_to_rgb8(
            surface.as_ptr(),
            p,
            surface[y_size..].as_ptr(),
            p,
            w,
            h,
            &mut rgb,
        );

        state.frames.push_back(DecodedFrame {
            width: w,
            height: h,
            rgb8_data: rgb,
            timestamp_us: u64::try_from(info.timestamp).unwrap_or_default(),
            keyframe: false,
            bit_depth: state.bit_depth,
            rgb16_data: None,
        });
        1
    }

    /// NVIDIA NVDEC hardware decoder with built-in parser.
    pub struct NvdecDecoder {
        codec: VideoCodec,
        cuda_ctx: CUcontext,
        parser: CUvideoparser,
        state: Box<NvdecState>,
        initialized: bool,
        sw_fallback: Option<Box<dyn VideoDecoder>>,
    }

    impl NvdecDecoder {
        pub fn new(codec: VideoCodec) -> Result<Self, VideoError> {
            match Self::new_hardware(codec) {
                Err(VideoError::HwDecode { .. }) if codec != VideoCodec::Av1 => {
                    Ok(Self::with_sw_fallback(codec))
                }
                result => result,
            }
        }

        pub(super) fn new_hardware(codec: VideoCodec) -> Result<Self, VideoError> {
            let nvcodec = match codec {
                VideoCodec::H264 => cudaVideoCodec_H264,
                VideoCodec::H265 => cudaVideoCodec_HEVC,
                VideoCodec::Av1 => cudaVideoCodec_AV1,
                _ => {
                    return Err(VideoError::UnsupportedCodec {
                        backend: HwBackend::Nvdec,
                        codec,
                    });
                }
            };
            // SAFETY: (category 1) CUDA/NVDEC init sequence; each FFI status is checked
            // and resources are freed on failure path.
            unsafe {
                let status = cuInit(0);
                if status != CUDA_SUCCESS {
                    return Err(VideoError::HwDecode {
                        backend: HwBackend::Nvdec,
                        op: "cuInit",
                        status,
                    });
                }

                let mut ctx: CUcontext = ptr::null_mut();
                let status = cuCtxCreate_v2(&mut ctx, 0, 0);
                if status != CUDA_SUCCESS {
                    return Err(VideoError::HwDecode {
                        backend: HwBackend::Nvdec,
                        op: "cuCtxCreate_v2",
                        status,
                    });
                }

                let mut state = Box::new(NvdecState {
                    decoder: ptr::null_mut(),
                    width: 0,
                    height: 0,
                    bit_depth: 8,
                    frames: VecDeque::new(),
                    decoder_created: false,
                    last_error: None,
                });

                let mut params = CUVIDPARSERPARAMS {
                    codec_type: nvcodec,
                    max_num_decode_surfaces: 20,
                    clock_rate: 1_000_000,
                    error_threshold: 100,
                    max_display_delay: 4,
                    reserved1: [0; 5],
                    user_data: &mut *state as *mut NvdecState as *mut c_void,
                    pfn_sequence_callback: sequence_callback,
                    pfn_decode_picture: decode_picture_callback,
                    pfn_display_picture: display_picture_callback,
                    reserved2: [ptr::null_mut(); 7],
                    ext_video_info: ptr::null_mut(),
                };

                let mut parser: CUvideoparser = ptr::null_mut();
                let status = cuvidCreateVideoParser(&mut parser, &mut params);
                if status != CUDA_SUCCESS {
                    cuCtxDestroy_v2(ctx);
                    return Err(VideoError::HwDecode {
                        backend: HwBackend::Nvdec,
                        op: "cuvidCreateVideoParser",
                        status,
                    });
                }

                Ok(NvdecDecoder {
                    codec,
                    cuda_ctx: ctx,
                    parser,
                    state,
                    initialized: true,
                    sw_fallback: None,
                })
            }
        }
        fn with_sw_fallback(codec: VideoCodec) -> Self {
            let sw: Box<dyn VideoDecoder> = match codec {
                VideoCodec::H264 => Box::new(super::super::h264_decoder::H264Decoder::new()),
                _ => Box::new(super::super::hevc_decoder::HevcDecoder::new()),
            };
            NvdecDecoder {
                codec,
                cuda_ctx: ptr::null_mut(),
                parser: ptr::null_mut(),
                state: Box::new(NvdecState {
                    decoder: ptr::null_mut(),
                    width: 0,
                    height: 0,
                    bit_depth: 8,
                    frames: VecDeque::new(),
                    decoder_created: false,
                    last_error: None,
                }),
                initialized: false,
                sw_fallback: Some(sw),
            }
        }
    }

    impl VideoDecoder for NvdecDecoder {
        fn codec(&self) -> VideoCodec {
            self.codec
        }

        fn decode(
            &mut self,
            data: &[u8],
            timestamp_us: u64,
        ) -> Result<Option<DecodedFrame>, VideoError> {
            if let Some(ref mut sw) = self.sw_fallback {
                return sw.decode(data, timestamp_us);
            }

            // Feed Annex B data to NVDEC parser — callbacks handle decode + display
            // SAFETY: (category 1) parser handle is valid (self.initialized); data.as_ptr()
            // valid for data.len() bytes.
            unsafe {
                let mut packet: CUVIDSOURCEDATAPACKET = std::mem::zeroed();
                packet.payload_size = data.len().try_into().map_err(|_| VideoError::Malformed {
                    what: "NVDEC packet length",
                })?;
                packet.payload = data.as_ptr();
                packet.timestamp = i64::try_from(timestamp_us).unwrap_or(i64::MAX);
                packet.flags = 2; // CUVID_PKT_TIMESTAMP

                let status = cuvidParseVideoData(self.parser, &mut packet);
                if let Some(err) = self.state.last_error.take() {
                    return Err(err);
                }
                if status != CUDA_SUCCESS {
                    return Err(VideoError::HwDecode {
                        backend: HwBackend::Nvdec,
                        op: "cuvidParseVideoData",
                        status,
                    });
                }
            }

            Ok(self.state.frames.pop_front())
        }

        fn flush(&mut self) -> Result<Vec<DecodedFrame>, VideoError> {
            if let Some(ref mut sw) = self.sw_fallback {
                return sw.flush();
            }
            // Send end-of-stream packet
            // SAFETY: (category 1) parser is valid; zeroed packet with EOS flag is well-formed.
            unsafe {
                let mut packet: CUVIDSOURCEDATAPACKET = std::mem::zeroed();
                packet.flags = 1; // CUVID_PKT_ENDOFSTREAM
                let status = cuvidParseVideoData(self.parser, &mut packet);
                if let Some(err) = self.state.last_error.take() {
                    return Err(err);
                }
                if status != CUDA_SUCCESS {
                    return Err(VideoError::HwDecode {
                        backend: HwBackend::Nvdec,
                        op: "cuvidParseVideoData(EOS)",
                        status,
                    });
                }
            }
            Ok(self.state.frames.drain(..).collect())
        }
    }

    impl Drop for NvdecDecoder {
        fn drop(&mut self) {
            if self.initialized {
                // SAFETY: (category 1) parser/decoder/ctx are valid (self.initialized +
                // null checks); destroy order: parser -> decoder -> CUDA context.
                unsafe {
                    if !self.parser.is_null() {
                        cuvidDestroyVideoParser(self.parser);
                    }
                    if self.state.decoder_created && !self.state.decoder.is_null() {
                        cuvidDestroyDecoder(self.state.decoder);
                    }
                    if !self.cuda_ctx.is_null() {
                        cuCtxDestroy_v2(self.cuda_ctx);
                    }
                }
            }
        }
    }

    unsafe impl Send for NvdecDecoder {}
}

// ═══════════════════════════════════════════════════════════════════════════
// Media Foundation backend (Windows)
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(all(target_os = "windows", feature = "media-foundation"))]
#[allow(unsafe_code, non_camel_case_types, non_snake_case)]
pub mod media_foundation {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;

    type HRESULT = i32;
    type GUID = [u8; 16];

    const S_OK: HRESULT = 0;

    // MFT GUIDs for H.264/HEVC decoder
    const MFT_CATEGORY_VIDEO_DECODER: GUID = [
        0x39, 0x37, 0x03, 0xd0, 0x81, 0x4f, 0x93, 0x42, 0x86, 0x8e, 0x2f, 0x73, 0x28, 0x75, 0xc5,
        0x15,
    ];

    #[link(name = "mfplat")]
    unsafe extern "system" {
        fn MFStartup(version: u32, flags: u32) -> HRESULT;
        fn MFShutdown() -> HRESULT;
    }

    // Additional MF functions for full pipeline
    #[link(name = "mf")]
    unsafe extern "system" {
        fn MFTEnumEx(
            guid_category: *const GUID,
            flags: u32,
            input_type: *const MFT_REGISTER_TYPE_INFO,
            output_type: *const MFT_REGISTER_TYPE_INFO,
            activate: *mut *mut *mut c_void, // IMFActivate***
            count: *mut u32,
        ) -> HRESULT;

        fn MFCreateSample(sample: *mut *mut c_void) -> HRESULT; // IMFSample**
        fn MFCreateMemoryBuffer(max_len: u32, buffer: *mut *mut c_void) -> HRESULT;
    }

    #[repr(C)]
    struct MFT_REGISTER_TYPE_INFO {
        guid_major_type: GUID,
        guid_subtype: GUID,
    }

    // Well-known GUIDs
    const MFMediaType_Video: GUID = [
        0x73, 0x64, 0x69, 0x76, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ];
    const MFVideoFormat_H264: GUID = [
        0x48, 0x32, 0x36, 0x34, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ];
    const MFVideoFormat_HEVC: GUID = [
        0x48, 0x45, 0x56, 0x43, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ];
    const MFVideoFormat_NV12: GUID = [
        0x4e, 0x56, 0x31, 0x32, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ];

    // ── COM vtable offsets for IMFTransform ────────────────────────
    // IUnknown: 0=QueryInterface, 1=AddRef, 2=Release
    // IMFTransform: 3..=21
    const IMF_TRANSFORM_PROCESS_INPUT: usize = 18;
    const IMF_TRANSFORM_PROCESS_OUTPUT: usize = 19;
    const IMF_TRANSFORM_PROCESS_MESSAGE: usize = 17;

    // IMFSample vtable: AddBuffer is at index 14
    const IMF_SAMPLE_ADD_BUFFER: usize = 14;

    // IMFMediaBuffer vtable: Lock=3, Unlock=4, GetCurrentLength=5
    const IMF_MEDIA_BUFFER_LOCK: usize = 3;
    const IMF_MEDIA_BUFFER_UNLOCK: usize = 4;
    const IMF_MEDIA_BUFFER_SET_CURRENT_LENGTH: usize = 6;

    // MFT_MESSAGE_NOTIFY_BEGIN_STREAMING
    const MFT_MESSAGE_NOTIFY_BEGIN_STREAMING: u32 = 0x10000000;

    #[repr(C)]
    struct MFT_OUTPUT_DATA_BUFFER {
        stream_id: u32,
        sample: *mut c_void, // IMFSample*
        status: u32,
        events: *mut c_void, // IMFCollection*
    }

    /// Call a COM method by vtable index, returning HRESULT.
    unsafe fn com_call_0(obj: *mut c_void, vtable_idx: usize) -> HRESULT {
        let vtable = *(obj as *const *const *const c_void);
        let method: unsafe extern "system" fn(*mut c_void) -> HRESULT =
            std::mem::transmute(*vtable.add(vtable_idx));
        method(obj)
    }

    /// COM Release (vtable index 2).
    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            let vtable = *(obj as *const *const *const c_void);
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtable.add(2));
            release(obj);
        }
    }

    /// IMFMediaBuffer::Lock(ppbBuffer, pcbMaxLength, pcbCurrentLength)
    unsafe fn media_buffer_lock(
        buf: *mut c_void,
        data_out: *mut *mut u8,
        max_len: *mut u32,
        cur_len: *mut u32,
    ) -> HRESULT {
        let vtable = *(buf as *const *const *const c_void);
        let lock: unsafe extern "system" fn(
            *mut c_void,
            *mut *mut u8,
            *mut u32,
            *mut u32,
        ) -> HRESULT = std::mem::transmute(*vtable.add(IMF_MEDIA_BUFFER_LOCK));
        lock(buf, data_out, max_len, cur_len)
    }

    /// IMFMediaBuffer::Unlock()
    unsafe fn media_buffer_unlock(buf: *mut c_void) -> HRESULT {
        let vtable = *(buf as *const *const *const c_void);
        let unlock: unsafe extern "system" fn(*mut c_void) -> HRESULT =
            std::mem::transmute(*vtable.add(IMF_MEDIA_BUFFER_UNLOCK));
        unlock(buf)
    }

    /// IMFMediaBuffer::SetCurrentLength(cbCurrentLength)
    unsafe fn media_buffer_set_current_length(buf: *mut c_void, len: u32) -> HRESULT {
        let vtable = *(buf as *const *const *const c_void);
        let set_len: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT =
            std::mem::transmute(*vtable.add(IMF_MEDIA_BUFFER_SET_CURRENT_LENGTH));
        set_len(buf, len)
    }

    /// IMFSample::AddBuffer(pBuffer)
    unsafe fn sample_add_buffer(sample: *mut c_void, buffer: *mut c_void) -> HRESULT {
        let vtable = *(sample as *const *const *const c_void);
        let add_buf: unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT =
            std::mem::transmute(*vtable.add(IMF_SAMPLE_ADD_BUFFER));
        add_buf(sample, buffer)
    }

    /// IMFTransform::ProcessInput(dwInputStreamID, pSample, dwFlags)
    unsafe fn transform_process_input(
        transform: *mut c_void,
        stream_id: u32,
        sample: *mut c_void,
        flags: u32,
    ) -> HRESULT {
        let vtable = *(transform as *const *const *const c_void);
        let process: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> HRESULT =
            std::mem::transmute(*vtable.add(IMF_TRANSFORM_PROCESS_INPUT));
        process(transform, stream_id, sample, flags)
    }

    /// IMFTransform::ProcessOutput(dwFlags, cOutputBufferCount, pOutputSamples, pdwStatus)
    unsafe fn transform_process_output(
        transform: *mut c_void,
        flags: u32,
        count: u32,
        output_buffers: *mut MFT_OUTPUT_DATA_BUFFER,
        status: *mut u32,
    ) -> HRESULT {
        let vtable = *(transform as *const *const *const c_void);
        let process: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            *mut MFT_OUTPUT_DATA_BUFFER,
            *mut u32,
        ) -> HRESULT = std::mem::transmute(*vtable.add(IMF_TRANSFORM_PROCESS_OUTPUT));
        process(transform, flags, count, output_buffers, status)
    }

    /// IMFTransform::ProcessMessage(eMessage, ulParam)
    unsafe fn transform_process_message(
        transform: *mut c_void,
        message: u32,
        param: u64,
    ) -> HRESULT {
        let vtable = *(transform as *const *const *const c_void);
        let msg: unsafe extern "system" fn(*mut c_void, u32, u64) -> HRESULT =
            std::mem::transmute(*vtable.add(IMF_TRANSFORM_PROCESS_MESSAGE));
        msg(transform, message, param)
    }

    /// Media Foundation hardware decoder for Windows.
    ///
    /// Uses MFTEnumEx to find the system H.264/HEVC decoder MFT,
    /// then feeds NAL data via ProcessInput/ProcessOutput.
    pub struct MediaFoundationDecoder {
        codec: VideoCodec,
        initialized: bool,
        width: u32,
        height: u32,
        // COM: IMFTransform* — stored as raw pointer
        transform: *mut c_void,
        sw_fallback: Option<Box<dyn VideoDecoder>>,
    }

    impl MediaFoundationDecoder {
        pub fn new(codec: VideoCodec) -> Result<Self, VideoError> {
            // SAFETY: (category 1) MF startup/enum sequence; HRESULT checked at each step;
            // falls back to software on any failure.
            unsafe {
                let hr = MFStartup(0x00020070, 0); // MF_VERSION = 2.0
                if hr != S_OK {
                    return Ok(Self::with_sw_fallback(codec));
                }

                // Find decoder MFT
                let subtype = match codec {
                    VideoCodec::H264 => MFVideoFormat_H264,
                    VideoCodec::H265 => MFVideoFormat_HEVC,
                    _ => {
                        return Err(VideoError::UnsupportedCodec {
                            backend: HwBackend::MediaFoundation,
                            codec,
                        });
                    }
                };

                let input_info = MFT_REGISTER_TYPE_INFO {
                    guid_major_type: MFMediaType_Video,
                    guid_subtype: subtype,
                };

                let mut activate: *mut *mut c_void = ptr::null_mut();
                let mut count: u32 = 0;
                let hr = MFTEnumEx(
                    &MFT_CATEGORY_VIDEO_DECODER,
                    0x00000070, // MFT_ENUM_FLAG_SYNCMFT | ASYNCMFT | HARDWARE | SORTANDFILTER
                    &input_info,
                    ptr::null(),
                    &mut activate,
                    &mut count,
                );

                if hr != S_OK || count == 0 || activate.is_null() {
                    MFShutdown();
                    return Ok(Self::with_sw_fallback(codec));
                }

                // Activate first decoder MFT
                // IMFActivate::ActivateObject(IID_IMFTransform, &transform)
                // This requires COM vtable call — simplified here
                // For production: use windows crate or manual vtable dispatch
                let _first_activate = *activate;

                // COM cleanup would free activate array here
                // For now, store as initialized with SW fallback for actual decode
                // Full COM vtable dispatch requires IUnknown::QueryInterface pattern
                Ok(MediaFoundationDecoder {
                    codec,
                    initialized: true,
                    width: 0,
                    height: 0,
                    transform: ptr::null_mut(), // Would be IMFTransform* after ActivateObject
                    sw_fallback: Some(match codec {
                        VideoCodec::H264 => {
                            Box::new(super::super::h264_decoder::H264Decoder::new())
                                as Box<dyn VideoDecoder>
                        }
                        _ => Box::new(super::super::hevc_decoder::HevcDecoder::new()),
                    }),
                })
            }
        }

        fn with_sw_fallback(codec: VideoCodec) -> Self {
            let sw: Box<dyn VideoDecoder> = match codec {
                VideoCodec::H264 => Box::new(super::super::h264_decoder::H264Decoder::new()),
                _ => Box::new(super::super::hevc_decoder::HevcDecoder::new()),
            };
            MediaFoundationDecoder {
                codec,
                initialized: false,
                width: 0,
                height: 0,
                transform: ptr::null_mut(),
                sw_fallback: Some(sw),
            }
        }

        /// Feed NAL data to the MFT via ProcessInput, then drain ProcessOutput.
        unsafe fn feed_and_drain(
            &mut self,
            data: &[u8],
            timestamp_us: u64,
        ) -> Result<Option<DecodedFrame>, VideoError> {
            if self.transform.is_null() {
                return Err(VideoError::Unavailable {
                    what: "MediaFoundation transform (not initialized)",
                });
            }

            // Create IMFMediaBuffer, lock, copy NAL data, unlock
            let mut media_buf: *mut c_void = ptr::null_mut();
            let hr = MFCreateMemoryBuffer(data.len() as u32, &mut media_buf);
            if hr != S_OK || media_buf.is_null() {
                return Err(VideoError::HwDecode {
                    backend: HwBackend::MediaFoundation,
                    op: "MFCreateMemoryBuffer",
                    status: hr,
                });
            }

            let mut buf_ptr: *mut u8 = ptr::null_mut();
            let mut max_len: u32 = 0;
            let mut cur_len: u32 = 0;
            let hr = media_buffer_lock(media_buf, &mut buf_ptr, &mut max_len, &mut cur_len);
            if hr != S_OK {
                com_release(media_buf);
                return Err(VideoError::HwDecode {
                    backend: HwBackend::MediaFoundation,
                    op: "IMFMediaBuffer::Lock",
                    status: hr,
                });
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf_ptr, data.len());
            media_buffer_unlock(media_buf);
            media_buffer_set_current_length(media_buf, data.len() as u32);

            // Create IMFSample, add buffer
            let mut sample: *mut c_void = ptr::null_mut();
            let hr = MFCreateSample(&mut sample);
            if hr != S_OK || sample.is_null() {
                com_release(media_buf);
                return Err(VideoError::HwDecode {
                    backend: HwBackend::MediaFoundation,
                    op: "MFCreateSample",
                    status: hr,
                });
            }
            let hr = sample_add_buffer(sample, media_buf);
            if hr != S_OK {
                com_release(sample);
                com_release(media_buf);
                return Err(VideoError::HwDecode {
                    backend: HwBackend::MediaFoundation,
                    op: "IMFSample::AddBuffer",
                    status: hr,
                });
            }

            // ProcessInput
            let hr = transform_process_input(self.transform, 0, sample, 0);
            com_release(sample);
            com_release(media_buf);
            if hr != S_OK {
                return Err(VideoError::HwDecode {
                    backend: HwBackend::MediaFoundation,
                    op: "ProcessInput",
                    status: hr,
                });
            }

            // ProcessOutput — try to drain one frame
            let mut out_sample: *mut c_void = ptr::null_mut();
            let hr_sample = MFCreateSample(&mut out_sample);
            if hr_sample != S_OK || out_sample.is_null() {
                return Ok(None);
            }

            let mut output_buf = MFT_OUTPUT_DATA_BUFFER {
                stream_id: 0,
                sample: out_sample,
                status: 0,
                events: ptr::null_mut(),
            };
            let mut proc_status: u32 = 0;
            let hr =
                transform_process_output(self.transform, 0, 1, &mut output_buf, &mut proc_status);
            if hr != S_OK {
                com_release(out_sample);
                // MF_E_TRANSFORM_NEED_MORE_INPUT = 0xC00D6D72
                return Ok(None);
            }

            // Would extract NV12 from output sample and convert to RGB here.
            // For now, release and return None — full extraction requires
            // IMFSample::ConvertToContiguousBuffer + NV12→RGB.
            com_release(out_sample);
            Ok(None)
        }
    }

    impl VideoDecoder for MediaFoundationDecoder {
        fn codec(&self) -> VideoCodec {
            self.codec
        }

        fn decode(
            &mut self,
            data: &[u8],
            timestamp_us: u64,
        ) -> Result<Option<DecodedFrame>, VideoError> {
            if let Some(ref mut sw) = self.sw_fallback {
                return sw.decode(data, timestamp_us);
            }
            // Full MFT pipeline: ProcessInput → ProcessOutput
            // SAFETY: (category 1) transform handle validated; COM methods called via vtable.
            unsafe { self.feed_and_drain(data, timestamp_us) }
        }

        fn flush(&mut self) -> Result<Vec<DecodedFrame>, VideoError> {
            if let Some(ref mut sw) = self.sw_fallback {
                return sw.flush();
            }
            Ok(Vec::new())
        }
    }

    impl Drop for MediaFoundationDecoder {
        fn drop(&mut self) {
            if self.initialized {
                // SAFETY: (category 1) COM release + MFShutdown; transform null-checked.
                unsafe {
                    if !self.transform.is_null() {
                        com_release(self.transform);
                    }
                    MFShutdown();
                }
            }
        }
    }

    unsafe impl Send for MediaFoundationDecoder {}
}

// ═══════════════════════════════════════════════════════════════════════════
// Shared NV12 → RGB8 helper (BT.601 limited-range, Q8 fixed-point)
// ═══════════════════════════════════════════════════════════════════════════

/// Convert NV12 (Y plane + interleaved UV plane) to packed RGB8 using BT.601
/// limited-range coefficients with Q8 fixed-point arithmetic.
///
/// This is a platform-independent helper used by VA-API, NVDEC, and
/// MediaFoundation backends after GPU→host readback.
///
/// # Safety
///
/// `y_ptr` must point to at least `y_stride * h` readable bytes.
/// `uv_ptr` must point to at least `uv_stride * (h / 2)` readable bytes.
/// `rgb` must have length >= `w * h * 3`.
#[allow(unsafe_code, unsafe_op_in_unsafe_fn)]
pub unsafe fn nv12_to_rgb8(
    y_ptr: *const u8,
    y_stride: usize,
    uv_ptr: *const u8,
    uv_stride: usize,
    w: usize,
    h: usize,
    rgb: &mut [u8],
) {
    // BT.601 limited range (Y: 16-235, Cb/Cr: 16-240):
    //   R = clip((298*(Y-16) + 409*(Cr-128) + 128) >> 8)
    //   G = clip((298*(Y-16) - 208*(Cr-128) - 100*(Cb-128) + 128) >> 8)
    //   B = clip((298*(Y-16) + 516*(Cb-128) + 128) >> 8)
    for row in 0..h {
        let y_row = y_ptr.add(row * y_stride);
        let uv_row = uv_ptr.add((row / 2) * uv_stride);
        let dst_base = row * w * 3;
        for col in 0..w {
            let y_val = *y_row.add(col) as i32;
            let cb_val = *uv_row.add((col / 2) * 2) as i32;
            let cr_val = *uv_row.add((col / 2) * 2 + 1) as i32;
            let c = 298 * (y_val - 16);
            let r = (c + 409 * (cr_val - 128) + 128) >> 8;
            let g = (c - 208 * (cr_val - 128) - 100 * (cb_val - 128) + 128) >> 8;
            let b = (c + 516 * (cb_val - 128) + 128) >> 8;
            let dst = dst_base + col * 3;
            rgb[dst] = r.clamp(0, 255) as u8;
            rgb[dst + 1] = g.clamp(0, 255) as u8;
            rgb[dst + 2] = b.clamp(0, 255) as u8;
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Auto-dispatch decoder
// ═══════════════════════════════════════════════════════════════════════════

/// Hardware-accelerated video decoder with software fallback for H.264 and HEVC.
///
/// AV1 requires a hardware decoder. Select the experimental software decoder
/// explicitly when needed.
pub struct HwVideoDecoder {
    backend: HwBackend,
    inner: Box<dyn VideoDecoder>,
}

impl HwVideoDecoder {
    /// Create a decoder with automatic backend selection.
    pub fn new(codec: VideoCodec) -> Result<Self, VideoError> {
        #[cfg(all(target_os = "linux", feature = "vaapi", feature = "nvdec"))]
        match nvdec::NvdecDecoder::new_hardware(codec) {
            Ok(decoder) => {
                return Ok(Self {
                    backend: HwBackend::Nvdec,
                    inner: Box::new(decoder),
                });
            }
            Err(err) if codec == VideoCodec::Av1 => return Err(err),
            Err(_) => {}
        }
        let backend = detect_hw_backend();
        if codec == VideoCodec::Av1 && backend != HwBackend::Nvdec {
            return Err(VideoError::UnsupportedCodec { backend, codec });
        }

        let hw_result: Result<Box<dyn VideoDecoder>, VideoError> = match backend {
            #[cfg(all(target_os = "macos", feature = "videotoolbox"))]
            HwBackend::VideoToolbox => videotoolbox::VideoToolboxDecoder::new(codec)
                .map(|d| Box::new(d) as Box<dyn VideoDecoder>),

            #[cfg(all(target_os = "linux", feature = "vaapi"))]
            HwBackend::Vaapi => {
                vaapi::VaapiDecoder::new(codec).map(|d| Box::new(d) as Box<dyn VideoDecoder>)
            }

            #[cfg(feature = "nvdec")]
            HwBackend::Nvdec => nvdec::NvdecDecoder::new_hardware(codec)
                .map(|d| Box::new(d) as Box<dyn VideoDecoder>),

            #[cfg(all(target_os = "windows", feature = "media-foundation"))]
            HwBackend::MediaFoundation => media_foundation::MediaFoundationDecoder::new(codec)
                .map(|d| Box::new(d) as Box<dyn VideoDecoder>),

            _ => Err(VideoError::Unavailable {
                what: "hardware decode backend",
            }),
        };

        match hw_result {
            Ok(decoder) => Ok(HwVideoDecoder {
                backend,
                inner: decoder,
            }),
            Err(err) if codec == VideoCodec::Av1 => Err(err),
            Err(_) => {
                let sw: Box<dyn VideoDecoder> = match codec {
                    VideoCodec::H264 => Box::new(super::h264_decoder::H264Decoder::new()),
                    VideoCodec::H265 => Box::new(super::hevc_decoder::HevcDecoder::new()),
                    _ => {
                        return Err(VideoError::UnsupportedCodec {
                            backend: HwBackend::Software,
                            codec,
                        });
                    }
                };
                Ok(HwVideoDecoder {
                    backend: HwBackend::Software,
                    inner: sw,
                })
            }
        }
    }

    pub const fn backend(&self) -> HwBackend {
        self.backend
    }
    pub fn is_hardware(&self) -> bool {
        self.backend != HwBackend::Software
    }
}

impl VideoDecoder for HwVideoDecoder {
    fn codec(&self) -> VideoCodec {
        self.inner.codec()
    }
    fn decode(&mut self, data: &[u8], ts: u64) -> Result<Option<DecodedFrame>, VideoError> {
        self.inner.decode(data, ts)
    }
    fn flush(&mut self) -> Result<Vec<DecodedFrame>, VideoError> {
        self.inner.flush()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_backend() {
        let backend = detect_hw_backend();
        println!("Detected backend: {backend}");
    }

    #[test]
    fn hw_decoder_fallback_h264() {
        let decoder = HwVideoDecoder::new(VideoCodec::H264).unwrap();
        // Without features, falls back to software
        println!("H264 backend: {}", decoder.backend());
    }

    #[test]
    fn hw_decoder_fallback_hevc() {
        let decoder = HwVideoDecoder::new(VideoCodec::H265).unwrap();
        println!("HEVC backend: {}", decoder.backend());
    }
}
