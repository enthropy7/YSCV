use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use super::codec::VideoDecoder as _;
use super::error::VideoError;
use super::frame::Rgb8Frame;

/// Video container metadata.
#[derive(Debug, Clone)]
pub struct VideoMeta {
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub fps: f32,
    pub properties: FxHashMap<String, String>,
}

/// Reads raw RGB8 frames from a simple uncompressed video file.
///
/// Format: [8 bytes: magic "RCVVIDEO"] [4 bytes: width LE] [4 bytes: height LE] [4 bytes: frame_count LE] [4 bytes: fps as f32 LE bits] [frames: width*height*3 bytes each].
pub struct RawVideoReader {
    pub meta: VideoMeta,
    data: Vec<u8>,
    frame_offset: usize,
    current_frame: u32,
}

const MAGIC: &[u8; 8] = b"RCVVIDEO";

impl RawVideoReader {
    /// Opens a raw video file for reading.
    pub fn open(path: &Path) -> Result<Self, VideoError> {
        let mut file = std::fs::File::open(path).map_err(|e| VideoError::Io {
            op: "open",
            path: Some(path.to_path_buf()),
            source: Arc::new(e),
        })?;
        // Prevent OOM on large files
        let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        if file_size > 2 * 1024 * 1024 * 1024 {
            return Err(VideoError::FileTooLarge {
                path: path.to_path_buf(),
                size: file_size,
                limit: 2 * 1024 * 1024 * 1024,
            });
        }
        let mut data = Vec::new();
        file.read_to_end(&mut data).map_err(|e| VideoError::Io {
            op: "read",
            path: Some(path.to_path_buf()),
            source: Arc::new(e),
        })?;

        if data.len() < 24 || &data[..8] != MAGIC {
            return Err(VideoError::Malformed {
                what: "raw video file header",
            });
        }

        let width = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        let height = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        let frame_count = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        let fps = f32::from_le_bytes([data[20], data[21], data[22], data[23]]);

        Ok(Self {
            meta: VideoMeta {
                width,
                height,
                frame_count,
                fps,
                properties: FxHashMap::default(),
            },
            data,
            frame_offset: 24,
            current_frame: 0,
        })
    }

    /// Reads the next frame, if available.
    pub fn next_frame(&mut self) -> Option<Rgb8Frame> {
        if self.current_frame >= self.meta.frame_count {
            return None;
        }
        let frame_size = (self.meta.width as usize)
            .checked_mul(self.meta.height as usize)
            .and_then(|x| x.checked_mul(3))?;
        let start = self
            .frame_offset
            .checked_add((self.current_frame as usize).checked_mul(frame_size)?)?;
        let end = start + frame_size;
        if end > self.data.len() {
            return None;
        }
        self.current_frame += 1;
        Rgb8Frame::from_bytes(
            self.current_frame as u64 - 1,
            0,
            self.meta.width as usize,
            self.meta.height as usize,
            bytes::Bytes::copy_from_slice(&self.data[start..end]),
        )
        .ok()
    }

    /// Resets to the beginning.
    pub const fn seek_start(&mut self) {
        self.current_frame = 0;
    }

    /// Returns the frame count.
    pub const fn frame_count(&self) -> u32 {
        self.meta.frame_count
    }
}

/// Writes raw RGB8 frames to a simple uncompressed video file.
pub struct RawVideoWriter {
    width: u32,
    height: u32,
    fps: f32,
    frames: Vec<Vec<u8>>,
}

impl RawVideoWriter {
    pub const fn new(width: u32, height: u32, fps: f32) -> Self {
        Self {
            width,
            height,
            fps,
            frames: Vec::new(),
        }
    }

    /// Appends an RGB8 frame (must be width*height*3 bytes).
    pub fn push_frame(&mut self, rgb8_data: &[u8]) -> Result<(), VideoError> {
        let expected = self.width as usize * self.height as usize * 3;
        if rgb8_data.len() != expected {
            return Err(VideoError::RawFrameSizeMismatch {
                expected,
                got: rgb8_data.len(),
            });
        }
        self.frames.push(rgb8_data.to_vec());
        Ok(())
    }

    /// Writes the video to a file.
    pub fn save(&self, path: &Path) -> Result<(), VideoError> {
        let mut file = std::fs::File::create(path).map_err(|e| VideoError::Io {
            op: "create",
            path: Some(path.to_path_buf()),
            source: Arc::new(e),
        })?;

        let wr = |f: &mut std::fs::File, d: &[u8]| -> Result<(), VideoError> {
            f.write_all(d).map_err(|e| VideoError::Io {
                op: "write",
                path: Some(path.to_path_buf()),
                source: Arc::new(e),
            })
        };
        wr(&mut file, MAGIC)?;
        wr(&mut file, &self.width.to_le_bytes())?;
        wr(&mut file, &self.height.to_le_bytes())?;
        wr(&mut file, &(self.frames.len() as u32).to_le_bytes())?;
        wr(&mut file, &self.fps.to_le_bytes())?;

        for frame in &self.frames {
            wr(&mut file, frame)?;
        }

        Ok(())
    }

    pub const fn frame_count(&self) -> usize {
        self.frames.len()
    }
}

/// Image sequence reader: reads numbered image files as a video stream.
///
/// Pattern example: `frames/frame_%04d.png` -> reads `frame_0000.png`, `frame_0001.png`, etc.
pub struct ImageSequenceReader {
    pub width: usize,
    pub height: usize,
    paths: Vec<std::path::PathBuf>,
    current: usize,
}

impl ImageSequenceReader {
    /// Creates a reader from a sorted list of image file paths.
    pub const fn from_paths(paths: Vec<std::path::PathBuf>) -> Self {
        Self {
            width: 0,
            height: 0,
            paths,
            current: 0,
        }
    }

    /// Returns the total number of frames.
    pub const fn frame_count(&self) -> usize {
        self.paths.len()
    }

    /// Resets to the beginning.
    pub const fn seek_start(&mut self) {
        self.current = 0;
    }

    /// Returns the next image path without loading.
    pub fn next_path(&mut self) -> Option<&Path> {
        if self.current >= self.paths.len() {
            return None;
        }
        let path = &self.paths[self.current];
        self.current += 1;
        Some(path)
    }
}

// ---------------------------------------------------------------------------
// MP4 / H.264 Video Reader
// ---------------------------------------------------------------------------

/// Detected video codec in an MP4 container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mp4Codec {
    H264,
    Hevc,
    Av1,
}

/// Reads H.264 or HEVC encoded MP4 video files and decodes frames to RGB8.
///
/// Combines the MP4 box parser, NAL extraction, and the appropriate decoder
/// (H.264 or HEVC) into a single end-to-end reader. The codec is auto-detected
/// from the MP4 sample entry type (avc1/hvc1/hev1).
///
/// ```ignore
/// let mut reader = Mp4VideoReader::open("input.mp4")?;
/// while let Some(frame) = reader.next_frame()? {
///     // frame.rgb8_data is Vec<u8>, frame.width / frame.height
/// }
/// ```
/// Internal decoder — either H.264, HEVC, or hardware-accelerated.
enum Mp4Decoder {
    H264(super::h264_decoder::H264Decoder),
    Hevc(super::hevc_decoder::HevcDecoder),
    Av1(super::av1_decoder::Av1Decoder),
    /// Hardware decoder (VideoToolbox/VAAPI/NVDEC/MediaFoundation).
    Hw(super::hw_decode::HwVideoDecoder),
}

pub struct Mp4VideoReader {
    decoder: Mp4Decoder,
    codec: Mp4Codec,
    /// File handle for lazy sample reading.
    file: Option<std::fs::File>,
    /// Audio track info (if present in MP4).
    audio: Option<super::audio::AudioTrackInfo>,
    /// Parameter set NALs (SPS/PPS/VPS) — small, kept in memory.
    param_nals_h264: Vec<super::codec::NalUnit>,
    param_nals_hevc: Vec<Vec<u8>>,
    av1_config_obus: Vec<u8>,
    /// Sample table: (file_offset, size) per video sample. ~12 bytes per frame.
    sample_table: Vec<(u64, u32)>,
    /// MP4 presentation timestamps, stored in sample (decode) order.
    sample_timestamps: Vec<u64>,
    /// Earliest timestamp at or after each sample, for decoders that output in decode order.
    pending_timestamps: Vec<u64>,
    /// Reconstructed frames waiting for earlier presentation timestamps.
    pending_frames: BTreeMap<(u64, usize), super::codec::DecodedFrame>,
    /// NAL length size from avcC/hvcC (typically 4).
    nal_length_size: usize,
    /// Current sample index.
    current_sample: usize,
    /// Whether parameter sets have been fed to the decoder.
    params_fed: bool,

    /// Parameter set init AU for HW decode (prepended to first sample).
    hw_init_au: Option<Vec<u8>>,
    /// Current HW sample index for streaming decode.
    hw_sample_idx: usize,
    /// Software can restart the stream if the backend fails before any output.
    hw_has_output: bool,
    /// Frames drained from the decoder's display-reorder buffer at end of
    /// stream (B-frame latency), returned one per `next_frame` call.
    flush_queue: std::collections::VecDeque<super::codec::DecodedFrame>,
    /// Whether the end-of-stream flush has been performed.
    flushed: bool,
}

impl Mp4VideoReader {
    /// Open the first video track in an MP4 file containing H.264, HEVC or AV1.
    ///
    /// Reads the track metadata at open and loads individual samples on demand.
    pub fn open(path: &Path) -> Result<Self, VideoError> {
        use std::io::{Read as _, Seek, SeekFrom};

        // Step 1: Read only enough to find moov box (scan box headers, not mdat)
        let mut file = std::fs::File::open(path).map_err(|e| VideoError::Io {
            op: "open",
            path: Some(path.to_path_buf()),
            source: Arc::new(e),
        })?;
        let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);

        // Read moov box: scan for it by reading box headers
        // moov is typically at the start or end of the file, usually < 5MB
        let mut moov_data: Vec<u8> = Vec::new();
        let mut pos = 0u64;
        let mut header_buf = [0u8; 8];

        while pos < file_size {
            file.seek(SeekFrom::Start(pos))
                .map_err(|e| VideoError::Io {
                    op: "seek",
                    path: Some(path.to_path_buf()),
                    source: Arc::new(e),
                })?;
            if file.read_exact(&mut header_buf).is_err() {
                break;
            }
            let box_size =
                u32::from_be_bytes([header_buf[0], header_buf[1], header_buf[2], header_buf[3]])
                    as u64;
            let box_type = &header_buf[4..8];
            let real_size = if box_size == 1 {
                // Extended size
                let mut ext = [0u8; 8];
                let _ = file.read_exact(&mut ext);
                u64::from_be_bytes(ext)
            } else if box_size == 0 {
                file_size - pos
            } else {
                box_size
            };

            if box_type == b"moov" {
                let content_size = (real_size - 8) as usize;
                moov_data.resize(content_size, 0);
                let _ = file.read_exact(&mut moov_data);
                break;
            }
            pos += real_size.max(8);
        }

        if moov_data.is_empty() {
            return Err(VideoError::Missing {
                what: "MP4 moov box",
            });
        }

        // Use the same track for the byte ranges, timing and codec configuration.
        let track = find_video_trak(&moov_data).ok_or(VideoError::Missing {
            what: "MP4 video trak",
        })?;
        let (sample_table, description_index) = build_sample_table(track)?;

        if sample_table.is_empty() {
            return Err(VideoError::Missing {
                what: "MP4 video samples",
            });
        }
        let (detected_codec, config) = video_sample_config(track, description_index)?;
        let sample_timestamps = sample_timestamps(&moov_data, track, sample_table.len());
        let pending_timestamps = if detected_codec == Mp4Codec::Hevc {
            earliest_timestamps(&sample_timestamps)
        } else {
            Vec::new()
        };

        let mut param_nals_h264 = Vec::new();
        let mut param_nals_hevc = Vec::new();
        let mut av1_config = Vec::new();
        let (decoder, nal_length_size) = match detected_codec {
            Mp4Codec::H264 => {
                param_nals_h264 = extract_avcc_nals(config);
                let length = config.get(4).map_or(4, |&byte| usize::from(byte & 3) + 1);
                (
                    Mp4Decoder::H264(super::h264_decoder::H264Decoder::new()),
                    length,
                )
            }
            Mp4Codec::Hevc => {
                param_nals_hevc = extract_hvcc_nals(config);
                let length = config.get(21).map_or(4, |&byte| usize::from(byte & 3) + 1);
                (
                    Mp4Decoder::Hevc(super::hevc_decoder::HevcDecoder::new()),
                    length,
                )
            }
            Mp4Codec::Av1 => {
                if config.first() == Some(&0x81)
                    && let Some(obus) = config.get(4..)
                {
                    av1_config.extend_from_slice(obus);
                }
                (Mp4Decoder::Av1(super::av1_decoder::Av1Decoder::new()), 0)
            }
        };

        // Parse audio track info (if present)
        let audio = find_audio_trak(&moov_data).and_then(parse_mp4_audio_info);

        Ok(Self {
            decoder,
            codec: detected_codec,
            file: Some(file),
            audio,
            param_nals_h264,
            param_nals_hevc,
            av1_config_obus: av1_config,
            sample_table,
            sample_timestamps,
            pending_timestamps,
            pending_frames: BTreeMap::new(),
            nal_length_size,
            current_sample: 0,
            params_fed: false,
            hw_init_au: None,
            hw_sample_idx: 0,
            hw_has_output: false,
            flush_queue: std::collections::VecDeque::new(),
            flushed: false,
        })
    }

    /// Open with hardware decode. H.264 and HEVC can restart in software if
    /// hardware fails before the first frame. AV1 returns the hardware error.
    pub fn open_hw(path: &std::path::Path) -> Result<Self, VideoError> {
        let mut reader = Self::open(path)?;
        let vc = match reader.codec {
            Mp4Codec::H264 => crate::VideoCodec::H264,
            Mp4Codec::Hevc => crate::VideoCodec::H265,
            Mp4Codec::Av1 => crate::VideoCodec::Av1,
        };
        let hw = super::hw_decode::HwVideoDecoder::new(vc)?;
        if hw.is_hardware() {
            // Build parameter set init blob (prepended to first AU only)
            let mut init_au = Vec::new();
            match reader.codec {
                Mp4Codec::H264 => {
                    for nal in &reader.param_nals_h264 {
                        init_au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                        init_au.extend_from_slice(&nal.data);
                    }
                }
                Mp4Codec::Hevc => {
                    for nal in &reader.param_nals_hevc {
                        init_au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                        init_au.extend_from_slice(nal);
                    }
                }
                Mp4Codec::Av1 => {
                    init_au.extend_from_slice(&reader.av1_config_obus);
                }
            }

            // Store init AU for streaming — samples are read one-at-a-time in next_frame
            reader.hw_init_au = Some(init_au);
            if hw.backend() == super::hw_decode::HwBackend::Vaapi && reader.codec == Mp4Codec::H264
            {
                reader.pending_timestamps = earliest_timestamps(&reader.sample_timestamps);
            }
            reader.decoder = Mp4Decoder::Hw(hw);
        }
        Ok(reader)
    }

    /// Which hardware backend is being used (Software if no HW).
    pub const fn hw_backend(&self) -> super::hw_decode::HwBackend {
        match &self.decoder {
            Mp4Decoder::Hw(hw) => hw.backend(),
            _ => super::hw_decode::HwBackend::Software,
        }
    }

    /// Read one sample from file at the given sample_table index.
    fn read_sample(&mut self, idx: usize) -> Result<Vec<u8>, VideoError> {
        use std::io::{Read as _, Seek, SeekFrom};
        let (offset, size) = self.sample_table[idx];
        let file = self.file.as_mut().ok_or(VideoError::Unavailable {
            what: "MP4 file handle (closed)",
        })?;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| VideoError::Io {
                op: "seek",
                path: None,
                source: Arc::new(e),
            })?;
        let mut buf = vec![0u8; size as usize];
        file.read_exact(&mut buf).map_err(|e| VideoError::Io {
            op: "read sample",
            path: None,
            source: Arc::new(e),
        })?;
        Ok(buf)
    }

    /// Decode the next frame. Reads one sample at a time from disk — O(1) memory.
    pub fn next_frame(&mut self) -> Result<Option<super::codec::DecodedFrame>, VideoError> {
        // Recreate the AV1 hardware decoder after a rewind, before feeding data.
        if self.codec == Mp4Codec::Av1
            && matches!(self.decoder, Mp4Decoder::Hw(_))
            && self.hw_sample_idx == 0
            && self.hw_init_au.is_none()
        {
            let hw = super::hw_decode::HwVideoDecoder::new(crate::VideoCodec::Av1)?;
            self.decoder = Mp4Decoder::Hw(hw);
            self.hw_init_au = Some(self.av1_config_obus.clone());
        }
        // HW decode path — streaming: read one sample from disk per call
        if let Mp4Decoder::Hw(ref hw) = self.decoder {
            let can_fallback = self.codec != Mp4Codec::Av1;
            let reorder = hw.backend() == super::hw_decode::HwBackend::Vaapi
                && !self.pending_timestamps.is_empty();
            loop {
                if reorder && let Some(frame) = self.take_ready_frame(self.hw_sample_idx) {
                    self.hw_has_output = true;
                    return Ok(Some(frame));
                }
                let idx = self.hw_sample_idx;
                if idx == self.sample_table.len() {
                    break;
                }
                self.hw_sample_idx += 1;
                let timestamp_us = self.sample_timestamps[idx];

                // Read sample from disk (borrows self.file only)
                let sample_data = self.read_sample(idx)?;
                let mut au = if idx == 0 {
                    self.hw_init_au.take().unwrap_or_default()
                } else {
                    Vec::new()
                };

                if self.codec == Mp4Codec::Av1 {
                    au.extend_from_slice(&sample_data);
                } else {
                    for nal_data in parse_length_prefixed_nals(&sample_data, self.nal_length_size) {
                        au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
                        au.extend_from_slice(&nal_data);
                    }
                }
                if !au.is_empty()
                    && let Mp4Decoder::Hw(ref mut hw) = self.decoder
                {
                    match hw.decode(&au, timestamp_us) {
                        Ok(Some(frame)) if reorder => self.queue_frame(frame, idx)?,
                        Ok(Some(frame)) => {
                            self.hw_has_output = true;
                            return Ok(Some(frame));
                        }
                        Ok(None) => {}
                        Err(_) if can_fallback && !self.hw_has_output => {
                            self.seek_start();
                            return self.next_frame();
                        }
                        Err(err) => return Err(err),
                    }
                }
            }
            if !self.flushed
                && let Mp4Decoder::Hw(ref mut hw) = self.decoder
            {
                self.flushed = true;
                match hw.flush() {
                    Ok(frames) if !frames.is_empty() => self.flush_queue.extend(frames),
                    Ok(_) | Err(_) if can_fallback && !self.hw_has_output => {
                        self.seek_start();
                        return self.next_frame();
                    }
                    Ok(_) if !can_fallback && !self.hw_has_output && self.hw_sample_idx > 0 => {
                        return Err(VideoError::Missing {
                            what: "AV1 hardware frame",
                        });
                    }
                    Ok(_) => {}
                    Err(err) => return Err(err),
                }
            }
            return Ok(self.flush_queue.pop_front());
        }

        // Feed parameter sets first (once)
        if !self.params_fed {
            self.params_fed = true;
            match self.codec {
                Mp4Codec::H264 => {
                    let Mp4Decoder::H264(ref mut dec) = self.decoder else {
                        return Ok(None);
                    };
                    for nal in &self.param_nals_h264 {
                        let _ = dec.process_nal(nal);
                    }
                }
                Mp4Codec::Hevc => {
                    let Mp4Decoder::Hevc(ref mut dec) = self.decoder else {
                        return Ok(None);
                    };
                    for nal in &self.param_nals_hevc {
                        let _ = dec.decode_nal(nal);
                    }
                }
                Mp4Codec::Av1 => {
                    if let Mp4Decoder::Av1(ref mut decoder) = self.decoder {
                        decoder.decode_obu(&self.av1_config_obus, 0)?;
                    }
                }
            }
        }

        // AV1 SW decode path — OBU-based, not NAL-based
        if self.codec == Mp4Codec::Av1 {
            while self.current_sample < self.sample_table.len() {
                let idx = self.current_sample;
                let sample_data = self.read_sample(idx)?;
                self.current_sample += 1;

                let Mp4Decoder::Av1(ref mut dec) = self.decoder else {
                    return Ok(None);
                };
                if let Some(frame) = dec.decode_obu(&sample_data, self.sample_timestamps[idx])? {
                    return Ok(Some(frame));
                }
            }
            return Ok(None);
        }

        if self.codec == Mp4Codec::Hevc {
            return self.next_hevc_frame();
        }

        // Streaming: read one sample at a time from file
        while self.current_sample < self.sample_table.len() {
            let idx = self.current_sample;
            let sample_data = self.read_sample(idx)?;
            self.current_sample += 1;
            let timestamp_us = self.sample_timestamps[idx];

            // Parse NALs from this sample and feed to decoder
            let nals = parse_length_prefixed_nals(&sample_data, self.nal_length_size);
            for nal_data in nals {
                if nal_data.is_empty() {
                    continue;
                }
                let Mp4Decoder::H264(ref mut dec) = self.decoder else {
                    continue;
                };
                let header = nal_data[0];
                let nal = super::codec::NalUnit {
                    nal_type: super::codec::NalUnitType::from_byte(header),
                    nal_ref_idc: (header >> 5) & 3,
                    data: nal_data,
                };
                if let Some(frame) = dec.process_nal_at(&nal, timestamp_us)? {
                    return Ok(Some(frame));
                }
            }
        }

        // End of samples: drain the H.264 decoder's display-reorder buffer
        // (trailing B-frames held for display order), one frame per call.
        if !self.flushed {
            self.flushed = true;
            if let Mp4Decoder::H264(ref mut dec) = self.decoder {
                use super::codec::VideoDecoder;
                self.flush_queue.extend(dec.flush().unwrap_or_default());
            }
        }
        Ok(self.flush_queue.pop_front())
    }

    fn next_hevc_frame(&mut self) -> Result<Option<super::codec::DecodedFrame>, VideoError> {
        loop {
            if let Some(frame) = self.take_ready_frame(self.current_sample) {
                return Ok(Some(frame));
            }
            let index = self.current_sample;
            if index == self.sample_table.len() {
                return Ok(None);
            }
            let sample = self.read_sample(index)?;
            self.current_sample += 1;
            let Mp4Decoder::Hevc(ref mut decoder) = self.decoder else {
                return Ok(None);
            };
            let nals = parse_length_prefixed_nals(&sample, self.nal_length_size);
            if let Some(mut frame) = decoder.decode_access_unit(&nals)? {
                frame.timestamp_us = self.sample_timestamps[index];
                if self.pending_timestamps.is_empty() {
                    return Ok(Some(frame));
                }
                self.queue_frame(frame, index)?;
            }
        }
    }

    fn take_ready_frame(&mut self, next_sample: usize) -> Option<super::codec::DecodedFrame> {
        let (&(timestamp, _), _) = self.pending_frames.first_key_value()?;
        if self
            .pending_timestamps
            .get(next_sample)
            .is_some_and(|&earliest| timestamp > earliest)
        {
            return None;
        }
        self.pending_frames.pop_first().map(|(_, frame)| frame)
    }

    fn queue_frame(
        &mut self,
        frame: super::codec::DecodedFrame,
        index: usize,
    ) -> Result<(), VideoError> {
        // H.264 and HEVC bound the decoded picture buffer at 16 frames.
        if self.pending_frames.len() >= 16 {
            return Err(VideoError::Malformed {
                what: "MP4 video presentation order",
            });
        }
        self.pending_frames
            .insert((frame.timestamp_us, index), frame);
        Ok(())
    }

    /// Decode the next frame in luma-only mode (skip RGB conversion entirely).
    /// Fair comparison with ffmpeg `-f null` which also skips color conversion.
    pub fn next_frame_luma_only(
        &mut self,
    ) -> Result<Option<super::codec::DecodedFrame>, VideoError> {
        // Enable skip_rgb on the software decoders
        if let Mp4Decoder::Hevc(ref mut dec) = self.decoder {
            dec.skip_rgb = true;
        }
        if let Mp4Decoder::H264(ref mut dec) = self.decoder {
            dec.skip_rgb = true;
        }
        self.next_frame()
    }

    /// Reset to the beginning (re-decode from first sample).
    pub fn seek_start(&mut self) {
        self.current_sample = 0;
        self.hw_sample_idx = 0;
        self.hw_has_output = false;
        self.params_fed = false;
        self.flushed = false;
        self.flush_queue.clear();
        self.pending_frames.clear();
        if self.codec == Mp4Codec::Av1 && matches!(self.decoder, Mp4Decoder::Hw(_)) {
            self.hw_init_au = None;
            return;
        }
        match self.codec {
            Mp4Codec::H264 => {
                self.decoder = Mp4Decoder::H264(super::h264_decoder::H264Decoder::new());
            }
            Mp4Codec::Hevc => {
                self.decoder = Mp4Decoder::Hevc(super::hevc_decoder::HevcDecoder::new());
            }
            Mp4Codec::Av1 => {
                self.decoder = Mp4Decoder::Av1(super::av1_decoder::Av1Decoder::new());
            }
        }
    }

    /// Total number of video samples (approximately = frame count).
    pub const fn nal_count(&self) -> usize {
        self.sample_table.len()
    }

    /// Returns the detected video codec.
    pub const fn codec(&self) -> super::codec::VideoCodec {
        match self.codec {
            Mp4Codec::H264 => super::codec::VideoCodec::H264,
            Mp4Codec::Hevc => super::codec::VideoCodec::H265,
            Mp4Codec::Av1 => super::codec::VideoCodec::Av1,
        }
    }

    /// Audio track info, if the MP4 contains an audio track.
    pub const fn audio_info(&self) -> Option<&super::audio::AudioTrackInfo> {
        self.audio.as_ref()
    }
}

// ---------------------------------------------------------------------------
// MP4 sample table parsing (stbl/stco/stsz/stsc)
// ---------------------------------------------------------------------------

/// Find a box by tag scanning raw data (recursive search within moov).
fn find_box_data<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let mut i = 0;
    while i + 8 <= data.len() {
        let sz = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
        if sz < 8 || i + sz > data.len() {
            break;
        }
        if &data[i + 4..i + 8] == tag {
            return Some(&data[i + 8..i + sz]);
        }
        // Recurse into container boxes
        let box_tag = &data[i + 4..i + 8];
        if matches!(box_tag, b"trak" | b"mdia" | b"minf" | b"stbl" | b"edts")
            && let Some(found) = find_box_data(&data[i + 8..i + sz], tag)
        {
            return Some(found);
        }
        i += sz;
    }
    None
}

/// Find the video trak in moov data (contains 'vmhd' in minf).
fn find_video_trak(moov_data: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    while i + 8 <= moov_data.len() {
        let sz = u32::from_be_bytes([
            moov_data[i],
            moov_data[i + 1],
            moov_data[i + 2],
            moov_data[i + 3],
        ]) as usize;
        if sz < 8 || i + sz > moov_data.len() {
            break;
        }
        if &moov_data[i + 4..i + 8] == b"trak" {
            let trak_data = &moov_data[i + 8..i + sz];
            // Check if this trak has a vmhd (video media header) — means it's video
            if find_box_data(trak_data, b"vmhd").is_some() {
                return Some(trak_data);
            }
        }
        i += sz;
    }
    None
}

fn timescale(header: &[u8]) -> Option<u32> {
    let offset = match header.first()? {
        0 => 12,
        1 => 20,
        _ => return None,
    };
    let scale = u32::from_be_bytes(header.get(offset..offset + 4)?.try_into().ok()?);
    (scale != 0).then_some(scale)
}

fn timing_runs(data: &[u8]) -> impl Iterator<Item = (usize, [u8; 4])> + '_ {
    let entries = data.get(4..8).and_then(|b| b.try_into().ok());
    data.get(8..)
        .unwrap_or_default()
        .as_chunks::<8>()
        .0
        .iter()
        .take(entries.map_or(0, u32::from_be_bytes) as usize)
        .map(|b| {
            let count = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize;
            (count, [b[4], b[5], b[6], b[7]])
        })
}

fn earliest_timestamps(timestamps: &[u64]) -> Vec<u64> {
    if timestamps.is_sorted() {
        return Vec::new();
    }
    let mut pending = timestamps.to_vec();
    let mut earliest = u64::MAX;
    for timestamp in pending.iter_mut().rev() {
        earliest = earliest.min(*timestamp);
        *timestamp = earliest;
    }
    pending
}

fn sample_timestamps(moov: &[u8], track: &[u8], count: usize) -> Vec<u64> {
    let Some(scale) = find_box_data(track, b"mdhd").and_then(timescale) else {
        return vec![0; count];
    };
    let mut pts = vec![0i128; count];
    let mut dts = 0i128;
    let mut sample = 0;
    for (run, delta) in timing_runs(find_box_data(track, b"stts").unwrap_or_default()) {
        let take = run.min(count - sample);
        for pts in &mut pts[sample..sample + take] {
            *pts = dts;
            dts += i128::from(u32::from_be_bytes(delta));
        }
        sample += take;
    }
    if let Some(ctts) = find_box_data(track, b"ctts") {
        let mut sample = 0;
        for (run, offset) in timing_runs(ctts) {
            let offset = if ctts.first() == Some(&1) {
                i128::from(i32::from_be_bytes(offset))
            } else {
                i128::from(u32::from_be_bytes(offset))
            };
            let take = run.min(count - sample);
            for pts in &mut pts[sample..sample + take] {
                *pts += offset;
            }
            sample += take;
        }
    }

    // The usual edit list skips composition delay and may precede the media
    // edit with an empty edit (used to delay the track on the movie timeline).
    let mut media_origin = 0i128;
    let mut lead_us = 0i128;
    if let Some(edits) = find_box_data(track, b"elst") {
        let movie_scale = find_box_data(moov, b"mvhd").and_then(timescale);
        let entries = edits.get(4..8).and_then(|b| b.try_into().ok());
        let size = if edits.first() == Some(&1) { 20 } else { 12 };
        for edit in edits
            .get(8..)
            .unwrap_or_default()
            .chunks_exact(size)
            .take(entries.map_or(0, u32::from_be_bytes) as usize)
        {
            let (duration, media_time) = if size == 20 {
                let duration = u64::from_be_bytes(edit[..8].try_into().unwrap_or_default());
                let media_time = i64::from_be_bytes(edit[8..16].try_into().unwrap_or_default());
                (duration, media_time)
            } else {
                let duration = u32::from_be_bytes(edit[..4].try_into().unwrap_or_default());
                let media_time = i32::from_be_bytes(edit[4..8].try_into().unwrap_or_default());
                (u64::from(duration), i64::from(media_time))
            };
            if media_time >= 0 {
                media_origin = i128::from(media_time);
                break;
            }
            if let Some(movie_scale) = movie_scale {
                lead_us += i128::from(duration) * 1_000_000 / i128::from(movie_scale);
            }
        }
    }

    pts.into_iter()
        .map(|pts| {
            let us = (pts - media_origin) * 1_000_000 / i128::from(scale) + lead_us;
            u64::try_from(us.max(0)).unwrap_or(u64::MAX)
        })
        .collect()
}

/// Find the first audio trak in a moov box (looks for smhd = Sound Media Header).
fn find_audio_trak(moov_data: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    while i + 8 <= moov_data.len() {
        let sz = u32::from_be_bytes([
            moov_data[i],
            moov_data[i + 1],
            moov_data[i + 2],
            moov_data[i + 3],
        ]) as usize;
        if sz < 8 || i + sz > moov_data.len() {
            break;
        }
        if &moov_data[i + 4..i + 8] == b"trak" {
            let trak_data = &moov_data[i + 8..i + sz];
            if find_box_data(trak_data, b"smhd").is_some() {
                return Some(trak_data);
            }
        }
        i += sz;
    }
    None
}

/// Parse audio info from an audio trak's stsd box (mp4a → esds).
fn parse_mp4_audio_info(trak_data: &[u8]) -> Option<super::audio::AudioTrackInfo> {
    let stsd = find_box_data(trak_data, b"stsd")?;
    // stsd: version(1) + flags(3) + entry_count(4) + entries...
    if stsd.len() < 8 {
        return None;
    }
    let entry_data = &stsd[8..];

    // Scan for mp4a/alac/Opus codec box
    let mut codec = super::audio::AudioCodec::Unknown;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;

    for i in 0..entry_data.len().saturating_sub(32) {
        let tag = &entry_data[i..i + 4];
        if tag == b"mp4a" || tag == b"alac" || tag == b"Opus" || tag == b"fLaC" {
            codec = super::audio::audio_codec_from_mp4(tag.try_into().unwrap_or(&[0; 4]));
            // AudioSampleEntry layout AFTER the 4-byte codec tag:
            // +0:  reserved(6)
            // +6:  data_ref_index(2)
            // +8:  reserved(8)
            // +16: channel_count(2)
            // +18: sample_size(2)
            // +20: compression_id(2)
            // +22: packet_size(2)
            // +24: sample_rate(4, 16.16 fixed-point)
            let base = i + 4; // skip tag
            if base + 28 <= entry_data.len() {
                channels = u16::from_be_bytes([entry_data[base + 16], entry_data[base + 17]]);
                let sr_fixed = u32::from_be_bytes([
                    entry_data[base + 24],
                    entry_data[base + 25],
                    entry_data[base + 26],
                    entry_data[base + 27],
                ]);
                sample_rate = sr_fixed >> 16;
            }
            break;
        }
    }

    if codec == super::audio::AudioCodec::Unknown {
        return None;
    }

    Some(super::audio::AudioTrackInfo {
        codec,
        sample_rate,
        channels,
        bits_per_sample: 0,
        duration_ms: 0,
        codec_private: Vec::new(),
    })
}

fn video_sample_config(track: &[u8], index: u32) -> Result<(Mp4Codec, &[u8]), VideoError> {
    let descriptions = find_box_data(track, b"stsd")
        .and_then(|data| data.get(8..))
        .ok_or(VideoError::Missing {
            what: "MP4 video sample descriptions",
        })?;
    let entry = super::codec::parse_mp4_boxes(descriptions)?
        .into_iter()
        .nth(index.checked_sub(1).ok_or(VideoError::Malformed {
            what: "MP4 video sample description index",
        })? as usize)
        .ok_or(VideoError::Missing {
            what: "MP4 video sample description",
        })?;
    let (codec, tag) = match &entry.box_type {
        b"avc1" | b"avc2" | b"avc3" | b"avc4" => (Mp4Codec::H264, b"avcC"),
        b"hvc1" | b"hev1" => (Mp4Codec::Hevc, b"hvcC"),
        b"av01" => (Mp4Codec::Av1, b"av1C"),
        _ => {
            return Err(VideoError::Unavailable {
                what: "MP4 video sample codec",
            });
        }
    };
    // VisualSampleEntry fields precede the codec configuration boxes.
    let children = descriptions
        .get(entry.offset as usize..)
        .and_then(|data| {
            data.get(usize::from(entry.header_size) + 78..usize::try_from(entry.size).ok()?)
        })
        .ok_or(VideoError::Truncated {
            what: "MP4 visual sample entry",
        })?;
    Ok((codec, find_box_data(children, tag).unwrap_or_default()))
}

#[cfg(test)]
#[test]
fn codec_configuration_uses_the_selected_video_description() -> Result<(), VideoError> {
    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        [&((body.len() + 8) as u32).to_be_bytes()[..], &tag[..], body].concat()
    }

    let av1 = [0x81, 0, 0, 0, 0x0a, 0x02, 0x34, 0x56];
    let avc = [1, 66, 0, 30, 0xff];
    let av1_box = mp4_box(b"av1C", &av1);
    let avc_box = mp4_box(b"avcC", &avc);
    let first = mp4_box(b"avc1", &[&[0; 78][..], &avc_box].concat());
    let second = mp4_box(b"av01", &[&[0; 78][..], &av1_box].concat());
    let descriptions = mp4_box(
        b"stsd",
        &[&[0, 0, 0, 0, 0, 0, 0, 2][..], &first, &second].concat(),
    );
    let table = mp4_box(b"stbl", &descriptions);
    let media_info = mp4_box(b"minf", &[&mp4_box(b"vmhd", &[])[..], &table].concat());
    let track = mp4_box(b"mdia", &media_info);
    assert_eq!(video_sample_config(&track, 1)?, (Mp4Codec::H264, &avc[..]));
    assert_eq!(video_sample_config(&track, 2)?, (Mp4Codec::Av1, &av1[..]));
    assert!(video_sample_config(&track, 3).is_err());

    let short_entry = mp4_box(b"avc1", &[0; 77]);
    let descriptions = mp4_box(
        b"stsd",
        &[&[0, 0, 0, 0, 0, 0, 0, 1][..], &short_entry].concat(),
    );
    assert!(matches!(
        video_sample_config(&descriptions, 1),
        Err(VideoError::Truncated { .. })
    ));
    Ok(())
}

/// Parse stco (chunk offset) box → list of absolute file offsets.
fn parse_stco(box_data: &[u8]) -> Vec<u64> {
    if box_data.len() < 8 {
        return Vec::new();
    }
    // version(1) + flags(3) + entry_count(4)
    let count = u32::from_be_bytes([box_data[4], box_data[5], box_data[6], box_data[7]]) as usize;
    let mut offsets = Vec::with_capacity(count);
    for j in 0..count {
        let pos = 8 + j * 4;
        if pos + 4 > box_data.len() {
            break;
        }
        offsets.push(u32::from_be_bytes([
            box_data[pos],
            box_data[pos + 1],
            box_data[pos + 2],
            box_data[pos + 3],
        ]) as u64);
    }
    offsets
}

/// Parse co64 (64-bit chunk offset) box.
fn parse_co64(box_data: &[u8]) -> Vec<u64> {
    if box_data.len() < 8 {
        return Vec::new();
    }
    let count = u32::from_be_bytes([box_data[4], box_data[5], box_data[6], box_data[7]]) as usize;
    let mut offsets = Vec::with_capacity(count);
    for j in 0..count {
        let pos = 8 + j * 8;
        if pos + 8 > box_data.len() {
            break;
        }
        offsets.push(u64::from_be_bytes([
            box_data[pos],
            box_data[pos + 1],
            box_data[pos + 2],
            box_data[pos + 3],
            box_data[pos + 4],
            box_data[pos + 5],
            box_data[pos + 6],
            box_data[pos + 7],
        ]));
    }
    offsets
}

/// Parse stsz (sample size) box → list of per-sample sizes.
fn parse_stsz(box_data: &[u8]) -> Vec<u32> {
    if box_data.len() < 12 {
        return Vec::new();
    }
    let default_size = u32::from_be_bytes([box_data[4], box_data[5], box_data[6], box_data[7]]);
    let count = u32::from_be_bytes([box_data[8], box_data[9], box_data[10], box_data[11]]) as usize;
    if default_size > 0 {
        return vec![default_size; count];
    }
    let mut sizes = Vec::with_capacity(count);
    for j in 0..count {
        let pos = 12 + j * 4;
        if pos + 4 > box_data.len() {
            break;
        }
        sizes.push(u32::from_be_bytes([
            box_data[pos],
            box_data[pos + 1],
            box_data[pos + 2],
            box_data[pos + 3],
        ]));
    }
    sizes
}

/// Parse stsc (sample-to-chunk) box → entries of (first_chunk, samples_per_chunk, sdi).
fn parse_stsc(box_data: &[u8]) -> Vec<(u32, u32, u32)> {
    if box_data.len() < 8 {
        return Vec::new();
    }
    let count = u32::from_be_bytes([box_data[4], box_data[5], box_data[6], box_data[7]]) as usize;
    let mut entries = Vec::with_capacity(count);
    for j in 0..count {
        let pos = 8 + j * 12;
        if pos + 12 > box_data.len() {
            break;
        }
        let first_chunk = u32::from_be_bytes([
            box_data[pos],
            box_data[pos + 1],
            box_data[pos + 2],
            box_data[pos + 3],
        ]);
        let spc = u32::from_be_bytes([
            box_data[pos + 4],
            box_data[pos + 5],
            box_data[pos + 6],
            box_data[pos + 7],
        ]);
        let sdi = u32::from_be_bytes([
            box_data[pos + 8],
            box_data[pos + 9],
            box_data[pos + 10],
            box_data[pos + 11],
        ]);
        entries.push((first_chunk, spc, sdi));
    }
    entries
}

/// Build the byte ranges and sample description of one video track.
fn build_sample_table(video_trak: &[u8]) -> Result<(Vec<(u64, u32)>, u32), VideoError> {
    let chunk_offsets = if let Some(co64_data) = find_box_data(video_trak, b"co64") {
        parse_co64(co64_data)
    } else if let Some(stco_data) = find_box_data(video_trak, b"stco") {
        parse_stco(stco_data)
    } else {
        return Err(VideoError::Missing {
            what: "MP4 stco/co64 box",
        });
    };

    let sample_sizes = if let Some(stsz_data) = find_box_data(video_trak, b"stsz") {
        parse_stsz(stsz_data)
    } else {
        return Err(VideoError::Missing {
            what: "MP4 stsz box",
        });
    };

    let stsc_entries = if let Some(stsc_data) = find_box_data(video_trak, b"stsc") {
        parse_stsc(stsc_data)
    } else {
        vec![(1, 1, 1)]
    };

    let mut table = Vec::with_capacity(sample_sizes.len());
    let mut sample_idx = 0;
    let mut description_index = None;

    for (chunk_idx, mut offset) in chunk_offsets.into_iter().enumerate() {
        if sample_idx == sample_sizes.len() {
            break;
        }
        let chunk_num = chunk_idx as u32 + 1;
        let (_, samples_in_chunk, description) = stsc_entries
            .iter()
            .rev()
            .find(|&&(first, _, _)| chunk_num >= first)
            .copied()
            .unwrap_or((1, 1, 1));
        if samples_in_chunk == 0 {
            continue;
        }
        if *description_index.get_or_insert(description) != description {
            return Err(VideoError::Unavailable {
                what: "MP4 video track with changing sample descriptions",
            });
        }
        for &size in sample_sizes
            .iter()
            .skip(sample_idx)
            .take(samples_in_chunk as usize)
        {
            table.push((offset, size));
            offset += u64::from(size);
            sample_idx += 1;
        }
    }
    Ok((table, description_index.unwrap_or(1)))
}

/// Parse length-prefixed NAL units from a single sample.
fn parse_length_prefixed_nals(sample: &[u8], nal_length_size: usize) -> Vec<Vec<u8>> {
    let mut nals = Vec::new();
    let mut pos = 0;
    while pos + nal_length_size <= sample.len() {
        let nal_len = match nal_length_size {
            1 => sample[pos] as usize,
            2 => u16::from_be_bytes([sample[pos], sample[pos + 1]]) as usize,
            4 => u32::from_be_bytes([
                sample[pos],
                sample[pos + 1],
                sample[pos + 2],
                sample[pos + 3],
            ]) as usize,
            _ => break,
        };
        pos += nal_length_size;
        if nal_len == 0 || pos + nal_len > sample.len() {
            break;
        }
        nals.push(sample[pos..pos + nal_len].to_vec());
        pos += nal_len;
    }
    nals
}

#[cfg(test)]
#[test]
fn hevc_annex_b_keeps_independent_slices_together() -> Result<(), VideoError> {
    use super::codec::VideoDecoder;
    use super::hevc_decoder::HevcDecoder;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/hevc/main10_pb_three_slices_wpp_320x238.mp4");
    let mut mp4 = Mp4VideoReader::open(&path)?;
    let mut expected = std::collections::BTreeMap::new();
    while let Some(frame) = mp4.next_frame()? {
        expected.insert(frame.timestamp_us, frame.rgb8_data);
    }

    let mut stream = Vec::new();
    for nal in &mp4.param_nals_hevc {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(nal);
    }
    let mut start = 0;
    let mut decoder = HevcDecoder::new();
    let mut last_rgb = Vec::new();
    for index in 0..mp4.sample_table.len() {
        let sample = mp4.read_sample(index)?;
        for nal in parse_length_prefixed_nals(&sample, mp4.nal_length_size) {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&nal);
        }
        let timestamp = mp4.sample_timestamps[index];
        let frame = decoder
            .decode(&stream[start..], timestamp)?
            .ok_or(VideoError::Missing {
                what: "HEVC Annex B picture",
            })?;
        assert_eq!(frame.timestamp_us, timestamp);
        assert_eq!(
            expected.remove(&timestamp).as_deref(),
            Some(frame.rgb8_data.as_slice())
        );
        last_rgb = frame.rgb8_data;
        start = stream.len();
    }
    assert!(expected.is_empty());
    let last = HevcDecoder::new().decode(&stream, 0)?;
    assert_eq!(last.map(|frame| frame.rgb8_data), Some(last_rgb));
    Ok(())
}

fn read_config_nal<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]> {
    let (len, rest) = input.split_first_chunk::<2>()?;
    let (nal, tail) = rest.split_at_checked(usize::from(u16::from_be_bytes(*len)))?;
    *input = tail;
    (!nal.is_empty()).then_some(nal)
}

/// Extract parameter NALs from an HEVC decoder configuration record.
fn extract_hvcc_nals(config: &[u8]) -> Vec<Vec<u8>> {
    let mut nals = Vec::new();
    let Some((&array_count, mut data)) = config.get(22..).and_then(<[u8]>::split_first) else {
        return nals;
    };
    for _ in 0..array_count {
        let Some((header, rest)) = data.split_first_chunk::<3>() else {
            break;
        };
        data = rest;
        let count = u16::from_be_bytes([header[1], header[2]]);
        for _ in 0..count {
            let Some(nal) = read_config_nal(&mut data) else {
                return nals;
            };
            nals.push(nal.to_vec());
        }
    }
    nals
}

/// Extract SPS and PPS NAL units from an AVC decoder configuration record.
pub(crate) fn extract_avcc_nals(config: &[u8]) -> Vec<super::codec::NalUnit> {
    use super::codec::{NalUnit, NalUnitType};

    let mut nals = Vec::new();
    let Some(mut data) = config.get(5..) else {
        return nals;
    };
    for (nal_type, count_mask) in [(NalUnitType::Sps, 0x1f), (NalUnitType::Pps, 0xff)] {
        let Some((&count, rest)) = data.split_first() else {
            break;
        };
        data = rest;
        for _ in 0..(count & count_mask) {
            let Some(nal) = read_config_nal(&mut data) else {
                return nals;
            };
            nals.push(NalUnit {
                nal_type,
                nal_ref_idc: (nal[0] >> 5) & 3,
                data: nal.to_vec(),
            });
        }
    }
    nals
}
