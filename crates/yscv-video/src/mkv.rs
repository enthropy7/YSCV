//! Minimal Matroska (MKV/WebM) demuxer.
//!
//! Parses EBML structure to extract H.264 and HEVC video tracks from MKV/WebM files.
//! Only video track extraction is supported — audio tracks are skipped.

use crate::VideoError;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// EBML element IDs (subset needed for video extraction)
// ---------------------------------------------------------------------------

const EBML_HEADER: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const SEGMENT_INFO: u32 = 0x1549_A966;
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const TRACK_TYPE: u32 = 0x83;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63A2;
const CLUSTER: u32 = 0x1F43_B675;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const TIMECODE: u32 = 0xE7;

/// Codec type detected from MKV track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MkvCodec {
    H264,
    Hevc,
    Av1,
    Unknown,
}

/// A parsed video frame from an MKV file.
#[derive(Debug)]
pub struct MkvFrame {
    pub data: Vec<u8>,
    pub timestamp_ms: u64,
    pub keyframe: bool,
}

/// Minimal MKV demuxer state.
///
/// Uses streaming design: stores file path + frame index (offset, size, timestamp),
/// reads frame data lazily from disk on `next_frame()`.
pub struct MkvDemuxer {
    /// Full file data (only for files < 512MB; needed for EBML structure traversal).
    data: Vec<u8>,
    codec: MkvCodec,
    codec_private: Vec<u8>,
    video_track: Option<u64>,
    /// Frame index: (data_offset, data_size, timestamp_ms, keyframe).
    frame_index: Vec<(usize, usize, u64, bool)>,
    current_frame: usize,
    /// Audio track info (if any audio track found).
    audio_info: Option<super::audio::AudioTrackInfo>,
}

impl MkvDemuxer {
    /// Open an MKV/WebM file and parse its structure.
    ///
    /// **Warning**: currently reads the entire file into memory.
    /// For files > 256MB, consider using `Mp4VideoReader` instead.
    /// A streaming MKV parser could reduce memory usage for large files.
    pub fn open(path: &std::path::Path) -> Result<Self, VideoError> {
        // Check file size to prevent OOM
        let meta = std::fs::metadata(path).map_err(|e| VideoError::Io {
            op: "stat",
            path: Some(path.to_path_buf()),
            source: Arc::new(e),
        })?;
        if meta.len() > 512 * 1024 * 1024 {
            return Err(VideoError::FileTooLarge {
                path: path.to_path_buf(),
                size: meta.len(),
                limit: 512 * 1024 * 1024,
            });
        }

        let data = std::fs::read(path).map_err(|e| VideoError::Io {
            op: "read",
            path: Some(path.to_path_buf()),
            source: Arc::new(e),
        })?;

        if data.len() < 4 {
            return Err(VideoError::Truncated { what: "MKV file" });
        }

        let mut demuxer = MkvDemuxer {
            data,
            audio_info: None,
            codec: MkvCodec::Unknown,
            codec_private: Vec::new(),
            video_track: None,
            frame_index: Vec::new(),
            current_frame: 0,
        };
        demuxer.parse()?;
        Ok(demuxer)
    }

    /// Detected video codec.
    pub const fn codec(&self) -> MkvCodec {
        self.codec
    }

    /// Codec-specific initialization data (avcC/hvcC box equivalent).
    pub fn codec_private(&self) -> &[u8] {
        &self.codec_private
    }

    /// Total number of video frames found.
    pub const fn frame_count(&self) -> usize {
        self.frame_index.len()
    }

    /// Get the next frame, reading data lazily from the in-memory buffer.
    /// Returns None when exhausted.
    pub fn next_frame(&mut self) -> Option<MkvFrame> {
        if self.current_frame < self.frame_index.len() {
            let (offset, size, ts, kf) = self.frame_index[self.current_frame];
            self.current_frame += 1;
            if offset + size <= self.data.len() {
                Some(MkvFrame {
                    data: self.data[offset..offset + size].to_vec(),
                    timestamp_ms: ts,
                    keyframe: kf,
                })
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Audio track info, if an audio track was found.
    pub const fn audio_info(&self) -> Option<&super::audio::AudioTrackInfo> {
        self.audio_info.as_ref()
    }

    /// Reset to beginning.
    pub const fn seek_start(&mut self) {
        self.current_frame = 0;
    }

    // -----------------------------------------------------------------------
    // EBML parsing
    // -----------------------------------------------------------------------

    fn parse(&mut self) -> Result<(), VideoError> {
        let mut pos = 0;
        let len = self.data.len();
        let mut clusters = Vec::new();

        // Parse EBML header
        if pos + 4 > len {
            return Err(VideoError::Truncated {
                what: "MKV EBML header",
            });
        }

        while pos < len {
            let (id, id_len) = read_ebml_id(&self.data[pos..])?;
            pos += id_len;
            let (size, size_len) = read_ebml_size(&self.data[pos..])?;
            pos += size_len;

            match id {
                EBML_HEADER => {
                    // Skip EBML header content
                    pos += size as usize;
                }
                SEGMENT => {
                    // Parse segment children (don't skip — descend)
                    // The segment contains tracks and clusters
                }
                TRACKS => {
                    self.parse_tracks(pos, size as usize)?;
                    pos += size as usize;
                }
                CLUSTER => {
                    // Track metadata can appear after a cluster.
                    clusters.push((pos, size as usize));
                    pos += size as usize;
                }
                SEGMENT_INFO => {
                    pos += size as usize;
                }
                _ => {
                    // Skip unknown elements
                    if size > 0 && size < u64::MAX {
                        pos += size as usize;
                    }
                }
            }

            if pos > len {
                break;
            }
        }

        for (start, size) in clusters {
            self.parse_cluster(start, size)?;
        }
        Ok(())
    }

    fn parse_tracks(&mut self, start: usize, size: usize) -> Result<(), VideoError> {
        let end = (start + size).min(self.data.len());
        let mut pos = start;

        while pos < end {
            let (id, id_len) = read_ebml_id(&self.data[pos..])?;
            pos += id_len;
            let (el_size, size_len) = read_ebml_size(&self.data[pos..])?;
            pos += size_len;
            let el_end = pos
                .checked_add(el_size as usize)
                .ok_or(VideoError::Malformed {
                    what: "MKV element size (overflows usize)",
                })?;

            if id == TRACK_ENTRY {
                self.parse_track_entry(pos, el_size as usize)?;
            }
            pos = el_end.min(end);
        }
        Ok(())
    }

    fn parse_track_entry(&mut self, start: usize, size: usize) -> Result<(), VideoError> {
        let end = (start + size).min(self.data.len());
        let mut pos = start;
        let mut track_number = 0;
        let mut track_type = 0u64;
        let mut codec_id = String::new();
        let mut codec_private = Vec::new();

        while pos < end {
            let (id, id_len) = read_ebml_id(&self.data[pos..])?;
            pos += id_len;
            let (el_size, size_len) = read_ebml_size(&self.data[pos..])?;
            pos += size_len;
            let el_end = pos
                .checked_add(el_size as usize)
                .ok_or(VideoError::Malformed {
                    what: "MKV element size (overflows usize)",
                })?;
            let el_end = el_end.min(end);

            match id {
                TRACK_NUMBER => {
                    track_number = read_ebml_uint(&self.data[pos..el_end]);
                }
                TRACK_TYPE => {
                    track_type = read_ebml_uint(&self.data[pos..el_end]);
                }
                CODEC_ID => {
                    if let Ok(s) = std::str::from_utf8(&self.data[pos..el_end]) {
                        codec_id = s.to_string();
                    }
                }
                CODEC_PRIVATE => {
                    codec_private = self.data[pos..el_end].to_vec();
                }
                _ => {}
            }
            pos = el_end;
        }

        // Select the first numbered video track and keep its metadata together.
        if track_type == 1 && track_number != 0 && self.video_track.is_none() {
            self.video_track = Some(track_number);
            self.codec = match codec_id.as_str() {
                "V_MPEG4/ISO/AVC" => MkvCodec::H264,
                "V_MPEGH/ISO/HEVC" => MkvCodec::Hevc,
                "V_AV1" => MkvCodec::Av1,
                _ => MkvCodec::Unknown,
            };
            self.codec_private = codec_private;
        }

        // Track type 2 = audio
        if track_type == 2 && self.audio_info.is_none() {
            let audio_codec = super::audio::audio_codec_from_mkv(&codec_id);
            self.audio_info = Some(super::audio::AudioTrackInfo {
                codec: audio_codec,
                sample_rate: 0,
                channels: 0,
                bits_per_sample: 0,
                duration_ms: 0,
                codec_private: Vec::new(),
            });
        }

        Ok(())
    }

    fn parse_cluster(&mut self, start: usize, size: usize) -> Result<(), VideoError> {
        let end = (start + size).min(self.data.len());
        let mut pos = start;
        let mut cluster_timestamp = 0u64;

        while pos < end {
            let (id, id_len) = read_ebml_id(&self.data[pos..])?;
            pos += id_len;
            let (el_size, size_len) = read_ebml_size(&self.data[pos..])?;
            pos += size_len;
            let el_end = pos
                .checked_add(el_size as usize)
                .ok_or(VideoError::Malformed {
                    what: "MKV element size (overflows usize)",
                })?
                .min(end);

            match id {
                TIMECODE => {
                    cluster_timestamp = read_ebml_uint(&self.data[pos..el_end]);
                }
                SIMPLE_BLOCK if pos < el_end => {
                    self.parse_simple_block(pos, el_size as usize, cluster_timestamp);
                }
                SIMPLE_BLOCK => {}
                BLOCK_GROUP => {
                    // Parse Block inside BlockGroup
                    self.parse_block_group(pos, el_size as usize, cluster_timestamp);
                }
                _ => {}
            }
            pos = el_end;
        }
        Ok(())
    }

    fn parse_simple_block(&mut self, start: usize, size: usize, cluster_ts: u64) {
        if size < 4 || start + size > self.data.len() {
            return;
        }
        // SimpleBlock: track_number (vint) + timecode (i16) + flags (u8) + data
        let (track, track_len) = match read_ebml_vint(&self.data[start..start + size]) {
            Ok(v) => v,
            Err(_) => return,
        };
        if self.video_track != Some(track) {
            return;
        }
        let header_start = start + track_len;
        if header_start + 3 > start + size {
            return;
        }
        let block_ts =
            i16::from_be_bytes([self.data[header_start], self.data[header_start + 1]]) as i64;
        let flags = self.data[header_start + 2];
        let keyframe = (flags & 0x80) != 0;
        let data_start = header_start + 3;
        let data_end = start + size;

        if data_start < data_end {
            // Store index only — data read lazily in next_frame()
            self.frame_index.push((
                data_start,
                data_end - data_start,
                (cluster_ts as i64 + block_ts) as u64,
                keyframe,
            ));
        }
    }

    fn parse_block_group(&mut self, start: usize, size: usize, cluster_ts: u64) {
        let end = (start + size).min(self.data.len());
        let mut pos = start;
        while pos < end {
            let (id, id_len) = match read_ebml_id(&self.data[pos..]) {
                Ok(v) => v,
                Err(_) => return,
            };
            pos += id_len;
            let (el_size, size_len) = match read_ebml_size(&self.data[pos..]) {
                Ok(v) => v,
                Err(_) => return,
            };
            pos += size_len;

            if id == BLOCK {
                self.parse_simple_block(pos, el_size as usize, cluster_ts);
            }
            pos += el_size as usize;
        }
    }
}

// ---------------------------------------------------------------------------
// EBML primitives
// ---------------------------------------------------------------------------

/// Read a variable-length EBML element ID. Returns (id, bytes_consumed).
fn read_ebml_id(data: &[u8]) -> Result<(u32, usize), VideoError> {
    if data.is_empty() {
        return Err(VideoError::Truncated {
            what: "MKV EBML ID",
        });
    }
    let first = data[0];
    let (len, mask) = if first & 0x80 != 0 {
        (1, 0x80u32)
    } else if first & 0x40 != 0 {
        (2, 0x4000u32)
    } else if first & 0x20 != 0 {
        (3, 0x20_0000u32)
    } else if first & 0x10 != 0 {
        (4, 0x1000_0000u32)
    } else {
        return Err(VideoError::FieldOutOfRange {
            field: "MKV EBML ID leading byte",
            value: first.into(),
        });
    };
    if data.len() < len {
        return Err(VideoError::Truncated {
            what: "MKV EBML ID",
        });
    }
    let mut id = 0u32;
    for i in 0..len {
        id = (id << 8) | data[i] as u32;
    }
    // Keep the class bits in the ID (MKV IDs include them)
    let _ = mask;
    Ok((id, len))
}

/// Read a variable-length EBML size. Returns (size, bytes_consumed).
fn read_ebml_size(data: &[u8]) -> Result<(u64, usize), VideoError> {
    let (value, len) = read_ebml_vint(data)?;
    let all_ones = (1u64 << (7 * len)) - 1;
    Ok((if value == all_ones { 0 } else { value }, len))
}

fn read_ebml_vint(data: &[u8]) -> Result<(u64, usize), VideoError> {
    if data.is_empty() {
        return Err(VideoError::Truncated {
            what: "MKV EBML size",
        });
    }
    let first = data[0];
    let (len, mask) = if first & 0x80 != 0 {
        (1, 0x7Fu8)
    } else if first & 0x40 != 0 {
        (2, 0x3Fu8)
    } else if first & 0x20 != 0 {
        (3, 0x1Fu8)
    } else if first & 0x10 != 0 {
        (4, 0x0Fu8)
    } else if first & 0x08 != 0 {
        (5, 0x07u8)
    } else if first & 0x04 != 0 {
        (6, 0x03u8)
    } else if first & 0x02 != 0 {
        (7, 0x01u8)
    } else if first & 0x01 != 0 {
        (8, 0x00u8)
    } else {
        return Err(VideoError::FieldOutOfRange {
            field: "MKV EBML size leading byte",
            value: first.into(),
        });
    };
    if data.len() < len {
        return Err(VideoError::Truncated {
            what: "MKV EBML size",
        });
    }
    let mut size = (first & mask) as u64;
    for i in 1..len {
        size = (size << 8) | data[i] as u64;
    }
    Ok((size, len))
}

/// Read a big-endian unsigned integer from EBML data.
fn read_ebml_uint(data: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in data {
        val = (val << 8) | b as u64;
    }
    val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ebml_id_parsing() {
        // 1-byte ID: 0xA3 (SimpleBlock)
        assert_eq!(read_ebml_id(&[0xA3]).unwrap(), (0xA3, 1));
        // 2-byte ID: 0x4286 (EBMLVersion)
        assert_eq!(read_ebml_id(&[0x42, 0x86]).unwrap(), (0x4286, 2));
        // 4-byte ID: 0x1A45DFA3 (EBML)
        assert_eq!(
            read_ebml_id(&[0x1A, 0x45, 0xDF, 0xA3]).unwrap(),
            (0x1A45DFA3, 4)
        );
    }

    #[test]
    fn ebml_size_parsing() {
        // 1-byte size: 0x85 = 5
        assert_eq!(read_ebml_size(&[0x85]).unwrap(), (5, 1));
        // 2-byte size: 0x40 0x05 = 5
        assert_eq!(read_ebml_size(&[0x40, 0x05]).unwrap(), (5, 2));
    }

    #[test]
    fn ebml_uint_parsing() {
        assert_eq!(read_ebml_uint(&[0x01]), 1);
        assert_eq!(read_ebml_uint(&[0x01, 0x00]), 256);
    }

    #[test]
    fn indexes_only_the_selected_video_track() -> Result<(), VideoError> {
        let data = [
            // Cluster before Tracks, with audio on track 1 and video on track 129.
            0x1f, 0x43, 0xb6, 0x75, 0x8f, 0xa3, 0x85, 0x81, 0, 0, 0x80, 0xaa, 0xa3, 0x86, 0x40,
            0x81, 0, 2, 0x80, 0xbb, 0x16, 0x54, 0xae, 0x6b, 0x89, 0xae, 0x87, 0xd7, 0x82, 0, 129,
            0x83, 0x81, 1,
        ];
        let mut reader = MkvDemuxer {
            data: data.to_vec(),
            codec: MkvCodec::Unknown,
            codec_private: Vec::new(),
            video_track: None,
            frame_index: Vec::new(),
            current_frame: 0,
            audio_info: None,
        };
        reader.parse()?;
        assert_eq!(reader.frame_count(), 1);
        let frame = reader.next_frame().expect("video block on track 129");
        assert_eq!(frame.data, [0xbb]);
        assert_eq!(frame.timestamp_ms, 2);
        Ok(())
    }
}
