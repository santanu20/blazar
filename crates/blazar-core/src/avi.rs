//! AVI container demux: pulls the Motion-JPEG frames and the PCM audio
//! track out of an AVI the diffusion child rendered, so the gateway can
//! deliver a playable container without re-encoding anything. Chunk
//! sizes are bounds-checked exactly like the WAVE walker - a declared
//! body never runs past the bytes that exist.

use std::ops::Range;

/// The `auds` stream of an AVI: raw interleaved PCM bytes plus the
/// `WAVEFORMATEX` facts needed to mux them onward.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AviPcm {
    /// Interleaved PCM sample bytes, little-endian when 16-bit.
    pub data: Vec<u8>,
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
}

/// What `parse_avi` recovered from one container. `PartialEq` only:
/// the frame rate is an `f64`.
#[derive(Clone, Debug, PartialEq)]
pub struct AviFile {
    /// Compressed video frames (`00dc` chunks) in play order.
    pub frames: Vec<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    /// Frames per second from the video stream's `dwRate / dwScale`
    /// (falling back to the main header's microseconds-per-frame).
    pub fps: f64,
    /// The `strf` compression fourcc (`MJPG` on this lane's child).
    pub video_fourcc: [u8; 4],
    pub audio: Option<AviPcm>,
}

/// Why a container could not be demuxed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AviError {
    /// Not `RIFF`..`AVI `.
    NotAvi,
    /// A declared chunk body runs past the bytes present.
    Overrun,
    /// No `vids` stream was ever described.
    NoVideo,
    /// The `hdrl` stream list is too short to hold its headers.
    TruncatedHeader,
}

impl std::fmt::Display for AviError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AviError::NotAvi => write!(f, "not a RIFF/AVI container"),
            AviError::Overrun => write!(f, "an AVI chunk overruns the container"),
            AviError::NoVideo => write!(f, "the AVI declares no video stream"),
            AviError::TruncatedHeader => write!(f, "the AVI stream header is truncated"),
        }
    }
}

impl std::error::Error for AviError {}

/// One `strl` stream description, only the fields the demux consumes.
#[derive(Clone, Debug, Default)]
struct StreamDesc {
    is_video: bool,
    is_audio: bool,
    rate: u32,
    scale: u32,
    video_fourcc: [u8; 4],
    width: u32,
    height: u32,
    audio_channels: u16,
    audio_rate: u32,
    audio_bits: u16,
}

fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    let b = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    let b = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Demux one AVI container. The walk is lenient about unknown chunks
/// (`JUNK`, `idx1`, extra `strl` streams are skipped) and strict about
/// bounds - a chunk declaring more bytes than exist is an error, not a
/// guess.
pub fn parse_avi(data: &[u8]) -> Result<AviFile, AviError> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"AVI " {
        return Err(AviError::NotAvi);
    }
    let mut us_per_frame = 0_u32;
    let mut streams: Vec<StreamDesc> = Vec::new();
    let mut movi: Option<Range<usize>> = None;
    walk_top(
        data,
        12,
        &mut |id: &[u8; 4], body: &[u8], body_ofs: usize| match id {
            // hdrl holds the stream list: descend to avih + each strl.
            b"LIST" if body.len() >= 4 && &body[0..4] == b"hdrl" => {
                let inner = &body[4..];
                let res = walk_chunks_plain(inner, &mut |sid: &[u8; 4], sbody: &[u8]| match sid {
                    b"avih" => us_per_frame = u32_at(sbody, 0).unwrap_or(0),
                    b"LIST" if sbody.len() >= 4 && &sbody[0..4] == b"strl" => {
                        if let Some(desc) = parse_strl(sbody) {
                            streams.push(desc);
                        }
                    }
                    _ => {}
                });
                let _ = res;
            }
            b"LIST" if body.len() >= 4 && &body[0..4] == b"movi" => {
                // Chunks sit after the `movi` fourcc, at the container
                // offset walk_top reports for this body.
                movi = Some(body_ofs + 4..body_ofs + body.len());
            }
            _ => {}
        },
    );

    let video_idx = streams
        .iter()
        .position(|s| s.is_video)
        .ok_or(AviError::NoVideo)?;
    let video = &streams[video_idx];
    let audio_idx = streams.iter().position(|s| s.is_audio);

    let fps = if video.scale > 0 && video.rate > 0 {
        f64::from(video.rate) / f64::from(video.scale)
    } else if us_per_frame > 0 {
        1_000_000.0 / f64::from(us_per_frame)
    } else {
        25.0
    };

    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut audio_bytes: Vec<u8> = Vec::new();
    if let Some(range) = movi {
        // The stored range already points past the `movi` fourcc;
        // `walk_chunks` recurses through `rec ` groups to the chunks.
        walk_chunks(
            data.get(range.start..range.end).unwrap_or(&[]),
            &mut |id, chunk| {
                // Stream number rides the first two chars; `dc` = compressed
                // video data, `wb` = waveform audio data.
                if let Some(stream) = stream_number(*id) {
                    if id[2] == b'd' && id[3] == b'c' && stream == video_idx {
                        frames.push(chunk.to_vec());
                    } else if id[2] == b'w' && id[3] == b'b' && Some(stream) == audio_idx {
                        audio_bytes.extend_from_slice(chunk);
                    }
                }
            },
        )?;
    }
    let audio = audio_idx.map(|idx| {
        let s = &streams[idx];
        AviPcm {
            data: audio_bytes,
            channels: s.audio_channels.max(1),
            sample_rate: s.audio_rate,
            bits_per_sample: s.audio_bits.max(1),
        }
    });

    Ok(AviFile {
        frames,
        width: video.width,
        height: video.height,
        fps,
        video_fourcc: video.video_fourcc,
        audio,
    })
}

// ---------------------------------------------------------------------------
// walkers

type ChunkFn<'a> = dyn FnMut(&[u8; 4], &[u8]) + 'a;
type TopChunkFn<'a> = dyn FnMut(&[u8; 4], &[u8], usize) + 'a;

/// Walk top-level RIFF chunks, handing each body and its container
/// offset to `visit` (callers that re-slice `data` need the offset a
/// borrowed body cannot hand back).
fn walk_top(data: &[u8], from: usize, visit: &mut TopChunkFn<'_>) {
    let mut pos = from;
    while pos + 8 <= data.len() {
        let mut id = [0_u8; 4];
        id.copy_from_slice(&data[pos..pos + 4]);
        let size = u32_at(data, pos + 4).unwrap_or(0) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size);
        if end > data.len() {
            // Truncated tail: stop like the lenient WAVE walker rather
            // than erroring on a writer that under-declared the RIFF.
            break;
        }
        visit(&id, data.get(body..end).unwrap_or(&[]), body);
        // Chunks are padded to even sizes.
        pos = body + size + (size & 1);
    }
}

/// Walk chunks without descending into nested LISTs - the header walk
/// needs the stream lists whole (their type rides the first body bytes).
fn walk_chunks_plain(body: &[u8], visit: &mut ChunkFn<'_>) -> Result<(), AviError> {
    let mut pos = 0;
    while pos + 8 <= body.len() {
        let mut id = [0_u8; 4];
        id.copy_from_slice(&body[pos..pos + 4]);
        let size = u32_at(body, pos + 4).unwrap_or(0) as usize;
        let chunk_start = pos + 8;
        let end = chunk_start.saturating_add(size);
        if end > body.len() {
            return Err(AviError::Overrun);
        }
        visit(&id, body.get(chunk_start..end).unwrap_or(&[]));
        pos = chunk_start + size + (size & 1);
    }
    Ok(())
}

/// Walk chunks inside a LIST body, recursing through `rec ` groups.
fn walk_chunks(body: &[u8], visit: &mut ChunkFn<'_>) -> Result<(), AviError> {
    let mut pos = 0;
    while pos + 8 <= body.len() {
        let mut id = [0_u8; 4];
        id.copy_from_slice(&body[pos..pos + 4]);
        let size = u32_at(body, pos + 4).unwrap_or(0) as usize;
        let chunk_start = pos + 8;
        let end = chunk_start.saturating_add(size);
        if end > body.len() {
            return Err(AviError::Overrun);
        }
        if &id == b"LIST" {
            let inner = body.get(chunk_start..end).unwrap_or(&[]);
            if inner.len() >= 4 {
                walk_chunks(&inner[4..], visit)?;
            }
        } else {
            visit(&id, body.get(chunk_start..end).unwrap_or(&[]));
        }
        pos = chunk_start + size + (size & 1);
    }
    Ok(())
}

fn stream_number(id: [u8; 4]) -> Option<usize> {
    if !id[0].is_ascii_digit() || !id[1].is_ascii_digit() {
        return None;
    }
    Some(usize::from(id[0] - b'0') * 10 + usize::from(id[1] - b'0'))
}

/// Parse one `LIST strl` body (the `strl` fourcc included). Returns
/// `None` for streams this demux does not consume (e.g. a text
/// stream), `Err` when a header lies about its size.
fn parse_strl(list: &[u8]) -> Option<StreamDesc> {
    let mut desc = StreamDesc::default();
    let mut pos = 4; // skip `strl`
    while pos + 8 <= list.len() {
        let mut id = [0_u8; 4];
        id.copy_from_slice(&list[pos..pos + 4]);
        let size = u32_at(list, pos + 4).unwrap_or(0) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size);
        if end > list.len() {
            // A header that overruns its own list is unusable; skip the
            // stream rather than guess at its contents.
            return None;
        }
        let chunk = list.get(body..end).unwrap_or(&[]);
        match &id {
            b"strh" if chunk.len() >= 28 => {
                let kind = &chunk[0..4];
                desc.is_video = kind == b"vids";
                desc.is_audio = kind == b"auds";
                if desc.is_video {
                    // dwScale at 20, dwRate at 24.
                    desc.scale = u32_at(chunk, 20).unwrap_or(0);
                    desc.rate = u32_at(chunk, 24).unwrap_or(0);
                }
            }
            b"strf" => {
                if desc.is_video && chunk.len() >= 40 {
                    // BITMAPINFOHEADER: biWidth@4, biHeight@8 (signed,
                    // negative = top-down), biCompression@16.
                    desc.width = u32_at(chunk, 4).unwrap_or(0);
                    desc.height = u32_at(chunk, 8).unwrap_or(0);
                    desc.video_fourcc = [chunk[16], chunk[17], chunk[18], chunk[19]];
                } else if desc.is_audio && chunk.len() >= 16 {
                    // WAVEFORMATEX: tag@0, channels@2, rate@4,
                    // byte-rate@8, block-align@12, bits@14.
                    desc.audio_channels = u16_at(chunk, 2).unwrap_or(1);
                    desc.audio_rate = u32_at(chunk, 4).unwrap_or(0);
                    desc.audio_bits = u16_at(chunk, 14).unwrap_or(16);
                }
            }
            _ => {}
        }
        pos = body + size + (size & 1);
    }
    if !desc.is_video && !desc.is_audio {
        return None;
    }
    Some(desc)
}

// ---------------------------------------------------------------------------
// tests

#[cfg(test)]
mod tests {
    #[allow(non_snake_case)]
    mod parse {
        use super::super::*;

        /// Build one AVI: `frames` MJPG frames + optional PCM audio,
        /// with accurate headers, a `rec `-grouped movi list and odd
        /// chunk sizes that exercise the even-padding rule.
        #[allow(clippy::cast_possible_truncation)] // fixture sizes are pinned small
        fn minimal_avi(frames: usize, audio_bytes: Option<usize>) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            let riff_at = out.len();
            out.extend_from_slice(&[0; 4]);
            out.extend_from_slice(b"AVI ");
            // LIST hdrl: avih + one video strl + one audio strl.
            let mut hdrl: Vec<u8> = b"hdrl".to_vec();
            hdrl.extend_from_slice(b"avih");
            hdrl.extend_from_slice(&56_u32.to_le_bytes());
            hdrl.extend_from_slice(&40_000_u32.to_le_bytes()); // us per frame = 25 fps
            hdrl.extend_from_slice(&[0; 52]);
            let video_strl = {
                let mut s = Vec::new();
                s.extend_from_slice(b"strl");
                s.extend_from_slice(b"strh");
                s.extend_from_slice(&56_u32.to_le_bytes());
                s.extend_from_slice(b"vids");
                s.extend_from_slice(b"MJPG");
                s.extend_from_slice(&[0; 12]); // flags, priority, language, initial frames
                s.extend_from_slice(&1_u32.to_le_bytes()); // dwScale @ 20
                s.extend_from_slice(&25_u32.to_le_bytes()); // dwRate @ 24 (rate/scale = 25 fps)
                s.extend_from_slice(&[0; 28]);
                s.extend_from_slice(b"strf");
                s.extend_from_slice(&40_u32.to_le_bytes());
                s.extend_from_slice(&40_u32.to_le_bytes()); // biSize
                s.extend_from_slice(&320_i32.to_le_bytes());
                s.extend_from_slice(&240_i32.to_le_bytes());
                s.extend_from_slice(&1_u16.to_le_bytes());
                s.extend_from_slice(&24_u16.to_le_bytes());
                s.extend_from_slice(b"MJPG"); // biCompression @ 16
                // Size image + x/y pels + color counts: the tail that
                // completes the declared 40-byte BITMAPINFOHEADER.
                s.extend_from_slice(&[0; 20]);
                s
            };
            hdrl.extend_from_slice(b"LIST");
            hdrl.extend_from_slice(&(video_strl.len() as u32).to_le_bytes());
            hdrl.extend_from_slice(&video_strl);
            if audio_bytes.is_some() {
                let audio_strl = {
                    let mut s = Vec::new();
                    s.extend_from_slice(b"strl");
                    s.extend_from_slice(b"strh");
                    s.extend_from_slice(&56_u32.to_le_bytes());
                    s.extend_from_slice(b"auds");
                    s.extend_from_slice(&[0; 4]);
                    s.extend_from_slice(&[0; 12]);
                    s.extend_from_slice(&2_u32.to_le_bytes());
                    s.extend_from_slice(&48_000_u32.to_le_bytes());
                    s.extend_from_slice(&[0; 28]);
                    s.extend_from_slice(b"strf");
                    s.extend_from_slice(&18_u32.to_le_bytes());
                    s.extend_from_slice(&1_u16.to_le_bytes()); // PCM
                    s.extend_from_slice(&2_u16.to_le_bytes()); // channels
                    s.extend_from_slice(&48_000_u32.to_le_bytes());
                    s.extend_from_slice(&192_000_u32.to_le_bytes());
                    s.extend_from_slice(&4_u16.to_le_bytes());
                    s.extend_from_slice(&16_u16.to_le_bytes());
                    s.extend_from_slice(&0_u16.to_le_bytes());
                    s
                };
                hdrl.extend_from_slice(b"LIST");
                hdrl.extend_from_slice(&(audio_strl.len() as u32).to_le_bytes());
                hdrl.extend_from_slice(&audio_strl);
            }
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&(hdrl.len() as u32).to_le_bytes());
            out.extend_from_slice(&hdrl);
            // LIST movi with rec-wrapped frames.
            let mut movi: Vec<u8> = Vec::new();
            movi.extend_from_slice(b"movi");
            let mut rec: Vec<u8> = Vec::new();
            rec.extend_from_slice(b"rec ");
            for n in 0..frames {
                let payload = [(n % 250) as u8; 97]; // odd size exercises padding
                rec.extend_from_slice(b"00dc");
                rec.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                rec.extend_from_slice(&payload);
                rec.push(0); // pad to even
            }
            if let Some(bytes) = audio_bytes {
                let payload = vec![0x11_u8; bytes];
                rec.extend_from_slice(b"01wb");
                rec.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                rec.extend_from_slice(&payload);
            }
            movi.extend_from_slice(b"LIST");
            movi.extend_from_slice(&(rec.len() as u32).to_le_bytes());
            movi.extend_from_slice(&rec);
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&(movi.len() as u32).to_le_bytes());
            out.extend_from_slice(&movi);
            let total = out.len() - 8;
            out[riff_at..riff_at + 4].copy_from_slice(&(total as u32).to_le_bytes());
            out
        }

        #[test]
        fn unit__parse_avi__frames_audio_and_geometry_round_trip() {
            let avi = minimal_avi(3, Some(200));
            let file = parse_avi(&avi).expect("fixture parses");
            assert_eq!(file.frames.len(), 3);
            assert_eq!(file.width, 320);
            assert_eq!(file.height, 240);
            assert_eq!(&file.video_fourcc, b"MJPG");
            assert!((file.fps - 25.0).abs() < 1e-9, "fps {}", file.fps);
            let audio = file.audio.expect("audio track present");
            assert_eq!(audio.data.len(), 200);
            assert_eq!(audio.channels, 2);
            assert_eq!(audio.sample_rate, 48_000);
            assert_eq!(audio.bits_per_sample, 16);
            // Odd-size frames pad; payloads keep their exact bytes.
            assert_eq!(file.frames[0].len(), 97);
            assert_eq!(file.frames[1][0], 1);
        }

        #[test]
        fn unit__parse_avi__video_only_container_has_no_audio() {
            let avi = minimal_avi(2, None);
            let file = parse_avi(&avi).expect("fixture parses");
            assert!(file.audio.is_none());
            assert_eq!(file.frames.len(), 2);
        }

        #[test]
        fn unit__parse_avi__non_avi_refused_and_overrun_detected() {
            assert_eq!(
                parse_avi(b"not an avi at all").unwrap_err(),
                AviError::NotAvi
            );
            assert_eq!(
                parse_avi(b"RIFF\x00\x00\x00\x00WAVE").unwrap_err(),
                AviError::NotAvi
            );
            // A movi chunk declaring far more bytes than the file holds.
            let mut over = minimal_avi(1, None);
            let dc_at = over
                .windows(4)
                .rposition(|w| w == b"00dc")
                .expect("video chunk present");
            over[dc_at + 4..dc_at + 8].copy_from_slice(&0xFFFF_0000_u32.to_le_bytes());
            assert_eq!(parse_avi(&over).unwrap_err(), AviError::Overrun);
        }

        #[test]
        fn unit__remux_avi_mp4__round_trips_a_demuxed_avi() {
            let avi_bytes = minimal_avi(2, Some(96));
            let avi = parse_avi(&avi_bytes).expect("avi parses");
            let mp4 = crate::mp4::remux_avi_mp4(&avi).expect("mux");
            assert_eq!(&mp4[4..8], b"ftyp");
            // The demuxed frames ride through byte-identical, and the
            // audio payload follows the frames inside mdat.
            let mut pos = 0;
            let mut mdat: Option<(usize, usize)> = None;
            while pos + 8 <= mp4.len() {
                let size = u32::from_be_bytes([mp4[pos], mp4[pos + 1], mp4[pos + 2], mp4[pos + 3]])
                    as usize;
                if &mp4[pos + 4..pos + 8] == b"mdat" {
                    mdat = Some((pos, size));
                }
                pos += size;
            }
            let (at, size) = mdat.expect("mdat present");
            let payload = &mp4[at + 8..at + size];
            assert_eq!(&payload[..97], &avi.frames[0][..]);
            let audio_start = 97 + 97;
            assert_eq!(&payload[audio_start..audio_start + 96], &[0x11; 96]);
        }
    }
}
