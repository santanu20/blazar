//! RIFF/WAVE container inspection: the one chunk walker every lane
//! shares - speech output validation, the transcription upload guard
//! and stream slicing. Declared chunk sizes are never trusted past the
//! bytes actually present.

use std::ops::Range;

/// The `fmt ` fields a decoder needs, plus where the audio bytes live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WavHeader {
    pub audio_format: u16,
    pub channels: u16,
    pub sample_rate: u32,
    pub byte_rate: u32,
    pub block_align: u16,
    pub bits_per_sample: u16,
    /// Byte range of the `data` chunk body inside the container.
    pub data: Range<usize>,
}

impl WavHeader {
    /// Seconds of audio the `data` chunk holds; `None` when `byte_rate`
    /// is zero (a header no decoder could honour).
    #[must_use]
    pub fn duration_secs(&self) -> Option<f64> {
        if self.byte_rate == 0 {
            return None;
        }
        // A chunk declares its length in a u32, so the data range never
        // exceeds u32::MAX and converts without loss.
        let bytes = u32::try_from(self.data.len()).ok()?;
        Some(f64::from(bytes) / f64::from(self.byte_rate))
    }
}

/// Why a container could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WavError {
    /// Shorter than a RIFF header, or not `RIFF`..`WAVE`.
    NotWave,
    /// A chunk declares more body than the container holds - a
    /// truncated upload or a corrupt header.
    ChunkOverruns { chunk: [u8; 4] },
    /// No usable `fmt ` chunk or no `data` chunk.
    MissingFmtOrData,
}

impl std::fmt::Display for WavError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotWave => f.write_str("not a RIFF/WAVE container"),
            Self::ChunkOverruns { chunk } => write!(
                f,
                "chunk {} overruns the container",
                String::from_utf8_lossy(&chunk[..])
            ),
            Self::MissingFmtOrData => f.write_str("missing fmt or data chunk"),
        }
    }
}

impl std::error::Error for WavError {}

/// Strict read: a chunk that declares more body than the container
/// holds is an error, and the walk continues past `data` so a later
/// chunk is checked too. For containers the gateway must vouch for.
///
/// # Errors
///
/// [`WavError::NotWave`] for anything that is not a RIFF/WAVE container,
/// [`WavError::ChunkOverruns`] for a declared size beyond the bytes
/// present, [`WavError::MissingFmtOrData`] without both chunks.
pub fn parse(wav: &[u8]) -> Result<WavHeader, WavError> {
    walk(wav, false)
}

/// Lenient read: an overrunning chunk is clipped to the bytes present
/// (streamed writers leave stale size words behind) and the walk stops
/// at `data`. For containers a downstream decoder consumes anyway.
///
/// # Errors
///
/// [`WavError::NotWave`] for anything that is not a RIFF/WAVE container,
/// [`WavError::MissingFmtOrData`] without both chunks.
pub fn parse_lenient(wav: &[u8]) -> Result<WavHeader, WavError> {
    walk(wav, true)
}

/// `clip` selects the lenient rules; see [`parse`] and [`parse_lenient`].
fn walk(wav: &[u8], clip: bool) -> Result<WavHeader, WavError> {
    if wav.len() < 12 || &wav[0..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return Err(WavError::NotWave);
    }
    let len = wav.len();
    let mut fmt: Option<(u16, u16, u32, u32, u16, u16)> = None;
    let mut data: Option<Range<usize>> = None;
    let mut pos = 12;
    while pos + 8 <= len {
        let id = [wav[pos], wav[pos + 1], wav[pos + 2], wav[pos + 3]];
        let declared = u32_at(wav, pos + 4) as usize;
        let body = pos + 8;
        let size = match body.checked_add(declared) {
            Some(end) if end <= len => declared,
            _ if clip => len - body,
            _ => return Err(WavError::ChunkOverruns { chunk: id }),
        };
        if &id == b"fmt " && size >= 16 {
            fmt = Some((
                u16_at(wav, body),
                u16_at(wav, body + 2),
                u32_at(wav, body + 4),
                u32_at(wav, body + 8),
                u16_at(wav, body + 12),
                u16_at(wav, body + 14),
            ));
        } else if &id == b"data" {
            data = Some(body..body + size);
            if clip {
                break;
            }
        }
        // Chunks are word-aligned: an odd body is followed by a pad
        // byte. An empty chunk still advances by its 8-byte header.
        pos = body + size + (size & 1);
    }
    let Some((audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample)) = fmt
    else {
        return Err(WavError::MissingFmtOrData);
    };
    let data = data.ok_or(WavError::MissingFmtOrData)?;
    Ok(WavHeader {
        audio_format,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        data,
    })
}

fn u16_at(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[cfg(test)]
#[allow(non_snake_case)] // suite convention: unit__scenario__expected
mod tests {
    use super::*;

    /// PCM16LE mono 16 kHz: 32000 bytes/s, 2-byte frames.
    const FMT_PCM16_MONO_16K: [u8; 16] = [1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0];

    /// A RIFF/WAVE container whose `data` chunk declares `declared`
    /// bytes while holding exactly `audio`. The RIFF size word is left
    /// stale on purpose: no walker here reads it.
    fn container(declared: u32, audio: &[u8]) -> Vec<u8> {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&0u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&FMT_PCM16_MONO_16K);
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&declared.to_le_bytes());
        wav.extend_from_slice(audio);
        wav
    }

    fn header(wav: &[u8]) -> WavHeader {
        parse(wav).expect("a well-formed container parses")
    }

    #[test]
    fn unit__parse__overrunning_data_chunk_is_refused_strict_and_clipped_lenient() {
        let wav = container(1 << 30, &[7u8; 64]);

        let strict = parse(&wav).expect_err("a 1 GiB claim over 64 bytes is corrupt");
        assert_eq!(strict, WavError::ChunkOverruns { chunk: *b"data" });
        assert_eq!(strict.to_string(), "chunk data overruns the container");

        let lenient = parse_lenient(&wav).expect("lenient keeps the bytes that exist");
        assert_eq!(lenient.data, 44..108);
        assert_eq!(lenient.duration_secs(), Some(0.002));
    }

    #[test]
    fn unit__parse__zero_size_chunk_cannot_loop_forever() {
        let mut wav = container(4, &[1, 2, 3, 4]);
        // An empty LIST chunk sits between fmt and data: each step must
        // still advance past its 8-byte header.
        let mut with_list = wav[..36].to_vec();
        with_list.extend_from_slice(b"LIST");
        with_list.extend_from_slice(&0u32.to_le_bytes());
        with_list.extend_from_slice(&wav[36..]);
        wav = with_list;

        let strict = header(&wav);
        assert_eq!(strict.data, 52..56);
        assert_eq!(parse_lenient(&wav).expect("lenient parses").data, 52..56);
    }

    #[test]
    fn unit__parse__non_wave_riff_is_not_wave() {
        let mut webp = container(4, &[1, 2, 3, 4]);
        webp[8..12].copy_from_slice(b"WEBP");
        for bad in [&webp[..], &[0u8; 5][..], &b"RIFX"[..]] {
            assert_eq!(parse(bad), Err(WavError::NotWave));
            assert_eq!(parse_lenient(bad), Err(WavError::NotWave));
        }
        assert_eq!(WavError::NotWave.to_string(), "not a RIFF/WAVE container");
    }

    #[test]
    fn unit__parse__walks_past_odd_sized_chunks_on_word_boundaries() {
        let mut wav = container(4, &[1, 2, 3, 4]);
        let mut padded = wav[..36].to_vec();
        padded.extend_from_slice(b"LIST");
        padded.extend_from_slice(&3u32.to_le_bytes());
        padded.extend_from_slice(&[9, 9, 9, 0]);
        padded.extend_from_slice(&wav[36..]);
        wav = padded;

        let strict = header(&wav);
        assert_eq!(strict.data, 56..60);
        assert_eq!(strict.channels, 1);
        assert_eq!(strict.sample_rate, 16_000);
        assert_eq!(strict.byte_rate, 32_000);
        assert_eq!(strict.block_align, 2);
        assert_eq!(strict.bits_per_sample, 16);
        assert_eq!(parse_lenient(&wav).expect("lenient parses").data, 56..60);
    }

    #[test]
    fn unit__parse__missing_fmt_or_data_chunk() {
        let wav = container(4, &[1, 2, 3, 4]);
        let fmt_only = &wav[..36];
        let data_only = [&wav[..12], &wav[36..]].concat();

        for incomplete in [fmt_only, data_only.as_slice()] {
            assert_eq!(parse(incomplete), Err(WavError::MissingFmtOrData));
            assert_eq!(parse_lenient(incomplete), Err(WavError::MissingFmtOrData));
        }

        // A fmt chunk shorter than its 16-byte body carries no format.
        let mut thin_fmt = wav.clone();
        thin_fmt[16..20].copy_from_slice(&14u32.to_le_bytes());
        thin_fmt.drain(30..32);
        assert_eq!(parse(&thin_fmt), Err(WavError::MissingFmtOrData));
        assert_eq!(
            WavError::MissingFmtOrData.to_string(),
            "missing fmt or data chunk"
        );
    }

    #[test]
    fn unit__parse__strict_keeps_walking_after_data_and_refuses_a_later_overrun() {
        let mut wav = container(4, &[1, 2, 3, 4]);
        // A trailing chunk that declares a byte it does not carry.
        wav.extend_from_slice(b"LIST");
        wav.extend_from_slice(&1u32.to_le_bytes());

        assert_eq!(
            parse(&wav),
            Err(WavError::ChunkOverruns { chunk: *b"LIST" })
        );
        let lenient = parse_lenient(&wav).expect("lenient stops at data");
        assert_eq!(lenient.data, 44..48);
    }

    #[test]
    fn unit__parse__ten_megabyte_container_parses_in_under_a_millisecond() {
        // The walk is O(chunks): a 10 MiB body costs the same as a
        // 64-byte one. The fixtures match a real upload size anyway,
        // because the acceptance is stated per uploaded byte count.
        let uploads: Vec<Vec<u8>> = (0..10)
            .map(|i| container(10 * 1024 * 1024, &vec![i; 10 * 1024 * 1024]))
            .collect();
        let started = std::time::Instant::now();
        for upload in &uploads {
            let header = parse(upload).expect("a well-formed upload parses");
            std::hint::black_box(&header);
        }
        let per_upload = started.elapsed() / 10;
        println!("strict parse of a 10 MiB container: {per_upload:?}");
        assert!(
            per_upload < std::time::Duration::from_millis(1),
            "the upload guard must stay under 1 ms, took {per_upload:?}"
        );
    }
}
