//! MP4 muxing of engine-encoded tracks: writes Motion-JPEG frames and
//! 16-bit PCM audio into a standards-shaped `isom` file without any
//! encoder. This is the delivery-side remux - the video bytes the
//! engine produced ride through untouched, and the audio the AVI
//! carried (the track the broken `WebM` path drops upstream) rides as a
//! `sowt` (signed 16-bit little-endian) track.

use crate::avi::AviFile;

/// The MP4 movie timescale (milliseconds).
const MOVIE_TIMESCALE: u32 = 1000;

type Fourcc = [u8; 4];

fn u16be(v: u16, out: &mut Vec<u8>) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn u32be(v: u32, out: &mut Vec<u8>) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn u32_of(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

fn box_of(kind: Fourcc, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&u32_of(8 + payload.len()).to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(payload);
    out
}

/// `FullBox`: type + version(1) + flags(3) + payload.
fn full_box(kind: Fourcc, version: u8, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    body.push(version);
    body.extend_from_slice(&[0, 0, 0]); // flags
    body.extend_from_slice(payload);
    box_of(kind, &body)
}

/// The `QuickTime` unity display matrix.
fn unity_matrix(out: &mut Vec<u8>) {
    u32be(0x0001_0000, out);
    u32be(0, out);
    u32be(0, out);
    u32be(0, out);
    u32be(0x0001_0000, out);
    u32be(0, out);
    u32be(0, out);
    u32be(0, out);
    u32be(0x4000_0000, out);
}

/// Video facts the mux needs; frames are referenced, never copied.
pub struct Mp4Video<'a> {
    pub frames: &'a [Vec<u8>],
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

/// A track of interleaved 16-bit little-endian PCM.
pub struct Mp4Pcm<'a> {
    pub data: &'a [u8],
    pub channels: u16,
    pub sample_rate: u32,
}

/// Why a mux could not be produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mp4Error {
    /// No frames to place.
    NoFrames,
    /// The PCM track is empty or carries a zero channel count or rate -
    /// the facts a `sowt` entry cannot live without.
    UnsupportedPcm,
}

impl std::fmt::Display for Mp4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Mp4Error::NoFrames => write!(f, "the video carries no frames"),
            Mp4Error::UnsupportedPcm => {
                write!(f, "the PCM track is empty or carries no channel/rate facts")
            }
        }
    }
}

impl std::error::Error for Mp4Error {}

/// Write one MJPEG + optional-PCM MP4. Layout: `ftyp`, `mdat`, `moov`
/// (moov last - the pipe-friendly form, no seek needed to read it).
pub fn write_mjpeg_mp4(
    video: &Mp4Video<'_>,
    audio: Option<&Mp4Pcm<'_>>,
) -> Result<Vec<u8>, Mp4Error> {
    if video.frames.is_empty() {
        return Err(Mp4Error::NoFrames);
    }
    if let Some(a) = audio
        && (a.data.is_empty() || a.channels == 0 || a.sample_rate == 0)
    {
        return Err(Mp4Error::UnsupportedPcm);
    }
    // The video mdhd runs at whole frames-per-second * 1000 so integer
    // frame rates (what the lane renders) stay exact; fractional rates
    // round to the nearest whole one.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let fps_whole = video.fps.round().max(1.0) as u32;
    let video_timescale = fps_whole.checked_mul(1000).unwrap_or(1_000_000);
    let frame_delta = 1000_u32;

    // mdat layout: ftyp (28 bytes) + mdat header (8) + frames + audio.
    let mut video_offsets: Vec<u32> = Vec::with_capacity(video.frames.len());
    let mut cursor = 28 + 8;
    for frame in video.frames {
        video_offsets.push(u32_of(cursor));
        cursor += frame.len();
    }
    let audio_offset = u32_of(cursor);
    let audio_len = audio.map_or(0, |a| a.data.len());

    let mut out = Vec::with_capacity(cursor);
    let mut ftyp = Vec::new();
    ftyp.extend_from_slice(b"isom");
    u32be(0, &mut ftyp);
    ftyp.extend_from_slice(b"isom");
    ftyp.extend_from_slice(b"iso2");
    ftyp.extend_from_slice(b"mp42");
    out.extend_from_slice(&box_of(*b"ftyp", &ftyp));
    let mdat_at = out.len();
    out.extend_from_slice(&[0; 8]);
    out[mdat_at + 4..mdat_at + 8].copy_from_slice(b"mdat");
    for frame in video.frames {
        out.extend_from_slice(frame);
    }
    if let Some(a) = audio {
        out.extend_from_slice(a.data);
    }
    let mdat_size = out.len() - mdat_at;
    out[mdat_at..mdat_at + 4].copy_from_slice(&u32_of(mdat_size).to_be_bytes());

    let frame_count = video_offsets.len() as u64;
    let video_duration_ms = frame_count * u64::from(frame_delta);
    let audio_frames = audio.map_or(0, |a| {
        let block = usize::from(a.channels) * 2;
        u64::try_from(a.data.len().checked_div(block).unwrap_or(0)).unwrap_or(u64::MAX)
    });
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let audio_duration_ms = audio.map_or(0, |a| {
        if a.sample_rate == 0 {
            0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let secs = audio_frames as f64 / f64::from(a.sample_rate);
            (secs * 1000.0) as u64
        }
    });
    let movie_duration_ms = video_duration_ms.max(audio_duration_ms);

    let moov = build_moov(
        video,
        audio,
        video_timescale,
        frame_delta,
        &video_offsets,
        audio_offset,
        u32_of(audio_len),
        movie_duration_ms,
    );
    out.extend_from_slice(&moov);
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_moov(
    video: &Mp4Video<'_>,
    audio: Option<&Mp4Pcm<'_>>,
    video_timescale: u32,
    frame_delta: u32,
    video_offsets: &[u32],
    audio_offset: u32,
    audio_len: u32,
    movie_duration_ms: u64,
) -> Vec<u8> {
    let mut moov = Vec::new();
    // mvhd (v0): creation/modification times stay zero - no clock
    // claims, just the timescale and the duration.
    let mut mvhd_body = Vec::new();
    u32be(MOVIE_TIMESCALE, &mut mvhd_body);
    u32be(duration_u32(movie_duration_ms), &mut mvhd_body);
    u32be(0x0001_0000, &mut mvhd_body); // preferred rate 1.0
    u16be(0x0100, &mut mvhd_body); // full volume
    mvhd_body.extend_from_slice(&[0; 10]); // reserved
    unity_matrix(&mut mvhd_body);
    mvhd_body.extend_from_slice(&[0; 24]); // pre_defined
    u32be(3, &mut mvhd_body); // next track id
    moov.extend_from_slice(&full_box(*b"mvhd", 0, &mvhd_body));

    moov.extend_from_slice(&build_video_trak(
        video,
        video_timescale,
        frame_delta,
        video_offsets,
        movie_duration_ms,
    ));
    if let Some(a) = audio {
        moov.extend_from_slice(&build_audio_trak(
            a,
            audio_offset,
            audio_len,
            movie_duration_ms,
        ));
    }
    box_of(*b"moov", &moov)
}

fn duration_u32(ms: u64) -> u32 {
    u32::try_from(ms).unwrap_or(u32::MAX)
}

/// tkhd (v0). The `full_box` helper writes flags 0; tkhd needs 3
/// (track enabled + in movie), patched in after the fact.
fn tkhd(track_id: u32, volume: u16, width: u32, height: u32, movie_duration_ms: u64) -> Vec<u8> {
    let mut body = Vec::new();
    u32be(0, &mut body); // creation
    u32be(0, &mut body); // modification
    u32be(track_id, &mut body);
    u32be(0, &mut body); // reserved
    u32be(duration_u32(movie_duration_ms), &mut body);
    body.extend_from_slice(&[0; 8]); // reserved
    u16be(0, &mut body); // layer
    u16be(0, &mut body); // alternate group
    u16be(volume, &mut body);
    body.extend_from_slice(&[0; 2]); // reserved
    unity_matrix(&mut body);
    u32be(width.saturating_mul(0x0001_0000), &mut body); // 16.16 fixed
    u32be(height.saturating_mul(0x0001_0000), &mut body);
    full_box(*b"tkhd", 0, &body)
}

fn patch_tkhd_flags(trak: &mut [u8], flags: u32) {
    if trak.len() >= 16 {
        trak[12..16].copy_from_slice(&flags.to_be_bytes());
    }
}

#[allow(clippy::too_many_arguments)]
fn build_video_trak(
    video: &Mp4Video<'_>,
    timescale: u32,
    frame_delta: u32,
    offsets: &[u32],
    movie_duration_ms: u64,
) -> Vec<u8> {
    let frame_count = u32_of(offsets.len());
    let duration = u64::from(frame_count) * u64::from(frame_delta);
    let mut trak = Vec::new();
    let mut head = tkhd(1, 0, video.width, video.height, movie_duration_ms);
    patch_tkhd_flags(&mut head, 3);
    trak.extend_from_slice(&head);
    trak.extend_from_slice(&build_mdia(
        *b"vide",
        "VideoHandler",
        timescale,
        duration_u32(duration),
        &build_video_stbl(video, frame_delta, offsets, frame_count),
    ));
    box_of(*b"trak", &trak)
}

fn build_audio_trak(pcm: &Mp4Pcm<'_>, offset: u32, len: u32, movie_duration_ms: u64) -> Vec<u8> {
    let block = usize::from(pcm.channels.max(1)) * 2;
    let frames = u32_of(pcm.data.len().checked_div(block).unwrap_or(0));
    let mut trak = Vec::new();
    let mut head = tkhd(2, 0x0100, 0, 0, movie_duration_ms);
    patch_tkhd_flags(&mut head, 3);
    trak.extend_from_slice(&head);
    trak.extend_from_slice(&build_mdia(
        *b"soun",
        "SoundHandler",
        pcm.sample_rate,
        frames,
        &build_audio_stbl(pcm, offset, len, frames),
    ));
    box_of(*b"trak", &trak)
}

fn build_mdia(handler: Fourcc, name: &str, timescale: u32, duration: u32, stbl: &[u8]) -> Vec<u8> {
    let mut mdia = Vec::new();
    // mdhd (v0): timescale + duration in media time, language 0.
    let mut mdhd_body = Vec::new();
    u32be(0, &mut mdhd_body);
    u32be(0, &mut mdhd_body);
    u32be(timescale, &mut mdhd_body);
    u32be(duration, &mut mdhd_body);
    u16be(0, &mut mdhd_body); // language
    u16be(0, &mut mdhd_body); // pre_defined
    mdia.extend_from_slice(&full_box(*b"mdhd", 0, &mdhd_body));
    // hdlr: pre_defined, handler fourcc, reserved 12, name cstring.
    let mut hdlr_body = Vec::new();
    u32be(0, &mut hdlr_body);
    hdlr_body.extend_from_slice(&handler);
    hdlr_body.extend_from_slice(&[0; 12]);
    hdlr_body.extend_from_slice(name.as_bytes());
    hdlr_body.push(0);
    mdia.extend_from_slice(&full_box(*b"hdlr", 0, &hdlr_body));
    // minf: media header + dref + stbl.
    let mut minf = Vec::new();
    let media_header = if &handler == b"vide" {
        let mut b = Vec::new();
        u16be(0, &mut b); // graphics mode
        u16be(0, &mut b);
        u16be(0, &mut b); // opcolor
        u16be(0, &mut b);
        u16be(0, &mut b);
        u16be(0, &mut b);
        full_box(*b"vmhd", 1, &b)
    } else {
        let mut b = Vec::new();
        u16be(0, &mut b); // balance
        u16be(0, &mut b); // reserved
        full_box(*b"smhd", 0, &b)
    };
    minf.extend_from_slice(&media_header);
    // dinf > dref > one self-contained 'url ' entry.
    let mut dref_body = Vec::new();
    u32be(1, &mut dref_body); // entry count
    dref_body.extend_from_slice(&full_box(*b"url ", 0, &[]));
    let dref = full_box(*b"dref", 0, &dref_body);
    minf.extend_from_slice(&box_of(*b"dinf", &dref));
    minf.extend_from_slice(stbl);
    mdia.extend_from_slice(&box_of(*b"minf", &minf));
    box_of(*b"mdia", &mdia)
}

#[allow(clippy::similar_names)] // sample-table locals mirror the box names (stsd/stts/stsc/stsz/stco)
fn build_video_stbl(
    video: &Mp4Video<'_>,
    frame_delta: u32,
    offsets: &[u32],
    frame_count: u32,
) -> Vec<u8> {
    let mut stbl = Vec::new();
    // stsd with one 'jpeg' VisualSampleEntry.
    let mut entry = Vec::new();
    entry.extend_from_slice(&[0; 6]); // reserved
    u16be(1, &mut entry); // data reference index
    u16be(0, &mut entry); // pre_defined
    u16be(0, &mut entry); // reserved
    entry.extend_from_slice(&[0; 12]); // pre_defined
    u16be(u16::try_from(video.width).unwrap_or(u16::MAX), &mut entry);
    u16be(u16::try_from(video.height).unwrap_or(u16::MAX), &mut entry);
    u32be(0x0048_0000, &mut entry); // 72 dpi horizontal
    u32be(0x0048_0000, &mut entry); // 72 dpi vertical
    u32be(0, &mut entry); // reserved
    u16be(1, &mut entry); // frames per sample
    entry.extend_from_slice(&[0; 32]); // compressor name
    u16be(24, &mut entry); // depth
    u16be(0xFFFF, &mut entry); // pre_defined -1
    let mut stsd_body = Vec::new();
    u32be(1, &mut stsd_body); // entry count
    stsd_body.extend_from_slice(&box_of(*b"jpeg", &entry));
    stbl.extend_from_slice(&full_box(*b"stsd", 0, &stsd_body));

    // stts: one run - every frame the same delta.
    let mut stts_body = Vec::new();
    u32be(1, &mut stts_body);
    u32be(frame_count, &mut stts_body);
    u32be(frame_delta, &mut stts_body);
    stbl.extend_from_slice(&full_box(*b"stts", 0, &stts_body));

    // stsc: every frame its own chunk.
    let mut stsc_body = Vec::new();
    u32be(1, &mut stsc_body);
    u32be(1, &mut stsc_body); // first chunk
    u32be(1, &mut stsc_body); // samples per chunk
    u32be(1, &mut stsc_body); // sample description index
    stbl.extend_from_slice(&full_box(*b"stsc", 0, &stsc_body));

    // stsz: per-sample sizes (MJPEG frames vary).
    let mut stsz_body = Vec::new();
    u32be(0, &mut stsz_body); // sample size 0 = per-sample table
    u32be(frame_count, &mut stsz_body);
    for frame in video.frames {
        u32be(u32_of(frame.len()), &mut stsz_body);
    }
    stbl.extend_from_slice(&full_box(*b"stsz", 0, &stsz_body));

    // stco: chunk offsets.
    let mut stco_body = Vec::new();
    u32be(frame_count, &mut stco_body);
    for offset in offsets {
        u32be(*offset, &mut stco_body);
    }
    stbl.extend_from_slice(&full_box(*b"stco", 0, &stco_body));

    // stss: every MJPEG frame is a sync sample.
    let mut stss_body = Vec::new();
    u32be(frame_count, &mut stss_body);
    for n in 1..=frame_count {
        u32be(n, &mut stss_body);
    }
    stbl.extend_from_slice(&full_box(*b"stss", 0, &stss_body));
    box_of(*b"stbl", &stbl)
}

#[allow(clippy::similar_names)] // sample-table locals mirror the box names (stsd/stts/stsc/stsz/stco)
fn build_audio_stbl(pcm: &Mp4Pcm<'_>, offset: u32, len: u32, frames: u32) -> Vec<u8> {
    let _ = frames;
    let mut stbl = Vec::new();
    // stsd with one 'sowt' AudioSampleEntry (signed 16-bit LE).
    let mut entry = Vec::new();
    entry.extend_from_slice(&[0; 6]); // reserved
    u16be(1, &mut entry); // data reference index
    u16be(0, &mut entry); // version
    u16be(0, &mut entry); // revision
    entry.extend_from_slice(&[0; 4]); // vendor
    u16be(pcm.channels, &mut entry);
    u16be(16, &mut entry); // sample size in bits
    u16be(0, &mut entry); // compression id
    u16be(0, &mut entry); // packet size
    u32be(pcm.sample_rate.saturating_mul(1 << 16), &mut entry); // 16.16 fixed
    let mut stsd_body = Vec::new();
    u32be(1, &mut stsd_body);
    stsd_body.extend_from_slice(&box_of(*b"sowt", &entry));
    stbl.extend_from_slice(&full_box(*b"stsd", 0, &stsd_body));

    // The whole track is one sample in one chunk: valid ISO media that
    // ffmpeg, ffprobe and VLC index without complaint.
    let mut stts_body = Vec::new();
    u32be(1, &mut stts_body);
    u32be(1, &mut stts_body);
    let block = usize::from(pcm.channels.max(1)) * 2;
    let sample_frames = u32_of(pcm.data.len().checked_div(block).unwrap_or(0));
    u32be(sample_frames, &mut stts_body);
    stbl.extend_from_slice(&full_box(*b"stts", 0, &stts_body));

    let mut stsc_body = Vec::new();
    u32be(1, &mut stsc_body);
    u32be(1, &mut stsc_body);
    u32be(1, &mut stsc_body);
    u32be(1, &mut stsc_body);
    stbl.extend_from_slice(&full_box(*b"stsc", 0, &stsc_body));

    let mut stsz_body = Vec::new();
    u32be(0, &mut stsz_body);
    u32be(1, &mut stsz_body);
    u32be(len, &mut stsz_body);
    stbl.extend_from_slice(&full_box(*b"stsz", 0, &stsz_body));

    let mut stco_body = Vec::new();
    u32be(1, &mut stco_body);
    u32be(offset, &mut stco_body);
    stbl.extend_from_slice(&full_box(*b"stco", 0, &stco_body));
    box_of(*b"stbl", &stbl)
}

/// Demux + mux in one step: an AVI the child rendered becomes an MP4
/// with the same video bytes and (when 16-bit) the same audio.
pub fn remux_avi_mp4(avi: &AviFile) -> Result<Vec<u8>, Mp4Error> {
    let video = Mp4Video {
        frames: &avi.frames,
        width: avi.width,
        height: avi.height,
        fps: avi.fps,
    };
    // Non-16-bit PCM drops the audio track rather than guessing at a
    // sample layout; the deviation text names this.
    let audio = avi
        .audio
        .as_ref()
        .filter(|a| a.bits_per_sample == 16)
        .map(|a| Mp4Pcm {
            data: &a.data,
            channels: a.channels,
            sample_rate: a.sample_rate,
        });
    write_mjpeg_mp4(&video, audio.as_ref())
}

// ---------------------------------------------------------------------------
// tests

#[cfg(test)]
mod tests {
    #[allow(non_snake_case)]
    mod mux {
        use super::super::*;

        /// Walk top-level boxes; return (offset, size) of `kind`.
        #[allow(clippy::trivially_copy_pass_by_ref)] // test-local walker shape
        fn find_box(data: &[u8], kind: &[u8; 4]) -> Option<(usize, usize)> {
            let mut pos = 0;
            while pos + 8 <= data.len() {
                let size =
                    u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                        as usize;
                if size < 8 || pos + size > data.len() {
                    return None;
                }
                if &data[pos + 4..pos + 8] == kind {
                    return Some((pos, size));
                }
                pos += size;
            }
            None
        }

        /// Descend a box path, returning the final box's (offset, size).
        fn find_nested(data: &[u8], path: &[&[u8; 4]]) -> Option<(usize, usize)> {
            let mut cur = data;
            let mut at = 0;
            for kind in path {
                let (pos, size) = find_box(cur, kind)?;
                at += pos + 8;
                cur = &cur[pos + 8..pos + size];
            }
            Some((at - 8, cur.len() + 8))
        }

        #[allow(clippy::cast_possible_truncation)] // i % 7 fits a u8
        fn frames(n: usize) -> Vec<Vec<u8>> {
            (0..n).map(|i| vec![(i % 7) as u8; 100 + i]).collect()
        }

        #[test]
        fn unit__write_mjpeg_mp4__box_skeleton_and_payload_layout() {
            let f = frames(3);
            let video = Mp4Video {
                frames: &f,
                width: 320,
                height: 240,
                fps: 25.0,
            };
            let pcm = Mp4Pcm {
                data: &[0xAB; 4000],
                channels: 2,
                sample_rate: 48_000,
            };
            let mp4 = write_mjpeg_mp4(&video, Some(&pcm)).expect("mux");
            // ftyp first, isom brand; mdat present; moov present.
            assert_eq!(&mp4[4..8], b"ftyp");
            assert_eq!(&mp4[8..12], b"isom");
            let (mdat_at, mdat_size) = find_box(&mp4, b"mdat").expect("mdat");
            assert!(find_box(&mp4, b"moov").is_some());
            // Frames land byte-identical inside mdat.
            let payload = &mp4[mdat_at + 8..mdat_at + mdat_size];
            assert_eq!(&payload[..f[0].len()], &f[0]);
            assert_eq!(&payload[100..100 + f[1].len()], &f[1]);
            // Audio rides after the video frames (100+101+102 bytes).
            assert_eq!(&payload[303..319], &[0xAB; 16]);
            // The video stsd carries a 'jpeg' entry; the audio trak a
            // 'sowt' one (entry fourcc sits at stsd payload offset 12).
            let stsd = find_nested(
                &mp4,
                &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"],
            )
            .map(|(at, size)| mp4[at..at + size].to_vec())
            .expect("video stsd");
            let entry_at = 8 + 4 + 4; // header + version/flags + count
            assert_eq!(&stsd[entry_at + 4..entry_at + 8], b"jpeg");
            // Second trak holds the audio (traks live inside moov).
            let moov_at = find_box(&mp4, b"moov").expect("moov").0;
            let moov_payload = &mp4[moov_at + 8..];
            let tracks: Vec<(usize, usize)> = {
                let mut v = Vec::new();
                let mut pos = 0;
                while pos + 8 <= moov_payload.len() {
                    let size = u32::from_be_bytes([
                        moov_payload[pos],
                        moov_payload[pos + 1],
                        moov_payload[pos + 2],
                        moov_payload[pos + 3],
                    ]) as usize;
                    if size < 8 || pos + size > moov_payload.len() {
                        break;
                    }
                    if &moov_payload[pos + 4..pos + 8] == b"trak" {
                        v.push((pos, size));
                    }
                    pos += size;
                }
                v
            };
            assert_eq!(tracks.len(), 2, "video and audio tracks");
            let audio_trak =
                &mp4[moov_at + 8 + tracks[1].0..moov_at + 8 + tracks[1].0 + tracks[1].1];
            // The slice carries the trak box itself, so the path starts
            // at `trak` and descends from there.
            let audio_stsd =
                find_nested(audio_trak, &[b"trak", b"mdia", b"minf", b"stbl", b"stsd"])
                    .map(|(at, size)| audio_trak[at..at + size].to_vec())
                    .expect("audio stsd");
            let entry_at = 8 + 4 + 4;
            assert_eq!(&audio_stsd[entry_at + 4..entry_at + 8], b"sowt");
            // Handlers are present for both media types.
            assert!(find_nested(&mp4, &[b"moov", b"trak", b"mdia", b"hdlr"]).is_some());
            assert!(find_nested(audio_trak, &[b"trak", b"mdia", b"hdlr"]).is_some());
        }

        #[test]
        fn unit__write_mjpeg_mp4__video_only_and_refusals() {
            let f = frames(2);
            let video = Mp4Video {
                frames: &f,
                width: 64,
                height: 64,
                fps: 16.0,
            };
            let mp4 = write_mjpeg_mp4(&video, None).expect("mux");
            assert!(mp4.len() > 8 + 200);
            // One track only when no audio rides along (traks live
            // inside moov, not at the top level).
            let moov_at = find_box(&mp4, b"moov").expect("moov").0;
            let moov_payload = &mp4[moov_at + 8..];
            let mut track_count = 0;
            let mut pos = 0;
            while pos + 8 <= moov_payload.len() {
                let size = u32::from_be_bytes([
                    moov_payload[pos],
                    moov_payload[pos + 1],
                    moov_payload[pos + 2],
                    moov_payload[pos + 3],
                ]) as usize;
                if size < 8 || pos + size > moov_payload.len() {
                    break;
                }
                if &moov_payload[pos + 4..pos + 8] == b"trak" {
                    track_count += 1;
                }
                pos += size;
            }
            assert_eq!(track_count, 1);
            let empty = Mp4Video {
                frames: &[],
                width: 64,
                height: 64,
                fps: 16.0,
            };
            assert_eq!(
                write_mjpeg_mp4(&empty, None).unwrap_err(),
                Mp4Error::NoFrames
            );
            let pcm = Mp4Pcm {
                data: &[],
                channels: 2,
                sample_rate: 48_000,
            };
            assert_eq!(
                write_mjpeg_mp4(&video, Some(&pcm)).unwrap_err(),
                Mp4Error::UnsupportedPcm
            );
        }

        #[test]
        fn unit__write_mjpeg_mp4__stco_offsets_point_at_the_frames() {
            let f = frames(3);
            let video = Mp4Video {
                frames: &f,
                width: 64,
                height: 64,
                fps: 25.0,
            };
            let mp4 = write_mjpeg_mp4(&video, None).expect("mux");
            let (mdat_at, _) = find_box(&mp4, b"mdat").expect("mdat");
            // stco payload: count + one offset per frame.
            let stco = find_nested(
                &mp4,
                &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stco"],
            )
            .map(|(at, size)| mp4[at..at + size].to_vec())
            .expect("stco");
            let count = u32::from_be_bytes([stco[12], stco[13], stco[14], stco[15]]);
            assert_eq!(count, 3);
            let first = u32::from_be_bytes([stco[16], stco[17], stco[18], stco[19]]);
            assert_eq!(
                first as usize,
                mdat_at + 8,
                "first frame offset points inside mdat"
            );
            let second = u32::from_be_bytes([stco[20], stco[21], stco[22], stco[23]]);
            assert_eq!(second as usize, mdat_at + 8 + f[0].len());
        }
    }
}
