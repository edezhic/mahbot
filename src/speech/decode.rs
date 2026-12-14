//! The recogniser's input: a recording decoded to mono f32 at its own rate, which the engine
//! resamples.
//!
//! The codec comes from the bytes, never the name: WAV (PCM or float), OGG/Opus and MP3 are decoded
//! here, everything else is converted first by the product's own ffmpeg copy, used only where it is
//! already in place. The name only says a file is a recording at all, and which decoder it gets
//! when the bytes say nothing. Conversions run one at a time.

use anyhow::{Context as _, Result, bail};
use std::path::Path;
use tracing::warn;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AudioFormat {
    Wav,
    Opus,
    Mp3,
}

/// What the recogniser makes of a recording.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sound {
    InProcess(AudioFormat),
    /// No decoder here: the product's media toolchain reads it.
    Managed,
}

/// The RIFF/WAVE encodings read here: PCM of 8, 16, 24 or 32 bits, and 32-bit float.
const PCM: u16 = 1;
const FLOAT: u16 = 3;
/// The extensible `fmt ` chunk, which names the real encoding in a GUID.
const EXTENSIBLE: u16 = 0xFFFE;

/// ASF's header GUID: a WMA file begins with it.
const ASF_MAGIC: [u8; 16] = [
    0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11, 0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];

/// AC-3's sync word.
const AC3_SYNC: [u8; 2] = [0x0B, 0x77];

/// What a recording's bytes are; `None` when not a sound.
fn sound_of(bytes: &[u8]) -> Option<Sound> {
    match after_id3(bytes) {
        // A tagged file: the frames behind the tag decide.
        Some(frames) => sound_of_frames(frames).or(Some(Sound::InProcess(AudioFormat::Mp3))),
        None => sound_of_frames(bytes),
    }
}

/// The bytes after a leading ID3v2 tag, whose header carries its length.
fn after_id3(bytes: &[u8]) -> Option<&[u8]> {
    let size = bytes.get(6..10).filter(|_| bytes.starts_with(b"ID3"))?;
    let length = size.iter().fold(0usize, |length, byte| {
        (length << 7) | usize::from(byte & 0x7F)
    });
    bytes.get(length.saturating_add(10)..)
}

/// What the bytes are, with no tag in front.
fn sound_of_frames(bytes: &[u8]) -> Option<Sound> {
    if is_wav(bytes) {
        // The `fmt ` chunk decides: PCM and float here, else the toolchain's.
        return Some(match wav_layout(bytes) {
            Some(wav) if wav.in_process() => Sound::InProcess(AudioFormat::Wav),
            _ => Sound::Managed,
        });
    }
    if bytes.starts_with(b"OggS") {
        return Some(ogg_sound(bytes));
    }
    if is_mpeg_sync(bytes) {
        return Some(mpeg_sound(bytes));
    }
    (bytes.starts_with(b"fLaC")
        || bytes.starts_with(b"caff")
        || bytes.starts_with(&ASF_MAGIC)
        || bytes.starts_with(&AC3_SYNC)
        || is_mp4(bytes)
        || is_aiff(bytes)
        || is_amr(bytes))
    .then_some(Sound::Managed)
}

fn is_wav(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

fn is_aiff(bytes: &[u8]) -> bool {
    bytes.len() >= 12
        && &bytes[0..4] == b"FORM"
        && (&bytes[8..12] == b"AIFF" || &bytes[8..12] == b"AIFC")
}

fn is_amr(bytes: &[u8]) -> bool {
    bytes.starts_with(b"#!AMR\n") || bytes.starts_with(b"#!AMR-WB\n")
}

/// Whether these bytes begin an M4A or M4B: an MP4 family file, first box `ftyp`.
fn is_mp4(bytes: &[u8]) -> bool {
    matches!(bytes.get(4..8), Some(b"ftyp"))
}

/// Whether these bytes begin an MPEG audio frame: the sync, then a defined header.
fn is_mpeg_sync(bytes: &[u8]) -> bool {
    let (Some(first), Some(second), Some(third)) = (bytes.first(), bytes.get(1), bytes.get(2))
    else {
        return false;
    };
    *first == 0xFF
        && second & 0xE0 == 0xE0
        // Version field: 0b01 is reserved.
        && second & 0x18 != 0x08
        // Bitrate index: 0b1111 is not a bitrate.
        && third >> 4 != 0x0F
        // Sample rate index: 0b11 is reserved.
        && (third >> 2) & 0x03 != 0x03
}

/// Raw MPEG audio: layer III is MP3, read here; the rest is not.
fn mpeg_sound(bytes: &[u8]) -> Sound {
    if bytes[1] & 0x06 == 0x02 {
        Sound::InProcess(AudioFormat::Mp3)
    } else {
        Sound::Managed
    }
}

/// An OGG first packet names its codec: Opus here, else the toolchain's.
fn ogg_sound(bytes: &[u8]) -> Sound {
    let first = ogg::reading::PacketReader::new(std::io::Cursor::new(bytes))
        .read_packet()
        .ok()
        .flatten();
    match first {
        Some(packet) if packet.data.starts_with(b"OpusHead") => Sound::InProcess(AudioFormat::Opus),
        _ => Sound::Managed,
    }
}

/// How much of a file is read to ask what it holds.
const HEAD: usize = 64 * 1024;

/// What this file is: its bytes first, then a name the media path reads as a sound.
pub(crate) fn sound_of_file(path: &Path) -> std::io::Result<Option<Sound>> {
    sniff(path).map(|(_, _, sound)| sound)
}

/// The bytes a sniff needed, and whether they are the whole file.
fn sniff(path: &Path) -> std::io::Result<(Vec<u8>, bool, Option<Sound>)> {
    let (head, whole) = read_head(path)?;
    // A WAV's codec is only in its `fmt ` chunk, which a chunk list past the head hides.
    if !whole && is_wav(&head) && wav_layout(&head).is_none() {
        let bytes = std::fs::read(path)?;
        let sound = sound_of(&bytes).or_else(|| named_sound(path));
        return Ok((bytes, true, sound));
    }
    let sound = sound_of(&head).or_else(|| named_sound(path));
    Ok((head, whole, sound))
}

fn read_head(path: &Path) -> std::io::Result<(Vec<u8>, bool)> {
    use std::io::Read as _;
    let mut head = Vec::with_capacity(HEAD);
    std::fs::File::open(path)?
        .take(HEAD as u64)
        .read_to_end(&mut head)?;
    let whole = head.len() < HEAD;
    Ok((head, whole))
}

/// The sound a name claims when its bytes name no codec: its decoder here, or the toolchain's.
fn named_sound(path: &Path) -> Option<Sound> {
    if !crate::util::is_audio_extension(path) {
        return None;
    }
    let name = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match name.as_str() {
        "wav" => Sound::InProcess(AudioFormat::Wav),
        "ogg" | "oga" | "opus" => Sound::InProcess(AudioFormat::Opus),
        "mp3" => Sound::InProcess(AudioFormat::Mp3),
        _ => Sound::Managed,
    })
}

/// One conversion at a time: a burst must not put several decodes on the machine.
static CONVERTING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// A recording as the engine's input, or the toolchain marker.
enum Read {
    /// Decoded here: the samples, and the rate they were taken at.
    Ready(Vec<f32>, u32),
    /// A sound this process has no decoder for.
    Convert,
}

/// The whole recording as the engine's input: mono f32 at its own rate.
pub(crate) async fn samples_of(path: &Path) -> Result<(Vec<f32>, u32)> {
    let owned = path.to_owned();
    match tokio::task::spawn_blocking(move || read(&owned))
        .await
        .context("Audio decode task panicked")??
    {
        Read::Ready(samples, rate) => Ok((samples, rate)),
        Read::Convert => convert(path).await,
    }
}

/// A recording read in one pass: the codec from its head, then the sound.
fn read(path: &Path) -> Result<Read> {
    let (bytes, whole, sound) =
        sniff(path).with_context(|| format!("Failed to read audio file: {}", path.display()))?;
    match sound {
        None => bail!("{} is not a recording", path.display()),
        Some(Sound::Managed) => Ok(Read::Convert),
        Some(Sound::InProcess(format)) => {
            let bytes = if whole {
                bytes
            } else {
                std::fs::read(path)
                    .with_context(|| format!("Failed to read audio file: {}", path.display()))?
            };
            decode_in_process(&bytes, format, path)
                .map(|(samples, rate)| Read::Ready(samples, rate))
        }
    }
}

/// A file read here, decoded: a piece of a media read's sound track.
pub(crate) fn decode_file_in_process(path: &Path) -> Result<(Vec<f32>, u32)> {
    match read(path)? {
        Read::Ready(samples, rate) => Ok((samples, rate)),
        Read::Convert => bail!(
            "{} is not a sound this process reads itself",
            path.display()
        ),
    }
}

/// No decoder here: ffmpeg converts it to 16 kHz mono WAV, one at a time.
async fn convert(path: &Path) -> Result<(Vec<f32>, u32)> {
    use crate::ffmpeg::FfmpegError;

    let audio = {
        let _one = CONVERTING.lock().await;
        crate::ffmpeg::convert_audio(path).await.map_err(|error| {
            let reason = match error {
                FfmpegError::Unavailable(reason) => reason,
                FfmpegError::NoAudioTrack | FfmpegError::NoVideoTrack => {
                    "it holds no sound to read".to_string()
                }
                FfmpegError::Undecodable => "it holds no sound the product can decode".to_string(),
                FfmpegError::TimedOut => {
                    "it could not be converted within the time a conversion is given".to_string()
                }
                FfmpegError::InvalidOptions(reason) => reason.to_string(),
            };
            anyhow::anyhow!("{} cannot be read: {reason}", path.display())
        })?
    };
    let converted = audio.path().to_owned();
    let owned = path.to_owned();
    tokio::task::spawn_blocking(move || {
        let bytes = std::fs::read(&converted).with_context(|| {
            format!("Failed to read the converted sound of {}", owned.display())
        })?;
        decode_in_process(&bytes, AudioFormat::Wav, &owned)
    })
    .await
    .context("Audio decode task panicked")?
}

/// Decode bytes read here to mono f32 at their own rate; no frames decodes to nothing.
fn decode_in_process(bytes: &[u8], format: AudioFormat, path: &Path) -> Result<(Vec<f32>, u32)> {
    if bytes.len() < 8 {
        bail!("Audio file too small: {}", path.display());
    }
    match format {
        AudioFormat::Wav => decode_wav(bytes, path),
        AudioFormat::Opus => decode_opus_from_ogg(bytes, path),
        AudioFormat::Mp3 => decode_mp3(bytes, path),
    }
}

/// A WAV's chunks: the declared encoding, and where its sound sits.
struct Wav {
    format: u16,
    channels: u16,
    rate: u32,
    bits: u16,
    sound: (usize, usize),
}

impl Wav {
    /// Whether this process decodes the encoding: PCM 8-32 bits or float 32.
    fn in_process(&self) -> bool {
        matches!(
            (self.format, self.bits),
            (PCM, 8 | 16 | 24 | 32) | (FLOAT, 32)
        )
    }
}

/// Walk a WAV's chunk list rather than assume it; the last `data` chunk is the sound.
fn wav_layout(bytes: &[u8]) -> Option<Wav> {
    if !is_wav(bytes) {
        return None;
    }
    let mut format = None;
    let mut channels = 0u16;
    let mut rate = 0u32;
    let mut bits = 0u16;
    let mut sound = None;
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let len = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap_or_default()) as usize;
        let body = at + 8;
        match id {
            b"fmt " if len >= 16 && body + 16 <= bytes.len() => {
                format = Some(u16::from_le_bytes([bytes[body], bytes[body + 1]]));
                channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]);
                rate = u32::from_le_bytes(bytes[body + 4..body + 8].try_into().unwrap_or_default());
                bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
                if format == Some(EXTENSIBLE) && len >= 26 && body + 26 <= bytes.len() {
                    format = Some(u16::from_le_bytes([bytes[body + 24], bytes[body + 25]]));
                }
            }
            b"data" => {
                let len = len.min(bytes.len().saturating_sub(body));
                sound = Some((body, len));
            }
            _ => {}
        }
        at = body.saturating_add(len + (len & 1));
    }
    Some(Wav {
        format: format?,
        channels,
        rate,
        bits,
        sound: sound?,
    })
}

/// A WAV into mono f32 at its declared rate: PCM 8/16/24/32 and float 32, averaged to mono.
#[expect(clippy::cast_precision_loss)]
fn decode_wav(data: &[u8], path: &Path) -> Result<(Vec<f32>, u32)> {
    let Some(wav) = wav_layout(data) else {
        bail!("{} is not a RIFF/WAVE file holding a sound", path.display());
    };
    if wav.channels == 0 || wav.rate == 0 {
        bail!(
            "{} declares {} channels at {} Hz",
            path.display(),
            wav.channels,
            wav.rate
        );
    }
    let Wav {
        format,
        channels,
        rate,
        bits,
        sound: (from, len),
    } = wav;
    // The encoding is the whole decoder: anything else is refused.
    let sample: fn(&[u8]) -> f32 = match (format, bits) {
        (PCM, 8) => |bytes| f32::from(bytes[0]) / 128.0 - 1.0,
        (PCM, 16) => |bytes| f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / 32768.0,
        (PCM, 24) => |bytes| {
            (i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8) as f32 / 8_388_608.0
        },
        (PCM, 32) => |bytes| {
            i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as f32 / 2_147_483_648.0
        },
        (FLOAT, 32) => |bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => bail!(
            "{} is not PCM or float audio (format {}, {} bits)",
            path.display(),
            format,
            bits
        ),
    };
    let width = usize::from(bits / 8);
    let frames = len / (width * usize::from(channels));
    // No frames is a valid file holding no sound, so it decodes to nothing.
    if frames == 0 {
        return Ok((Vec::new(), rate));
    }
    let channels = usize::from(channels);
    let mut samples = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut sum = 0f32;
        for channel in 0..channels {
            let at = from + (frame * channels + channel) * width;
            sum += sample(&data[at..at + width]);
        }
        samples.push(sum / channels as f32);
    }
    Ok((samples, rate))
}

/// Decode an OGG/Opus file into mono f32 at 16 kHz through the pure-Rust `opus_decoder`.
fn decode_opus_from_ogg(data: &[u8], path: &Path) -> Result<(Vec<f32>, u32)> {
    use ogg::reading::PacketReader;
    use std::io::Cursor;

    let cursor = Cursor::new(data);
    let mut reader = PacketReader::new(cursor);
    let sample_rate: u32 = 16_000;
    let mut decoder: Option<opus_decoder::OpusDecoder> = None;
    let mut channels: usize = 1; // Will be set from OpusHead
    let mut samples: Vec<f32> = Vec::new();

    loop {
        let packet = match reader.read_packet() {
            Ok(Some(pkt)) => pkt,
            Ok(None) => break, // End of stream
            Err(e) => {
                warn!(path = %path.display(), error = %e, "OGG demux error, stopping");
                break;
            }
        };

        let packet_data = packet.data;

        if decoder.is_none() {
            if packet_data.starts_with(b"OpusHead") {
                if packet_data.len() < 18 {
                    bail!("Invalid Opus identification header (too short)");
                }
                channels = packet_data[9] as usize;
                match opus_decoder::OpusDecoder::new(sample_rate, channels) {
                    Ok(d) => {
                        decoder = Some(d);
                    }
                    Err(e) => {
                        bail!("Failed to create Opus decoder: {e:?}");
                    }
                }
            } else {
                bail!("OGG file does not contain Opus data");
            }
            continue;
        }

        // Skip the OpusTags header: decode_float reports it as an error.
        if packet_data.starts_with(b"OpusTags") {
            continue;
        }

        if packet_data.is_empty() {
            continue; // Empty packet
        }

        // Max packet: ~120 ms at 48 kHz stereo = 5760 samples/channel; the buffer has margin.
        let max_pcm_len = 5760 * channels.max(2);
        let mut pcm = vec![0.0f32; max_pcm_len];
        let Some(dec) = decoder.as_mut() else {
            bail!("Opus decoder not initialized — missing OpusHead header");
        };
        match dec.decode_float(&packet_data, &mut pcm, false) {
            Ok(n_per_channel) => {
                if channels == 1 {
                    samples.extend_from_slice(&pcm[..n_per_channel]);
                } else {
                    // Stereo → mono by the midpoint: no overflow, rounds like (l + r) * 0.5.
                    for i in 0..n_per_channel {
                        samples.push(pcm[i * 2].midpoint(pcm[i * 2 + 1]));
                    }
                }
            }
            Err(e) => {
                warn!(path = %path.display(), error = ?e, "Opus decode error, skipping packet");
            }
        }
    }

    if samples.is_empty() {
        bail!("No audio decoded from {}", path.display());
    }

    Ok((samples, sample_rate))
}

/// Decode an MP3 into mono f32 at its own rate through `minimp3`, a C library wrapper.
#[expect(clippy::cast_precision_loss)]
fn decode_mp3(data: &[u8], path: &Path) -> Result<(Vec<f32>, u32)> {
    use minimp3::Decoder as Mp3Decoder;

    let mut decoder = Mp3Decoder::new(data);
    let mut samples: Vec<f32> = Vec::new();
    let mut sample_rate: u32 = 0;

    loop {
        match decoder.next_frame() {
            Ok(frame) => {
                if sample_rate == 0 {
                    sample_rate = u32::try_from(frame.sample_rate).unwrap_or_default();
                }

                let n_ch = frame.channels;
                if n_ch == 1 {
                    for &val in &frame.data {
                        samples.push(f32::from(val) / 32768.0);
                    }
                } else {
                    for chunk in frame.data.chunks(n_ch) {
                        let mono: f32 = chunk.iter().map(|&v| f32::from(v)).sum::<f32>()
                            / n_ch as f32
                            / 32768.0;
                        samples.push(mono);
                    }
                }
            }
            Err(minimp3::Error::Eof) => break,
            Err(e) => {
                warn!(path = %path.display(), error = %e, "MP3 decode error, stopping");
                break;
            }
        }
    }

    if samples.is_empty() {
        bail!("No audio decoded from {}", path.display());
    }
    if sample_rate == 0 {
        bail!("{} declares no sample rate", path.display());
    }

    Ok((samples, sample_rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WAV of `frames` frames: `bits` per sample, `channels` channels, all the same value.
    fn wav(bits: u16, format: u16, channels: u16, rate: u32, frames: usize) -> Vec<u8> {
        let width = usize::from(bits / 8);
        let data = vec![0u8; frames * width * usize::from(channels)];
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(
            &u32::try_from(36 + data.len())
                .expect("a small wav")
                .to_le_bytes(),
        );
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        out.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(
            &u32::try_from(data.len())
                .expect("a small wav")
                .to_le_bytes(),
        );
        out.extend_from_slice(&data);
        out
    }

    /// An OGG stream whose first packet is `packet`, from the crate's own muxer.
    fn ogg(packet: &[u8]) -> Vec<u8> {
        use ogg::writing::{PacketWriteEndInfo, PacketWriter};
        let mut out = Vec::new();
        let mut writer = PacketWriter::new(std::io::Cursor::new(&mut out));
        writer
            .write_packet(packet, 0, PacketWriteEndInfo::EndPage, 0)
            .expect("an ogg page");
        out
    }

    /// `frames` behind an ID3v2 tag of `tag` bytes.
    fn tagged(tag: usize, frames: &[u8]) -> Vec<u8> {
        let mut out = b"ID3\x04\x00\x00".to_vec();
        let size = u32::try_from(tag).expect("a small tag");
        // The tag's length, seven bits to a byte, most significant first.
        let byte = |shift: u32| u8::try_from((size >> shift) & 0x7F).expect("seven bits");
        out.extend_from_slice(&[byte(21), byte(14), byte(7), byte(0)]);
        out.resize(out.len() + tag, 0);
        out.extend_from_slice(frames);
        out
    }

    /// A tag says nothing about the codec: the frames behind it decide.
    #[test]
    fn a_tag_never_decides_the_codec() {
        let adts = [0xFF, 0xF1, 0x50, 0x80, 0, 0, 0, 0];
        assert_eq!(sound_of(&tagged(64, &adts)), Some(Sound::Managed));
        let mp3 = [0xFF, 0xFB, 0x90, 0x00, 0, 0, 0, 0];
        assert_eq!(
            sound_of(&tagged(64, &mp3)),
            Some(Sound::InProcess(AudioFormat::Mp3))
        );
        // Frames that name nothing are the ordinary tagged MP3: minimp3 skips the tag.
        assert_eq!(
            sound_of(&tagged(64, b"\0\0\0\0")),
            Some(Sound::InProcess(AudioFormat::Mp3))
        );
        // A tag claiming more bytes than the file holds hides its frames.
        assert_eq!(sound_of(b"ID3\x04\x00\x00\x7F\x7F\x7F\x7F"), None);
    }

    /// An OGG first packet names its codec: Opus here, Vorbis in the toolchain.
    #[test]
    fn the_codec_inside_decides_not_the_name() {
        assert_eq!(
            sound_of(&ogg(
                b"OpusHead\x01\x01\x00\x00\x80\xbb\x00\x00\x00\x00\x00"
            )),
            Some(Sound::InProcess(AudioFormat::Opus))
        );
        assert_eq!(sound_of(&ogg(b"\x01vorbis\0\0\0\0")), Some(Sound::Managed));
    }

    #[serial_test::serial(ffmpeg_live, ffmpeg_releases)]
    /// A file under a name the media path reads is a recording even when its bytes say nothing.
    #[test]
    fn a_files_name_says_what_it_is_but_never_what_it_holds() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let file = |name: &str, bytes: &[u8]| {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).expect("a file");
            path
        };
        // Bytes that name no codec: the name says which decoder it gets.
        assert_eq!(
            sound_of_file(&file("a.m4a", b"\0\0\0\0\0\0\0\0")).expect("a file"),
            Some(Sound::Managed)
        );
        assert_eq!(
            sound_of_file(&file("a.wav", b"\0\0\0\0\0\0\0\0")).expect("a file"),
            Some(Sound::InProcess(AudioFormat::Wav))
        );
        // Bytes that name one decide it, whatever the name says.
        assert_eq!(
            sound_of_file(&file("a.ogg", &ogg(b"\x01vorbis\0\0\0\0"))).expect("a file"),
            Some(Sound::Managed)
        );
        assert_eq!(
            sound_of_file(&file("a.wav", &wav(8, 6, 1, 8_000, 8))).expect("a file"),
            Some(Sound::Managed)
        );
    }
}
