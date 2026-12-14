//! The one `ffprobe` document the product reads: a pure function of the JSON `ffprobe` prints,
//! which is what the tests feed it.

use std::time::Duration;

use super::ClipInfo;

/// The facts [`ClipInfo`] needs from one `-print_format json` document, or `None` when it names no
/// duration. A duration with no stream is a readable container holding neither track, not a read
/// failure; a corrupt or foreign file prints an empty object, sometimes with status 0. The file's
/// own size is not in the document, so `bytes` is left zero for the caller to fill.
pub(super) fn parse(json: &[u8]) -> Option<ClipInfo> {
    let document: serde_json::Value = serde_json::from_slice(json).ok()?;
    let no_streams = Vec::new();
    let streams = document["streams"].as_array().unwrap_or(&no_streams);

    let mut has_audio = false;
    let mut dimensions: Option<(u32, u32)> = None;
    let mut streamed: Option<f64> = None;
    let mut pictured: Option<f64> = None;
    let mut sounded: Option<f64> = None;
    for stream in streams {
        match stream["codec_type"].as_str() {
            Some("audio") => {
                has_audio = true;
                if let Some(seconds) = seconds(stream["duration"].as_str()) {
                    sounded = Some(sounded.map_or(seconds, |longest| longest.max(seconds)));
                }
            }
            // Cover art has its own video stream, not the file's video.
            Some("video") if stream["disposition"]["attached_pic"].as_u64() != Some(1) => {
                if let Some(seconds) = seconds(stream["duration"].as_str()) {
                    pictured = Some(pictured.map_or(seconds, |longest| longest.max(seconds)));
                }
                if dimensions.is_none()
                    && let (Some(width), Some(height)) =
                        (side(&stream["width"]), side(&stream["height"]))
                {
                    dimensions = Some(upright(width, height, rotation(stream)));
                }
            }
            _ => {}
        }
        if let Some(seconds) = seconds(stream["duration"].as_str()) {
            streamed = Some(streamed.map_or(seconds, |longest| longest.max(seconds)));
        }
    }

    let duration = seconds(document["format"]["duration"].as_str()).or(streamed)?;
    let duration = Duration::try_from_secs_f64(duration).ok()?;
    // A track can stop before its container; its own length says so.
    let stream_length = |seconds: Option<f64>| {
        seconds
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .map(|length| length.min(duration))
    };
    Some(ClipInfo {
        duration,
        dimensions,
        has_audio,
        picture: stream_length(pictured),
        sound: stream_length(sounded),
        bytes: 0,
    })
}

fn side(value: &serde_json::Value) -> Option<u32> {
    u32::try_from(value.as_u64()?).ok().filter(|side| *side > 0)
}

/// A duration in seconds; `ffprobe` prints it as a string or `N/A`.
fn seconds(value: Option<&str>) -> Option<f64> {
    let seconds: f64 = value?.parse().ok()?;
    (seconds.is_finite() && seconds >= 0.0).then_some(seconds)
}

/// The rotation in degrees; the display matrix beats the `rotate` tag.
fn rotation(stream: &serde_json::Value) -> i64 {
    let from_matrix = stream["side_data_list"]
        .as_array()
        .into_iter()
        .flatten()
        .find_map(|side_data| side_data["rotation"].as_f64());
    if let Some(degrees) = from_matrix {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a container's rotation is a whole number of degrees"
        )]
        return degrees.round() as i64;
    }
    stream["tags"]["rotate"]
        .as_str()
        .and_then(|tag| tag.parse().ok())
        .unwrap_or(0)
}

/// A viewer's dimensions: a quarter turn swaps them.
fn upright(width: u32, height: u32, rotation: i64) -> (u32, u32) {
    if rotation.rem_euclid(180) == 90 {
        (height, width)
    } else {
        (width, height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quarter_turn_reports_the_upright_size() {
        for (rotation, expected) in [(90, (720, 1280)), (-90, (720, 1280)), (270, (720, 1280))] {
            let document = format!(
                r#"{{"streams": [{{"codec_type": "video", "width": 1280, "height": 720,
                   "side_data_list": [{{"rotation": {rotation}}}]}}],
                   "format": {{"duration": "2.0"}}}}"#
            );
            let info = parse(document.as_bytes()).expect("a rotated clip is readable");
            assert_eq!(info.dimensions, Some(expected), "rotation {rotation}");
        }
        let upside_down = br#"{"streams": [{"codec_type": "video", "width": 1280, "height": 720,
                               "side_data_list": [{"rotation": 180}]}],
                               "format": {"duration": "2.0"}}"#;
        assert_eq!(
            parse(upside_down).expect("readable").dimensions,
            Some((1280, 720))
        );
        let tagged = br#"{"streams": [{"codec_type": "video", "width": 640, "height": 480,
                         "tags": {"rotate": "90"}}], "format": {"duration": "2.0"}}"#;
        assert_eq!(
            parse(tagged).expect("readable").dimensions,
            Some((480, 640))
        );
    }

    #[test]
    fn what_ffprobe_cannot_name_is_undecodable() {
        assert_eq!(parse(b"{\n\n}"), None);
        assert_eq!(parse(b""), None);
        assert_eq!(parse(b"not json at all"), None);
        // Timed but streamless: a fact about the file, not a read failure.
        let empty = parse(br#"{"format": {"duration": "2.0"}}"#).expect("a timed container");
        assert_eq!(empty.duration, Duration::from_secs(2));
        assert_eq!(empty.dimensions, None);
        assert!(!empty.has_audio);
        // Crafted media must not take the parse down.
        let absurd = br#"{"streams": [{"codec_type": "video", "width": 2, "height": 2}],
                          "format": {"duration": "1e30"}}"#;
        assert_eq!(parse(absurd), None, "a duration no Duration holds");
    }

    #[test]
    fn a_stream_that_stops_early_reports_its_own_length() {
        let document = br#"{
            "streams": [
                {"codec_type": "video", "width": 640, "height": 480, "duration": "5.000000"},
                {"codec_type": "audio", "duration": "10.000000"}
            ],
            "format": {"duration": "40.000000"}
        }"#;
        let info = parse(document).expect("a readable container");
        assert_eq!(info.duration, Duration::from_secs(40));
        assert_eq!(info.sound, Some(Duration::from_secs(10)));
        assert_eq!(info.picture, Some(Duration::from_secs(5)));
    }
}
