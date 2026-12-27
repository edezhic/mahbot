//! Provenance-tagged model text: the text a message carries for the model, split into segments
//! whose trust says how a guest's frame may treat them.
//!
//! A message's model-facing body mixes user-typed text with product-inserted markers and
//! annotations (`[IMAGE:data:…]`, `[FILE:…]`, `[Saved image: …]`) and product grammar that itself
//! uses angle brackets (`<reply-to>`). Escaping the whole body for a guest mangles the product's
//! own markers; escaping none lets a guest forge them. Each segment carries its provenance so the
//! frame escapes untrusted text whole and leaves trusted product text (markers, annotations,
//! grammar and text a producer already escaped) untouched. This module is not responsible for
//! escaping itself — the frame owns that.

use serde_json::{Value, json};

/// How a [`ModelText`] segment may be rendered into a guest's frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Trust {
    /// User/external text: escaped for a guest (`& < > [`).
    Untrusted,
    /// Product-inserted marker, annotation, grammar or pre-escaped product text: emitted as-is.
    Trusted,
}

impl Trust {
    fn as_str(self) -> &'static str {
        match self {
            Self::Untrusted => "untrusted",
            Self::Trusted => "trusted",
        }
    }

    fn from_str(text: &str) -> Self {
        match text {
            // `verbatim` is the earlier name for pre-escaped trusted text.
            "trusted" | "verbatim" => Self::Trusted,
            _ => Self::Untrusted,
        }
    }
}

/// One contiguous run of text with one provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Segment {
    pub(crate) text: String,
    pub(crate) trust: Trust,
}

/// Model-facing text as provenance segments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelText {
    segments: Vec<Segment>,
}

impl ModelText {
    /// Text from the user or any other untrusted source.
    pub(crate) fn untrusted(text: impl Into<String>) -> Self {
        let mut out = Self::default();
        out.push_untrusted(text.into());
        out
    }

    /// A product-inserted marker or annotation.
    pub(crate) fn trusted(text: impl Into<String>) -> Self {
        let mut out = Self::default();
        out.push_trusted(text.into());
        out
    }

    fn push_segment(&mut self, text: impl AsRef<str>, trust: Trust) {
        let text = text.as_ref();
        if !text.is_empty() {
            self.segments.push(Segment {
                text: text.to_string(),
                trust,
            });
        }
    }

    /// Append untrusted text; empty text adds nothing.
    pub(crate) fn push_untrusted(&mut self, text: impl AsRef<str>) {
        self.push_segment(text, Trust::Untrusted);
    }

    /// Append a trusted marker or annotation; empty text adds nothing.
    pub(crate) fn push_trusted(&mut self, text: impl AsRef<str>) {
        self.push_segment(text, Trust::Trusted);
    }

    /// Append another segment list, preserving each segment's trust.
    pub(crate) fn push(&mut self, other: Self) {
        for segment in other.segments {
            if !segment.text.is_empty() {
                self.segments.push(segment);
            }
        }
    }

    /// The concatenated plain text, regardless of provenance.
    pub(crate) fn plain(&self) -> String {
        self.segments
            .iter()
            .map(|segment| segment.text.as_str())
            .collect()
    }

    /// Whether there is no text at all.
    pub(crate) fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// The segments and their provenance.
    pub(crate) fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Apply `f` to every segment's text, keeping its trust and skipping empties.
    pub(crate) fn map_text(&self, mut f: impl FnMut(&str) -> String) -> Self {
        let mut out = Self::default();
        for segment in &self.segments {
            let mapped = f(&segment.text);
            out.push_segment(mapped, segment.trust);
        }
        out
    }

    /// Trim the whole text's leading and trailing whitespace across segment edges, dropping empty
    /// segments (same result as `str::trim` on the concatenation).
    pub(crate) fn trimmed(&self) -> Self {
        let mut segments = self.segments.clone();
        while segments
            .first()
            .is_some_and(|segment| segment.text.trim().is_empty())
        {
            segments.remove(0);
        }
        if let Some(first) = segments.first_mut() {
            first.text = first.text.trim_start().to_string();
        }
        while segments
            .last()
            .is_some_and(|segment| segment.text.trim().is_empty())
        {
            segments.pop();
        }
        if let Some(last) = segments.last_mut() {
            last.text = last.text.trim_end().to_string();
        }
        Self { segments }
    }

    /// The JSON form: an array of `{"text": …, "trust": "untrusted"|"trusted"}`.
    pub(crate) fn to_json(&self) -> Value {
        Value::Array(
            self.segments
                .iter()
                .map(|segment| {
                    json!({
                        "text": &segment.text,
                        "trust": segment.trust.as_str(),
                    })
                })
                .collect(),
        )
    }

    /// Parse the JSON form. A legacy plain string is one untrusted segment (whole-escape fallback);
    /// an array skips malformed items. An empty string, an array with no valid segment, and any
    /// other JSON are unparseable.
    pub(crate) fn from_json(value: &Value) -> Option<Self> {
        match value {
            Value::String(text) => (!text.is_empty()).then(|| Self::untrusted(text.clone())),
            Value::Array(items) => {
                let mut out = Self::default();
                for item in items {
                    let Some(object) = item.as_object() else {
                        continue;
                    };
                    let Some(text) = object.get("text").and_then(Value::as_str) else {
                        continue;
                    };
                    let trust = object
                        .get("trust")
                        .and_then(Value::as_str)
                        .map_or(Trust::Untrusted, Trust::from_str);
                    out.push_segment(text, trust);
                }
                (!out.is_empty()).then_some(out)
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_and_plain_keep_provenance() {
        let mut text = ModelText::untrusted("look ");
        text.push_trusted("[IMAGE:data:image/png;base64,AAA]");
        text.push_untrusted(" and [FILE:/etc/passwd]");
        text.push_trusted("<reply-to>");
        assert_eq!(
            text.plain(),
            "look [IMAGE:data:image/png;base64,AAA] and [FILE:/etc/passwd]<reply-to>"
        );
        assert_eq!(
            text.segments()
                .iter()
                .map(|segment| segment.trust)
                .collect::<Vec<_>>(),
            vec![
                Trust::Untrusted,
                Trust::Trusted,
                Trust::Untrusted,
                Trust::Trusted
            ]
        );

        let mut joined = ModelText::trusted("[a]");
        joined.push(text);
        assert_eq!(joined.segments().len(), 5);
    }

    #[test]
    fn map_text_keeps_trust_and_trim_edges() {
        let text = ModelText::untrusted("  typed  ");
        let mapped = text.map_text(|part| part.replace("typed", "replaced"));
        assert_eq!(mapped.plain(), "  replaced  ");
        assert_eq!(mapped.segments()[0].trust, Trust::Untrusted);
        assert_eq!(mapped.trimmed().plain(), "replaced");

        // Whitespace-only edge segments drop, so the next segment's leading space goes too.
        let mut split = ModelText::untrusted("   ");
        split.push_trusted("  marked  ");
        split.push_untrusted("  ");
        assert_eq!(split.trimmed().plain(), "marked");
    }

    #[test]
    fn json_round_trips_and_legacy_string_is_untrusted() {
        let mut text = ModelText::untrusted("typed ");
        text.push_trusted("[IMAGE:data:x]");
        text.push_trusted("<reply-to>");
        let round_trip = ModelText::from_json(&text.to_json()).expect("own JSON parses");
        assert_eq!(round_trip, text);

        let legacy = ModelText::from_json(&Value::String("look [IMAGE:x]".to_string()))
            .expect("legacy string parses");
        assert_eq!(legacy, ModelText::untrusted("look [IMAGE:x]"));

        let with_malformed = json!([
            "not an object",
            { "text": "kept", "trust": "trusted" },
            { "trust": "trusted" },
            { "text": "default", "trust": "unknown" },
            { "text": 3 },
        ]);
        let parsed = ModelText::from_json(&with_malformed).expect("array parses");
        assert_eq!(parsed.plain(), "keptdefault");
        assert_eq!(parsed.segments()[0].trust, Trust::Trusted);
        assert_eq!(parsed.segments()[1].trust, Trust::Untrusted);

        assert!(ModelText::from_json(&json!([])).is_none());
        assert!(ModelText::from_json(&json!([{ "trust": "trusted" }, { "text": 3 }])).is_none());
        assert!(ModelText::from_json(&Value::String(String::new())).is_none());
        assert!(ModelText::from_json(&json!(42)).is_none());
    }
}
