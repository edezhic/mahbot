//! Per-endpoint zero-data-retention compatibility for the OpenRouter benchmark, read from
//! OpenRouter's ZDR endpoint list (`GET /endpoints/zdr`).
//!
//! Matching is exact on `(model_id, tag)` where `model_id` is the permaslug the endpoints listing
//! reports for the benched model, not the requested id. Informational only: nothing in discovery,
//! selection, ordering, routing or the benchmark requests depends on it.

use serde::{Deserialize, Serialize};

use crate::bench_openrouter::discovery::DiscoveryClient;

const ZDR_URL: &str = "https://openrouter.ai/api/v1/endpoints/zdr";

/// The `source` of a snapshot whose list could not be obtained or parsed.
pub(crate) const UNAVAILABLE: &str = "unavailable";

/// The `source` of a snapshot whose list was obtained.
pub(crate) const OBTAINED: &str = "openrouter";

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub(crate) struct ZdrEntry {
    pub model_id: String,
    pub tag: String,
    #[serde(default)]
    pub safety_retention: bool,
}

#[derive(Deserialize)]
struct ZdrResponse {
    data: Vec<ZdrEntry>,
}

/// Whether a row's endpoint is in OpenRouter's ZDR list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Zdr {
    Yes { safety_retention: bool },
    No,
    Unknown,
}

impl Zdr {
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Yes { .. } => "yes",
            Self::No => "no",
            Self::Unknown => "unknown",
        }
    }

    /// `Some` only for a ZDR endpoint; `no` and `unknown` have no retention reading.
    #[must_use]
    pub(crate) fn safety_retention(self) -> Option<bool> {
        match self {
            Self::Yes { safety_retention } => Some(safety_retention),
            Self::No | Self::Unknown => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ZdrSnapshot {
    /// `None` when the list could not be obtained or parsed.
    pub entries: Option<Vec<ZdrEntry>>,
}

impl ZdrSnapshot {
    #[must_use]
    pub(crate) fn unavailable() -> Self {
        Self { entries: None }
    }

    #[must_use]
    pub(crate) fn source_label(&self) -> &str {
        if self.entries.is_some() {
            OBTAINED
        } else {
            UNAVAILABLE
        }
    }

    /// Exact `(model_id, tag)` match. A list that was obtained without a matching pair is
    /// [`Zdr::No`]; [`Zdr::Unknown`] means only that the list could not be obtained. Duplicate
    /// entries take the strictest retention reading.
    #[must_use]
    pub(crate) fn value_for(&self, model_id: &str, tag: &str) -> Zdr {
        let Some(entries) = &self.entries else {
            return Zdr::Unknown;
        };
        let mut matched = false;
        let mut safety_retention = false;
        for entry in entries {
            if entry.model_id == model_id && entry.tag == tag {
                matched = true;
                safety_retention |= entry.safety_retention;
            }
        }
        if matched {
            Zdr::Yes { safety_retention }
        } else {
            Zdr::No
        }
    }
}

/// Fetch the ZDR list once per run; any transport, status or schema failure degrades to
/// [`ZdrSnapshot::unavailable`] with a warning, so the run continues.
pub(crate) async fn resolve(client: &DiscoveryClient) -> ZdrSnapshot {
    let value = match client.fetch_json(ZDR_URL).await {
        Ok(value) => value,
        Err(error) => {
            warn_unavailable(&error);
            return ZdrSnapshot::unavailable();
        }
    };
    match serde_json::from_value::<ZdrResponse>(value) {
        Ok(response) => ZdrSnapshot {
            entries: Some(response.data),
        },
        Err(error) => {
            warn_unavailable(&error);
            ZdrSnapshot::unavailable()
        }
    }
}

fn warn_unavailable(reason: &dyn std::fmt::Display) {
    eprintln!("Warning: ZDR endpoint list unavailable ({ZDR_URL}): {reason}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(entries: &[(&str, &str, bool)]) -> ZdrSnapshot {
        ZdrSnapshot {
            entries: Some(
                entries
                    .iter()
                    .map(|&(model_id, tag, safety_retention)| ZdrEntry {
                        model_id: model_id.to_string(),
                        tag: tag.to_string(),
                        safety_retention,
                    })
                    .collect(),
            ),
        }
    }

    #[test]
    fn matches_exactly_on_model_id_and_tag() {
        let zdr = snapshot(&[
            ("acme/model-1", "acme-a/fp8", false),
            ("acme/model-1", "acme-b/fp8", true),
        ]);
        assert_eq!(
            zdr.value_for("acme/model-1", "acme-a/fp8"),
            Zdr::Yes {
                safety_retention: false
            }
        );
        assert_eq!(
            zdr.value_for("acme/model-1", "acme-b/fp8"),
            Zdr::Yes {
                safety_retention: true
            }
        );
        assert_eq!(zdr.value_for("acme/model-1", "acme-c/fp8"), Zdr::No);
        // A different model id never matches, even with the same tag.
        assert_eq!(zdr.value_for("acme/model-1:batch", "acme-a/fp8"), Zdr::No);
        // No prefix matching: a parent slug is not a match.
        assert_eq!(zdr.value_for("acme/model-1", "acme-a"), Zdr::No);
    }

    #[test]
    fn an_obtained_list_matching_nothing_is_no_not_unknown() {
        let zdr = snapshot(&[("other/model", "acme-a/fp8", false)]);
        assert_eq!(zdr.source_label(), OBTAINED);
        assert_eq!(zdr.value_for("acme/model-1", "acme-a/fp8"), Zdr::No);
        assert_eq!(
            snapshot(&[]).value_for("acme/model-1", "acme-a/fp8"),
            Zdr::No
        );
    }

    #[test]
    fn an_unavailable_list_reads_unknown() {
        let zdr = ZdrSnapshot::unavailable();
        assert_eq!(zdr.source_label(), UNAVAILABLE);
        assert_eq!(zdr.value_for("acme/model-1", "acme-a/fp8"), Zdr::Unknown);
        assert_eq!(Zdr::Unknown.as_str(), "unknown");
        assert_eq!(Zdr::Unknown.safety_retention(), None);
        assert_eq!(Zdr::No.safety_retention(), None);
    }

    #[test]
    fn duplicate_entries_take_the_strictest_retention_reading() {
        let zdr = snapshot(&[
            ("acme/model-1", "acme-a/fp8", false),
            ("acme/model-1", "acme-a/fp8", true),
        ]);
        assert_eq!(
            zdr.value_for("acme/model-1", "acme-a/fp8"),
            Zdr::Yes {
                safety_retention: true
            }
        );
    }

    #[test]
    fn malformed_response_does_not_parse() {
        let missing_data = serde_json::json!({"entries": []});
        assert!(serde_json::from_value::<ZdrResponse>(missing_data).is_err());
        let bad_entry = serde_json::json!({"data": [{"tag": "acme-a/fp8"}]});
        assert!(serde_json::from_value::<ZdrResponse>(bad_entry).is_err());
        let parsed = serde_json::json!({
            "data": [{"model_id": "acme/model-1", "tag": "acme-a/fp8", "safety_retention": true}]
        });
        let response = serde_json::from_value::<ZdrResponse>(parsed).expect("valid list");
        assert_eq!(response.data.len(), 1);
        assert!(response.data[0].safety_retention);
    }
}
