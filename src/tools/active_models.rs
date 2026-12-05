//! Rendering of the `<active-models-opts>` block from the live image/video model
//! catalogs, plus the persisted snapshot used for mid-session change detection.
//!
//! The block is injected into Assistant sessions at session start and re-emitted after
//! compaction, rendering only the models the account holds a tool for; only typed catalog fields
//! are rendered — never raw model name/description strings. Static per-model editing nuances render
//! whenever the active video model matches, independently of catalog availability; the remaining
//! sections are omitted (fail-open) when their catalog is unavailable and the static tool schema
//! applies.

use std::fmt::Write;

use super::{MAX_LIST_VALUES, format_durations, join_capped};
use crate::tools::custom::AccountTools;
use crate::tools::media_catalog::image::{self, ImageModelInfo, ParameterConstraint};
use crate::tools::media_catalog::video::{self, VideoModelInfo};

/// Snapshot of the model ids rendered in the current block, persisted to
/// `session_metadata.active_models` and compared against live config reads on each user
/// message. A field is `Some` only when that model's section actually rendered, so a
/// section absent from the block has no baseline and a later switch of it never fires a
/// change-info. Model ids only — a provider-endpoint switch under the same id is invisible
/// until the next compaction re-renders the block (accepted per ticket scope).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct ModelSnapshot {
    pub(crate) image: Option<String>,
    pub(crate) video: Option<String>,
}

impl ModelSnapshot {
    /// The account's active models, for the sides it holds a tool for: a model the account cannot
    /// use has no baseline, so a change of it is never announced.
    pub(crate) async fn from_user(user_name: &str, account: &AccountTools) -> Self {
        Self {
            image: if account.holds(ModelKind::Image.tool()) {
                Some(crate::users::resolve_image_gen_model(user_name).await)
            } else {
                None
            },
            video: if account.holds(ModelKind::Video.tool()) {
                Some(crate::users::resolve_video_model(user_name).await)
            } else {
                None
            },
        }
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        serde_json::json!({ "image": self.image, "video": self.video }).to_string()
    }

    /// `None` for an absent or malformed value — no baseline to compare against.
    #[must_use]
    pub(crate) fn from_json(s: &str) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_str(s).ok()?;
        Some(Self {
            image: v
                .get("image")
                .and_then(serde_json::Value::as_str)
                .map(String::from),
            video: v
                .get("video")
                .and_then(serde_json::Value::as_str)
                .map(String::from),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelKind {
    Image,
    Video,
}

impl ModelKind {
    #[must_use]
    pub(crate) fn label(self) -> &'static str {
        match self {
            ModelKind::Image => "image",
            ModelKind::Video => "video",
        }
    }

    /// The tool that produces this kind of media — the grant it follows.
    #[must_use]
    pub(crate) fn tool(self) -> &'static str {
        match self {
            ModelKind::Image => crate::tools::custom::GATED_IMAGE_GEN,
            ModelKind::Video => crate::tools::custom::GATED_VIDEO_GEN,
        }
    }
}

/// Render the full block for `user_name`'s active models, or `None` when no section
/// renders. Image and video render independently — an unavailable catalog suppresses only
/// its own section, and static editing nuances still render without a catalog entry. The
/// image side renders only when the account holds `image_gen` (or is the admin), the video side
/// only for `video_gen`, so a model the account cannot use never enters the block. The
/// returned snapshot records exactly which ids were rendered; the persisted baseline must
/// never be re-derived from the live per-user resolution.
pub(crate) async fn render_block(
    user_name: &str,
    account: &AccountTools,
) -> Option<(String, ModelSnapshot)> {
    let current = ModelSnapshot::from_user(user_name, account).await;
    let (image, video) = tokio::join!(
        render_side(ModelKind::Image, current.image.as_deref()),
        render_side(ModelKind::Video, current.video.as_deref()),
    );

    let mut out = String::from("<active-models-opts>\n");
    let mut first = true;
    for (_, section) in [&image, &video].into_iter().flatten() {
        if !first {
            out.push('\n');
        }
        out.push_str(section);
        first = false;
    }
    if first {
        return None;
    }
    out.push_str("</active-models-opts>");
    Some((
        out,
        ModelSnapshot {
            image: image.as_ref().map(|(id, _)| id.clone()),
            video: video.as_ref().map(|(id, _)| id.clone()),
        },
    ))
}

/// One model's section, or `None` when the model is absent from the catalog, the catalog is
/// unavailable, or it declares no renderable envelope and has no static nuances (a
/// header-only section would be noise).
async fn render_side(kind: ModelKind, model: Option<&str>) -> Option<(String, String)> {
    let model = model?;
    let section = render_section(kind, model).await?;
    Some((model.to_string(), section))
}

/// The capability section for one model, used by the session-start block and the
/// mid-session change-info. `None` when the model is absent, the catalog is unavailable and
/// it has no static nuances — callers then fall back to a change-only line. The catalog
/// fetch is timeout-bounded (see [`crate::util::catalog_cache`]).
pub(crate) async fn render_section(kind: ModelKind, model: &str) -> Option<String> {
    match kind {
        ModelKind::Image => {
            let catalog = image::get_catalog().await?;
            catalog
                .find(model)
                .and_then(|info| render_image_section(model, info))
        }
        ModelKind::Video => {
            // Static per-model editing nuances render even without a catalog (fail-open must
            // not drop nuance text on a model switch).
            let catalog = video::get_catalog().await;
            let info = catalog.as_ref().and_then(|c| c.find(model));
            render_video_section(model, info)
        }
    }
}

/// Catalog `supported_parameters` keys → `image_gen` schema names. Only mapped parameters
/// render: the tool silently discards unknown keys, so listing a raw catalog key would
/// mislead the LLM into passing an unactionable argument.
fn tool_param_name(catalog_key: &str) -> Option<&'static str> {
    match catalog_key {
        "resolution" | "size" => Some("size"),
        "aspect_ratio" => Some("aspect_ratio"),
        "input_references" => Some("images"),
        _ => None,
    }
}

/// The declared image parameters, mapped to `image_gen` parameter names. `None` when the
/// model declares no renderable envelope (only unmapped parameters). Rendering is derived
/// from the buffer: the header is the whole prefix written before any field.
fn render_image_section(model: &str, info: &ImageModelInfo) -> Option<String> {
    let mut out = format!("Image model: {model}\n");
    let header = out.len();
    let mut params: Vec<(&str, &ParameterConstraint)> = info
        .supported_parameters
        .iter()
        .filter_map(|(name, constraint)| tool_param_name(name).map(|tool| (tool, constraint)))
        .collect();
    // "resolution" and "size" map to the same tool param — dedupe by tool name.
    params.sort_by_key(|(name, _)| *name);
    params.dedup_by_key(|(name, _)| *name);
    for (name, constraint) in params {
        match constraint {
            ParameterConstraint::Enum(values) => {
                let _ = writeln!(out, "- {name}: {}", join_capped(values, MAX_LIST_VALUES));
            }
            ParameterConstraint::Range { max } => {
                // A model may declare more reference images than the provider accepts:
                // the advertised maximum is clamped to the ceiling.
                let max = if name == "images" {
                    super::effective_reference_max(*max)
                } else {
                    *max
                };
                let _ = writeln!(out, "- {name}: max {max}");
            }
            ParameterConstraint::Boolean => {
                let _ = writeln!(out, "- {name}: supported");
            }
            ParameterConstraint::Unknown => {}
        }
    }
    (out.len() > header).then_some(out)
}

/// The declared video capabilities (typed fields, named as the `video_gen` schema) plus the
/// static per-model editing nuances. `None` when the model declares no capability fields
/// and no nuance data. Rendering is derived from the buffer: the header is the whole prefix
/// written before any field, so a helper collapsing the repeated `- label: …` lines must
/// write to the buffer and return nothing, never a flag.
fn render_video_section(model: &str, info: Option<&VideoModelInfo>) -> Option<String> {
    let mut out = format!("Video model: {model}\n");
    let header = out.len();
    if let Some(info) = info {
        if let Some(resolutions) = &info.resolutions
            && !resolutions.is_empty()
        {
            let _ = writeln!(
                out,
                "- resolution: {}",
                join_capped(resolutions, MAX_LIST_VALUES)
            );
        }
        if let Some(ratios) = &info.aspect_ratios
            && !ratios.is_empty()
        {
            let _ = writeln!(
                out,
                "- aspect_ratio: {}",
                join_capped(ratios, MAX_LIST_VALUES)
            );
        }
        if let Some(durations) = &info.durations
            && !durations.is_empty()
        {
            let _ = writeln!(out, "- duration: {} seconds", format_durations(durations));
        }
        if let Some(sizes) = &info.sizes
            && !sizes.is_empty()
        {
            let _ = writeln!(out, "- size: {}", join_capped(sizes, MAX_LIST_VALUES));
        }
        if let Some(frames) = &info.frame_images
            && !frames.is_empty()
        {
            let _ = writeln!(
                out,
                "- frame images: {}",
                join_capped(frames, MAX_LIST_VALUES)
            );
        }
        if let Some(audio) = info.generate_audio {
            let _ = writeln!(
                out,
                "- generate_audio: {}",
                if audio { "yes" } else { "no" }
            );
        }
        if let Some(seed) = info.seed {
            let _ = writeln!(out, "- seed: {}", if seed { "yes" } else { "no" });
        }
    }
    if let Some(nuance) = crate::tools::video_gen::video_model_nuances(model) {
        let _ = writeln!(out, "- editing: {nuance}");
    }
    (out.len() > header).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_from_json_tolerates_garbage() {
        assert!(ModelSnapshot::from_json("not json").is_none());
        assert!(ModelSnapshot::from_json("").is_none());
        assert!(ModelSnapshot::from_json("{\"image\":\"only\"}").is_some());
    }

    /// The snapshot covers exactly the sides the account holds a tool for: an ungranted guest has
    /// no baseline for either side, so its block never renders — and a later switch of a model it
    /// cannot use has nothing to fire a change line from.
    #[tokio::test]
    async fn a_snapshot_covers_only_the_sides_the_account_holds() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let user = "snapshot_grant_guest";
        let store = crate::users::store();
        store
            .add_user(user)
            .await
            .expect("create the guest account");
        store
            .set_image_gen_model(user, "image-a")
            .await
            .expect("store the image pick");
        store
            .set_video_model(user, "video-a")
            .await
            .expect("store the video pick");

        let ungranted = ModelSnapshot::from_user(user, &AccountTools::default()).await;
        assert!(
            ungranted.image.is_none() && ungranted.video.is_none(),
            "an ungranted guest has no baseline for either side: {ungranted:?}"
        );

        let image_only = ModelSnapshot::from_user(
            user,
            &AccountTools::new(false, vec!["image_gen".to_string()]),
        )
        .await;
        assert_eq!(
            image_only.image.as_deref(),
            Some("image-a"),
            "a granted `image_gen` gives the image side its baseline"
        );
        assert!(
            image_only.video.is_none(),
            "the ungranted video side stays out: {image_only:?}"
        );

        let video_only = ModelSnapshot::from_user(
            user,
            &AccountTools::new(false, vec!["video_gen".to_string()]),
        )
        .await;
        assert!(
            video_only.image.is_none(),
            "the ungranted image side stays out: {video_only:?}"
        );
        assert_eq!(
            video_only.video.as_deref(),
            Some("video-a"),
            "a granted `video_gen` gives the video side its baseline"
        );

        let admin = ModelSnapshot::from_user(user, &AccountTools::admin()).await;
        assert_eq!(
            admin.image.as_deref(),
            Some("image-a"),
            "the owner holds the image side unconditionally"
        );
        assert_eq!(
            admin.video.as_deref(),
            Some("video-a"),
            "the owner holds the video side unconditionally"
        );

        assert!(
            render_block(user, &AccountTools::default()).await.is_none(),
            "no side renders, so there is no block and no baseline to fire a change line from"
        );
    }

    /// Build a catalog entry declaring `params` — the shipped helper for the
    /// envelope cases below, whose rows differ only in what is declared.
    fn image_info(params: &[(&str, ParameterConstraint)]) -> ImageModelInfo {
        let mut info = ImageModelInfo::default();
        for (name, constraint) in params {
            info.supported_parameters
                .insert((*name).to_string(), constraint.clone());
        }
        info
    }

    /// One envelope row: the declared capabilities, and the lines the section
    /// must carry together with how many mapped lines it renders — `None` when
    /// no section may render at all.
    struct ImageEnvelopeCase {
        name: &'static str,
        info: ImageModelInfo,
        expected: Option<(&'static [&'static str], usize)>,
    }

    /// Guards the three decisions the image envelope makes: the declared
    /// reference maximum is clamped to the provider ceiling (the live catalog
    /// declares 20), `resolution`/`size` are one tool parameter listed once,
    /// and a model declaring nothing the tool accepts renders no section.
    #[test]
    fn the_image_envelope_clamps_the_reference_max_lists_size_once_and_omits_an_unmapped_model() {
        let cases = [
            ImageEnvelopeCase {
                name: "a max within the ceiling renders unchanged",
                info: image_info(&[("input_references", ParameterConstraint::Range { max: 4 })]),
                expected: Some((&["- images: max 4\n"], 1)),
            },
            ImageEnvelopeCase {
                name: "a declared max above the ceiling is clamped",
                info: image_info(&[("input_references", ParameterConstraint::Range { max: 20 })]),
                expected: Some((&["- images: max 16\n"], 1)),
            },
            ImageEnvelopeCase {
                name: "size is identity-mapped",
                info: image_info(&[("size", ParameterConstraint::Enum(vec!["512x512".into()]))]),
                expected: Some((&["- size: 512x512\n"], 1)),
            },
            ImageEnvelopeCase {
                name: "size and resolution collapse to one line",
                info: image_info(&[
                    (
                        "resolution",
                        ParameterConstraint::Enum(vec!["1K".into(), "2K".into()]),
                    ),
                    ("size", ParameterConstraint::Enum(vec!["512x512".into()])),
                ]),
                expected: Some((&[], 1)),
            },
            ImageEnvelopeCase {
                name: "a model with only unmapped params renders nothing",
                info: image_info(&[
                    ("n", ParameterConstraint::Range { max: 4 }),
                    ("future", ParameterConstraint::Unknown),
                ]),
                expected: None,
            },
        ];

        for case in &cases {
            let name = case.name;
            let rendered = render_image_section("test/model", &case.info);
            let Some((contains, mapped_lines)) = case.expected else {
                assert!(
                    rendered.is_none(),
                    "case: {name} — expected no section, got {rendered:?}"
                );
                continue;
            };
            let out = rendered.unwrap_or_else(|| panic!("case: {name} — expected a section"));
            assert!(
                out.starts_with("Image model: test/model\n"),
                "case: {name}: {out}"
            );
            for line in contains {
                assert!(
                    out.contains(line),
                    "case: {name} — expected {line:?}: {out}"
                );
            }
            assert_eq!(
                out.lines().filter(|line| line.starts_with("- ")).count(),
                mapped_lines,
                "case: {name} — mapped-line count: {out}"
            );
        }
    }
}
