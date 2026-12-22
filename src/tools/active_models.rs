//! Rendering of the `<active-models-opts>` block from the live image/video catalogs, plus the
//! persisted snapshot used for mid-session change detection.
//!
//! The models are the one global image model and the one global video model; an account's tool
//! grants still gate which sides render. Only typed catalog fields render, never raw model strings.
//! An unavailable catalog omits only its own section (fail-open, static schema applies); video
//! editing nuances render regardless.

use std::fmt::Write;

use super::{MAX_LIST_VALUES, format_durations, join_capped};
use crate::tools::custom::AccountTools;
use crate::tools::media_catalog::image::{self, ImageModelInfo, ParameterConstraint};
use crate::tools::media_catalog::video::{self, VideoModelInfo};

/// The model ids rendered in the block, persisted to `session_metadata.active_models`: a field is
/// `Some` only when that section rendered, so a missing section never fires a change-info.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct ModelSnapshot {
    pub(crate) image: Option<String>,
    pub(crate) video: Option<String>,
}

impl ModelSnapshot {
    /// The account's active models — the configured global image and video models — for the sides
    /// it holds a tool for; the rest have no baseline.
    #[must_use]
    pub(crate) fn for_account(account: &AccountTools) -> Self {
        Self {
            image: if account.holds(ModelKind::Image.tool()) {
                Some(crate::config::CONFIG.image_gen_model())
            } else {
                None
            },
            video: if account.holds(ModelKind::Video.tool()) {
                Some(crate::config::CONFIG.video_model())
            } else {
                None
            },
        }
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        serde_json::json!({ "image": self.image, "video": self.video }).to_string()
    }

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

/// Render the full block for `account`, or `None` when no section renders. The image side renders
/// only when the account holds `image_gen`, the video side only for `video_gen`, so a model the
/// account cannot use never enters the block; an unavailable catalog suppresses only its own
/// section. The returned snapshot records exactly which ids were rendered; the persisted baseline
/// must never be re-derived from the live resolution.
pub(crate) async fn render_block(account: &AccountTools) -> Option<(String, ModelSnapshot)> {
    let current = ModelSnapshot::for_account(account);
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

/// One model's section, or `None` when nothing renderable is known about it.
async fn render_side(kind: ModelKind, model: Option<&str>) -> Option<(String, String)> {
    let model = model?;
    let section = render_section(kind, model).await?;
    Some((model.to_string(), section))
}

/// The capability section for one model, used by the block and the change-info. The catalog fetch
/// is timeout-bounded (see [`crate::util::catalog_cache`]).
pub(crate) async fn render_section(kind: ModelKind, model: &str) -> Option<String> {
    match kind {
        ModelKind::Image => {
            let catalog = image::get_catalog().await?;
            catalog
                .find(model)
                .and_then(|info| render_image_section(model, info))
        }
        ModelKind::Video => {
            // Static nuances render even without a catalog (fail-open).
            let catalog = video::get_catalog().await;
            let info = catalog.as_ref().and_then(|c| c.find(model));
            render_video_section(model, info)
        }
    }
}

/// Catalog `supported_parameters` keys → `image_gen` schema names: the tool silently discards
/// unknown keys, so a raw catalog key would mislead the LLM into an unactionable argument.
fn tool_param_name(catalog_key: &str) -> Option<&'static str> {
    match catalog_key {
        "resolution" | "size" => Some("size"),
        "aspect_ratio" => Some("aspect_ratio"),
        "input_references" => Some("images"),
        _ => None,
    }
}

/// The declared image parameters, mapped to `image_gen` names; `None` when none maps. The header is
/// the prefix written before any field, so rendering is derived from the buffer.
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
                // A model may declare more reference images than the provider accepts: clamp.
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

/// Write a `- {label}: …` line for a non-empty optional list; an absent or empty list writes
/// nothing.
fn push_list(out: &mut String, label: &str, values: Option<&[String]>) {
    if let Some(values) = values
        && !values.is_empty()
    {
        let _ = writeln!(out, "- {label}: {}", join_capped(values, MAX_LIST_VALUES));
    }
}

/// The declared video capabilities (named as the `video_gen` schema) plus static editing nuances;
/// `None` when there is neither.
fn render_video_section(model: &str, info: Option<&VideoModelInfo>) -> Option<String> {
    let mut out = format!("Video model: {model}\n");
    let header = out.len();
    if let Some(info) = info {
        push_list(&mut out, "resolution", info.resolutions.as_deref());
        push_list(&mut out, "aspect_ratio", info.aspect_ratios.as_deref());
        if let Some(durations) = &info.durations
            && !durations.is_empty()
        {
            let _ = writeln!(out, "- duration: {} seconds", format_durations(durations));
        }
        push_list(&mut out, "size", info.sizes.as_deref());
        push_list(&mut out, "frame images", info.frame_images.as_deref());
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

    #[test]
    fn video_section_renders_declared_capabilities_in_order() {
        let info = VideoModelInfo {
            resolutions: Some(vec!["720p".to_string(), "1080p".to_string()]),
            aspect_ratios: Some(vec!["16:9".to_string()]),
            durations: Some(vec![5, 6, 8]),
            sizes: Some(vec!["1280x720".to_string()]),
            frame_images: Some(vec!["first_frame".to_string()]),
            generate_audio: Some(true),
            seed: Some(false),
        };
        assert_eq!(
            render_video_section("video-a", Some(&info)).as_deref(),
            Some(
                "Video model: video-a\n\
                 - resolution: 720p, 1080p\n\
                 - aspect_ratio: 16:9\n\
                 - duration: 5, 6, 8 seconds\n\
                 - size: 1280x720\n\
                 - frame images: first_frame\n\
                 - generate_audio: yes\n\
                 - seed: no\n"
            )
        );

        let empty = VideoModelInfo {
            resolutions: Some(Vec::new()),
            ..VideoModelInfo::default()
        };
        assert!(render_video_section("video-a", Some(&empty)).is_none());
    }

    #[tokio::test]
    #[serial_test::serial(active_models, config_persist)]
    async fn a_snapshot_covers_only_the_sides_the_account_holds() {
        let _config = crate::util::test::ConfigFixture::snapshot();
        let _ = crate::config::CONFIG.set_string_field("image_gen_model", "image-a");
        let _ = crate::config::CONFIG.set_string_field("video_model", "video-a");

        let ungranted = ModelSnapshot::for_account(&AccountTools::default());
        assert!(
            ungranted.image.is_none() && ungranted.video.is_none(),
            "an ungranted guest has no baseline for either side: {ungranted:?}"
        );

        let image_only =
            ModelSnapshot::for_account(&AccountTools::new(false, vec!["image_gen".to_string()]));
        assert_eq!(
            image_only.image.as_deref(),
            Some("image-a"),
            "a granted `image_gen` gives the image side its baseline"
        );
        assert!(
            image_only.video.is_none(),
            "the ungranted video side stays out: {image_only:?}"
        );

        let video_only =
            ModelSnapshot::for_account(&AccountTools::new(false, vec!["video_gen".to_string()]));
        assert!(
            video_only.image.is_none(),
            "the ungranted image side stays out: {video_only:?}"
        );
        assert_eq!(
            video_only.video.as_deref(),
            Some("video-a"),
            "a granted `video_gen` gives the video side its baseline"
        );

        let admin = ModelSnapshot::for_account(&AccountTools::admin());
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
            render_block(&AccountTools::default()).await.is_none(),
            "no side renders, so there is no block and no baseline to fire a change line from"
        );
    }
}
