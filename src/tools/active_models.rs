//! Rendering of the `<active-models-opts>` block from the live image/video catalogs, plus the
//! persisted snapshot used for mid-session change detection.
//!
//! Only typed catalog fields render, never raw model strings. An unavailable catalog omits only its
//! own section (fail-open, static schema applies); video editing nuances render regardless.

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
    /// The account's active models, for the sides it holds a tool for; the rest have no baseline.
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

/// Render the full block for `user_name`, or `None` when no section renders. The image side renders
/// only when the account holds `image_gen`, the video side only for `video_gen`, so a model the
/// account cannot use never enters the block; an unavailable catalog suppresses only its own
/// section. The returned snapshot records exactly which ids were rendered; the persisted baseline
/// must never be re-derived from the live resolution.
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

/// The declared video capabilities (named as the `video_gen` schema) plus static editing nuances;
/// `None` when there is neither. A helper collapsing repeated `- label: …` lines must write to the
/// buffer, never return a flag.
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
}
