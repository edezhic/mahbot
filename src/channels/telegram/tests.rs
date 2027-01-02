//! Telegram transport tests: update and callback decoding, attachment markers, listener framing,
//! intake claims and Bot API HTML rendering.
//!
//! Checks use the product's own services ([`crate::channels::product`]) where they need
//! product-owned rows or messages — marker parsing and logging, sends, and the listener; the
//! `Recording*` doubles are composed over them.

use super::*;
use crate::channels::marker_rule::MarkerRule;
use crate::channels::telegram::commands::control_input;
use crate::channels::{LocalRelay, RefusedMarker, Staging};
use crate::intake_ledger::{IntakeLedgerStore, RETENTION_HOURS};
use crate::util::test::canonical_without_verbatim_prefix;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};

/// The Issues-view wording the transport's checks pin: the product owns the strings, and a change
/// to one must be a visible change here too.
const REFUSED_MARKER_MESSAGE: &str = "a media marker was refused";
const REPAIRED_MARKER_MESSAGE: &str = "a media marker's directory was repaired";

pub(crate) fn test_update(overrides: &[(&str, serde_json::Value)]) -> serde_json::Value {
    let mut update = serde_json::json!({
        "update_id": 1,
        "message": {
            "message_id": 33,
            "text": "hello",
            "from": { "id": 555, "username": "alice" },
            "chat": { "id": -100_200_300 }
        }
    });
    let obj = update.as_object_mut().unwrap();
    for (key, value) in overrides {
        obj.insert(key.to_string(), value.clone());
    }
    update
}

/// The rendering of each refusal the failure note carries, for the assertions below.
fn refusal_lines(refused: &[crate::channels::RefusedMarker]) -> Vec<String> {
    refused
        .iter()
        .map(|refusal| format!("{}: {}", refusal.marker, refusal.reason))
        .collect()
}

async fn test_channel() -> TelegramChannel {
    crate::users::test_util::init_test_store().await;
    let services = crate::channels::product::services(NAME, cloud_relay());
    TelegramChannel::new_with("token".into(), CLOUD_API_BASE.to_string(), false, services)
}

#[test]
fn test_markdown_to_telegram_html() {
    let r = markdown_to_telegram_html("[click](https://example.com?q=\"x\"&a='b')");
    assert_eq!(
        r,
        "<a href=\"https://example.com?q=&quot;x&quot;&amp;a=&#39;b&#39;\">click</a>"
    );
    let r = markdown_to_telegram_html("say \"hi\" & <tag> 'ok'");
    assert_eq!(r, "say &quot;hi&quot; &amp; &lt;tag&gt; &#39;ok&#39;");
    let r = markdown_to_telegram_html("```rust\" onclick=\"alert(1)\nlet x = 1;\n```");
    assert_eq!(r, "<pre><code>let x = 1;</code></pre>");
    assert!(!r.contains("language-"));
    assert!(!r.contains("onclick"));

    let r = markdown_to_telegram_html("```\nsome **bold** and `code`\n```");
    assert_eq!(r, "<pre><code>some **bold** and `code`</code></pre>");

    let r = markdown_to_telegram_html("```\n<div> & \"it\" 'works'\n```");
    assert_eq!(
        r,
        "<pre><code>&lt;div&gt; &amp; &quot;it&quot; &#39;works&#39;</code></pre>"
    );

    let r = markdown_to_telegram_html("```\nuse &lt;/code&gt;\n```");
    assert_eq!(r, "<pre><code>use &amp;lt;/code&amp;gt;</code></pre>");

    let r = markdown_to_telegram_html("<blockquote>");
    assert_eq!(r, "<blockquote>");

    let r = markdown_to_telegram_html("</blockquote>");
    assert_eq!(r, "</blockquote>");

    let r = markdown_to_telegram_html("<blockquote>\nHello **world**\n</blockquote>");
    assert_eq!(r, "<blockquote>\nHello <b>world</b>\n</blockquote>");

    let r = markdown_to_telegram_html("<blockquote123>");
    assert_eq!(r, "&lt;blockquote123&gt;");

    let r = markdown_to_telegram_html("<blockquote class=\"x\">");
    assert_eq!(r, "&lt;blockquote class=&quot;x&quot;&gt;");

    let r = markdown_to_telegram_html("<blockquote >");
    assert_eq!(r, "&lt;blockquote &gt;");

    let r = markdown_to_telegram_html("## [docs](https://example.com)");
    assert_eq!(r, "<a href=\"https://example.com\">docs</a>");
}

/// The board listing is converted line by line, so a hostile title must never unbalance another
/// line's HTML — Telegram would reject the whole listing.
#[test]
fn a_hostile_line_never_unbalances_another_line() {
    let lines = [
        "🔨 `mahbot-1` Fix * unclosed italic (+2/-1)",
        "🔨 `mahbot-2` Use `git status` and *pair* ok",
        "🔨 `mahbot-3` <script>alert(1)</script> & tags",
        "🔨 `mahbot-4` Bold **crash** inside title",
        "🔨 `mahbot-5` [link](https://example.com/x?y=1&z=2)",
        "🔨 `mahbot-6` backtick ` unclosed",
        "🔨 `mahbot-7` Normal ticket (+12/-3)",
    ];
    let html = markdown_to_telegram_html(&lines.join("\n"));

    for line in html.split('\n') {
        assert!(line.starts_with("🔨 "), "phase emoji lost: {line:?}");
        assert!(
            line.contains("<code>") && line.contains("</code> "),
            "id formatting lost: {line:?}"
        );
    }
    assert!(
        html.contains("(+2/-1)") && html.contains("(+12/-3)"),
        "diff stat suffix lost: {html}"
    );
    // No unbalanced tags anywhere — an unclosed marker in a title must be escaped, not emitted as a
    // dangling tag (that would degrade the whole listing to plain text via Telegram's HTML parse
    // failure fallback).
    for (open, close) in [("<b>", "</b>"), ("<i>", "</i>"), ("<code>", "</code>")] {
        assert_eq!(
            html.matches(open).count(),
            html.matches(close).count(),
            "unbalanced {open}/{close} in: {html}"
        );
    }
}

/// A real 1×1 red PNG: the classifier rejects non-raster "images", so fixtures must decode.
fn write_test_png(path: &std::path::Path) {
    let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255]));
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("test PNG must encode");
    std::fs::write(path, buf).unwrap();
}

/// Parse markers under the admin rule with cloud transfer limits; only the operations, message and
/// roots vary.
fn parse_cloud_markers(
    operations: &dyn crate::channels::Operations,
    message: &str,
    roots: &[PathBuf],
) -> (String, Vec<TelegramAttachment>, Vec<RefusedMarker>) {
    parse_cloud_markers_as(operations, message, &MarkerRule::new(true, roots))
}

/// Parse markers under an explicit rule with cloud transfer limits.
fn parse_cloud_markers_as(
    operations: &dyn crate::channels::Operations,
    message: &str,
    rule: &MarkerRule,
) -> (String, Vec<TelegramAttachment>, Vec<RefusedMarker>) {
    let parsed = parse_attachment_markers(operations, message, rule, TransferLimits::CLOUD.upload);
    let attachments = parsed
        .attachments
        .into_iter()
        .map(|attachment| TelegramAttachment {
            kind: TelegramAttachmentKind::from(attachment.kind),
            target: attachment.target,
        })
        .collect();
    (parsed.text, attachments, parsed.refusals)
}

#[test]
fn a_voice_note_maps_to_the_voice_marker_and_audio_stays_audio() {
    let path = std::path::Path::new("recording.ogg");
    assert_eq!(
        format_attachment_content(IncomingAttachmentKind::Voice, path, Some("audio/ogg")),
        format!("[VOICE:{}]", path.display()),
        "a voice note is a recording, not an ordinary audio attachment"
    );
    let audio = std::path::Path::new("song.mp3");
    assert_eq!(
        format_attachment_content(IncomingAttachmentKind::Audio, audio, Some("audio/mpeg")),
        format!("[AUDIO:{}]", audio.display()),
        "attached audio keeps the audio marker"
    );
}

#[test]
fn parse_attachment_markers_attach_known_targets_and_refuse_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let png = dir.path().join("a.png");
    let ogg = dir.path().join("voice.ogg");
    let vid = dir.path().join("vid.mp4");
    write_test_png(&png);
    std::fs::write(&ogg, b"fake-ogg").unwrap();
    std::fs::write(&vid, b"fake-mp4").unwrap();
    let roots = vec![dir.path().to_path_buf()];

    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        "use `[IMAGE:path]` or `[VIDEO:...]`",
        &roots,
    );
    assert_eq!(cleaned, "use `[IMAGE:path]` or `[VIDEO:...]`");
    assert!(att.is_empty());
    assert!(refusals.is_empty());

    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        &format!(
            "Here are files [IMAGE:{}] and [AUDIO:{}]",
            png.display(),
            ogg.display()
        ),
        &roots,
    );
    assert_eq!(cleaned, "Here are files  and");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 2);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Image);
    assert_eq!(
        att[0].target,
        canonical_without_verbatim_prefix(&png).to_string_lossy()
    );
    assert_eq!(att[1].kind, TelegramAttachmentKind::Audio);
    assert_eq!(
        att[1].target,
        canonical_without_verbatim_prefix(&ogg).to_string_lossy()
    );

    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        "See [VIDEO:https://example.com/vid.mp4] and [IMAGE:https://example.com/a.png]",
        &roots,
    );
    assert_eq!(cleaned, "See  and");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 2);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Video);
    assert_eq!(att[0].target, "https://example.com/vid.mp4");
    assert_eq!(att[1].kind, TelegramAttachmentKind::Image);
    assert_eq!(att[1].target, "https://example.com/a.png");

    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        "[IMAGE:https://example.com:bad/x.png]",
        &roots,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[IMAGE:https://example.com:bad/x.png]: it is not a valid address."]
    );

    let (cleaned, att, refusals) =
        parse_cloud_markers(test_operations(), "Report [UNKNOWN:/tmp/a.bin]", &roots);
    assert_eq!(cleaned, "Report [UNKNOWN:/tmp/a.bin]");
    assert!(att.is_empty());
    assert!(refusals.is_empty());

    let (cleaned, att, _) = parse_cloud_markers(
        test_operations(),
        &format!("[image:{}]", png.display()),
        &roots,
    );
    assert_eq!(cleaned, "");
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Image);

    // Regression (case-insensitive gate): a lowercase `[image:...]` targeting an existing
    // NON-raster file must not bypass the classifier — it is refused rather than shown to the user
    // as marker text.
    let nonimg = dir.path().join("note.txt");
    std::fs::write(&nonimg, b"not an image").unwrap();
    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        &format!("[image:{}]", nonimg.display()),
        &roots,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty(), "a non-raster image marker must not attach");
    assert_eq!(
        refusal_lines(&refusals),
        vec![format!("[IMAGE:{}]: it is not an image.", nonimg.display())]
    );
}

#[test]
fn uppercase_http_scheme_markers_are_remote_for_display_and_telegram() {
    let marker = "[IMAGE:HTTPS://example.com/a.png]";
    let (cleaned, att, refusals) = parse_cloud_markers(test_operations(), marker, &[]);
    assert_eq!(cleaned, "");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Image);
    assert_eq!(att[0].target, "HTTPS://example.com/a.png");
    assert_eq!(
        attachment_route(TelegramAttachmentKind::Image, &att[0].target),
        AttachmentRoute::ByAddress
    );
    assert_eq!(
        attachment_route(TelegramAttachmentKind::Video, "HTTPS://example.com/v.mp4"),
        AttachmentRoute::FetchThenUpload
    );

    let scanned = crate::channels::marker_scan::scan(marker, MarkerRule::new(true, &[]));
    let display = scanned
        .edits
        .into_iter()
        .find_map(|edit| match edit.replacement {
            crate::channels::marker_scan::MarkerReplacement::Media(
                crate::channels::marker_scan::ClassifiedMedia::Remote { url, kind, name },
            ) => Some((url, kind, name)),
            _ => None,
        });
    assert_eq!(
        display,
        Some((
            att[0].target.clone(),
            MediaMarkerKind::Image,
            "a.png".to_string()
        )),
        "the display classifies the uppercase-scheme marker as the remote image Telegram delivers"
    );

    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        "[IMAGE:HTTPS://example.com:bad/a.png]",
        &[],
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[IMAGE:HTTPS://example.com:bad/a.png]: it is not a valid address."],
        "a malformed uppercase-scheme address is refused in its written form"
    );
}

/// One delivered file leaves one repair record, however many kinds or spellings named it, and a
/// repaired marker the kind's gate refuses leaves none: the row counts deliveries, not markers.
#[tokio::test]
#[serial_test::serial(log_surface)] // the telemetry store seam is process-global
async fn a_delivered_file_leaves_one_repair_record() {
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let generated = root.join("userspaces").join("lyuba").join("generated");
    std::fs::create_dir_all(&generated).unwrap();
    let png = generated.join("shot.png");
    write_test_png(&png);
    std::fs::write(generated.join("clip.mp4"), b"fake-mp4").unwrap();
    let roots = vec![root.to_path_buf()];
    let typo = root
        .join("userseas")
        .join("lyuba")
        .join("generated")
        .join("shot.png");
    let other_typo = root
        .join("userspacse")
        .join("lyuba")
        .join("generated")
        .join("shot.png");

    let (_, att, refusals) = parse_cloud_markers(
        crate::channels::product::operations(),
        &format!(
            "[IMAGE:{}] [FILE:{}] [IMAGE:{}]",
            typo.display(),
            typo.display(),
            other_typo.display()
        ),
        &roots,
    );
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1, "one file, one attachment");
    crate::telemetry::drain_for_test().await;
    let repair_rows = marker_row_workspaces(&store, REPAIRED_MARKER_MESSAGE, &typo).await;
    assert_eq!(repair_rows.len(), 1, "one file, one repair record");
    assert_eq!(
        repair_rows[0],
        root.file_name().unwrap().to_string_lossy().into_owned(),
        "the row belongs to the workspace holding the file"
    );

    let (_, att, refusals) = parse_cloud_markers(
        crate::channels::product::operations(),
        &format!("[IMAGE:{}] [IMAGE:{}]", png.display(), other_typo.display()),
        &roots,
    );
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    crate::telemetry::drain_for_test().await;
    assert_eq!(
        marker_row_workspaces(&store, REPAIRED_MARKER_MESSAGE, &other_typo)
            .await
            .len(),
        1,
        "a repaired twin of a delivered file is still one repair"
    );

    let clip_typo = root
        .join("userseas")
        .join("lyuba")
        .join("generated")
        .join("clip.mp4");
    let (_, att, refusals) = parse_cloud_markers(
        crate::channels::product::operations(),
        &format!("[IMAGE:{}]", clip_typo.display()),
        &roots,
    );
    assert!(att.is_empty());
    assert_eq!(refusals.len(), 1);
    crate::telemetry::drain_for_test().await;
    assert!(
        marker_row_workspaces(&store, REPAIRED_MARKER_MESSAGE, &clip_typo)
            .await
            .is_empty(),
        "a repaired marker the gate refused is not a repair"
    );
}

/// A marker record for a path under no workspace carries no workspace at all, rather than an
/// unrelated one: the per-workspace counts stay honest.
#[tokio::test]
#[serial_test::serial(log_surface)] // the telemetry store seam is process-global
async fn a_marker_record_outside_every_workspace_carries_no_workspace() {
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let roots = vec![workspace.path().to_path_buf()];

    let missing = outside.path().join("gone.png");
    let (_, att, refusals) = parse_cloud_markers(
        crate::channels::product::operations(),
        &format!("[IMAGE:{}]", missing.display()),
        &roots,
    );
    assert!(att.is_empty());
    assert_eq!(refusals.len(), 1);

    let pictures = outside.path().join("pictures");
    std::fs::create_dir(&pictures).unwrap();
    write_test_png(&pictures.join("shot.png"));
    let typo = outside.path().join("picturrs").join("shot.png");
    let (_, att, refusals) = parse_cloud_markers(
        crate::channels::product::operations(),
        &format!("[IMAGE:{}]", typo.display()),
        &roots,
    );
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);

    crate::telemetry::drain_for_test().await;
    assert_eq!(
        marker_row_workspaces(&store, REFUSED_MARKER_MESSAGE, &missing).await,
        vec![String::new()],
        "a refusal under no workspace names none"
    );
    assert_eq!(
        marker_row_workspaces(&store, REPAIRED_MARKER_MESSAGE, &typo).await,
        vec![String::new()],
        "a repair under no workspace names none"
    );

    let escaped = workspace
        .path()
        .join("..")
        .join(outside.path().file_name().unwrap())
        .join("gone.png");
    let (_, att, refusals) = parse_cloud_markers(
        crate::channels::product::operations(),
        &format!("[IMAGE:{}]", escaped.display()),
        &roots,
    );
    assert!(att.is_empty());
    assert_eq!(refusals.len(), 1);
    crate::telemetry::drain_for_test().await;
    assert_eq!(
        marker_row_workspaces(&store, REFUSED_MARKER_MESSAGE, &escaped).await,
        vec![String::new()],
        "a `..` does not make an outside path belong to the workspace it is spelled under"
    );
}

/// The workspaces of the marker rows whose message is `message` and whose fields name `path`.
async fn marker_row_workspaces(
    store: &crate::logs::LogStore,
    message: &str,
    path: &std::path::Path,
) -> Vec<String> {
    let needle = path.to_string_lossy();
    let rows = store
        .conn
        .query(
            "SELECT workspace, fields FROM logs WHERE message = ?1",
            crate::db::params![message],
        )
        .await
        .expect("read the marker rows");
    rows.iter()
        .filter_map(|row| {
            let fields = row.get::<String>(1).ok()?;
            fields
                .contains(needle.as_ref())
                .then(|| row.get::<String>(0).unwrap_or_default())
        })
        .collect()
}

/// The one marker rule: the admin side takes any readable local file (delivering the canonical
/// path), a guest stays inside its workspace roots, and code-region markers never attach.
#[test]
fn file_markers_follow_the_one_rule_for_admin_and_guest() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let roots = vec![dir.path().to_path_buf()];
    let escape = outside.path().join("secret.txt");
    std::fs::write(&escape, b"secret").unwrap();

    let pdf = dir.path().join("specs.pdf");
    std::fs::write(&pdf, b"fake-pdf").unwrap();
    let canonical = canonical_without_verbatim_prefix(&pdf);
    let guest = MarkerRule::new(false, &roots);

    let (cleaned, att, refusals) = parse_cloud_markers_as(
        test_operations(),
        &format!("Here: [FILE:{}]", pdf.display()),
        &guest,
    );
    assert_eq!(cleaned, "Here:");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Document);
    assert_eq!(att[0].target, canonical.to_string_lossy());

    let (cleaned, att, refusals) =
        parse_cloud_markers_as(test_operations(), "[FILE:specs.pdf]", &guest);
    assert_eq!(cleaned, "");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].target, canonical.to_string_lossy());

    // A relative target no earlier root holds resolves against the first root that does: relayed
    // Manager→Assistant content names a file in the originating workspace.
    let other = tempfile::tempdir().unwrap();
    let relayed = other.path().join("relayed.pdf");
    std::fs::write(&relayed, b"fake-pdf").unwrap();
    let relay_roots = vec![dir.path().to_path_buf(), other.path().to_path_buf()];
    let relay_guest = MarkerRule::new(false, &relay_roots);
    let (cleaned, att, refusals) =
        parse_cloud_markers_as(test_operations(), "[FILE:relayed.pdf]", &relay_guest);
    assert_eq!(cleaned, "");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(
        att[0].target,
        canonical_without_verbatim_prefix(&relayed).to_string_lossy()
    );

    // A guest is confined to its roots; the admin side takes the same outside file.
    let text = format!("[FILE:{}]", escape.display());
    let (cleaned, att, refusals) = parse_cloud_markers_as(test_operations(), &text, &guest);
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    let outside_marker = format!("[FILE:{}]: it is outside your workspace.", escape.display());
    assert_eq!(refusal_lines(&refusals), vec![outside_marker]);
    let admin = MarkerRule::new(true, &roots);
    let (cleaned, att, refusals) = parse_cloud_markers_as(test_operations(), &text, &admin);
    assert_eq!(cleaned, "");
    assert_eq!(att.len(), 1);
    assert!(refusals.is_empty());
    assert_eq!(
        att[0].target,
        canonical_without_verbatim_prefix(&escape).to_string_lossy()
    );

    let (cleaned, att, refusals) =
        parse_cloud_markers_as(test_operations(), "[FILE:missing.pdf]", &guest);
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE:missing.pdf]: file not found."]
    );

    let sub = dir.path().join("reports");
    std::fs::create_dir(&sub).unwrap();
    let (_, att, refusals) = parse_cloud_markers_as(
        test_operations(),
        &format!("[FILE:{}]", sub.display()),
        &guest,
    );
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec![format!("[FILE:{}]: it is a directory.", sub.display())]
    );

    let (cleaned, att, refusals) =
        parse_cloud_markers_as(test_operations(), "[FILE:http://x/y.pdf]", &guest);
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE:http://x/y.pdf]: an address is not a local file."]
    );

    // An absolute target needs no root on the admin side; a guest without roots is outside.
    let (cleaned, att, refusals) =
        parse_cloud_markers(test_operations(), &format!("[FILE:{}]", pdf.display()), &[]);
    assert_eq!(cleaned, "");
    assert_eq!(att.len(), 1);
    assert!(refusals.is_empty());
    let rootless_guest = MarkerRule::new(false, &[]);
    let (_, att, refusals) = parse_cloud_markers_as(
        test_operations(),
        &format!("[FILE:{}]", pdf.display()),
        &rootless_guest,
    );
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec![format!(
            "[FILE:{}]: it is outside your workspace.",
            pdf.display()
        )]
    );
    let (_, att, refusals) =
        parse_cloud_markers_as(test_operations(), "[FILE:specs.pdf]", &rootless_guest);
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE:specs.pdf]: the message's workspace is unknown."]
    );

    let blob = format!("[FILE:data:application/pdf;base64,{}]", "A".repeat(500));
    let (cleaned, att, refusals) = parse_cloud_markers(test_operations(), &blob, &roots);
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE]: it carries an inline payload, not a file."]
    );

    // A marker inside a code block is an example, never an attachment.
    let fenced = format!("```\n[FILE:{}]\n```", pdf.display());
    let (cleaned, att, refusals) = parse_cloud_markers(test_operations(), &fenced, &roots);
    assert_eq!(cleaned, fenced);
    assert!(att.is_empty());
    assert!(refusals.is_empty());
}

/// Relative `[IMAGE:…]` and `[FILE:…]` markers resolve inside the authorizing workspace root: the
/// personal-workspace form an assistant reply writes.
#[test]
fn relative_image_and_file_markers_resolve_within_the_workspace_root() {
    let dir = tempfile::tempdir().unwrap();
    let work = dir.path().join("work").join("provence-kalka");
    std::fs::create_dir_all(&work).unwrap();
    let image = work.join("menu.jpg");
    write_test_png(&image);
    let patches = dir.path().join("patches");
    std::fs::create_dir_all(&patches).unwrap();
    let patch = patches.join("fix.patch");
    std::fs::write(&patch, b"diff").unwrap();
    let roots = vec![dir.path().to_path_buf()];

    let (cleaned, att, refusals) = parse_cloud_markers(
        test_operations(),
        "Here [IMAGE:work/provence-kalka/menu.jpg] and [FILE:patches/fix.patch]",
        &roots,
    );
    assert_eq!(cleaned, "Here  and");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 2);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Image);
    assert_eq!(
        att[0].target,
        canonical_without_verbatim_prefix(&image).to_string_lossy()
    );
    assert_eq!(att[1].kind, TelegramAttachmentKind::Document);
    assert_eq!(
        att[1].target,
        canonical_without_verbatim_prefix(&patch).to_string_lossy()
    );
}

/// A symlink inside the workspace pointing outside it is refused for a guest: containment is
/// checked against the CANONICAL target, so the link cannot smuggle a file out.
#[cfg(unix)]
#[test]
fn parse_file_markers_refuse_symlink_out_of_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let escape = outside.path().join("secret.txt");
    std::fs::write(&escape, b"secret").unwrap();
    let link = dir.path().join("link.txt");
    std::os::unix::fs::symlink(&escape, &link).unwrap();

    let roots = [dir.path().to_path_buf()];
    let guest = MarkerRule::new(false, &roots);
    let (cleaned, att, refusals) = parse_cloud_markers_as(
        test_operations(),
        &format!("[FILE:{}]", link.display()),
        &guest,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec![format!(
            "[FILE:{}]: it is outside your workspace.",
            link.display()
        )]
    );
}

fn assert_document_upload(fake: &FakeTelegram, name: &str, bytes: &str) {
    assert_eq!(fake.count("sendDocument"), 1);
    assert_eq!(fake.count("sendVideo"), 0);
    let body = String::from_utf8_lossy(&fake.bodies("sendDocument")[0]).into_owned();
    assert!(body.contains("name=\"document\""), "{body}");
    assert!(body.contains("disable_content_type_detection"), "{body}");
    assert!(body.contains(name), "the file keeps its name: {body}");
    assert!(
        body.contains(bytes),
        "the file's bytes go out as they are: {body}"
    );
    for geometry in [
        "width",
        "height",
        "duration",
        "thumbnail",
        "supports_streaming",
    ] {
        assert!(
            !body.contains(geometry),
            "no {geometry} may be claimed: {body}"
        );
    }
}

/// What the product puts on the wire for a video: a document upload carrying the file's own bytes,
/// content-type detection off and no geometry claim — the recipient's own player, not the message,
/// describes the clip.
#[tokio::test]
async fn a_video_reaches_the_chat_as_one_document_upload() {
    crate::users::test_util::init_test_store().await;
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("clip.mov");
    std::fs::write(&clip, b"fake-mov-bytes").unwrap();

    telegram
        .send(
            &SendMessage::new(format!("[VIDEO:{}]", clip.display()), "42".to_string())
                .confined(false),
        )
        .await
        .expect("the video is delivered");

    assert_document_upload(&fake, "clip.mov", "fake-mov-bytes");

    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_file("clip", b"remote-video-bytes", Duration::ZERO);
    let telegram = fake_channel(&fake);
    let url = format!("{}/file/bottoken-a/{}", fake.base, file_path_of("clip"));

    telegram
        .send(&SendMessage::new(
            format!("[VIDEO:{url}]"),
            "42".to_string(),
        ))
        .await
        .expect("the remote video is delivered");

    assert_document_upload(&fake, "clip.mp4", "remote-video-bytes");
}

/// An address the model supplied passes the shared screen on every hop — the first one it wrote and
/// each one a redirect names.
#[tokio::test]
async fn an_address_is_screened_on_every_hop() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_file("clip.mov", b"remote-video-bytes", Duration::ZERO);
    let telegram = fake_channel(&fake);
    let file = format!("{}/file/bottoken-a/{}", fake.base, file_path_of("clip.mov"));

    let direct = telegram
        .fetch_remote_upload("http://169.254.169.254/latest/meta-data")
        .await
        .err()
        .expect("a metadata address is refused on the first hop");
    assert!(format!("{direct:#}").contains("SSRF"), "{direct:#}");

    let followed = telegram
        .fetch_remote_upload(&format!("{}/redirect?to={file}", fake.base))
        .await
        .expect("a redirect to the file itself is followed");
    assert_eq!(
        tokio::fs::read(&followed.path).await.unwrap(),
        b"remote-video-bytes"
    );

    let hopped = telegram
        .fetch_remote_upload(&format!(
            "{}/redirect?to=http://169.254.169.254/latest/meta-data",
            fake.base
        ))
        .await
        .err()
        .expect("a metadata hop is refused");
    assert!(format!("{hopped:#}").contains("SSRF"), "{hopped:#}");
}

/// The shared body stream refuses a declared length over its ceiling before the file is created,
/// and stores a body at the ceiling byte for byte — the inbound/outbound bound.
#[tokio::test]
async fn a_declared_length_over_the_ceiling_is_refused_before_writing() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_file("clip", b"twelve bytes", Duration::ZERO);
    let telegram = fake_channel(&fake);
    let url = format!("{}/file/bottoken-a/{}", fake.base, file_path_of("clip"));
    let dir = tempfile::tempdir().unwrap();
    let over_limit = |size: u64, max: u64| anyhow::anyhow!("{size} over {max}");

    let over = dir.path().join("over.bin");
    let response = telegram.transfer_client().get(&url).send().await.unwrap();
    let refused = stream_capped(response, &over, Some(4), over_limit)
        .await
        .expect_err("the declared length is over the ceiling");
    assert_eq!(refused.to_string(), "12 over 4");
    assert!(!over.exists(), "a refused body must not be created");

    let exact = dir.path().join("exact.bin");
    let response = telegram.transfer_client().get(&url).send().await.unwrap();
    stream_capped(response, &exact, Some(12), over_limit)
        .await
        .expect("a body at the ceiling is delivered");
    assert_eq!(tokio::fs::read(&exact).await.unwrap(), b"twelve bytes");
}

/// A marker naming a missing file leaves nothing in the delivered body: the conversation that wrote
/// it is told instead, so the owner gets no broken attachment, and the failure is reported back for
/// that conversation.
#[tokio::test]
async fn a_refused_marker_leaves_no_notice_in_the_delivered_message() {
    crate::users::test_util::init_test_store().await;
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    let dir = tempfile::tempdir().unwrap();
    let roots = vec![dir.path().to_path_buf()];

    let outcome = telegram
        .send(
            &SendMessage::new(
                "Here it is [FILE:missing.pdf]".to_string(),
                "42".to_string(),
            )
            .file_roots(roots.clone()),
        )
        .await
        .expect("the surrounding text is delivered");

    assert_eq!(
        refusal_lines(&outcome.refused),
        vec!["[FILE:missing.pdf]: file not found."]
    );
    assert_eq!(fake.sent_texts(), vec!["Here it is"]);

    let outcome = telegram
        .send(
            &SendMessage::new("[FILE:missing.pdf]".to_string(), "42".to_string()).file_roots(roots),
        )
        .await
        .expect("nothing to deliver is not an error");

    assert_eq!(outcome.refused.len(), 1);
    assert_eq!(
        fake.sent_texts(),
        vec!["Here it is"],
        "a message that is only the failed marker sends nothing"
    );
}

/// A hand-over naming a file outside the directory the product gave the server is refused: nothing
/// is copied, and the named file is not deleted.
#[tokio::test]
async fn a_local_hand_over_outside_the_servers_directory_is_refused() {
    let root = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let source = elsewhere.path().join("owner.txt");
    std::fs::write(&source, b"owner data").unwrap();
    let dest = root.path().join("staged.txt");
    let channel = local_channel(root.path().to_path_buf());

    let started = std::time::Instant::now();
    let err = channel
        .download_file(&source.to_string_lossy(), &dest, Some(10))
        .await
        .expect_err("a hand-over outside the server's directory must be refused");
    assert!(
        err.to_string().contains(LOCAL_FILE_OUTSIDE_REASON),
        "the refusal must name the hand-over: {err}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "an outside path is not waited for"
    );
    assert!(source.exists(), "the named file must be left untouched");
    assert!(!dest.exists(), "nothing may be copied out of the refusal");
}

#[tokio::test]
async fn an_unknown_sender_is_recorded_and_never_answered() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    let ch = channel("token-a", &fake, &store);
    let update = test_update(&[(
        "message",
        serde_json::json!({
            "message_id": 9,
            "text": "ping",
            "from": {
                "id": 555,
                "username": "stranger"
            },
            "chat": {
                "id": 12345
            }
        }),
    )]);
    let Event::Unreadable(Unreadable::UnknownSender {
        reply_target,
        sender,
    }) = ch
        .parse_incoming_update(&update)
        .await
        .expect("parse the update")
    else {
        panic!("an unbound sender must not produce a message");
    };
    assert_eq!(reply_target.as_deref(), Some("12345"));
    assert_eq!(
        sender.as_deref(),
        Some("stranger"),
        "a stranger's record names the handle that makes it actionable"
    );

    let _lock = crate::util::test::STORE_LOCK.lock().await;
    assert!(take_one(&ch, &store, &update).await.is_none());
    assert!(fake.sent_texts().is_empty(), "a stranger is never answered");
}

#[tokio::test]
async fn an_article_formatted_message_is_read_as_text() {
    let ch = test_channel().await;
    let update = test_update(&[(
        "message",
        serde_json::json!({
            "message_id": 21,
            "from": { "id": 555, "username": "alice" },
            "chat": { "id": 12345 },
            "rich_message": { "blocks": [
                { "type": "heading", "text": "Weekly report", "size": 1 },
                { "type": "paragraph", "text": "All good." },
                { "type": "photo", "photo": [{ "file_id": "p" }], "caption": { "text": "A cat" } }
            ]}
        }),
    )]);

    let msg = parsed_message(&ch, &update).await;
    assert!(msg.rich);
    assert_eq!(
        msg.content,
        "Weekly report\n\nAll good.\n\n(picture: A cat)"
    );
    assert!(
        msg.attachment_dirs.is_empty(),
        "an article's picture is no file"
    );
}

#[tokio::test]
async fn an_article_is_never_control_input() {
    let ch = test_channel().await;
    for first_line in ["/clear", "!hello"] {
        let update = test_update(&[(
            "message",
            serde_json::json!({
                "message_id": 23,
                "from": { "id": 555, "username": "alice" },
                "chat": { "id": 12345 },
                "rich_message": { "blocks": [{ "type": "paragraph", "text": first_line }] }
            }),
        )]);

        let msg = parsed_message(&ch, &update).await;
        assert_eq!(
            msg.content, first_line,
            "the article's body must survive intact"
        );
        assert!(
            control_input(&msg).is_none(),
            "{first_line} was read as control input out of an article"
        );
    }
}

#[tokio::test]
async fn a_sticker_is_recorded_and_its_sender_told_nothing() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    let ch = channel("token-a", &fake, &store);
    let update = test_update(&[(
        "message",
        serde_json::json!({
            "message_id": 25,
            "from": { "id": 555, "username": "alice" },
            "chat": { "id": 12345 },
            "sticker": { "file_id": "s", "emoji": "👍" }
        }),
    )]);

    assert!(take_one(&ch, &store, &update).await.is_none());
    let Event::Unreadable(Unreadable::NothingReadable { fields, kind, .. }) = ch
        .parse_incoming_update(&update)
        .await
        .expect("parse the update")
    else {
        panic!("a sticker is nothing the product can read");
    };
    assert_eq!(fields, vec!["sticker".to_string()]);
    assert!(
        kind.is_none(),
        "a sticker is not something its sender is owed a line about"
    );
    assert!(
        fake.sent_texts().is_empty(),
        "a sticker's sender must not be answered"
    );
}

/// Something the product does not recognise is a person trying to say something that was lost: the
/// sender is told, and the fact is queued for the conversation's next turn.
#[tokio::test]
async fn an_unrecognised_content_kind_is_told_and_recorded_for_the_next_turn() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    let ch = channel("token-a", &fake, &store);
    let _lock = crate::util::test::STORE_LOCK.lock().await;
    let update = test_update(&[(
        "message",
        serde_json::json!({
            "message_id": 27,
            "from": { "id": 555, "username": "alice" },
            "chat": { "id": 12345 },
            "brand_new_kind": { "anything": true }
        }),
    )]);

    assert!(take_one(&ch, &store, &update).await.is_none());
    assert_eq!(
        fake.sent_texts(),
        vec![crate::session::unreadable::NOTICE.to_string()]
    );
    assert_eq!(
        fake.sent_targets(),
        vec!["12345".to_string()],
        "the line goes to the chat the message came from"
    );

    let conv = crate::conversations::ensure_named(
        &crate::conversations::NewConversation::new(crate::conversations::Kind::Assistant)
            .account("alice"),
    )
    .await
    .expect("alice's assistant conversation");
    let noted = crate::session::unreadable::drain(&conv.id).note;
    assert!(
        noted.contains("a message of an unsupported kind")
            && noted.starts_with("<unreadable-message>"),
        "the note names the kind and rides the conversation's next turn: {noted}"
    );
}

/// The record of an update that closed without a message names its parts — the update number, the
/// chat, the sender and the message's own fields — and never what the sender wrote.
#[tokio::test(flavor = "current_thread")]
async fn an_unreadable_update_leaves_one_warning_naming_its_parts() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    let ch = channel("token-a", &fake, &store);
    let _lock = crate::util::test::STORE_LOCK.lock().await;
    let update = test_update(&[(
        "message",
        serde_json::json!({
            "message_id": 30,
            "from": { "id": 555, "username": "alice" },
            "chat": { "id": 12345 },
            "brand_new_kind": { "words": "the sender's own text" }
        }),
    )]);

    let capture = crate::util::test::EventCapture::default();
    {
        let _guard = capture.install();
        assert!(take_one(&ch, &store, &update).await.is_none());
    }

    let events = capture.events();
    let warnings: Vec<_> = events
        .iter()
        .filter(|event| {
            event.level == tracing::Level::WARN
                && event.message.contains("closed without a message")
        })
        .collect();
    // Every event on failure, not just the matching ones: when this breaks it is usually because
    // the one that was emitted says something else.
    assert_eq!(
        warnings.len(),
        1,
        "one warning per closed update: {warnings:?} of {events:?}"
    );
    let warning = warnings[0];
    assert!(
        warning.message.contains("nothing the product can read"),
        "{warning:?}"
    );
    for field in [
        "update_id=1",
        "chat=12345",
        "sender=alice",
        "message_fields=brand_new_kind",
    ] {
        assert!(
            warning.fields.contains(field),
            "{field} missing from {warning:?}"
        );
    }
    assert!(
        !warning.fields.contains("the sender's own text"),
        "a warning never carries the sender's text: {warning:?}"
    );
}

#[tokio::test]
async fn only_an_unreadable_event_keeps_its_body() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    let ch = channel("token-a", &fake, &store);
    let _lock = crate::util::test::STORE_LOCK.lock().await;

    let intake = run(&store, "run-check", "700");
    let readable = test_update(&[]);
    intake.hold(&[&readable]).await.expect("hold the event");
    let msg = ch
        .take_event(&intake, BatchOrigin::Fresh, 1, &readable)
        .await
        .expect("a readable event is handed on");
    intake.settle(&msg.intake).await;
    assert_eq!(
        store.payload_of("700", 1).await,
        None,
        "a read event keeps only its decision"
    );

    let unreadable = test_update(&[
        ("update_id", serde_json::json!(2)),
        (
            "message",
            serde_json::json!({
                "message_id": 29,
                "from": { "id": 555, "username": "alice" },
                "chat": { "id": 12345 },
                "brand_new_kind": { "anything": true }
            }),
        ),
    ]);
    assert!(take_one(&ch, &store, &unreadable).await.is_none());
    let kept = store
        .payload_of("700", 2)
        .await
        .expect("an unreadable event keeps its body");
    assert!(
        kept.contains("brand_new_kind"),
        "the kept body is the update itself: {kept}"
    );
}

fn test_callback_query(overrides: &[(&str, serde_json::Value)]) -> serde_json::Value {
    let mut cq = serde_json::json!({
        "id": "12345",
        "data": "callback-data",
        "from": { "id": 555, "username": "alice" },
        "message": {
            "message_id": 100,
            "chat": { "id": -100_200_300 },
            "date": 1_700_000_000
        }
    });
    let obj = cq.as_object_mut().unwrap();
    for (key, value) in overrides {
        obj.insert(key.to_string(), value.clone());
    }
    cq
}

/// What a callback query narrows on: absent/null data or message, and a sender nothing authorizes,
/// are refused — an empty-string data stays valid, and callback data becomes the message content.
#[tokio::test]
async fn parse_callback_query_narrows_only_on_absent_inputs() {
    let ch = test_channel().await;
    let unknown_user = serde_json::json!({ "id": 999, "username": "unknown_user" });
    let rejected = [
        ("no data", [("data", serde_json::Value::Null)]),
        ("no message", [("message", serde_json::Value::Null)]),
        ("unknown user", [("from", unknown_user)]),
    ];
    for (name, overrides) in &rejected {
        let cq = test_callback_query(overrides);
        assert!(
            ch.parse_callback_query(&cq)
                .await
                .expect("parse the query")
                .is_none(),
            "case {name}: expected rejection"
        );
    }

    // Regression pair: the `?` guard rejects absent/null data but not an empty string, and a null
    // id stays valid — unlike missing data.
    let accepted = [
        ("empty-string data", [("data", serde_json::json!(""))], ""),
        (
            "null id",
            [("id", serde_json::Value::Null)],
            "callback-data",
        ),
    ];
    for (name, overrides, content) in &accepted {
        let cq = test_callback_query(overrides);
        let msg = ch
            .parse_callback_query(&cq)
            .await
            .expect("parse the query")
            .unwrap_or_else(|| panic!("case {name}: expected a valid message"));
        assert_eq!(msg.content, *content, "case {name}");
    }
}

/// A sender with no nickname and one whose only handle is the reserved sentinel both reach the
/// product with no nickname at all: the transport never offers the sentinel as an identity.
#[tokio::test]
async fn a_sender_without_a_real_nickname_reports_only_its_number() {
    for sender in [
        serde_json::json!({"from": {"id": 1}}),
        serde_json::json!({"from": {"id": 1, "username": "unknown"}}),
    ] {
        let accounts = RecordingAccounts::answering(None);
        assert!(
            resolve_authorized_sender(
                &accounts,
                &sender,
                &serde_json::json!({"chat": {"id": 42}}),
            )
            .await
            .expect("resolve the sender")
            .is_none()
        );
        assert_eq!(
            accounts.seen(),
            vec![(Some("1".to_string()), None, "42".to_string())],
            "the reserved sentinel is never reported as a nickname: {sender}"
        );
    }
}

/// A sender that is a bot, or one that speaks for the chat rather than for a person
/// (`sender_chat`), is refused before the product is asked, even when its `from` names a bound
/// nickname.
#[tokio::test]
async fn a_bot_or_chat_attributed_sender_never_reaches_the_product() {
    for (case, sender) in [
        (
            "a bot sender",
            serde_json::json!({
                "from": {"id": 424_242, "username": "alice", "is_bot": true}
            }),
        ),
        (
            "a chat-attributed sender",
            serde_json::json!({
                "sender_chat": {"id": -100_200_300, "type": "channel", "title": "Chan"},
                "from": {"id": 424_243, "username": "alice"}
            }),
        ),
    ] {
        let accounts = RecordingAccounts::answering(Some("alice"));
        assert!(
            resolve_authorized_sender(
                &accounts,
                &sender,
                &serde_json::json!({"chat": {"id": 42}}),
            )
            .await
            .expect("resolve the sender")
            .is_none(),
            "{case} reached the product"
        );
        assert!(
            accounts.seen().is_empty(),
            "{case} was reported to the product"
        );
    }
}

#[tokio::test]
async fn attachment_message_reply_carries_reference() {
    // `try_parse_attachment_message` builds its context through `extract_message_context`, so a
    // reply to a media message must carry the reference too (the no-silent-drop path).
    let ch = test_channel().await;
    let message = serde_json::json!({
        "message_id": 7,
        "from": { "id": 1, "username": "alice" },
        "chat": { "id": 100, "type": "private" },
        "photo": [{ "file_id": "x", "width": 1, "height": 1 }],
        "reply_to_message": {
            "message_id": 5,
            "from": { "username": "bob" },
            "photo": [{ "file_id": "y", "width": 1, "height": 1 }]
        }
    });
    let ctx = ch
        .extract_message_context(&message)
        .await
        .expect("resolve the context")
        .expect("valid context");
    let reply = ctx.reply_reference.expect("media reply carries reference");
    assert_eq!(reply.author, "@bob");
    assert_eq!(reply.snippet, "[Photo]");
    assert_eq!(ctx.chat_id, "100");
    assert_eq!(ctx.message_id, 7);
    assert_eq!(ctx.reply_to_message_id, Some(5));
}

/// An inbound reply carries the platform id of the message it answers into the channel message.
#[tokio::test]
async fn inbound_reply_carries_the_platform_message_id() {
    let ch = test_channel().await;
    let message = serde_json::json!({
        "message_id": 12,
        "from": { "id": 1, "username": "alice" },
        "chat": { "id": 100, "type": "private" },
        "text": "yes",
        "reply_to_message": {
            "message_id": 7,
            "from": { "username": "bot" },
            "text": "are you sure?"
        }
    });
    let ctx = ch
        .extract_message_context(&message)
        .await
        .expect("resolve the context")
        .expect("valid context");
    assert_eq!(ctx.reply_to_message_id, Some(7));
    let channel_message = ctx.into_channel_message("yes".to_string());
    assert_eq!(channel_message.reply_to_message_id, Some(7));

    let message = serde_json::json!({
        "message_id": 13,
        "from": { "id": 1, "username": "alice" },
        "chat": { "id": 100, "type": "private" },
        "text": "no reply"
    });
    let ctx = ch
        .extract_message_context(&message)
        .await
        .expect("resolve the context")
        .expect("valid context");
    assert_eq!(ctx.reply_to_message_id, None);
}

#[test]
fn sanitize_attachment_filename_neutralizes_traversal() {
    let fallback = "file_1_2.pdf";
    assert_eq!(
        sanitize_attachment_filename("../../etc/passwd", fallback),
        "passwd"
    );
    assert_eq!(
        sanitize_attachment_filename("/etc/passwd", fallback),
        "passwd"
    );
    for rejected in ["..", ".", "", "/", "a/.."] {
        assert_eq!(
            sanitize_attachment_filename(rejected, fallback),
            fallback,
            "{rejected:?}"
        );
    }
    assert_eq!(
        sanitize_attachment_filename("..", "we]ird[\u{7}name.bin"),
        "we_ird__name.bin"
    );
    assert_eq!(
        sanitize_attachment_filename("C:\\evil\\x.txt", fallback),
        "C__evil_x.txt"
    );
    assert_eq!(
        sanitize_attachment_filename("a\nb\r\t.txt", fallback),
        "a_b__.txt"
    );
    // Brackets and frame angle brackets map out too: the emitted `[FILE:<path>]` marker's path
    // group cannot carry a `]`, and a name cannot close the `<agent-message>` frame.
    assert_eq!(
        sanitize_attachment_filename("notes]v2[1].pdf", fallback),
        "notes_v2_1_.pdf"
    );
    assert_eq!(
        sanitize_attachment_filename("a<b>c.txt", fallback),
        "a_b_c.txt"
    );
    assert_eq!(
        sanitize_attachment_filename(".bashrc", fallback),
        "_.bashrc"
    );
    let long = format!("{}.pdf", "x".repeat(500));
    let sanitized = sanitize_attachment_filename(&long, fallback);
    assert_eq!(sanitized, format!("{}.pdf", "x".repeat(176)));
    // A long extension-only name must not become a dotfile either; the `_` counts toward it.
    let long_ext = format!(".{}", "y".repeat(200));
    let dotted = sanitize_attachment_filename(&long_ext, fallback);
    assert!(dotted.starts_with("_."), "{dotted}");
    assert!(
        dotted.len() <= MAX_ATTACHMENT_FILENAME_BYTES,
        "{dotted} is {} bytes",
        dotted.len()
    );
    let huge_ext = format!("call.log.{}", "y".repeat(200));
    let capped = sanitize_attachment_filename(&huge_ext, fallback);
    assert_eq!(capped.len(), MAX_ATTACHMENT_FILENAME_BYTES);
    assert!(capped.starts_with("call.log."), "{capped}");
    let narrow = format!("🙂.{}", "y".repeat(177));
    let squeezed = sanitize_attachment_filename(&narrow, fallback);
    assert!(!squeezed.starts_with('.'), "{squeezed}");
    assert_eq!(squeezed.len(), MAX_ATTACHMENT_FILENAME_BYTES);
}

/// One polled update of a photo album: only the field the placement plan reads.
fn album_member_update(message_id: i64, group: &str) -> serde_json::Value {
    test_update(&[(
        "message",
        serde_json::json!({ "message_id": message_id, "media_group_id": group }),
    )])
}

fn album_button_press_update(group: &str) -> serde_json::Value {
    test_update(&[(
        "callback_query",
        test_callback_query(&[(
            "message",
            serde_json::json!({ "message_id": 42, "media_group_id": group }),
        )]),
    )])
}

/// The batch placement plan: an album is parsed whole at its first member and its later members are
/// skipped there, while a plain message between them stays put; a button press is never placed
/// inside an album.
#[test]
fn poll_plan_places_each_album_and_keeps_a_button_press_out_of_it() {
    let updates = vec![
        album_member_update(41, "g1"),
        test_update(&[]),
        album_member_update(42, "g1"),
        album_member_update(43, "g2"),
    ];
    assert_eq!(
        poll_plan(&updates),
        vec![
            PollPlacement::Album(vec![0, 2]),
            PollPlacement::Single,
            PollPlacement::Skip,
            PollPlacement::Album(vec![3]),
        ]
    );

    let press_first = vec![
        album_button_press_update("g1"),
        album_member_update(42, "g1"),
        album_member_update(43, "g1"),
    ];
    assert_eq!(
        poll_plan(&press_first),
        vec![
            PollPlacement::Callback,
            PollPlacement::Album(vec![1, 2]),
            PollPlacement::Skip,
        ]
    );

    let press_between = vec![
        album_member_update(41, "g1"),
        album_button_press_update("g1"),
        album_member_update(43, "g1"),
    ];
    assert_eq!(
        poll_plan(&press_between),
        vec![
            PollPlacement::Album(vec![0, 2]),
            PollPlacement::Callback,
            PollPlacement::Skip,
        ]
    );
}

#[test]
fn album_members_merge_into_one_message() {
    let first_chat = "-100";
    let second_chat = "-200";
    let mut first = test_msg("alice", "", "telegram", "chat");
    first.content = "a".into();
    first.attachment_dirs = vec![test_staging().dir_name(first_chat, 41)];
    first.intake = vec![7];
    first.intake_account = Some("700".into());
    let mut second = test_msg("bob", "", "telegram", "other");
    second.content = "b".into();
    second.attachment_dirs = vec![
        test_staging().dir_name(second_chat, 42),
        test_staging().dir_name(second_chat, 43),
    ];
    second.intake = vec![8];
    second.intake_account = Some("700".into());
    second.forwarded = true;

    let album = merge_album_member(None, first.clone());
    assert_eq!(album.content, "a");
    assert_eq!(album.attachment_dirs, first.attachment_dirs);
    assert!(
        !album.forwarded,
        "the first member is not forwarded content"
    );

    let album = merge_album_member(Some(album), second);
    assert_eq!(album.content, "a\nb");
    assert!(
        album.forwarded,
        "a forwarded member makes the album forwarded content"
    );
    assert_eq!(
        album.attachment_dirs,
        vec![
            test_staging().dir_name(first_chat, 41),
            test_staging().dir_name(second_chat, 42),
            test_staging().dir_name(second_chat, 43),
        ]
    );
    // Every member's record entry comes along: an album is one incoming event whose parts are each
    // their own entry, and a member left off it would be taken up a second time.
    assert_eq!(album.intake, vec![7, 8]);
    assert_eq!(album.intake_account.as_deref(), Some("700"));
}

/// A leading `!` is ordinary text: it is preserved in `content` and never stripped.
#[tokio::test]
async fn a_leading_exclamation_mark_is_ordinary_text() {
    let ch = test_channel().await;
    for text in ["!", "!hello", "!/clear"] {
        let update = test_update(&[(
            "message",
            serde_json::json!({
                "message_id": 46,
                "text": text,
                "from": { "id": 555, "username": "alice" },
                "chat": { "id": -100_200_300 }
            }),
        )]);

        let msg = parsed_message(&ch, &update).await;
        assert_eq!(msg.content, text);
        assert!(!msg.rich);
    }
}

async fn parsed_message(ch: &TelegramChannel, update: &serde_json::Value) -> ChannelMessage {
    match ch
        .parse_incoming_update(update)
        .await
        .expect("parse the update")
    {
        Event::Message(msg) => msg,
        Event::Unreadable(_) => panic!("expected the update to carry a message"),
    }
}

/// A refused forwarded attachment keeps its attribution: a refusal hands on a message of its own,
/// and the `[Forwarded from …]` prefix (with the forwarded fact) must ride on it too.
#[tokio::test]
async fn a_refused_forwarded_attachment_keeps_its_attribution() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    let ch = channel("token-a", &fake, &store);
    let update = forwarded_photo_update(1, 33, "huge", 30 * 1024 * 1024);

    let msg = parsed_message(&ch, &update).await;
    assert!(msg.forwarded);
    assert!(
        msg.content
            .starts_with("[Forwarded from channel: Daily News] [File "),
        "the refusal must keep its attribution: {}",
        msg.content
    );
    assert!(msg.content.contains("not received"));

    until(
        "the user is told the file could not be processed",
        || async {
            fake.sent_texts()
                .iter()
                .any(|text| text.contains("Could not process the file"))
        },
    )
    .await;
}

// `mirror_to_user_channels` sends a blockquote-format message to the user's bindings; serialized
// on MIRROR_TEST_LOCK because the channel registry and store singletons are global.

use crate::util::UnwrapPoison;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;

/// Serialization lock for the mirror check and the dispatch check: both use the process-global
/// [`CHANNEL_REGISTRY`] (the dispatch check replaces the `"telegram"` spy the mirror check sends
/// through) and the mirror check also shares store singletons.
static MIRROR_TEST_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

async fn acquire_mirror_lock() -> tokio::sync::MutexGuard<'static, ()> {
    MIRROR_TEST_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

fn setup_spy_channel() -> &'static Arc<Mutex<Vec<SendMessage>>> {
    static SPY_SENT: OnceLock<Arc<Mutex<Vec<SendMessage>>>> = OnceLock::new();
    SPY_SENT.get_or_init(|| {
        let (spy, sent) = crate::util::test::SpyChannel::new("telegram");
        let registry = crate::channels::CHANNEL_REGISTRY
            .get_or_init(crate::channels::ChannelRegistry::default);
        registry.register(Arc::new(spy) as Arc<dyn Channel>);
        sent
    })
}

async fn setup_mirror_test_env() -> (
    &'static Arc<Mutex<Vec<SendMessage>>>,
    tokio::sync::MutexGuard<'static, ()>,
) {
    let lock = acquire_mirror_lock().await;
    crate::util::test::init_test_stores().await;
    let sent = setup_spy_channel();
    (sent, lock)
}

fn test_msg(user_name: &str, content: &str, channel: &str, reply_target: &str) -> ChannelMessage {
    let mut message = ChannelMessage::new(user_name, channel, content);
    message.reply_target = reply_target.to_string();
    message.workspace = "test".to_string();
    message
}

fn gui_msg(user_name: &str, content: &str) -> ChannelMessage {
    test_msg(user_name, content, "gui", "")
}

fn telegram_msg(user_name: &str, content: &str) -> ChannelMessage {
    test_msg(user_name, content, "telegram", "chat:thread")
}

#[tokio::test]
async fn sends_to_multiple_telegram_bindings() {
    let (sent, _lock) = setup_mirror_test_env().await;
    let store = crate::users::store();
    store.add_user("multi_user").await.expect("add_user");
    store
        .bind_channel("multi_user", "telegram", "multi_user_1")
        .await
        .expect("bind_channel_1");
    store
        .bind_channel("multi_user", "telegram", "multi_user_2")
        .await
        .expect("bind_channel_2");
    store
        .update_channel_contact("telegram", "multi_user_1", "unique_multi_a")
        .await
        .expect("update_channel_contact_1");
    store
        .update_channel_contact("telegram", "multi_user_2", "unique_multi_b")
        .await
        .expect("update_channel_contact_2");

    let msg = gui_msg("multi_user", "Hi both!");
    crate::channels::mirror_to_user_channels(&msg).await;

    let guard = sent.lock().unwrap_poison();
    let our_msgs: Vec<_> = guard
        .iter()
        .filter(|m| m.recipient == "unique_multi_a" || m.recipient == "unique_multi_b")
        .collect();
    assert_eq!(our_msgs.len(), 2, "expected two messages (one per binding)");
    for m in &our_msgs {
        assert_eq!(m.content, "<blockquote>\nHi both!\n</blockquote>");
    }
    let recipients: Vec<&str> = our_msgs.iter().map(|m| m.recipient.as_str()).collect();
    assert!(recipients.contains(&"unique_multi_a"));
    assert!(recipients.contains(&"unique_multi_b"));
}

// The intake's guarantee — an event the platform handed over is never lost and is taken up exactly
// once — is checked against a fake Bot API: a listener on a local endpoint
// (`TelegramChannel::for_test`), scripted `getUpdates` batches, and a store of this check's own.
//
// Every check that starts a listener is serialized on the process-global drain flag: the listener
// races it in its poll loop, so a check running while another test winds the daemon down would see
// its listener stop.

/// How long a check waits for state it can observe before failing. Generous on purpose: everything
/// waited for is durable — a record row, a logged request, a held message — so a longer bound only
/// delays failure reporting, while a short one fails a stalled machine.
pub(crate) const OBSERVABLE_TIMEOUT: Duration = Duration::from_secs(5);

/// How long the injected fetch of a forwarded attachment takes: past the group's own ceiling, so a
/// pair reaching the assistant as one turn can only have been held across the fetch.
const FETCH_DELAY: Duration = Duration::from_millis(500);

const AT_MOST_ONE_TURN: Duration = Duration::from_secs(20);

pub(crate) struct FakeTelegram {
    base: String,
    state: Arc<FakeState>,
    stop: Arc<AtomicBool>,
    accept: Option<std::thread::JoinHandle<()>>,
}

struct FakeState {
    accounts: HashMap<String, i64>,
    batches: Mutex<HashMap<String, VecDeque<Vec<serde_json::Value>>>>,
    requests: Mutex<Vec<ServedRequest>>,
    sent_texts: Mutex<Vec<String>>,
    sent_targets: Mutex<Vec<String>>,
    files: Mutex<HashMap<String, FakeFile>>,
    transfers: Mutex<(usize, usize)>,
    menu_delay: Mutex<Duration>,
    next_message_id: Mutex<i64>,
    fail_send_message_after: Mutex<Option<usize>>,
    reject_parse_mode: Mutex<bool>,
}

struct ServedRequest {
    method: String,
    offset: Option<i64>,
    at: std::time::Instant,
    body: Vec<u8>,
    finished_transfers: usize,
}

/// A file the fake serves over its own transfer: the bytes, and the delay a slow-fetch check needs.
struct FakeFile {
    bytes: Vec<u8>,
    delay: Duration,
}

struct FakeRequest {
    path: String,
    body: Vec<u8>,
}

struct FakeHead {
    path: String,
    length: usize,
    buffer: Vec<u8>,
    head_end: usize,
}

impl FakeTelegram {
    pub(crate) fn start(accounts: &[(&str, i64)]) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the fake Bot API");
        listener
            .set_nonblocking(true)
            .expect("the fake Bot API accepts without blocking");
        let port = listener.local_addr().expect("fake Bot API address").port();
        let state = Arc::new(FakeState {
            accounts: accounts
                .iter()
                .map(|(token, id)| ((*token).to_string(), *id))
                .collect(),
            batches: Mutex::new(HashMap::new()),
            requests: Mutex::new(Vec::new()),
            sent_texts: Mutex::new(Vec::new()),
            sent_targets: Mutex::new(Vec::new()),
            files: Mutex::new(HashMap::new()),
            transfers: Mutex::new((0, 0)),
            menu_delay: Mutex::new(Duration::ZERO),
            next_message_id: Mutex::new(100),
            fail_send_message_after: Mutex::new(None),
            reject_parse_mode: Mutex::new(false),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let accept = std::thread::spawn({
            let state = Arc::clone(&state);
            let stop = Arc::clone(&stop);
            move || {
                while !stop.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            // The accepted socket can inherit the listener's non-blocking mode (it
                            // does on macOS), and a polling handler would then read nothing (or a
                            // half-arrived request) and close the connection before answering.
                            let _ = stream.set_nonblocking(false);
                            let state = Arc::clone(&state);
                            std::thread::spawn(move || serve(stream, &state));
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        // A transient accept error (a client gone before it was accepted,
                        // `ECONNABORTED`, ordinary on macOS) must not kill the fake: an accept loop
                        // that returns here stops serving every later request.
                        Err(_) => std::thread::sleep(Duration::from_millis(2)),
                    }
                }
            }
        });
        Self {
            base: format!("http://127.0.0.1:{port}"),
            state,
            stop,
            accept: Some(accept),
        }
    }
    fn set_menu_delay(&self, delay: Duration) {
        *self.state.menu_delay.lock().expect("fake menu delay lock") = delay;
    }

    /// Let `successes` `sendMessage` calls through, then answer every later one with a failure.
    fn fail_sends_after(&self, successes: usize) {
        *self
            .state
            .fail_send_message_after
            .lock()
            .expect("fake send failure lock") = Some(successes);
    }

    /// Reject every `sendMessage` that carries a parse mode, as Telegram does for bad markup.
    fn reject_parse_mode(&self) {
        *self
            .state
            .reject_parse_mode
            .lock()
            .expect("fake parse-mode rejection lock") = true;
    }

    pub(crate) fn push_batch(&self, token: &str, updates: Vec<serde_json::Value>) {
        self.state
            .batches
            .lock()
            .expect("fake batches lock")
            .entry(token.to_string())
            .or_default()
            .push_back(updates);
    }

    fn push_file(&self, file_id: &str, bytes: &[u8], delay: Duration) {
        self.state.files.lock().expect("fake files lock").insert(
            file_path_of(file_id),
            FakeFile {
                bytes: bytes.to_vec(),
                delay,
            },
        );
    }

    fn transfers(&self) -> (usize, usize) {
        *self.state.transfers.lock().expect("fake transfers lock")
    }

    fn transfers_finished_at_poll(&self, n: usize) -> Option<usize> {
        self.state
            .requests
            .lock()
            .expect("fake request log")
            .iter()
            .filter(|request| request.method == "getUpdates")
            .nth(n)
            .map(|request| request.finished_transfers)
    }

    fn poll_offsets(&self) -> Vec<i64> {
        self.state
            .requests
            .lock()
            .expect("fake request log")
            .iter()
            .filter(|request| request.method == "getUpdates")
            .filter_map(|request| request.offset)
            .collect()
    }

    fn count(&self, method: &str) -> usize {
        self.state
            .requests
            .lock()
            .expect("fake request log")
            .iter()
            .filter(|request| request.method == method)
            .count()
    }

    fn bodies(&self, method: &str) -> Vec<Vec<u8>> {
        self.state
            .requests
            .lock()
            .expect("fake request log")
            .iter()
            .filter(|request| request.method == method)
            .map(|request| request.body.clone())
            .collect()
    }

    fn sent_texts(&self) -> Vec<String> {
        self.state
            .sent_texts
            .lock()
            .expect("fake sendMessage log")
            .clone()
    }

    fn sent_targets(&self) -> Vec<String> {
        self.state
            .sent_targets
            .lock()
            .expect("fake sendMessage targets")
            .clone()
    }
}

impl Drop for FakeTelegram {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(accept) = self.accept.take() {
            let _ = accept.join();
        }
    }
}

fn bot_path(path: &str) -> Option<(&str, &str)> {
    let (token, method) = path.strip_prefix("/bot")?.split_once('/')?;
    (!token.is_empty() && !method.is_empty()).then_some((token, method))
}

fn file_path_of(file_id: &str) -> String {
    format!("photos/{file_id}.jpg")
}

fn not_found() -> serde_json::Value {
    serde_json::json!({ "ok": false, "error_code": 404, "description": "Not Found" })
}

fn serve(mut stream: TcpStream, state: &FakeState) {
    let Some(head) = read_head(&mut stream) else {
        return;
    };
    let Some(request) = read_body(&mut stream, head) else {
        return;
    };
    // A GET carries its parameters in the request line, so the target splits before the method.
    let target = request.path.split('?').next().unwrap_or_default();
    let method = target.rsplit('/').next().unwrap_or_default().to_string();
    let offset = if method == "getUpdates" {
        serde_json::from_slice::<serde_json::Value>(&request.body)
            .ok()
            .and_then(|body| body["offset"].as_i64())
    } else {
        None
    };
    // Recorded as the request arrives, before its answer: the log is the durable evidence.
    let finished_transfers = state.transfers.lock().expect("fake transfers lock").1;
    state
        .requests
        .lock()
        .expect("fake request log")
        .push(ServedRequest {
            method: method.clone(),
            offset,
            at: std::time::Instant::now(),
            body: request.body.clone(),
            finished_transfers,
        });

    if target == "/redirect"
        && let Some(to) = request.path.split("?to=").nth(1)
    {
        let head = format!(
            "HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(head.as_bytes());
        return;
    }

    // A file transfer is not a Bot API method: `{base}/file/bot<token>/<path>`, body is bytes.
    if let Some(rest) = target.strip_prefix("/file/bot")
        && let Some((token, file_path)) = rest.split_once('/')
    {
        serve_file(&mut stream, state, token, file_path);
        return;
    }
    let Some((token, _)) = bot_path(target) else {
        respond(&mut stream, &not_found());
        return;
    };
    let Some(account) = state.accounts.get(token).copied() else {
        respond(&mut stream, &not_found());
        return;
    };

    match method.as_str() {
        "getMe" => respond(
            &mut stream,
            &serde_json::json!({ "ok": true, "result": { "id": account } }),
        ),
        "getUpdates" => serve_get_updates(&mut stream, state, token, &request),
        "sendMessage" => serve_send_message(&mut stream, state, &request),
        "sendDocument" | "sendPhoto" | "sendAudio" => {
            let message_id = next_message_id(state);
            respond(
                &mut stream,
                &serde_json::json!({
                    "ok": true,
                    "result": { "message_id": message_id, "chat": { "id": 5 }, "date": 0 },
                }),
            );
        }
        "getFile" => serve_get_file(&mut stream, state, &request),
        "setMessageReaction" | "answerCallbackQuery" | "sendChatAction" => {
            respond(
                &mut stream,
                &serde_json::json!({ "ok": true, "result": true }),
            );
        }
        "setMyCommands" | "deleteMyCommands" => {
            let delay = *state.menu_delay.lock().expect("fake menu delay lock");
            if !delay.is_zero() {
                std::thread::sleep(delay);
            }
            respond(
                &mut stream,
                &serde_json::json!({ "ok": true, "result": true }),
            );
        }
        _ => respond(&mut stream, &not_found()),
    }
}

fn serve_get_file(stream: &mut TcpStream, state: &FakeState, request: &FakeRequest) {
    let Some(target) = request.path.split('?').nth(1) else {
        respond(stream, &not_found());
        return;
    };
    let Some((_, file_id)) = target.split_once('=') else {
        respond(stream, &not_found());
        return;
    };
    let path = file_path_of(file_id);
    let Some(size) = state
        .files
        .lock()
        .expect("fake files lock")
        .get(&path)
        .map(|file| file.bytes.len())
    else {
        respond(stream, &not_found());
        return;
    };
    respond(
        stream,
        &serde_json::json!({
            "ok": true,
            "result": { "file_id": file_id, "file_path": path, "file_size": size },
        }),
    );
}

fn serve_file(stream: &mut TcpStream, state: &FakeState, token: &str, file_path: &str) {
    if !state.accounts.contains_key(token) {
        respond(stream, &not_found());
        return;
    }
    let registered = state
        .files
        .lock()
        .expect("fake files lock")
        .get(file_path)
        .map(|file| (file.bytes.clone(), file.delay));
    let Some((bytes, delay)) = registered else {
        respond(stream, &not_found());
        return;
    };
    state.transfers.lock().expect("fake transfers lock").0 += 1;
    std::thread::sleep(delay);
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&bytes);
    state.transfers.lock().expect("fake transfers lock").1 += 1;
}

fn serve_get_updates(
    stream: &mut TcpStream,
    state: &FakeState,
    token: &str,
    request: &FakeRequest,
) {
    if let Some(batch) = pop_batch(state, token) {
        return respond(stream, &serde_json::json!({ "ok": true, "result": batch }));
    }
    let timeout = serde_json::from_slice::<serde_json::Value>(&request.body)
        .ok()
        .and_then(|body| body["timeout"].as_u64())
        .unwrap_or(0);
    if timeout == 0 {
        return respond(stream, &serde_json::json!({ "ok": true, "result": [] }));
    }
    // A long poll answers the moment a batch is queued, so a check may queue a later batch after
    // observing an earlier one; the socket waits non-blocking so the queue is re-read between
    // reads, and `Ok(0)` below is the client giving up, the poll ending unanswered.
    let _ = stream.set_nonblocking(true);
    let mut sink = [0u8; 1024];
    loop {
        if let Some(batch) = pop_batch(state, token) {
            let _ = stream.set_nonblocking(false);
            return respond(stream, &serde_json::json!({ "ok": true, "result": batch }));
        }
        match stream.read(&mut sink) {
            Ok(0) => return,
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return,
        }
    }
}

fn pop_batch(state: &FakeState, token: &str) -> Option<Vec<serde_json::Value>> {
    state
        .batches
        .lock()
        .expect("fake batches lock")
        .get_mut(token)
        .and_then(VecDeque::pop_front)
}

fn next_message_id(state: &FakeState) -> i64 {
    let mut id = state.next_message_id.lock().expect("fake message id lock");
    *id += 1;
    *id
}

fn send_message_should_fail(state: &FakeState) -> bool {
    let mut remaining = state
        .fail_send_message_after
        .lock()
        .expect("fake send failure lock");
    match *remaining {
        Some(0) => true,
        Some(n) => {
            *remaining = Some(n - 1);
            false
        }
        None => false,
    }
}

fn serve_send_message(stream: &mut TcpStream, state: &FakeState, request: &FakeRequest) {
    if send_message_should_fail(state) {
        respond_status(
            stream,
            "500 Internal Server Error",
            &serde_json::json!({ "ok": false, "description": "boom" }),
        );
        return;
    }
    let body = serde_json::from_slice::<serde_json::Value>(&request.body).ok();
    let rejects_parse_mode = *state
        .reject_parse_mode
        .lock()
        .expect("fake parse-mode rejection lock");
    if rejects_parse_mode
        && body
            .as_ref()
            .is_some_and(|body| body.get("parse_mode").is_some())
    {
        respond_status(
            stream,
            "400 Bad Request",
            &serde_json::json!({
                "ok": false,
                "error_code": 400,
                "description": "Bad Request: can't parse entities",
            }),
        );
        return;
    }
    if let Some(text) = body
        .as_ref()
        .and_then(|body| body["text"].as_str().map(str::to_string))
    {
        state
            .sent_texts
            .lock()
            .expect("fake sendMessage log")
            .push(text);
    }
    let target = body.as_ref().and_then(|body| match &body["chat_id"] {
        serde_json::Value::String(chat) => Some(chat.clone()),
        serde_json::Value::Number(number) => Some(number.to_string()),
        _ => None,
    });
    if let Some(target) = target {
        state
            .sent_targets
            .lock()
            .expect("fake sendMessage targets")
            .push(target);
    }
    let message_id = next_message_id(state);
    respond(
        stream,
        &serde_json::json!({
            "ok": true,
            "result": { "message_id": message_id, "chat": { "id": 5 }, "date": 0 },
        }),
    );
}

fn read_head(stream: &mut TcpStream) -> Option<FakeHead> {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 1024];
    let head_end = loop {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(at) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
            break at + 4;
        }
    };
    let (path, length) = {
        let head = String::from_utf8_lossy(&buffer[..head_end]);
        let path = head
            .lines()
            .next()?
            .split_whitespace()
            .nth(1)
            .unwrap_or_default()
            .to_string();
        let length = head
            .lines()
            .skip(1)
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())?
            })
            .unwrap_or(0);
        (path, length)
    };
    Some(FakeHead {
        path,
        length,
        buffer,
        head_end,
    })
}

fn read_body(stream: &mut TcpStream, head: FakeHead) -> Option<FakeRequest> {
    let FakeHead {
        path,
        length,
        mut buffer,
        head_end,
    } = head;
    let mut chunk = [0u8; 1024];
    while buffer.len() < head_end + length {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body = buffer[head_end..(head_end + length).min(buffer.len())].to_vec();
    Some(FakeRequest { path, body })
}

fn respond(stream: &mut TcpStream, body: &serde_json::Value) {
    respond_status(stream, "200 OK", body);
}

fn respond_status(stream: &mut TcpStream, status: &str, body: &serde_json::Value) {
    let text = body.to_string();
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        text.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(text.as_bytes());
}

/// Poll `probe` until it holds, or fail naming `what`: no fixed sleep that is slow or flaky.
pub(crate) async fn until<F, Fut>(what: &str, probe: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    until_within(OBSERVABLE_TIMEOUT, what, probe).await;
}

/// The same wait with the caller's bound: state reached only after the intake's own pause needs the
/// loose one, and only a failing run pays for it.
async fn until_within<F, Fut>(bound: Duration, what: &str, mut probe: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let deadline = tokio::time::Instant::now() + bound;
    loop {
        if probe().await {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting until {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// The next message the pipeline receives, or a panic naming `what`: a released burst crosses the
/// collector's own window first, so its message is never immediate.
pub(crate) async fn next_message(
    rx: &mut tokio::sync::mpsc::Receiver<ChannelMessage>,
    what: &str,
) -> ChannelMessage {
    next_message_within(OBSERVABLE_TIMEOUT, rx, what).await
}

/// The next message within `bound`, or a panic naming `what`: a released burst is a window away.
async fn next_message_within(
    bound: Duration,
    rx: &mut tokio::sync::mpsc::Receiver<ChannelMessage>,
    what: &str,
) -> ChannelMessage {
    tokio::time::timeout(bound, rx.recv())
        .await
        .unwrap_or_else(|_| panic!("nothing reached the pipeline: {what}"))
        .unwrap_or_else(|| panic!("the pipeline closed before delivering: {what}"))
}

pub(crate) fn test_text_update(update_id: i64, text: &str) -> serde_json::Value {
    test_update(&[
        ("update_id", serde_json::json!(update_id)),
        (
            "message",
            serde_json::json!({
                "message_id": 33,
                "text": text,
                "from": { "id": 555, "username": "alice" },
                "chat": { "id": -100_200_300 },
            }),
        ),
    ])
}

fn test_album_member(update_id: i64, group: &str, text: &str) -> serde_json::Value {
    test_update(&[
        ("update_id", serde_json::json!(update_id)),
        (
            "message",
            serde_json::json!({
                "message_id": 100 + update_id,
                "text": text,
                "media_group_id": group,
                "from": { "id": 555, "username": "alice" },
                "chat": { "id": -100_200_300 },
            }),
        ),
    ])
}

async fn take_one(
    ch: &TelegramChannel,
    store: &IntakeLedgerStore,
    update: &serde_json::Value,
) -> Option<ChannelMessage> {
    let intake = run(store, "run-check", "700");
    let update_id = update["update_id"].as_i64().expect("an update id");
    intake.hold(&[update]).await.expect("hold the event");
    ch.take_event(&intake, BatchOrigin::Fresh, update_id, update)
        .await
}

fn forwarded_photo_update(
    update_id: i64,
    message_id: i64,
    file_id: &str,
    file_size: u64,
) -> serde_json::Value {
    test_update(&[
        ("update_id", serde_json::json!(update_id)),
        (
            "message",
            serde_json::json!({
                "message_id": message_id,
                "date": 1_700_000_000,
                "from": { "id": 555, "username": "alice" },
                "chat": { "id": -100_200_300 },
                "photo": [{
                    "file_id": file_id,
                    "file_unique_id": "u1",
                    "width": 320,
                    "height": 240,
                    "file_size": file_size,
                }],
                "forward_origin": {
                    "type": "channel",
                    "date": 1_699_999_000,
                    "sender_chat": {
                        "id": -100_1234_5678_i64,
                        "type": "channel",
                        "title": "Daily News",
                    },
                },
            }),
        ),
    ])
}

/// This check's own store and the `TempDir` holding its rows; a restart records over the same rows.
pub(crate) async fn test_store() -> (IntakeLedgerStore, tempfile::TempDir) {
    // Alice must be bound to Telegram for a parsed update to authorize her.
    crate::users::test_util::init_test_store().await;
    crate::open_test_store!(IntakeLedgerStore, "intake_ledger")
}

/// A run's own handle onto `store`; `claim_label` names the run, a restart claims under another id.
fn run(store: &IntakeLedgerStore, claim_label: &str, account: &str) -> Arc<dyn IntakeJournal> {
    crate::channels::product::ledger(store).claim(NAME, claim_label.into(), account)
}

/// Simulate the pipeline's durable acknowledgement of a handed-over message: settle the intake
/// entries it carries under the account it names.
pub(crate) async fn ack_intake(store: &IntakeLedgerStore, msg: &ChannelMessage) {
    let account = msg
        .intake_account
        .as_deref()
        .expect("a telegram message names the intake account it belongs to");
    assert!(
        crate::intake_ledger::Intake::new(store.clone(), NAME, "test-ack".into(), account)
            .settle(&msg.intake)
            .await,
        "the test pipeline's acknowledgement must be recorded"
    );
}

fn cloud_relay() -> Arc<FakeRelay> {
    Arc::new(FakeRelay {
        mode: RelayMode::Platform,
        base: Some(CLOUD_API_BASE.to_string()),
        incoming: None,
    })
}

struct FakeRelay {
    mode: RelayMode,
    base: Option<String>,
    incoming: Option<std::path::PathBuf>,
}

impl LocalRelay for FakeRelay {
    fn mode(&self) -> RelayMode {
        self.mode
    }

    fn address(&self) -> Option<String> {
        self.base.clone()
    }

    fn incoming_dir(&self) -> Option<std::path::PathBuf> {
        self.incoming.clone()
    }

    fn ready(&self) -> bool {
        true
    }
}

struct TokenCredential;

impl crate::channels::ChannelCredential for TokenCredential {
    fn value(&self) -> Option<String> {
        Some("token".to_string())
    }
}

fn test_services(
    store: &IntakeLedgerStore,
    base: &str,
    incoming: Option<std::path::PathBuf>,
) -> ChannelServices {
    crate::channels::product::services_over(
        NAME,
        crate::channels::product::ledger(store),
        Arc::new(FakeRelay {
            mode: RelayMode::Platform,
            base: Some(base.to_string()),
            incoming,
        }),
    )
}

fn fake_channel(fake: &FakeTelegram) -> TelegramChannel {
    let relay = Arc::new(FakeRelay {
        mode: RelayMode::Platform,
        base: Some(fake.base.clone()),
        incoming: None,
    });
    TelegramChannel::new_with(
        "token-a".into(),
        fake.base.clone(),
        false,
        crate::channels::product::services(NAME, relay),
    )
}

#[test]
fn a_channel_is_built_from_the_relay_state() {
    let with = |mode: RelayMode, base: Option<&str>| {
        let mut services = crate::channels::product::services(
            NAME,
            Arc::new(FakeRelay {
                mode,
                base: base.map(str::to_string),
                incoming: None,
            }),
        );
        services.credential = Arc::new(TokenCredential);
        services
    };

    let cloud = TelegramChannel::from_services(with(RelayMode::Platform, None))
        .expect("the cloud always has a base");
    assert_eq!(cloud.endpoint().as_deref(), Some(CLOUD_API_BASE));
    assert!(!cloud.local, "the cloud is not the relay's");

    let local = TelegramChannel::from_services(with(RelayMode::Local, Some("http://127.0.0.1:9")))
        .expect("a published relay address is a base");
    assert_eq!(local.endpoint().as_deref(), Some("http://127.0.0.1:9"));
    assert!(local.local, "the relay's own limits apply");

    assert!(
        TelegramChannel::from_services(with(RelayMode::Local, None)).is_none(),
        "no listener may run against the cloud while the bot is local"
    );
}

fn local_channel(incoming: std::path::PathBuf) -> TelegramChannel {
    let relay = Arc::new(FakeRelay {
        mode: RelayMode::Local,
        base: Some("http://127.0.0.1:9".to_string()),
        incoming: Some(incoming),
    });
    TelegramChannel::new_with(
        "token".into(),
        "http://127.0.0.1:9".into(),
        true,
        crate::channels::product::services(NAME, relay),
    )
}

/// The burst windows a check's listener runs with: all three shortened, keeping the order
/// production keeps — a short quiet window, the longer extended wait, and a ceiling above both.
fn check_windows() -> crate::channels::telegram::group::Windows {
    crate::channels::telegram::group::Windows {
        quiet: Duration::from_millis(100),
        extended: Duration::from_millis(200),
        ceiling: Duration::from_millis(250),
    }
}

/// How long a check waits to observe that nothing arrived: twice the longest a check's collector
/// can hold a burst for, with the margin a stalled machine needs.
pub(crate) fn no_release_bound() -> Duration {
    check_windows().ceiling * 2
}

/// How long a check's listener pauses after a poll whose record could not be written for: long
/// enough to be the window a check mutates the failing store in, and to see the pause hold the
/// position back.
const CHECK_RECORD_FAILURE_BACKOFF: Duration = Duration::from_millis(400);

/// A listener pointed at `fake`, recording and claiming through `store`; its claim is its own, as
/// for a product listener, so a second listener over one store is a restart's other run.
pub(crate) fn channel(
    token: &str,
    fake: &FakeTelegram,
    store: &IntakeLedgerStore,
) -> TelegramChannel {
    TelegramChannel::for_test(
        token.into(),
        fake.base.clone(),
        test_services(store, &fake.base, None),
    )
    .with_windows(check_windows())
}

/// An event recorded but not handed on when the process died is taken up by the next run; otherwise
/// everything that arrived in the intake's last moments would be silently dropped.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn restart_takes_up_the_event_a_previous_listener_held() {
    let fake = FakeTelegram::start(&[("token-a", 700), ("token-b", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;

    let first = channel("token-a", &fake, &store);

    // The process dies mid-flight: the sink is gone, so the hand-over can never succeed and the
    // event stays held — what a run that died before handing it on leaves behind.
    let (tx, rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = first.listen(tx).await;
    });
    drop(rx);

    until("the record holds the event", || async {
        !store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
    let _ = listener.await;
    assert!(
        !store.held_ids("700").await.is_empty(),
        "the event must survive the process that never handed it on"
    );

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let restarted = channel("token-b", &fake, &store);
    let listener = tokio::spawn(async move {
        let _ = restarted.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the event the previous run held").await;
    assert_eq!(msg.content, "hello");
    assert_eq!(msg.channel, "telegram");
    assert_eq!(
        msg.intake,
        vec![1],
        "the hand-over leaves the record entries on the message until the pipeline acknowledges"
    );
    assert_eq!(msg.intake_account.as_deref(), Some("700"));
    assert!(
        !store.held_ids("700").await.is_empty(),
        "the transport must leave the event held until the pipeline acknowledges it"
    );
    ack_intake(&store, &msg).await;

    until("the hand-over settles the recovered event", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
}

/// A send that fails transiently releases its event back to the record; the running listener takes
/// it up again instead of leaving it until a restart.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_released_event_is_retried_by_the_running_listener() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;
    let telegram =
        channel("token-a", &fake, &store).with_held_retry_interval(Duration::from_millis(100));
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the fresh event").await;
    assert_eq!(msg.intake, vec![1]);
    crate::channels::MessageIntake {
        channel: NAME,
        account: msg.intake_account.as_deref(),
        claim: msg.intake_claim.as_deref(),
        ids: &msg.intake,
    }
    .record(&store, crate::channels::IntakeDecision::Release)
    .await;
    let retried = next_message(&mut rx, "the released event retried").await;
    assert_eq!(retried.content, "hello");
    assert_eq!(retried.intake, vec![1]);
    ack_intake(&store, &retried).await;
    until("the retried event is settled", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn an_album_is_taken_up_and_settled_as_one_event() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch(
        "token-a",
        vec![
            test_album_member(1, "group-1", "one"),
            test_album_member(2, "group-1", "two"),
        ],
    );
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the album, as one message").await;
    assert_eq!(
        msg.content, "one\ntwo",
        "an album's members must reach the pipeline as one message"
    );
    assert_eq!(msg.intake, vec![1, 2]);
    assert_eq!(msg.intake_account.as_deref(), Some("700"));
    assert!(
        !store.held_ids("700").await.is_empty(),
        "the transport must leave the album held until the pipeline acknowledges it"
    );
    ack_intake(&store, &msg).await;
    until("the album is settled whole", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;

    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "an album's member was handled as an unrelated message"
    );
    listener.abort();
}

/// A token change to another account takes up that account's own backlog, and leaves the previous
/// account's held events alone: an `update_id` is only an identity inside its account, so the new
/// listener must not read the old account's event as a repeat of its own.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_token_change_to_another_account_takes_its_own_backlog() {
    let fake = FakeTelegram::start(&[("token-a", 700), ("token-b", 800)]);
    let (store, _dir) = test_store().await;

    run(&store, "previous-run", "700")
        .hold(&[&test_text_update(1, "a-only")])
        .await
        .expect("hold the previous account's event");
    fake.push_batch("token-b", vec![test_text_update(1, "b-only")]);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let telegram = channel("token-b", &fake, &store);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the new account's own event").await;
    assert_eq!(msg.content, "b-only");

    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "the previous account's event was taken up under the new account"
    );
    assert!(
        !store.held_ids("700").await.is_empty(),
        "the previous account's held event must be left alone"
    );
    listener.abort();
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn an_event_the_retention_bound_swept_is_not_taken_for_a_repeat() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;

    let previous = run(&store, "previous-run", "700");
    previous
        .hold(&[&test_update(&[])])
        .await
        .expect("hold the old event");
    previous.settle(&[1]).await;
    let old = (chrono::Utc::now() - chrono::Duration::hours(RETENTION_HOURS + 1)).to_rfc3339();
    store.backdate(None, &old).await;

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let telegram = channel("token-a", &fake, &store);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the event the platform re-used the id of").await;
    assert_eq!(msg.content, "hello");
    ack_intake(&store, &msg).await;
    listener.abort();
}

/// A listener over a full pipeline, holding the one event the platform offered: the setup the
/// held-burst checks share.
struct HeldBurst {
    fake: FakeTelegram,
    store: IntakeLedgerStore,
    telegram: Arc<TelegramChannel>,
    rx: tokio::sync::mpsc::Receiver<ChannelMessage>,
    listener: tokio::task::JoinHandle<()>,
    _dir: tempfile::TempDir,
}

async fn held_burst() -> HeldBurst {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, dir) = test_store().await;

    // A pipeline with no room in it: the collector cannot hand the burst over until the check takes
    // something out, which is what holds the listener's frame open.
    let (tx, rx) = tokio::sync::mpsc::channel(1);
    tx.send(ChannelMessage::default())
        .await
        .expect("the pipeline accepts the message that fills it");
    let telegram = Arc::new(channel("token-a", &fake, &store));
    let listener = tokio::spawn({
        let telegram = Arc::clone(&telegram);
        async move {
            let _ = telegram.listen(tx).await;
        }
    });
    HeldBurst {
        fake,
        store,
        telegram,
        rx,
        listener,
        _dir: dir,
    }
}

/// Take the filler out of the full pipeline and the burst handed over after it.
async fn take_held_burst(burst: &mut HeldBurst, what: &str) -> ChannelMessage {
    let filler = burst
        .rx
        .recv()
        .await
        .expect("the message that filled the pipeline");
    assert!(filler.content.is_empty());
    let msg = next_message(&mut burst.rx, what).await;
    assert_eq!(msg.content, "hello");
    msg
}

/// Settle the handed-over event once the pipeline acknowledges it: the transport keeps it held
/// until then.
async fn settle_held_burst(burst: &HeldBurst, msg: &ChannelMessage) {
    assert!(
        !burst.store.held_ids("700").await.is_empty(),
        "the transport must leave the event held until the pipeline acknowledges it"
    );
    ack_intake(&burst.store, msg).await;
    until("the hand-over settles the event", || async {
        burst.store.held_ids("700").await.is_empty()
    })
    .await;
}

/// A listener's frame is over only once what it held has been handed on: the frame waits for its
/// collector, which hands over and settles the burst.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_cancelled_listener_ends_its_frame_only_once_what_it_held_is_handed_on() {
    let mut burst = held_burst().await;

    until("the intake takes the event on", || async {
        !burst.store.held_ids("700").await.is_empty()
    })
    .await;

    burst.telegram.cancel_own();
    assert!(
        tokio::time::timeout(no_release_bound(), burst.telegram.wait_stopped())
            .await
            .is_err(),
        "the frame ended while the burst it held was still unhanded"
    );

    let msg = take_held_burst(&mut burst, "the event the frame held").await;
    tokio::time::timeout(OBSERVABLE_TIMEOUT, burst.telegram.wait_stopped())
        .await
        .expect("the frame must end once what it held was handed on");
    settle_held_burst(&burst, &msg).await;
    burst.listener.abort();

    // The replacement a cancel-and-wait makes room for: since the event was acknowledged before the
    // replacement started, nothing is left to take up and it reaches the pipeline once.
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let replacement = channel("token-a", &burst.fake, &burst.store);
    let listener = tokio::spawn(async move {
        let _ = replacement.listen(tx).await;
    });
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "the replacement must not hand on what the cancelled frame already settled"
    );
    listener.abort();
}

/// The frame is the collector's, not the listening future's: a listener that ends abruptly — task
/// dropped, or a panic — still leaves its frame open while its collector holds an undelivered
/// burst, so a replacement waits the hand-over out instead of starting on top of it.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_dropped_listener_leaves_its_frame_open_until_the_burst_is_handed_on() {
    let mut burst = held_burst().await;

    // The frame is the collector's before the listener is dropped. Neither wait is a poll count
    // (the startup handshake polls too), and the collector's own state is not observable — its
    // burst row is written only after the hand-over a full pipeline blocks, so the quiet-window
    // sleep covers it.
    until("the intake took the event on", || async {
        !burst.store.held_ids("700").await.is_empty()
    })
    .await;
    tokio::time::sleep(check_windows().quiet + Duration::from_millis(100)).await;
    burst.listener.abort();
    let _ = (&mut burst.listener).await;

    assert!(
        burst.telegram.running(),
        "the frame must be the collector's, not the listening future's"
    );
    assert!(
        tokio::time::timeout(no_release_bound(), burst.telegram.wait_stopped())
            .await
            .is_err(),
        "the frame ended while the burst it held was still unhanded"
    );

    let msg = take_held_burst(&mut burst, "the burst the dropped listener held").await;
    tokio::time::timeout(OBSERVABLE_TIMEOUT, burst.telegram.wait_stopped())
        .await
        .expect("the frame must end once what it held was handed on");
    settle_held_burst(&burst, &msg).await;
}

/// Once the daemon winds down the intake stops fetching — but the event it already holds is still
/// handed over and settled.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_wind_down_stops_fetching_and_keeps_what_it_holds() {
    let mut burst = held_burst().await;

    // The intake has taken the event on: the acknowledgement its parse sent is the durable sign.
    until("the intake takes the event on", || async {
        burst.fake.count("setMessageReaction") >= 1
    })
    .await;
    until("the intake is polling", || async {
        burst.fake.count("getUpdates") >= 2
    })
    .await;
    let polls_before = burst.fake.count("getUpdates");

    let _drain = crate::util::test::DrainGuard::begin();

    // The listener cannot finish here: its frame is the collector's, still holding the burst, so an
    // await would hang rather than fail.
    assert_eq!(
        burst.store.held_ids("700").await,
        vec![1],
        "the wind-down must keep the event the intake already took on"
    );

    burst
        .rx
        .recv()
        .await
        .expect("the message that filled the pipeline");
    let msg = next_message(&mut burst.rx, "the event the wind-down flushed").await;
    assert_eq!(msg.content, "hello");
    assert!(
        !burst.store.held_ids("700").await.is_empty(),
        "the transport must leave the event held until the pipeline acknowledges it"
    );
    ack_intake(&burst.store, &msg).await;
    until("the wind-down settles the event", || async {
        burst.store.held_ids("700").await.is_empty()
    })
    .await;

    tokio::time::timeout(OBSERVABLE_TIMEOUT, burst.listener)
        .await
        .expect("the listener must stop when the daemon winds down")
        .expect("the listener task must not panic");

    assert_eq!(
        burst.fake.count("getUpdates"),
        polls_before,
        "the intake kept fetching while winding down"
    );
}

/// An event the record already holds is never taken up twice: the platform re-offers a batch until
/// its position moves past it, so the same update can legitimately arrive again.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn an_event_the_record_already_holds_is_not_taken_up_again() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the event, exactly once").await;
    assert_eq!(msg.content, "hello");
    ack_intake(&store, &msg).await;
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "an event the record already held was taken up again"
    );

    // The position must move past what the record holds: the platform re-offers a batch until it
    // does, so a stalled position would re-offer the event forever.
    until("the fake has logged three polls", || async {
        fake.count("getUpdates") >= 3
    })
    .await;
    // The handshake's poll is the first, at offset 0; every poll after it must ask for an offset
    // past the event the record holds (the fake serves `update_id` 1), or it is offered forever.
    let offsets = fake.poll_offsets();
    assert!(
        offsets[1..].iter().all(|&offset| offset >= 2),
        "the batch is offered again forever because the position never moved past \
         the event the record already holds: poll offsets {offsets:?}"
    );

    until("the hand-over settles the event", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
}

/// Control input recovered after a restart is not executed out of context: the user is told to
/// repeat it, so a stale `/clear` cannot wipe a session at a moment the user did not choose.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn recovered_control_input_is_not_executed_out_of_context() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let (store, _dir) = test_store().await;
    run(&store, "previous-run", "700")
        .hold(&[&test_text_update(1, "/clear")])
        .await
        .expect("hold the recovered command");

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let telegram = channel("token-a", &fake, &store);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    until("the recovered command is settled", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;

    assert!(
        fake.sent_texts()
            .iter()
            .any(|text| text == UNACTED_CONTROL_NOTICE),
        "the user must be told the recovered command was not carried out"
    );
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "a recovered command must not be executed out of context"
    );
    listener.abort();
}

/// The complement of the refusals: a command this run's own poll fetched is acted on as it always
/// was — the intake hands it to the pipeline.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn control_input_of_this_runs_own_poll_is_dispatched() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", Vec::new());
    fake.push_batch("token-a", vec![test_text_update(1, "/clear")]);
    let (store, _dir) = test_store().await;

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let telegram = channel("token-a", &fake, &store);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message(&mut rx, "the command this run's own poll fetched").await;
    assert_eq!(msg.content, "/clear");
    assert!(
        !fake
            .sent_texts()
            .iter()
            .any(|text| text == UNACTED_CONTROL_NOTICE),
        "a command of this run's own poll is carried out, not refused"
    );
    ack_intake(&store, &msg).await;
    until("the dispatched command is settled", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
}

/// Control input in a batch the intake had to fetch twice is not executed: the record could not be
/// written for it, so a command of unknown age must not run.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn control_input_in_a_reoffered_batch_is_not_executed() {
    // The same command three times: the handshake fetches the first copy with the record
    // unwritable, the loop's first poll the second, the poll after that the third.
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    for _ in 0..3 {
        fake.push_batch("token-a", vec![test_text_update(1, "/clear")]);
    }
    let (store, _dir) = test_store().await;
    store.hide_events().await;
    let telegram =
        channel("token-a", &fake, &store).with_record_failure_backoff(CHECK_RECORD_FAILURE_BACKOFF);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    until("the loop's poll", || async {
        fake.count("getUpdates") >= 2
    })
    .await;
    store.restore_events().await;

    until(
        "the user is told the re-offered command was not carried out",
        || async {
            fake.sent_texts()
                .iter()
                .any(|text| text == UNACTED_CONTROL_NOTICE)
        },
    )
    .await;
    until("the re-offered command is settled", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "control input in a batch this run already fetched once must not be executed"
    );
    listener.abort();
}

/// An event whose record cannot be written for is neither acknowledged nor confirmed: nothing is
/// answered before its fate is durable, and the intake backs off instead of re-polling.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn an_event_the_record_cannot_be_written_for_is_neither_acknowledged_nor_confirmed() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    // Two batches: the handshake consumes the first and the loop's first poll the second, which
    // gives a poll an unrecordable event — dropping the table alone is invisible until one arrives.
    fake.push_batch("token-a", vec![test_update(&[])]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;
    store.drop_events().await;
    let telegram =
        channel("token-a", &fake, &store).with_record_failure_backoff(CHECK_RECORD_FAILURE_BACKOFF);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    // The handshake consumed the first batch and the loop's first poll the second, whose record
    // could not be written for.
    until(
        "the intake retries the unrecordable batch after its backoff",
        || async { fake.count("getUpdates") >= 3 },
    )
    .await;

    // The pause belongs to the intake's own loop, and the handshake's poll is the one asking for
    // offset 0, so the loop's polls are those above 0.
    let loop_polls: Vec<std::time::Instant> = {
        let requests = fake.state.requests.lock().expect("fake request log");
        requests
            .iter()
            .filter(|request| {
                request.method == "getUpdates" && request.offset.is_some_and(|offset| offset > 0)
            })
            .map(|request| request.at)
            .collect()
    };
    let gap = loop_polls[1] - loop_polls[0];
    assert!(
        gap >= CHECK_RECORD_FAILURE_BACKOFF,
        "the intake re-polled an unrecordable batch after {gap:?}; it must back off"
    );

    // Nor is the event confirmed: every poll asked for an offset at or below the offered event's
    // own id (`test_update` carries `update_id` 1), because what the record lacks stays on offer.
    let offsets = fake.poll_offsets();
    assert!(
        offsets.iter().all(|&offset| offset <= 1),
        "the intake confirmed an event the record does not hold: poll offsets {offsets:?}"
    );

    assert_eq!(
        fake.count("setMessageReaction"),
        0,
        "an event must not be acknowledged before its fate is durable"
    );
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "an event the record could not be written for must not be handed on"
    );
    listener.abort();
}

/// A comment and its slow forwarded attachment reach the assistant as one turn.
#[tokio::test]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_comment_and_a_slow_forwarded_attachment_reach_the_assistant_as_one_turn() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", Vec::new());
    fake.push_batch(
        "token-a",
        vec![
            test_text_update(1, "look at this"),
            forwarded_photo_update(2, 34, "photo-1", 1024),
        ],
    );
    fake.push_file("photo-1", b"jpeg-bytes", FETCH_DELAY);
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message_within(
        AT_MOST_ONE_TURN,
        &mut rx,
        "the comment and its forwarded photo, as one turn",
    )
    .await;
    assert_eq!(msg.parts.len(), 2, "the pair must be one turn, not two");
    assert_eq!(msg.parts[0].content, "look at this");
    assert!(
        msg.parts[1]
            .content
            .starts_with("[Forwarded from channel: Daily News] [IMAGE:"),
        "the forwarded photo must keep its attribution: {}",
        msg.parts[1].content
    );
    assert!(
        msg.parts[1].forwarded,
        "the fetched forward must come back as forwarded"
    );
    ack_intake(&store, &msg).await;

    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "the comment and its forwarded photo must be one turn, not two"
    );

    // The record is the discriminating part: with nothing holding the group the two parts would be
    // a quiet window apart and the attachment a turn of its own.
    until_within(AT_MOST_ONE_TURN, "the release is recorded", || async {
        !store.bursts().await.is_empty()
    })
    .await;
    let rows = store.bursts().await;
    assert_eq!(rows.len(), 1, "one burst must be recorded for the one turn");
    assert_eq!(rows[0].user_name, "alice");
    assert_eq!(rows[0].parts, 2);
    assert_eq!(rows[0].released_by, "extended_window");
    assert_eq!(rows[0].part_times.len(), 2);
    let taken_at = |at: usize| {
        chrono::DateTime::parse_from_rfc3339(
            rows[0].part_times[at]["taken_at"]
                .as_str()
                .expect("taken_at is a string"),
        )
        .expect("taken_at is RFC 3339")
    };
    let gap = (taken_at(1) - taken_at(0))
        .to_std()
        .expect("the second part was taken after the first");
    assert!(
        gap >= FETCH_DELAY.saturating_sub(Duration::from_millis(200)),
        "the two parts must be a fetch apart, not a window apart: {gap:?}"
    );

    assert!(rows[0].part_times[0]["sent_at"].is_null());
    assert_eq!(
        rows[0].part_times[1]["sent_at"].as_str(),
        Some(
            chrono::DateTime::from_timestamp(1_700_000_000, 0)
                .expect("a valid timestamp")
                .to_rfc3339()
                .as_str()
        )
    );
    listener.abort();
}

/// The poll loop keeps polling while a batch is parsed: the fetch runs on the processor, so the
/// next `getUpdates` must arrive while it is in flight — the point of splitting the intake in two.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn the_poll_loop_keeps_polling_while_a_batch_is_parsed() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", Vec::new());
    fake.push_batch(
        "token-a",
        vec![forwarded_photo_update(1, 33, "photo-1", 1024)],
    );
    fake.push_batch("token-a", vec![test_text_update(2, "still here")]);
    fake.push_file("photo-1", b"jpeg-bytes", FETCH_DELAY);
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    let (tx, _rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    // The fetch must be running before the poll's bound starts: the window only means anything if
    // the transfer had begun, and under a saturated machine the spawn, the handshake and the first
    // poll can consume the transfer's whole length.
    until_within(AT_MOST_ONE_TURN, "the photo's transfer starts", || async {
        fake.transfers().0 >= 1
    })
    .await;
    until_within(
        FETCH_DELAY,
        "a third getUpdates arrives while the photo is still being fetched",
        || async { fake.poll_offsets().len() >= 3 },
    )
    .await;
    assert_eq!(
        fake.transfers_finished_at_poll(2),
        Some(0),
        "the third poll must arrive while the transfer is still in flight"
    );
    listener.abort();
}

#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn two_plain_messages_in_quick_succession_still_merge_and_a_later_one_is_its_own_turn() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch(
        "token-a",
        vec![test_text_update(1, "first"), test_text_update(2, "second")],
    );
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let msg = next_message_within(AT_MOST_ONE_TURN, &mut rx, "the two messages, as one turn").await;
    assert_eq!(msg.parts.len(), 2);
    assert_eq!(msg.parts[0].content, "first");
    assert_eq!(msg.parts[1].content, "second");
    ack_intake(&store, &msg).await;

    fake.push_batch("token-a", vec![test_text_update(3, "later")]);
    let later = next_message(&mut rx, "the later message, as its own turn").await;
    assert!(
        later.parts.is_empty(),
        "a message after the group is gone must be a turn of its own"
    );
    assert_eq!(later.content, "later");
    ack_intake(&store, &later).await;

    until("both releases are recorded", || async {
        store.bursts().await.len() == 2
    })
    .await;
    let rows = store.bursts().await;
    assert_eq!(rows[0].parts, 2, "the pair's own row comes first");
    assert_eq!(rows[1].parts, 1, "the lone message is recorded too");
    assert_eq!(rows[1].released_by, "quiet_window");
    listener.abort();
}

/// Control input still leaves the group open ahead of itself: a real bot command in a burst is
/// handed over after the group's own message, never in front of it, and is a turn of its own.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_command_in_a_burst_leaves_the_group_ahead_of_itself() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", Vec::new());
    fake.push_batch(
        "token-a",
        vec![
            test_text_update(1, "the group"),
            test_text_update(2, "/clear"),
        ],
    );
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    let group = next_message(&mut rx, "the group ahead of the command").await;
    assert_eq!(group.content, "the group");
    ack_intake(&store, &group).await;
    let command = next_message(&mut rx, "the command, as its own turn").await;
    assert!(command.parts.is_empty());
    assert_eq!(command.content, "/clear");
    ack_intake(&store, &command).await;

    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "nothing may follow the group and the command"
    );

    until("the group's release is recorded", || async {
        !store.bursts().await.is_empty()
    })
    .await;
    let rows = store.bursts().await;
    assert_eq!(rows.len(), 1, "only the group's own release is recorded");
    assert_eq!(rows[0].released_by, "control");
    assert_eq!(rows[0].parts, 1);
    listener.abort();
}

/// The token is part of the request URL, so a transport failure must never put that URL in the
/// error: the text becomes a failed call's recorded reason, which the log store keeps for days.
#[tokio::test]
async fn a_transport_failure_never_names_the_token() {
    // A port that was free a moment ago: the connection is refused, which is the transport failure
    // whose error text used to carry the URL.
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let client = crate::util::http::build_http_client(Duration::from_secs(5));
    let err = get_me(&client, &format!("http://127.0.0.1:{port}"), "123:secret")
        .await
        .expect_err("nothing listens on that port");
    let text = format!("{err:#}");
    assert!(!text.contains("123:secret"), "{text}");
    assert!(text.contains("Failed to reach Telegram API"), "{text}");
}

/// The same rule for the other way an exchange fails: a body that is not JSON makes the decoder's
/// error carry the request's URL, so it is stripped there too.
#[tokio::test]
async fn a_decode_failure_never_names_the_token() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("one request arrives");
        let mut request = [0u8; 1024];
        let _ = std::io::Read::read(&mut stream, &mut request);
        let body = "not json at all";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
    });
    let client = crate::util::http::build_http_client(Duration::from_secs(5));
    let err = get_me(&client, &format!("http://127.0.0.1:{port}"), "123:secret")
        .await
        .expect_err("that body is not JSON");
    let text = format!("{err:#}");
    assert!(!text.contains("123:secret"), "{text}");
    assert!(
        text.contains("Failed to parse Telegram API response"),
        "{text}"
    );
}

/// The same rule beyond `getMe`: every Bot API request carries the token in its URL, so a transport
/// failure on the send path (whose text becomes a logged failed call) must not name it either.
#[tokio::test]
async fn a_send_transport_failure_never_names_the_token() {
    let port = {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    let (store, _dir) = test_store().await;
    let base = format!("http://127.0.0.1:{port}");
    let telegram = TelegramChannel::for_test(
        "123:secret".into(),
        base.clone(),
        test_services(&store, &base, None),
    );
    let (_, error) = telegram
        .post_telegram_json("sendMessage", serde_json::json!({}), "sendMessage error")
        .await
        .expect_err("nothing listens on that port");
    assert!(!error.contains("123:secret"), "{error}");
}

// --- The control plane hands every decision to the product -------------------------------------

/// The product's presentation-only answers: a channel's control commands call the surface, not
/// these, so the recording is only what the remaining presentation bits ask for.
struct RecordingOperations;

impl RecordingOperations {
    const SILENT: Self = Self;
}

#[async_trait::async_trait]
impl crate::channels::Operations for RecordingOperations {
    fn unreadable_notice(&self) -> &'static str {
        "unreadable"
    }

    async fn note_unreadable(&self, _user_name: &str, _kind: &'static str) {}

    fn record_refused_marker(
        &self,
        _written: &str,
        _reason: &str,
        _path: &std::path::Path,
        _roots: &[std::path::PathBuf],
    ) {
    }

    fn record_repaired_marker(
        &self,
        _written: &str,
        _repaired: &std::path::Path,
        _roots: &[std::path::PathBuf],
    ) {
    }
}

type SeenIdentity = (Option<String>, Option<String>, String);

/// The product's account answers, recording the identity a check reported and returning a fixed
/// account name.
struct RecordingAccounts {
    name: Option<String>,
    seen: std::sync::Mutex<Vec<SeenIdentity>>,
}

impl RecordingAccounts {
    fn answering(name: Option<&str>) -> Self {
        Self {
            name: name.map(str::to_string),
            seen: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn seen(&self) -> Vec<SeenIdentity> {
        self.seen.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl crate::channels::Accounts for RecordingAccounts {
    async fn resolve_sender(
        &self,
        _channel: &str,
        sender: &SenderIdentity,
        address: &str,
    ) -> anyhow::Result<Option<String>> {
        self.seen.lock().unwrap().push((
            sender.numeric_id.clone(),
            sender.nickname.clone(),
            address.to_string(),
        ));
        Ok(self.name.clone())
    }

    async fn resolve_address(&self, _channel: &str, _address: &str) -> Option<String> {
        None
    }

    async fn command_menu(&self, _user_name: &str) -> Vec<MenuCommand> {
        Vec::new()
    }

    async fn known_addresses(&self, _channel: &str) -> Vec<String> {
        Vec::new()
    }
}

/// Two known chats: one granted a command, one with an empty menu.
struct MenuAccounts;

#[async_trait::async_trait]
impl crate::channels::Accounts for MenuAccounts {
    async fn resolve_sender(
        &self,
        _channel: &str,
        _sender: &SenderIdentity,
        _address: &str,
    ) -> anyhow::Result<Option<String>> {
        Ok(None)
    }

    async fn resolve_address(&self, _channel: &str, address: &str) -> Option<String> {
        match address {
            "111" => Some("alice".to_string()),
            "222" => Some("guest".to_string()),
            _ => None,
        }
    }

    async fn command_menu(&self, user_name: &str) -> Vec<MenuCommand> {
        if user_name == "alice" {
            vec![MenuCommand::Board, MenuCommand::Agents]
        } else {
            Vec::new()
        }
    }

    async fn known_addresses(&self, _channel: &str) -> Vec<String> {
        vec!["111".to_string(), "222".to_string()]
    }
}

#[derive(Default)]
struct RecordingOutbound {
    replies: std::sync::Mutex<Vec<(String, String)>>,
    literal_replies: std::sync::Mutex<Vec<(String, String)>>,
    code_block_replies: std::sync::Mutex<Vec<(String, Vec<String>)>>,
}

impl RecordingOutbound {
    fn replies(&self) -> Vec<(String, String)> {
        self.replies.lock().unwrap().clone()
    }

    fn literal_replies(&self) -> Vec<(String, String)> {
        self.literal_replies.lock().unwrap().clone()
    }

    fn code_block_replies(&self) -> Vec<(String, Vec<String>)> {
        self.code_block_replies.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl crate::channels::Outbound for RecordingOutbound {
    async fn send(&self, _channel: &str, _message: &SendMessage) -> anyhow::Result<()> {
        Ok(())
    }

    async fn reply(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()> {
        self.replies
            .lock()
            .unwrap()
            .push((message.channel.clone(), content.to_string()));
        Ok(())
    }

    async fn reply_literal(&self, message: &ChannelMessage, content: &str) -> anyhow::Result<()> {
        self.literal_replies
            .lock()
            .unwrap()
            .push((message.channel.clone(), content.to_string()));
        Ok(())
    }

    async fn reply_code_blocks(
        &self,
        message: &ChannelMessage,
        blocks: &[String],
    ) -> anyhow::Result<()> {
        self.code_block_replies
            .lock()
            .unwrap()
            .push((message.channel.clone(), blocks.to_vec()));
        Ok(())
    }
}

fn recording_services(
    operations: Arc<RecordingOperations>,
    outbound: Arc<RecordingOutbound>,
) -> crate::channels::ChannelServices {
    let mut services = crate::channels::product::services(NAME, cloud_relay());
    services.operations = operations;
    services.outbound = outbound;
    services
}

/// The staging double a channel-message check needs: its directory names.
struct TestStaging;

impl Staging for TestStaging {
    fn root(&self) -> PathBuf {
        std::env::temp_dir()
    }

    fn dir_name(&self, scope: &str, id: i64) -> String {
        format!("msg_{scope}_{id}")
    }

    fn contains(&self, path: &Path, roots: &[PathBuf]) -> bool {
        roots.iter().any(|root| path.starts_with(root))
    }
}

fn test_staging() -> &'static dyn Staging {
    static STAGING: TestStaging = TestStaging;
    &STAGING
}

fn test_operations() -> &'static dyn crate::channels::Operations {
    static OPERATIONS: RecordingOperations = RecordingOperations::SILENT;
    &OPERATIONS
}

/// Control commands call the surface operations and format their replies for Telegram: `/board`
/// lists every non-archived ticket, `/archive` archives done and cancelled tickets, `/agents` sends
/// its listing literally, `/clear` answers, and a non-admin is refused `/update`.
#[tokio::test]
async fn control_commands_answer_through_the_surface() {
    use crate::channels::telegram::commands::{BotCommand, handle_bot_command};

    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let admin = crate::users::ADMIN_USER_NAME;
    let outbound = Arc::new(RecordingOutbound::default());
    let services = recording_services(Arc::new(RecordingOperations::SILENT), outbound.clone());

    let msg = telegram_msg(admin, "/board");
    handle_bot_command(&msg, BotCommand::Board, &services).await;
    let (_, board) = outbound.replies().last().cloned().expect("board reply");
    assert!(board.starts_with("All workspaces — "), "{board}");

    let msg = telegram_msg(admin, "/archive");
    handle_bot_command(&msg, BotCommand::Archive, &services).await;
    let (_, archive) = outbound.replies().last().cloned().expect("archive reply");
    assert!(archive.starts_with("Archived "), "{archive}");

    let msg = telegram_msg(admin, "/archive foo");
    handle_bot_command(&msg, BotCommand::Archive, &services).await;
    let (_, stray) = outbound.replies().last().cloned().expect("stray reply");
    assert!(stray.contains("takes no other text"), "{stray}");

    let msg = telegram_msg(admin, "/agents");
    handle_bot_command(&msg, BotCommand::Agents, &services).await;
    assert_eq!(
        outbound.literal_replies().last().cloned(),
        Some(("telegram".to_string(), "No active agents.".to_string())),
        "/agents must send the listing literally so markdown never mangles it"
    );

    let msg = telegram_msg(admin, "/clear");
    handle_bot_command(&msg, BotCommand::Clear, &services).await;
    let (_, clear) = outbound.replies().last().cloned().expect("clear reply");
    assert!(clear.contains("Session cleared"), "{clear}");

    let guest = "control_commands_guest";
    crate::users::store()
        .add_user(guest)
        .await
        .expect("the guest account");
    let msg = telegram_msg(guest, "/update");
    handle_bot_command(&msg, BotCommand::Update, &services).await;
    let (_, refused) = outbound
        .literal_replies()
        .last()
        .cloned()
        .expect("update refusal");
    assert_eq!(refused, crate::self_update::ADMIN_ONLY_CMD_MSG);

    let msg = telegram_msg(guest, "/board");
    handle_bot_command(&msg, BotCommand::Board, &services).await;
    let (_, refused) = outbound
        .literal_replies()
        .last()
        .cloned()
        .expect("board refusal");
    assert_eq!(refused, crate::self_update::ADMIN_ONLY_CMD_MSG);

    let msg = telegram_msg(guest, "/archive foo");
    handle_bot_command(&msg, BotCommand::Archive, &services).await;
    let (_, refused) = outbound
        .literal_replies()
        .last()
        .cloned()
        .expect("archive refusal");
    assert_eq!(
        refused,
        crate::self_update::ADMIN_ONLY_CMD_MSG,
        "admin gating comes before the stray-argument refusal"
    );
}

/// `/errors` calls the surface's log-errors operation: an empty log answers with a literal notice,
/// entries go out as separate code blocks limited to the channel's three, and a guest is refused.
#[tokio::test]
#[serial_test::serial(log_surface)] // the telemetry store seam is process-global
async fn errors_command_replies_with_entries_or_notice() {
    use crate::channels::telegram::commands::{BotCommand, handle_bot_command};

    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let admin = crate::users::ADMIN_USER_NAME;
    let outbound = Arc::new(RecordingOutbound::default());
    let services = recording_services(Arc::new(RecordingOperations::SILENT), outbound.clone());

    let msg = telegram_msg(admin, "/errors");
    handle_bot_command(&msg, BotCommand::Errors, &services).await;
    assert_eq!(
        outbound.literal_replies().last().cloned(),
        Some(("telegram".to_string(), "No errors or warnings.".to_string())),
        "an empty log answers with a literal notice"
    );
    assert!(outbound.code_block_replies().is_empty());

    let entries: Vec<crate::logs::LogEntry> = (0..4)
        .map(|i| crate::logs::LogEntry {
            timestamp: format!("2026-01-0{}T00:00:00Z", i + 1),
            level: "ERROR".to_string(),
            target: "test".to_string(),
            message: format!("boom {i}"),
            ..crate::logs::LogEntry::default()
        })
        .collect();
    store.insert_batch(&entries).await.expect("seed logs");
    let msg = telegram_msg(admin, "/errors");
    handle_bot_command(&msg, BotCommand::Errors, &services).await;
    let (_, blocks) = outbound
        .code_block_replies()
        .last()
        .cloned()
        .expect("errors blocks");
    assert_eq!(blocks.len(), 3, "the channel's three-entry limit");
    assert!(
        blocks.iter().all(|block| block.contains("boom")),
        "{blocks:?}"
    );

    let guest = "errors_command_guest";
    crate::users::store()
        .add_user(guest)
        .await
        .expect("the guest account");
    let msg = telegram_msg(guest, "/errors");
    handle_bot_command(&msg, BotCommand::Errors, &services).await;
    let (_, refused) = outbound.literal_replies().last().cloned().expect("refusal");
    assert_eq!(refused, crate::self_update::ADMIN_ONLY_CMD_MSG);
}

/// Typed commands ignore trailing arguments. `/errors` is typed-only and never listed in the menu
/// or `/start`; `/agents` is advertised there.
#[test]
fn typed_commands_ignore_trailing_arguments() {
    use crate::channels::telegram::commands::{BotCommand, parse_bot_command};

    for (expected, spellings) in [
        (BotCommand::Errors, ["/errors", "/errors 10", "/ERRORS foo"]),
        (
            BotCommand::Agents,
            ["/agents", "/agents list", "/AGENTS foo"],
        ),
    ] {
        for content in spellings {
            assert_eq!(parse_bot_command(content), Some(expected), "{content}");
        }
    }
}

/// Literal text reaches Telegram verbatim: markdown-looking text is not restyled and a
/// `[IMAGE:…]`-shaped string in a log line is neither uploaded nor refused.
#[tokio::test]
#[serial_test::serial(log_surface)] // the telemetry store seam is process-global
async fn literal_send_delivers_text_verbatim_without_reading_markers() {
    crate::users::test_util::init_test_store().await;
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    let text = "2026-01-01  ERROR\n\ntarget: test  workspace: ws\n\n\
                **bold** `code` [IMAGE:/etc/passwd] [FILE:missing.pdf]";

    telegram
        .send(&SendMessage::new(text, "42").literal())
        .await
        .expect("the literal message is delivered");

    assert_eq!(fake.sent_texts(), vec![text.to_string()]);
    let bodies = fake.bodies("sendMessage");
    assert_eq!(bodies.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    assert!(body.get("parse_mode").is_none(), "no parse mode: {body}");
    assert_eq!(fake.count("sendDocument") + fake.count("sendPhoto"), 0);
    crate::telemetry::drain_for_test().await;
    let (rows, total) = store
        .query(&crate::logs::LogQuery::default())
        .await
        .unwrap();
    assert_eq!(total, 0, "no refusal row: {rows:?}");
}

/// `/errors` entries reach Telegram as their own escaped `<pre><code>` blocks: markup and
/// marker-like text in a log line is shown literally, never restyled or read as an attachment.
#[tokio::test]
#[serial_test::serial(log_surface)] // the telemetry store seam is process-global
async fn code_blocks_deliver_entries_escaped_and_verbatim() {
    crate::users::test_util::init_test_store().await;
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    let first = "2026-01-01  ERROR\n\n**bold** `code` [IMAGE:/etc/passwd] [FILE:missing.pdf]";
    let second = "<tag> & \"quoted\" 'apos' &lt; &amp; &#39; </code></pre>";

    telegram
        .send(&SendMessage::code_blocks(
            vec![first.to_string(), second.to_string()],
            "42",
        ))
        .await
        .expect("the entries are delivered");

    assert_eq!(
        fake.sent_texts(),
        vec![
            format!("<pre><code>{}</code></pre>", escape_html(first)),
            format!("<pre><code>{}</code></pre>", escape_html(second)),
        ]
    );
    let bodies = fake.bodies("sendMessage");
    assert_eq!(bodies.len(), 2);
    for body in &bodies {
        let body: serde_json::Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body["parse_mode"], "HTML", "{body}");
    }
    assert_eq!(fake.count("sendDocument") + fake.count("sendPhoto"), 0);
    crate::telemetry::drain_for_test().await;
    let (rows, total) = store
        .query(&crate::logs::LogQuery::default())
        .await
        .unwrap();
    assert_eq!(total, 0, "no refusal row: {rows:?}");
}

/// A long entry is split on raw text into several balanced code-block messages, each within
/// Telegram's UTF-16 limit, with no continuation marker; the chunks reassemble to the entry.
#[tokio::test]
async fn a_long_code_block_splits_into_balanced_messages_within_the_limit() {
    crate::users::test_util::init_test_store().await;
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    // Escaping expands each `<` and `&`, and every emoji is two UTF-16 units: both count.
    let entry = "line <&> 🚨 \"quoted\" 'apos'\n".repeat(400);

    telegram
        .send(&SendMessage::code_blocks(vec![entry.clone()], "42"))
        .await
        .expect("the split entry is delivered");

    let sent = fake.sent_texts();
    assert!(sent.len() > 1, "the entry must span several messages");
    let mut inner = String::new();
    for message in &sent {
        let units = message.encode_utf16().count();
        assert!(
            units <= TELEGRAM_MAX_MESSAGE_LENGTH,
            "a message exceeds Telegram's limit: {units} units"
        );
        let chunk = message
            .strip_prefix("<pre><code>")
            .and_then(|rest| rest.strip_suffix("</code></pre>"))
            .unwrap_or_else(|| panic!("not one balanced code block: {message}"));
        assert!(
            !chunk.contains("(continues...)") && !chunk.contains("(continued)"),
            "no continuation marker is added"
        );
        inner.push_str(chunk);
    }
    assert_eq!(
        inner,
        escape_html(&entry),
        "the chunks must reassemble the entry"
    );
}

/// A formatted code block Telegram rejects falls back to the same chunk as plain raw text — the
/// log text preserved exactly, entities and all — and writes no WARN/ERROR log entry.
#[tokio::test]
#[serial_test::serial(log_surface)] // the telemetry store seam is process-global
async fn a_rejected_code_block_falls_back_to_the_raw_text_without_an_issue_log() {
    crate::users::test_util::init_test_store().await;
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.reject_parse_mode();
    let telegram = fake_channel(&fake);
    let entry = "panic: <tag> & \"quoted\" &lt; &#39; [IMAGE:/etc/passwd]";

    telegram
        .send(&SendMessage::code_blocks(vec![entry.to_string()], "42"))
        .await
        .expect("the plain fallback is delivered");

    assert_eq!(
        fake.sent_texts(),
        vec![entry.to_string()],
        "the fallback is the raw entry, not tag-stripped HTML"
    );
    let bodies = fake.bodies("sendMessage");
    assert_eq!(bodies.len(), 2);
    let formatted: serde_json::Value = serde_json::from_slice(&bodies[0]).unwrap();
    assert_eq!(formatted["parse_mode"], "HTML", "{formatted}");
    let fallback: serde_json::Value = serde_json::from_slice(&bodies[1]).unwrap();
    assert!(fallback.get("parse_mode").is_none(), "{fallback}");
    crate::telemetry::drain_for_test().await;
    let (rows, total) = store
        .query(&crate::logs::LogQuery {
            level: Some(crate::logs::ISSUES_LEVEL_FILTER.to_string()),
            ..crate::logs::LogQuery::default()
        })
        .await
        .unwrap();
    assert_eq!(total, 0, "the fallback must not log an issue: {rows:?}");
}

/// Every outbound message reports the platform ids it was delivered as, text and attachments in
/// send order, with the recipient's chat and topic.
#[tokio::test]
async fn outbound_send_reports_the_platform_message_ids() {
    crate::users::test_util::init_test_store().await;
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);

    let outcome = telegram
        .send(&SendMessage::new("hello".to_string(), "42:99".to_string()))
        .await
        .expect("text is delivered");
    assert_eq!(
        outcome.deliveries,
        vec![DeliveryRef::new(NAME, "42", Some("99".to_string()), 101)]
    );

    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("clip.mov");
    std::fs::write(&clip, b"fake-mov-bytes").unwrap();
    let outcome = telegram
        .send(
            &SendMessage::new(format!("see [VIDEO:{}]", clip.display()), "42".to_string())
                .confined(false),
        )
        .await
        .expect("text and video are delivered");
    assert_eq!(
        outcome.deliveries,
        vec![
            DeliveryRef::new(NAME, "42", None, 102),
            DeliveryRef::new(NAME, "42", None, 103),
        ]
    );

    let outcome = telegram
        .send(&SendMessage::new("verbatim".to_string(), "42".to_string()).literal())
        .await
        .expect("literal text is delivered");
    assert_eq!(
        outcome.deliveries,
        vec![DeliveryRef::new(NAME, "42", None, 104)]
    );
}

/// A text send that fails partway still reports the ids the platform accepted, so the reply that
/// landed is not lost.
#[tokio::test]
async fn a_partial_text_send_failure_keeps_the_delivered_ids() {
    crate::users::test_util::init_test_store().await;
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    fake.fail_sends_after(1);
    let long = "a".repeat(TELEGRAM_MAX_MESSAGE_LENGTH + 100);

    let failure = telegram
        .send(&SendMessage::new(long, "42".to_string()))
        .await
        .expect_err("the second chunk fails");
    assert_eq!(
        failure.deliveries,
        vec![DeliveryRef::new(NAME, "42", None, 101)]
    );
    assert!(failure.delivered);
    assert!(failure.to_string().contains("sendMessage failed"));
    assert_eq!(fake.sent_texts().len(), 1);
}

/// The channel answers its own control plane through the interface: a command is handled and
/// awaited, and everything else — ordinary content, a rich message, a stale button payload — is
/// left to the agent.
#[tokio::test]
async fn the_channel_answers_only_its_own_control_input() {
    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let admin = crate::users::ADMIN_USER_NAME;
    let outbound = Arc::new(RecordingOutbound::default());
    let channel = TelegramChannel::new_with(
        "token-a".into(),
        CLOUD_API_BASE.into(),
        false,
        recording_services(Arc::new(RecordingOperations::SILENT), outbound.clone()),
    );

    assert!(channel.handle_control(&telegram_msg(admin, "/board")).await);
    let (channel_name, reply) = outbound.replies().last().cloned().expect("a board reply");
    assert_eq!(
        channel_name, NAME,
        "a command is answered on the channel it arrived on"
    );
    assert!(reply.starts_with("All workspaces — "), "{reply}");

    let mut rich = telegram_msg("alice", "/clear");
    rich.rich = true;
    for message in [rich, telegram_msg("alice", "hello")] {
        assert!(
            !channel.handle_control(&message).await,
            "{:?} is not control input and must reach the agent",
            message.content
        );
    }
}

/// Startup clears the default menu and refreshes every known chat: a granted account gets its
/// menu, an empty one is cleared with a chat-scoped delete rather than an empty command list.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)]
async fn startup_clears_the_default_menu_and_refreshes_known_chats() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", Vec::new());
    let (store, _dir) = test_store().await;
    let mut services = test_services(&store, &fake.base, None);
    services.accounts = Arc::new(MenuAccounts);
    let telegram = TelegramChannel::for_test("token-a".into(), fake.base.clone(), services)
        .with_windows(check_windows());

    let (tx, _rx) = tokio::sync::mpsc::channel(8);
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    until("startup clears both menus", || async {
        fake.count("deleteMyCommands") >= 2 && fake.count("setMyCommands") >= 1
    })
    .await;

    let deletes: Vec<serde_json::Value> = fake
        .bodies("deleteMyCommands")
        .iter()
        .map(|body| serde_json::from_slice(body).expect("deleteMyCommands body"))
        .collect();
    assert!(
        deletes
            .iter()
            .any(|body| body["scope"]["type"] == "default"),
        "the default scope must be cleared: {deletes:?}"
    );
    assert!(
        deletes
            .iter()
            .any(|body| { body["scope"]["type"] == "chat" && body["scope"]["chat_id"] == 222 }),
        "an account with no menu is cleared in its own scope: {deletes:?}"
    );

    let sets: Vec<serde_json::Value> = fake
        .bodies("setMyCommands")
        .iter()
        .map(|body| serde_json::from_slice(body).expect("setMyCommands body"))
        .collect();
    assert_eq!(
        sets.len(),
        1,
        "only the granted account gets a menu: {sets:?}"
    );
    assert_eq!(sets[0]["scope"]["chat_id"], 111);
    assert_eq!(sets[0]["commands"][0]["command"], "board");

    listener.abort();
}

/// An overlapping refresh for the same chat is coalesced into one rerun by the owner, and the
/// slot settles afterwards instead of wedging.
#[tokio::test]
async fn an_overlapping_menu_refresh_runs_once_more_instead_of_wedging() {
    crate::util::http::install_crypto_provider();
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.set_menu_delay(Duration::from_millis(200));
    let mut services = recording_services(
        Arc::new(RecordingOperations::SILENT),
        Arc::new(RecordingOutbound::default()),
    );
    services.accounts = Arc::new(MenuAccounts);
    let client = reqwest::Client::new();
    let cache = Arc::new(std::sync::Mutex::new(HashMap::new()));
    let cancel = tokio_util::sync::CancellationToken::new();

    let first = {
        let services = services.clone();
        let client = client.clone();
        let cache = Arc::clone(&cache);
        let cancel = cancel.clone();
        let api_base = fake.base.clone();
        tokio::spawn(async move {
            refresh_chat_menu(
                &services, &client, &api_base, "token-a", &cache, "111", &cancel,
            )
            .await;
        })
    };
    until("the first menu request reaches the API", || async {
        fake.count("setMyCommands") == 1
    })
    .await;
    refresh_chat_menu(
        &services, &client, &fake.base, "token-a", &cache, "111", &cancel,
    )
    .await;
    first.await.expect("the first refresh task");

    assert_eq!(
        fake.count("setMyCommands"),
        2,
        "the in-flight refresh reruns once with the newest menu"
    );
    assert!(
        matches!(
            cache.lock().unwrap().get("111"),
            Some(ChatMenuState::Registered(Some(_)))
        ),
        "the slot settles instead of staying in flight"
    );
    refresh_chat_menu(
        &services, &client, &fake.base, "token-a", &cache, "111", &cancel,
    )
    .await;
    assert_eq!(
        fake.count("setMyCommands"),
        2,
        "an unchanged menu is a cache hit"
    );
}

/// `/start` lists the account's menu commands and never advertises `/clear` or the removed
/// pickers; `/clear` still works when typed.
#[tokio::test]
async fn start_welcome_lists_the_menu_commands_without_clear() {
    use crate::channels::telegram::commands::{BotCommand, handle_bot_command};

    let outbound = Arc::new(RecordingOutbound::default());
    let mut services = recording_services(Arc::new(RecordingOperations::SILENT), outbound.clone());
    services.accounts = Arc::new(MenuAccounts);

    handle_bot_command(
        &telegram_msg("alice", "/start"),
        BotCommand::Start,
        &services,
    )
    .await;
    let replies = outbound.replies();
    let (_, text) = replies.last().expect("the welcome reply");
    for advertised in ["/board", "/agents — List active agents"] {
        assert!(
            text.contains(advertised),
            "the account's menu is listed: {text}"
        );
    }
    assert!(
        !text.contains("dispatched jobs"),
        "/agents must not advertise dispatched jobs: {text}"
    );
    for gone in ["/clear", "/errors", "/image_models", "/video_models"] {
        assert!(
            !text.contains(gone),
            "{gone} must not be advertised: {text}"
        );
    }
}

/// The join between the product's dispatch and this transport: a real channel registered under its
/// own name answers a command the dispatch hands it, and the same content on another surface is
/// that surface's, never this transport's.
#[tokio::test]
#[serial_test::serial(channel_registry)]
async fn the_dispatch_hands_a_command_to_the_registered_transport() {
    // The mirror check keeps a spy under this name for the process's life, so hold its lock:
    // neither check may see the other's channel.
    let _mirror = acquire_mirror_lock().await;
    let registry =
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
    let _guard = crate::util::test::lock_and_init_test_stores().await;
    let admin = crate::users::ADMIN_USER_NAME;
    let outbound = Arc::new(RecordingOutbound::default());
    let channel: Arc<dyn Channel> = Arc::new(TelegramChannel::new_with(
        "token-a".into(),
        CLOUD_API_BASE.into(),
        false,
        recording_services(Arc::new(RecordingOperations::SILENT), outbound.clone()),
    ));
    // `replace`, not `register`: the spy may already hold the name.
    let previous = registry.replace(Arc::clone(&channel));

    assert!(
        crate::channels::dispatch_control_input(&telegram_msg(admin, "/board")).await,
        "a command that arrived on this transport is answered"
    );
    let (_, reply) = outbound.replies().last().cloned().expect("a board reply");
    assert!(reply.starts_with("All workspaces — "), "{reply}");
    assert!(
        !crate::channels::dispatch_control_input(&test_msg("alice", "/board", "gui", "chat")).await,
        "another channel's content is never read as this transport's command"
    );

    // Put back what was there: the mirror check keeps using it.
    match previous {
        Some(previous) => {
            registry.replace(previous);
        }
        None => {
            registry.unregister_if(&channel);
        }
    }
    registry.replaced(NAME).retire(&channel);
}
