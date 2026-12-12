//! Telegram transport tests: update and callback decoding, attachment markers, listener framing,
//! intake claims and Bot API HTML rendering.
//!
//! A check of the transport's own decision uses a test double of the interface
//! ([`crate::channels::contract`]) — the sender mapping, the staging rule and the marker wording are
//! asserted on what the transport reports and asks for, while the product's answers are tested where
//! they live. Two groups still run the product's own services ([`crate::channels::product`]): the
//! wiring checks (intake over a store, the full service bundle), because that wiring is what the
//! owner runs, and the six marker-log checks, because the row they compare is written by the
//! product's Issues view.

use super::*;
use crate::channels::LocalRelay;
use crate::channels::telegram::commands::control_input;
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
    // A channel that only decodes never reaches the intake record, so the product's own bundle —
    // staging, outbound http, configuration — is what these checks run on.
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
/// line's HTML — Telegram would reject the whole listing. The lines are the shape the product's
/// listing hands over (phase emoji, monospace id, title); its wording is pinned where it is built.
#[test]
fn a_hostile_line_never_unbalances_another_line() {
    let lines = [
        "🔨 `mahbot-1` Fix * unclosed italic",
        "🔨 `mahbot-2` Use `git status` and *pair* ok",
        "🔨 `mahbot-3` <script>alert(1)</script> & tags",
        "🔨 `mahbot-4` Bold **crash** inside title",
        "🔨 `mahbot-5` [link](https://example.com/x?y=1&z=2)",
        "🔨 `mahbot-6` backtick ` unclosed",
        "🔨 `mahbot-7` Normal ticket",
    ];
    let html = markdown_to_telegram_html(&lines.join("\n"));

    // Every line keeps its phase emoji and monospace ID.
    for line in html.split('\n') {
        assert!(line.starts_with("🔨 "), "phase emoji lost: {line:?}");
        assert!(
            line.contains("<code>") && line.contains("</code> "),
            "id formatting lost: {line:?}"
        );
    }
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

/// Write a real 1×1 red PNG raster — the classifier rejects non-raster "images", so fixtures must
/// decode.
fn write_test_png(path: &std::path::Path) {
    let img = image::RgbaImage::from_pixel(1, 1, image::Rgba([255, 0, 0, 255]));
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
        .expect("test PNG must encode");
    std::fs::write(path, buf).unwrap();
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

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "use `[IMAGE:path]` or `[VIDEO:...]`",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "use `[IMAGE:path]` or `[VIDEO:...]`");
    assert!(att.is_empty());
    assert!(refusals.is_empty());

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!(
            "Here are files [IMAGE:{}] and [AUDIO:{}]",
            png.display(),
            ogg.display()
        ),
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "Here are files  and");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 2);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Image);
    assert_eq!(att[0].target, png.to_string_lossy());
    assert_eq!(att[1].kind, TelegramAttachmentKind::Audio);
    assert_eq!(att[1].target, ogg.to_string_lossy());

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "See [VIDEO:https://example.com/vid.mp4] and [IMAGE:https://example.com/a.png]",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "See  and");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 2);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Video);
    assert_eq!(att[0].target, "https://example.com/vid.mp4");
    assert_eq!(att[1].kind, TelegramAttachmentKind::Image);
    assert_eq!(att[1].target, "https://example.com/a.png");

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "[IMAGE:https://example.com:bad/x.png]",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[IMAGE:https://example.com:bad/x.png]: it is not a valid address."]
    );

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "Report [UNKNOWN:/tmp/a.bin]",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "Report [UNKNOWN:/tmp/a.bin]");
    assert!(att.is_empty());
    assert!(refusals.is_empty());

    let (cleaned, att, _) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("[image:{}]", png.display()),
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Image);

    // Regression (case-insensitive gate): a lowercase `[image:...]` targeting an existing
    // NON-raster file must not bypass the classifier — it is refused rather than shown to the user
    // as marker text.
    let nonimg = dir.path().join("note.txt");
    std::fs::write(&nonimg, b"not an image").unwrap();
    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("[image:{}]", nonimg.display()),
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty(), "a non-raster image marker must not attach");
    assert_eq!(
        refusal_lines(&refusals),
        vec![format!("[IMAGE:{}]: it is not an image.", nonimg.display())]
    );
}

/// One delivered file leaves one repair record, however many kinds or spellings named it, and a
/// repaired marker the kind's gate refuses leaves none: the row counts deliveries, not markers.
#[tokio::test]
#[serial_test::serial(provider)] // the telemetry store seam is process-global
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

    // Two kinds, two spellings, one file: one attachment and one repair record.
    let (_, att, refusals) = parse_attachment_markers(
        crate::channels::product::operations(),
        test_staging(),
        &format!(
            "[IMAGE:{}] [FILE:{}] [IMAGE:{}]",
            typo.display(),
            typo.display(),
            other_typo.display()
        ),
        &roots,
        TransferLimits::CLOUD,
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

    // A correct marker first and a repaired twin after still names one delivered file: one row.
    let (_, att, refusals) = parse_attachment_markers(
        crate::channels::product::operations(),
        test_staging(),
        &format!("[IMAGE:{}] [IMAGE:{}]", png.display(), other_typo.display()),
        &roots,
        TransferLimits::CLOUD,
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

    // Repaired, then refused by the kind's gate: nothing was delivered, so no repair row.
    let clip_typo = root
        .join("userseas")
        .join("lyuba")
        .join("generated")
        .join("clip.mp4");
    let (_, att, refusals) = parse_attachment_markers(
        crate::channels::product::operations(),
        test_staging(),
        &format!("[IMAGE:{}]", clip_typo.display()),
        &roots,
        TransferLimits::CLOUD,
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
/// unrelated one: the per-workspace counts stay honest. A repair outside every root is the same.
#[tokio::test]
#[serial_test::serial(provider)] // the telemetry store seam is process-global
async fn a_marker_record_outside_every_workspace_carries_no_workspace() {
    let (store, _store_tmp) = crate::open_test_store!(crate::logs::LogStore, "log");
    let _seam = crate::util::test::install_test_log_store(store.clone());
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let roots = vec![workspace.path().to_path_buf()];

    let missing = outside.path().join("gone.png");
    let (_, att, refusals) = parse_attachment_markers(
        crate::channels::product::operations(),
        test_staging(),
        &format!("[IMAGE:{}]", missing.display()),
        &roots,
        TransferLimits::CLOUD,
    );
    assert!(att.is_empty());
    assert_eq!(refusals.len(), 1);

    let pictures = outside.path().join("pictures");
    std::fs::create_dir(&pictures).unwrap();
    write_test_png(&pictures.join("shot.png"));
    let typo = outside.path().join("picturrs").join("shot.png");
    let (_, att, refusals) = parse_attachment_markers(
        crate::channels::product::operations(),
        test_staging(),
        &format!("[IMAGE:{}]", typo.display()),
        &roots,
        TransferLimits::CLOUD,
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

    // A `..` cannot smuggle an outside path into a workspace's count.
    let escaped = workspace
        .path()
        .join("..")
        .join(outside.path().file_name().unwrap())
        .join("gone.png");
    let (_, att, refusals) = parse_attachment_markers(
        crate::channels::product::operations(),
        test_staging(),
        &format!("[IMAGE:{}]", escaped.display()),
        &roots,
        TransferLimits::CLOUD,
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
/// Filtered by the test-unique path: the telemetry seam is process-global, so a concurrent test
/// recording a marker of its own must not be counted here.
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

/// `[FILE:...]` is local-only: it resolves against the authorizing workspace roots, carries the
/// CANONICAL path, and reports every refusal with the marker as written.
#[expect(clippy::too_many_lines)] // one cohesive table of what a marker resolves to or is refused for
#[test]
fn parse_file_markers_resolve_within_workspace_roots() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let roots = vec![dir.path().to_path_buf()];
    let escape = outside.path().join("secret.txt");
    std::fs::write(&escape, b"secret").unwrap();

    let pdf = dir.path().join("specs.pdf");
    std::fs::write(&pdf, b"fake-pdf").unwrap();
    let canonical = canonical_without_verbatim_prefix(&pdf);
    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("Here: [FILE:{}]", pdf.display()),
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "Here:");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].kind, TelegramAttachmentKind::Document);
    assert_eq!(att[0].target, canonical.to_string_lossy());

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "[FILE:specs.pdf]",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(att[0].target, canonical.to_string_lossy());

    // A relative target no earlier root holds resolves against the first root that does: relayed
    // Manager→Assistant content names a file in the originating workspace.
    let other = tempfile::tempdir().unwrap();
    let relayed = other.path().join("relayed.pdf");
    std::fs::write(&relayed, b"fake-pdf").unwrap();
    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "[FILE:relayed.pdf]",
        &[dir.path().to_path_buf(), other.path().to_path_buf()],
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(refusals.is_empty());
    assert_eq!(att.len(), 1);
    assert_eq!(
        att[0].target,
        canonical_without_verbatim_prefix(&relayed).to_string_lossy()
    );

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("[FILE:{}]", escape.display()),
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    let outside_marker = format!("[FILE:{}]: it is outside your workspace.", escape.display());
    assert_eq!(refusal_lines(&refusals), vec![outside_marker]);

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "[FILE:missing.pdf]",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE:missing.pdf]: file not found."]
    );

    let sub = dir.path().join("reports");
    std::fs::create_dir(&sub).unwrap();
    let (_, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("[FILE:{}]", sub.display()),
        &roots,
        TransferLimits::CLOUD,
    );
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec![format!("[FILE:{}]: it is a directory.", sub.display())]
    );

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        "[FILE:http://x/y.pdf]",
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE:http://x/y.pdf]: an address is not a local file."]
    );

    // No roots → no workspace to authorize a local file (the plain-text/mirror sends).
    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("[FILE:{}]", pdf.display()),
        &[],
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    let unknown = format!(
        "[FILE:{}]: the message's workspace is unknown.",
        pdf.display()
    );
    assert_eq!(refusal_lines(&refusals), vec![unknown]);

    // An inline payload is not a file to hand over, and the marker never echoes it back.
    let blob = format!("[FILE:data:application/pdf;base64,{}]", "A".repeat(500));
    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &blob,
        &roots,
        TransferLimits::CLOUD,
    );
    assert_eq!(cleaned, "");
    assert!(att.is_empty());
    assert_eq!(
        refusal_lines(&refusals),
        vec!["[FILE]: it carries an inline payload, not a file."]
    );
}

/// A symlink inside the workspace pointing outside it is refused: containment is checked against
/// the CANONICAL target, so the link cannot smuggle a file out.
#[cfg(unix)]
#[test]
fn parse_file_markers_refuse_symlink_out_of_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let escape = outside.path().join("secret.txt");
    std::fs::write(&escape, b"secret").unwrap();
    let link = dir.path().join("link.txt");
    std::os::unix::fs::symlink(&escape, &link).unwrap();

    let (cleaned, att, refusals) = parse_attachment_markers(
        test_operations(),
        test_staging(),
        &format!("[FILE:{}]", link.display()),
        &[dir.path().to_path_buf()],
        TransferLimits::CLOUD,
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
/// describes the clip. A URL-addressed video is the same after the fetch: one upload of the fetched
/// bytes, never a video message, never a handover by address.
#[tokio::test]
async fn a_video_reaches_the_chat_as_one_document_upload() {
    crate::users::test_util::init_test_store().await;
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    let telegram = fake_channel(&fake);
    let dir = tempfile::tempdir().unwrap();
    let clip = dir.path().join("clip.mov");
    std::fs::write(&clip, b"fake-mov-bytes").unwrap();

    telegram
        .send(&SendMessage::new(
            format!("[VIDEO:{}]", clip.display()),
            "42".to_string(),
        ))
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
/// each one a redirect names. A metadata target is refused however it is reached, and a hop to the
/// file itself is followed.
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

/// A marker naming a missing file leaves nothing in the delivered body: the conversation that
/// wrote it is told instead, so the owner gets no broken attachment, and the failure is reported
/// back for that conversation. A message that is nothing but the failed marker sends nothing at
/// all.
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
    // Refused as what it is, before the wait: not probed for a minute and then reported as a
    // transfer that never finished.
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

/// The article a message carries reaches the assistant as ordinary text, and no picture inside it
/// is delivered as a file.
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
    assert!(!msg.urgent);
}

/// A message carrying an article is content: its first line is never read as a command, an action
/// payload or an urgent mark, whatever it looks like.
#[tokio::test]
async fn an_article_is_never_control_input() {
    let ch = test_channel().await;
    for first_line in ["/clear", "__act__set_model|x", "!urgent"] {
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
            !msg.urgent,
            "an article's leading mark is not an urgent mark"
        );
        assert!(
            control_input(&msg).is_none(),
            "{first_line} was read as control input out of an article"
        );
    }
}

/// A kind the product deliberately leaves alone is recorded and its sender told nothing: nobody
/// expects a sticker to be read.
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

/// Something the product does not recognise is a person trying to say something that was lost:
/// the sender is told, and the fact is queued for the conversation's next turn.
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

    let (role, workspace) = crate::users::resolve_session_target("alice").await;
    let agent_id =
        crate::agent::message_router::user_message_agent_id("alice", role, &workspace.name);
    let noted = crate::session::unreadable::drain(&agent_id).note;
    assert!(
        noted.contains("a message of an unsupported kind")
            && noted.starts_with("<unreadable-message>"),
        "the note names the kind and rides the conversation's next turn: {noted}"
    );
}

/// One captured tracing event: its level, its message and its rendered fields.
#[derive(Debug, Clone)]
struct CapturedEvent {
    level: tracing::Level,
    message: String,
    fields: String,
}

/// Captures the events emitted while it is the thread's subscriber, so a test can assert what a
/// warning record actually says — tests install no process-wide subscriber.
#[derive(Clone, Default)]
struct EventRecorder {
    events: std::sync::Arc<std::sync::Mutex<Vec<CapturedEvent>>>,
}

impl EventRecorder {
    fn events(&self) -> Vec<CapturedEvent> {
        self.events.lock().unwrap_poison().clone()
    }
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for EventRecorder {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        self.events.lock().unwrap_poison().push(CapturedEvent {
            level: *event.metadata().level(),
            message: visitor.message,
            fields: visitor.fields.join(" "),
        });
    }
}

#[derive(Default)]
struct FieldVisitor {
    message: String,
    fields: Vec<String>,
}

impl FieldVisitor {
    fn push(&mut self, field: &tracing::field::Field, value: String) {
        if field.name() == "message" {
            self.message = value;
        } else {
            self.fields.push(format!("{}={value}", field.name()));
        }
    }
}

impl tracing::field::Visit for FieldVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.push(field, value.to_string());
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        self.push(field, value.to_string());
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.push(field, format!("{value:?}"));
    }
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

    let recorder = EventRecorder::default();
    {
        use tracing_subscriber::layer::SubscriberExt as _;
        let _capture =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(recorder.clone()));
        assert!(take_one(&ch, &store, &update).await.is_none());
    }

    let events = recorder.events();
    let warnings: Vec<&CapturedEvent> = events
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

/// An event that carried nothing readable keeps its body for the retention window; one that was
/// read drops it with the decision.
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
    // The pipeline settles a message it took; the record drops the body with the decision.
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
        "data": "set_model|test-model",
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
/// are refused — while an empty-string data stays valid with empty content, and a null
/// interaction id stays valid as `None`.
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

    // Regression pair: the `?` guard rejects absent/null data but not an empty string (empty
    // content, distinct from `process_updates`' `unwrap_or("")` ACK check), and a null/absent
    // interaction id stays valid as `None` — unlike missing data.
    let accepted = [
        (
            "empty-string data",
            [("data", serde_json::json!(""))],
            "",
            Some("12345"),
        ),
        (
            "null id",
            [("id", serde_json::Value::Null)],
            "set_model|test-model",
            None,
        ),
    ];
    for (name, overrides, content, cq_id) in &accepted {
        let cq = test_callback_query(overrides);
        let msg = ch
            .parse_callback_query(&cq)
            .await
            .expect("parse the query")
            .unwrap_or_else(|| panic!("case {name}: expected a valid message"));
        assert_eq!(msg.content, *content, "case {name}");
        assert_eq!(
            msg.origin.as_ref().and_then(|o| o.interaction.as_deref()),
            *cq_id,
            "case {name}"
        );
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

/// A bot sender is refused before the product is asked: it is no person to resolve.
#[tokio::test]
async fn a_bot_sender_never_reaches_the_product() {
    let accounts = RecordingAccounts::answering(Some("alice"));
    assert!(
        resolve_authorized_sender(
            &accounts,
            &serde_json::json!({
                "from": {"id": 424_242, "username": "alice", "is_bot": true}
            }),
            &serde_json::json!({"chat": {"id": 42}}),
        )
        .await
        .expect("resolve the sender")
        .is_none()
    );
    assert!(accounts.seen().is_empty());
}

/// A message that speaks for the chat rather than for a person (`sender_chat`) is refused before
/// the product is asked, even when its `from` names a bound nickname.
#[tokio::test]
async fn a_chat_attributed_sender_never_reaches_the_product() {
    let accounts = RecordingAccounts::answering(Some("alice"));
    assert!(
        resolve_authorized_sender(
            &accounts,
            &serde_json::json!({
                "sender_chat": {"id": -100_200_300, "type": "channel", "title": "Chan"},
                "from": {"id": 424_243, "username": "alice"}
            }),
            &serde_json::json!({"chat": {"id": 42}}),
        )
        .await
        .expect("resolve the sender")
        .is_none()
    );
    assert!(accounts.seen().is_empty());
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
}

#[test]
fn sanitize_attachment_filename_neutralizes_traversal() {
    let fallback = "file_1_2.pdf";
    // Only the final component survives, so an absolute path or a `..` climb can never escape the
    // per-message directory.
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
    // The fallback is cleaned the same way, so the marker invariant does not depend on the caller
    // having pre-sanitized it.
    assert_eq!(
        sanitize_attachment_filename("..", "we]ird[\u{7}name.bin"),
        "we_ird__name.bin"
    );
    assert_eq!(
        sanitize_attachment_filename("C:\\evil\\x.txt", fallback),
        "C:_evil_x.txt"
    );
    assert_eq!(
        sanitize_attachment_filename("a\nb\r\t.txt", fallback),
        "a_b__.txt"
    );
    // Brackets map out too: the emitted `[FILE:<path>]` marker's path group cannot carry a `]`, and
    // an unsanitized one would truncate the marker.
    assert_eq!(
        sanitize_attachment_filename("notes]v2[1].pdf", fallback),
        "notes_v2_1_.pdf"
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
    // The budget is hard: an extension longer than it leaves no stem room, so the name truncates
    // wholesale instead of appending the full extension.
    let huge_ext = format!("call.log.{}", "y".repeat(200));
    let capped = sanitize_attachment_filename(&huge_ext, fallback);
    assert_eq!(capped.len(), MAX_ATTACHMENT_FILENAME_BYTES);
    assert!(capped.starts_with("call.log."), "{capped}");
    // The same budget with a leading character that cannot be cut in two: the stem keeps nothing,
    // and a bare extension would be a dotfile.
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
/// skipped there — a plain message between them stays where it is — and a button press is never
/// placed inside an album. A press carries the message its button sits on, so joining the album
/// would hand the photo over twice or lose the album's other members.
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
    first.origin = Some(MessageOrigin::conversation(first_chat).message(41));
    first.content = "a".into();
    first.attachment_dirs = vec![test_staging().dir_name(first_chat, 41)];
    first.intake = vec![7];
    let mut second = test_msg("bob", "", "telegram", "other");
    second.origin = Some(MessageOrigin::conversation(second_chat).message(42));
    second.content = "b".into();
    second.attachment_dirs = vec![
        test_staging().dir_name(second_chat, 42),
        test_staging().dir_name(second_chat, 43),
    ];
    second.intake = vec![8];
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
    // their own entry, and this merged message is what the hand-over settles — a member left off it
    // would stay held and be taken up a second time by a later run.
    assert_eq!(album.intake, vec![7, 8]);
}

/// A message that is nothing but the urgent mark stays control input: it is delivered so the cut
/// happens, and it is never reported as content the product could not read.
#[tokio::test]
async fn a_lone_urgent_mark_is_control_input_not_unreadable_content() {
    let ch = test_channel().await;
    let update = test_update(&[(
        "message",
        serde_json::json!({
            "message_id": 46,
            "text": "!",
            "from": { "id": 555, "username": "alice" },
            "chat": { "id": -100_200_300 }
        }),
    )]);

    let msg = parsed_message(&ch, &update).await;
    assert!(msg.urgent, "the cut must still happen");
    assert_eq!(msg.content, "");
    assert!(!msg.rich);
}

/// A caption is text the user typed, so it carries the mark like any message does; the album its
/// parts fold into keeps it.
#[test]
fn a_caption_carries_the_mark_and_the_album_keeps_it() {
    let attachment = |caption: &str| {
        TelegramChannel::build_attachment(
            &serde_json::json!({ "file_id": "x" }),
            &serde_json::json!({ "caption": caption }),
            IncomingAttachmentKind::Photo,
        )
        .expect("a photo attachment")
    };

    let marked = attachment("!\tsee this");
    assert_eq!(marked.caption.as_deref(), Some("see this"));
    assert!(marked.urgent);

    let plain = attachment("see this");
    assert_eq!(plain.caption.as_deref(), Some("see this"));
    assert!(!plain.urgent);

    let mut urgent = ChannelMessage::new("", "", "b");
    urgent.urgent = true;
    let album = merge_album_member(Some(ChannelMessage::new("", "", "a")), urgent);
    assert_eq!(album.content, "a\nb");
    assert!(album.urgent);

    let album = merge_album_member(
        Some(ChannelMessage::new("", "", "a")),
        ChannelMessage::new("", "", "b"),
    );
    assert_eq!(album.content, "a\nb");
    assert!(!album.urgent);
}

/// The message an update produced, for the checks that only care about what was read.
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
/// and the `[Forwarded from …]` prefix (with the forwarded fact) must ride on it too. A declared
/// size past Telegram's own download cap is refused before any fetch.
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

// `mirror_to_user_channels` returns early for each guard condition, and otherwise sends a
// blockquote-format message to the user's bindings; serialized on MIRROR_TEST_LOCK because the
// channel registry and store singletons are global.

use crate::util::UnwrapPoison;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::OnceLock;

/// Serialization lock for all mirror tests: they share the global [`CHANNEL_REGISTRY`] and store
/// singletons. A `tokio::sync::Mutex` so holding it across await points blocks no worker thread.
static MIRROR_TEST_LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();

async fn acquire_mirror_lock() -> tokio::sync::MutexGuard<'static, ()> {
    MIRROR_TEST_LOCK
        .get_or_init(|| tokio::sync::Mutex::new(()))
        .lock()
        .await
}

/// A spy Telegram channel in the registry, and the buffer it records sends into. Idempotent.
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

/// Preamble shared by all mirror tests: take the lock, initialise stores, set up the spy. Returns
/// the spy buffer and the lock guard (kept alive for the test's duration).
async fn setup_mirror_test_env() -> (
    &'static Arc<Mutex<Vec<SendMessage>>>,
    tokio::sync::MutexGuard<'static, ()>,
) {
    let lock = acquire_mirror_lock().await;
    crate::util::test::init_test_stores().await;
    let sent = setup_spy_channel();
    (sent, lock)
}

/// Shared `ChannelMessage` constructor core; the `gui_msg`/`telegram_msg` wrappers differ only in
/// `channel` and `reply_target`.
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

/// Both model pickers carry model buttons only — one row per model, the account's active model
/// marked with ✓ — so a row that is not a model is a regression: clearing a session is `/clear`'s
/// job, not a selection menu's.
#[tokio::test]
async fn the_model_pickers_carry_model_buttons_only() {
    crate::util::test::init_test_stores().await;
    // An account no other check touches, whose own image model sits outside the configured
    // catalogue: the image picker then renders the merged active model beside the configured ones.
    let user = "picker_only_user";
    crate::users::store()
        .set_image_gen_model(user, "acme/picker-own")
        .await
        .expect("the account's own image model is set");

    for (kind, active, action_prefix) in [
        (
            GenerationKind::Image,
            crate::users::resolve_image_gen_model(user).await,
            "__act__set_image_model|",
        ),
        (
            GenerationKind::Video,
            crate::users::resolve_video_model(user).await,
            "__act__set_video_model|",
        ),
    ] {
        let keyboard = build_models_keyboard(
            &crate::channels::product::services(NAME, cloud_relay()),
            kind,
            user,
        )
        .await;

        let mut marked: Vec<String> = Vec::new();
        for row in &keyboard.rows {
            assert_eq!(row.len(), 1, "each model sits on its own row");
            let button = &row[0];
            let payload = button.payload.as_deref().expect("a callback payload");
            let model = payload
                .strip_prefix(action_prefix)
                .expect("the picker's own action");
            let label = button
                .label
                .strip_prefix("\u{2713} ")
                .unwrap_or(&button.label);
            assert_eq!(label, model, "a row is labelled with its model");
            if label != button.label {
                marked.push(model.to_string());
            }
        }

        assert_eq!(
            marked,
            vec![active],
            "exactly the active model carries the ✓"
        );
    }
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

/// How long the injected fetch of a forwarded attachment takes: past the group's own ceiling, and
/// far enough past it that the pair's gap — asserted with 200 ms of slack — still lands above
/// [`check_windows`]'s ceiling, so a pair reaching the assistant as one turn can only have been
/// held across the fetch.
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
    /// How many file transfers were started, and how many had answered: `(started, finished)`.
    transfers: Mutex<(usize, usize)>,
}

struct ServedRequest {
    method: String,
    offset: Option<i64>,
    at: std::time::Instant,
    body: Vec<u8>,
    /// How many file transfers had finished when this request was served — recorded under the
    /// request log, so "this poll landed mid-transfer" is one observation rather than two.
    finished_transfers: usize,
}

/// A file the fake serves over a transfer of its own: the bytes, and how long the answer takes. A
/// real fetch of a few megabytes takes seconds, which a slow-fetch check must reproduce.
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
                            // half-arrived request) and close the connection before answering. A
                            // handler blocks, so make the stream block.
                            let _ = stream.set_nonblocking(false);
                            let state = Arc::clone(&state);
                            std::thread::spawn(move || serve(stream, &state));
                        }
                        // Polling rather than blocking, so the loop can see `stop`: a blocking
                        // accept would outlive the check that drops the fake.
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

    pub(crate) fn push_batch(&self, token: &str, updates: Vec<serde_json::Value>) {
        self.state
            .batches
            .lock()
            .expect("fake batches lock")
            .entry(token.to_string())
            .or_default()
            .push_back(updates);
    }

    /// Register a file `file_id` can be fetched as: `getFile` answers the path [`file_path_of`]
    /// builds, and the transfer serves `bytes` after `delay`.
    fn push_file(&self, file_id: &str, bytes: &[u8], delay: Duration) {
        self.state.files.lock().expect("fake files lock").insert(
            file_path_of(file_id),
            FakeFile {
                bytes: bytes.to_vec(),
                delay,
            },
        );
    }

    /// How many file transfers were started and how many had answered: `(started, finished)`.
    fn transfers(&self) -> (usize, usize) {
        *self.state.transfers.lock().expect("fake transfers lock")
    }

    /// How many transfers had finished when the `n`-th `getUpdates` was served.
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

    /// The chats `sendMessage` was addressed to, in call order.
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
    // The `offset` a poll asked for, `None` for methods that carry none; read here because the log
    // line below is where it is recorded.
    let offset = if method == "getUpdates" {
        serde_json::from_slice::<serde_json::Value>(&request.body)
            .ok()
            .and_then(|body| body["offset"].as_i64())
    } else {
        None
    };
    // Recorded as the request arrives, before its answer: the log is the durable evidence. The
    // transfer count is read here, so a check that must prove a poll landed mid-transfer reads it
    // with the poll instead of sampling it separately afterwards.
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
        // A listener is only ever started on a token the fake was given, so nothing here models the
        // platform's own per-token authorization.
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
        "sendDocument" | "sendPhoto" | "sendAudio" => respond(
            &mut stream,
            &serde_json::json!({
                "ok": true,
                "result": { "message_id": 1, "chat": { "id": 5 }, "date": 0 },
            }),
        ),
        "getFile" => serve_get_file(&mut stream, state, &request),
        "setMessageReaction" | "answerCallbackQuery" | "setMyCommands" | "sendChatAction" => {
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

/// The file transfer's answer: the registered bytes after the transfer's own delay. Answered and
/// closed like every other connection, so a slow transfer holds only its handler thread.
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

/// The `getUpdates` answer: the oldest queued batch, an immediate empty result for the handshake's
/// zero-timeout probe, or — as the real long poll does — the batch queued while the client waits;
/// it ends unanswered only when the client gives up.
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
    // A long poll with nothing to offer yet: the real API answers the moment an update arrives, so
    // a batch queued while the client waits is served too — which is what lets a check queue a
    // later batch after observing an earlier one. The socket waits non-blocking so the queue can be
    // re-read between reads; `Ok(0)` below is the client giving up, the one case the poll ends
    // unanswered.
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

fn serve_send_message(stream: &mut TcpStream, state: &FakeState, request: &FakeRequest) {
    let body = serde_json::from_slice::<serde_json::Value>(&request.body).ok();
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
    respond(
        stream,
        &serde_json::json!({
            "ok": true,
            "result": { "message_id": 1, "chat": { "id": 5 }, "date": 0 },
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
    let text = body.to_string();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        text.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(text.as_bytes());
}

/// Poll `probe` until it holds, or fail naming `what`: a fixed sleep long enough for the slowest
/// machine is a slow check, and a short one is a flaky check.
pub(crate) async fn until<F, Fut>(what: &str, probe: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    until_within(OBSERVABLE_TIMEOUT, what, probe).await;
}

/// The same wait with the failure bound chosen by the caller: state reached only after the intake's
/// own pause is a pause away, so the cheap bound every other wait uses would fail on it — and only
/// a failing run pays for the loose one.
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

/// The next message the pipeline receives within `bound`, or a panic naming `what`: a released
/// burst crosses the collector's windows first, so its message arrives once the group is released —
/// a window, or the fetch a held part waits on, later.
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

/// Take one update the way the listener does: record it, then parse and close it. `None` is an
/// update that produced no message.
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

/// A forwarded photo from alice as Telegram sends one: the attachment is what a slow fetch is
/// injected for.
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

/// A store of this check's own plus the `TempDir` holding its rows, one per check. The store comes
/// back because a restarting check builds a second record over the same durable rows.
pub(crate) async fn test_store() -> (IntakeLedgerStore, tempfile::TempDir) {
    // Alice must be bound to Telegram for a parsed update to authorize her.
    crate::users::test_util::init_test_store().await;
    crate::open_test_store!(IntakeLedgerStore, "intake_ledger")
}

/// A run's own handle onto `store` — a listener's, or a check's own probe. `claim_label` names the
/// run it stands for: a restart, or a row a previous run left, must claim under another id.
fn run(store: &IntakeLedgerStore, claim_label: &str, account: &str) -> Arc<dyn IntakeJournal> {
    crate::channels::product::ledger(store).claim(NAME, claim_label.into(), account)
}

/// The relay a check presents when its state is not what the check is about: the cloud, no
/// incoming folder.
fn cloud_relay() -> Arc<FakeRelay> {
    Arc::new(FakeRelay {
        mode: RelayMode::Platform,
        base: Some(CLOUD_API_BASE.to_string()),
        incoming: None,
    })
}

/// The local relay as a check presents it: the side serving, an address when one is given, the
/// folder a local hand-over may come from, and up.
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

/// The product's credential with a fixture token: these checks store no configuration.
struct TokenCredential;

impl crate::channels::ChannelCredential for TokenCredential {
    fn value(&self) -> Option<String> {
        Some("token".to_string())
    }
}

/// The services a check's channel is built with: the check's own intake store, the relay it
/// presents, and the product's staging, outbound http, configuration and control-plane answers.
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

/// A channel pointed at a check's fake Bot API, on the product's own services: these checks drive
/// sends and transfers, never the intake record.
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

/// The channel the configured mode serves is built from the relay alone: the cloud base when the
/// platform serves, the relay's own address — and its own limits — when it does, and nothing at all
/// while a local mode has no address yet.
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
        // The product's settings read the live configuration, which this check does not set.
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

/// A channel served from a local Bot API server that lands its files in `incoming` — the one place
/// a local hand-over may come from.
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
/// [`no_release_bound`] is derived from them, and [`FETCH_DELAY`] is a constant of its own, long
/// enough to outlast every one of them: a check keeps its shape while the module costs a fraction
/// of the production windows, and nothing here measures production's own durations.
fn check_windows() -> crate::channels::telegram::group::Windows {
    crate::channels::telegram::group::Windows {
        quiet: Duration::from_millis(100),
        extended: Duration::from_millis(200),
        ceiling: Duration::from_millis(250),
    }
}

/// How long a check waits to observe that nothing arrived: twice the longest a check's collector
/// can hold a burst for — its ceiling — so the absence covers every release that collector could
/// still make, with the margin a stalled machine needs.
pub(crate) fn no_release_bound() -> Duration {
    check_windows().ceiling * 2
}

/// How long a check's listener pauses after a poll whose record could not be written for: long
/// enough to be the window a check mutates the failing store in, and to see the pause hold the
/// position back.
const CHECK_RECORD_FAILURE_BACKOFF: Duration = Duration::from_millis(400);

/// A listener pointed at `fake`, recording and claiming through `store`. Its claim is its own, as
/// for a product listener, so a second listener over one store is a restart's other run. It
/// collects a burst with [`check_windows`].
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
/// everything that arrived in the intake's last moments would be silently dropped. The restart runs
/// the token rotated for the same account: the record is keyed on the bot account the platform
/// names, not on the token's text, so what the dead run held is its to take.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn restart_takes_up_the_event_a_previous_listener_held() {
    // Two tokens the platform maps to one account: a rotation, not a new bot.
    let fake = FakeTelegram::start(&[("token-a", 700), ("token-b", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;

    let first = channel("token-a", &fake, &store);

    // The process dies mid-flight: the sink is gone, so the hand-over can never succeed and the
    // event stays held — what a run that died before handing it on leaves behind. Dropping the
    // receiver up front also keeps the wait below off the collector's one-second window.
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
    assert!(
        msg.intake.is_empty(),
        "the hand-over must settle the entries it carries"
    );

    until("the hand-over settles the recovered event", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
}

/// An album is one incoming event: its members are recorded, handed over as one message and settled
/// together, never taken up as unrelated messages.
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
    // Both members are settled by that one hand-over: the record keeps no part behind.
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

/// A row past the retention bound is swept before the first batch is matched: the platform re-uses
/// `update_id` after long silence, so a stale decision would swallow the new event.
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
    listener.abort();
}

/// A listener's frame is over only once what it held has been handed on: the frame waits for its
/// collector, which hands over and settles the burst. That is what lets a replacement take over
/// only what the cancelled listener really left behind.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_cancelled_listener_ends_its_frame_only_once_what_it_held_is_handed_on() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;

    // A pipeline with no room in it: the collector cannot hand the burst over until the check takes
    // something out, which is what holds the listener's frame open.
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    tx.send(ChannelMessage::default())
        .await
        .expect("the pipeline accepts the message that fills it");
    let telegram = std::sync::Arc::new(channel("token-a", &fake, &store));
    let listener = tokio::spawn({
        let telegram = std::sync::Arc::clone(&telegram);
        async move {
            let _ = telegram.listen(tx).await;
        }
    });

    until("the intake takes the event on", || async {
        !store.held_ids("700").await.is_empty()
    })
    .await;

    telegram.cancel_own();
    assert!(
        tokio::time::timeout(no_release_bound(), telegram.wait_stopped())
            .await
            .is_err(),
        "the frame ended while the burst it held was still unhanded"
    );

    // Make room: the hand-over goes through and settles the event; only then does the frame end.
    let filler = rx
        .recv()
        .await
        .expect("the message that filled the pipeline");
    assert!(filler.content.is_empty());
    let msg = next_message(&mut rx, "the event the frame held").await;
    assert_eq!(msg.content, "hello");
    tokio::time::timeout(OBSERVABLE_TIMEOUT, telegram.wait_stopped())
        .await
        .expect("the frame must end once what it held was handed on");
    until("the hand-over settles the event", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();

    // The replacement a cancel-and-wait makes room for: since the frame ended only once what it
    // held was handed on and settled, nothing is left to take up and the event reaches the pipeline
    // once. The wait below is [`no_release_bound`]: nothing the replacement's collector could still
    // release arrives within it.
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let replacement = channel("token-a", &fake, &store);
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
/// burst, so a replacement waits the hand-over out instead of starting on top of it. The cancelled
/// listener above ends the way a token change stops one; this end nobody asks for.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_dropped_listener_leaves_its_frame_open_until_the_burst_is_handed_on() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;

    // A pipeline with no room in it: the collector cannot hand the burst over until the check takes
    // something out, which is what holds the listener's frame open.
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    tx.send(ChannelMessage::default())
        .await
        .expect("the pipeline accepts the message that fills it");
    let telegram = std::sync::Arc::new(channel("token-a", &fake, &store));
    let listener = tokio::spawn({
        let telegram = std::sync::Arc::clone(&telegram);
        async move {
            let _ = telegram.listen(tx).await;
        }
    });

    // The frame is the collector's before the listener is dropped. Two things have to be true, and
    // neither is a poll count (the startup handshake polls too): the intake took the event on —
    // the record says so — and the collector has taken the part into its burst, which is what the
    // wait past its own quiet window guarantees. A full pipeline then blocks the hand-over, so the
    // frame cannot end under the abort. The collector's own state is not observable to wait on
    // instead: the burst row is written only after the hand-over that the full pipeline blocks.
    until("the intake took the event on", || async {
        !store.held_ids("700").await.is_empty()
    })
    .await;
    tokio::time::sleep(check_windows().quiet + Duration::from_millis(100)).await;
    listener.abort();
    let _ = listener.await;

    assert!(
        telegram.running(),
        "the frame must be the collector's, not the listening future's"
    );
    assert!(
        tokio::time::timeout(no_release_bound(), telegram.wait_stopped())
            .await
            .is_err(),
        "the frame ended while the burst it held was still unhanded"
    );

    // Make room: the collector hands the burst over and settles it, and only then does the frame
    // end — the state a replacement waits for.
    let filler = rx
        .recv()
        .await
        .expect("the message that filled the pipeline");
    assert!(filler.content.is_empty());
    let msg = next_message(&mut rx, "the burst the dropped listener held").await;
    assert_eq!(msg.content, "hello");
    tokio::time::timeout(OBSERVABLE_TIMEOUT, telegram.wait_stopped())
        .await
        .expect("the frame must end once what it held was handed on");
    until("the hand-over settles the event", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
}

/// Once the daemon winds down the intake stops fetching — but the event it already holds is still
/// handed over and settled. The pipeline has no room for the burst until the check makes it, so the
/// event sits in the record while the listener winds down, neither dropped nor left unhandled.
/// Serialized on the process-global drain flag, as that check is.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn a_wind_down_stops_fetching_and_keeps_what_it_holds() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    fake.push_batch("token-a", vec![test_update(&[])]);
    let (store, _dir) = test_store().await;
    let telegram = channel("token-a", &fake, &store);

    // A pipeline with no room: the burst cannot be handed over until the check takes something out,
    // which is what forces the hand-over under the wind-down below.
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    tx.send(ChannelMessage::default())
        .await
        .expect("the pipeline accepts the message that fills it");
    let listener = tokio::spawn(async move {
        let _ = telegram.listen(tx).await;
    });

    // The intake has taken the event on: the acknowledgement its parse sent is the durable sign.
    // The record's hold is not (the collector clears it on hand-over), but with no pipeline room it
    // stays where the assertion below reads it.
    until("the intake takes the event on", || async {
        fake.count("setMessageReaction") >= 1
    })
    .await;
    // The loop's own poll must be in flight before the count is read: a later one asks otherwise.
    until("the intake is polling", || async {
        fake.count("getUpdates") >= 2
    })
    .await;
    let polls_before = fake.count("getUpdates");

    let _drain = crate::util::test::DrainGuard::begin();

    // The listener cannot finish here: its frame is the collector's, still holding the burst, so an
    // await would hang rather than fail. What the check can see while the frame is open is that the
    // event is still in the record — the wind-down dropped nothing already taken on.
    assert_eq!(
        store.held_ids("700").await,
        vec![1],
        "the wind-down must keep the event the intake already took on"
    );

    // Make room: the collector hands the held burst over, and the event reaches the pipeline as
    // itself, not as the filler the check sent.
    rx.recv()
        .await
        .expect("the message that filled the pipeline");
    let msg = next_message(&mut rx, "the event the wind-down flushed").await;
    assert_eq!(msg.content, "hello");
    until("the wind-down settles the event", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;

    tokio::time::timeout(OBSERVABLE_TIMEOUT, listener)
        .await
        .expect("the listener must stop when the daemon winds down")
        .expect("the listener task must not panic");

    // Nothing was taken on after the wind-down began. The count is read last because the frame
    // cannot end while the burst is unhanded, so the fetch-stop cannot be asserted earlier.
    assert_eq!(
        fake.count("getUpdates"),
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
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "an event the record already held was taken up again"
    );

    // The position must move past what the record holds: the platform re-offers a batch until it
    // does, so a stalled position would re-offer the event forever. A duplicate costs the intake no
    // pause — its record accepted the event, it simply held it already — so the ordinary bound is
    // the one this wait needs.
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
    // Nothing is queued: the handshake's probe gets an empty result and the long poll then hangs,
    // which keeps the listener quiet while recovery runs.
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
/// was — the intake hands it to the pipeline. A classification refusing every control input would
/// leave every other check here green while breaking every command in production.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn control_input_of_this_runs_own_poll_is_dispatched() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    // The handshake's zero-timeout probe takes the empty batch, ending the backlog and leaving the
    // loop's own long poll fresh; the command is the batch after it.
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
    until("the dispatched command is settled", || async {
        store.held_ids("700").await.is_empty()
    })
    .await;
    listener.abort();
}

/// Control input in a batch the intake had to fetch twice is not executed: the record could not be
/// written for the handshake's batch, so the poll collecting it again is looking at events this run
/// already saw, and a command of unknown age must not run.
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
/// answered before its fate is durable, and the intake backs off instead of re-polling. The pause
/// is the check's own ([`CHECK_RECORD_FAILURE_BACKOFF`]) so the wait is the claim, not a production
/// delay reproduced.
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
    // could not be written for. The poll after it is the one the backoff holds off, and it hangs
    // with nothing to serve (still logged on arrival).
    until(
        "the intake retries the unrecordable batch after its backoff",
        || async { fake.count("getUpdates") >= 3 },
    )
    .await;

    // The pause belongs to the intake's own loop, and the handshake's poll is the one asking for
    // offset 0, so the loop's polls are those above 0. The gap between the first two is the real
    // claim: a tight retry would put them milliseconds apart, not the pause apart.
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

/// A comment and its slow forwarded attachment reach the assistant as one turn. Both arrive in one
/// poll with the comment first, so the group would be released after its quiet window while the
/// attachment is still fetched: the collector holds it on the preparation instead, past the group's
/// own ceiling since the fetch takes longer.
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

    // The pair is not also answered as its own turn.
    assert!(
        tokio::time::timeout(no_release_bound(), rx.recv())
            .await
            .is_err(),
        "the comment and its forwarded photo must be one turn, not two"
    );

    // The record is the discriminating part: with nothing holding the group the two parts would be
    // a quiet window apart and the attachment a turn of its own. A fetch apart is only possible
    // because the group was held while the fetch ran.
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
    // The handshake's zero-timeout probe takes the empty batch; the photo's batch is the first the
    // processor parses, and the third poll must arrive while that fetch still runs.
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
    // The count is the one recorded when that poll was served, so the fetch cannot complete
    // between the observation and the assertion.
    assert_eq!(
        fake.transfers_finished_at_poll(2),
        Some(0),
        "the third poll must arrive while the transfer is still in flight"
    );
    listener.abort();
}

/// Ordinary behaviour is unchanged: two plain messages in quick succession still merge into one
/// turn, and a message arriving after the group is gone is a turn of its own.
#[tokio::test(flavor = "multi_thread")]
#[serial_test::serial(drain)] // serializes the process-global drain flag
async fn two_plain_messages_in_quick_succession_still_merge_and_a_later_one_is_its_own_turn() {
    let fake = FakeTelegram::start(&[("token-a", 700)]);
    // The handshake consumes this batch; the loop's poll then waits for the later one, queued only
    // once the first turn is observed — queued up front it would merge into the group.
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

    fake.push_batch("token-a", vec![test_text_update(3, "later")]);
    let later = next_message(&mut rx, "the later message, as its own turn").await;
    assert!(
        later.parts.is_empty(),
        "a message after the group is gone must be a turn of its own"
    );
    assert_eq!(later.content, "later");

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
    // The handshake's zero-timeout probe takes the empty batch, ending the backlog, and the loop's
    // own poll fetches the burst — a command of this run, dispatched rather than refused as stale.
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
    let command = next_message(&mut rx, "the command, as its own turn").await;
    assert!(command.parts.is_empty());
    assert_eq!(command.content, "/clear");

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

// --- The control plane hands every decision to the product -------------------------------------

/// The product's control-plane answers, recording what a handler asked it and returning the reply
/// it is told to show.
struct RecordingOperations {
    /// `None` when a check only needs the answers: nothing then accumulates in the process-global
    /// [`test_operations`] keeps.
    calls: Option<std::sync::Mutex<Vec<String>>>,
    reply: &'static str,
    /// What the grant question answers — the worded refusal a picker check sends, or `None` when
    /// the account may pick.
    media_model_refusal: Option<&'static str>,
}

impl RecordingOperations {
    /// A control plane that answers `reply` and records what it is asked.
    fn answering(reply: &'static str) -> Self {
        Self {
            calls: Some(std::sync::Mutex::new(Vec::new())),
            reply,
            media_model_refusal: None,
        }
    }

    /// A control plane that answers nothing and records nothing.
    const SILENT: Self = Self {
        calls: None,
        reply: "",
        media_model_refusal: None,
    };

    fn record(&self, call: String) {
        if let Some(calls) = &self.calls {
            calls.lock().unwrap().push(call);
        }
    }

    fn calls(&self) -> Vec<String> {
        self.calls
            .as_ref()
            .map(|calls| calls.lock().unwrap().clone())
            .unwrap_or_default()
    }
}

#[async_trait::async_trait]
impl crate::channels::Operations for RecordingOperations {
    async fn board_listing(&self, user_name: &str) -> String {
        self.record(format!("board:{user_name}"));
        self.reply.to_string()
    }

    async fn archive(&self, user_name: &str, command: &str, stray: bool) -> String {
        self.record(format!("archive:{user_name}:{command}:{stray}"));
        self.reply.to_string()
    }

    async fn clear_session(&self, message: &ChannelMessage) {
        self.record(format!("clear:{}", message.user_name));
    }

    fn unreadable_notice(&self) -> &'static str {
        "unreadable"
    }

    async fn note_unreadable(&self, _user_name: &str, _kind: &'static str) {}

    async fn request_update(&self, message: &ChannelMessage) {
        self.record(format!("update:{}", message.user_name));
    }

    fn media_models(&self, _kind: GenerationKind) -> Vec<String> {
        Vec::new()
    }

    async fn active_media_model(&self, _user_name: &str, _kind: GenerationKind) -> String {
        String::new()
    }

    async fn media_model_refusal(&self, user_name: &str, kind: GenerationKind) -> Option<String> {
        self.record(format!("granted:{user_name}:{kind:?}"));
        self.media_model_refusal.map(str::to_string)
    }

    async fn set_media_model(
        &self,
        user_name: &str,
        _kind: GenerationKind,
        model: &str,
    ) -> Result<String, String> {
        self.record(format!("model:{user_name}:{model}"));
        Ok(String::new())
    }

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

/// The identity a check saw the transport report: numeric id, nickname, chat address.
type SeenIdentity = (Option<String>, Option<String>, String);

/// The product's account answers, recording the identity a check reported and returning a fixed
/// account name. Which account that identity is, is the product's question, tested where the
/// account store lives.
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
}

/// The channel's delivery surface, recording what the channel sent.
#[derive(Default)]
struct RecordingOutbound {
    replies: std::sync::Mutex<Vec<(String, String)>>,
}

impl RecordingOutbound {
    fn replies(&self) -> Vec<(String, String)> {
        self.replies.lock().unwrap().clone()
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

    fn can_edit(&self, _channel: &str) -> bool {
        false
    }

    async fn edit(
        &self,
        _channel: &str,
        _origin: &crate::channels::MessageOrigin,
        _message: &SendMessage,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn can_answer(&self, _channel: &str) -> bool {
        false
    }

    async fn answer(
        &self,
        _channel: &str,
        _origin: &crate::channels::MessageOrigin,
        _text: Option<String>,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

/// A bundle whose control plane and delivery are the checks' own, over the product's other services.
fn recording_services(
    operations: Arc<RecordingOperations>,
    outbound: Arc<RecordingOutbound>,
) -> crate::channels::ChannelServices {
    let mut services = crate::channels::product::services(NAME, cloud_relay());
    services.operations = operations;
    services.outbound = outbound;
    services
}

/// The staging rule a marker check needs: lexical containment over the roots it is handed. The
/// product's own containment rule is tested where it lives.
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

/// A control plane that answers nothing and records nothing, for a check that only parses markers.
fn test_operations() -> &'static dyn crate::channels::Operations {
    static OPERATIONS: RecordingOperations = RecordingOperations::SILENT;
    &OPERATIONS
}

/// The staging rule as a check presents it.
fn test_staging() -> &'static dyn Staging {
    static STAGING: TestStaging = TestStaging;
    &STAGING
}

/// `/board` and `/archive` ask the product for the text and send exactly what they are handed;
/// `/clear` and `/update` ask the product and send nothing themselves.
#[tokio::test]
async fn control_commands_hand_every_decision_to_the_product() {
    use crate::channels::telegram::commands::{BotCommand, handle_bot_command};

    let operations = Arc::new(RecordingOperations::answering("the product's answer"));
    let outbound = Arc::new(RecordingOutbound::default());
    let services = recording_services(operations.clone(), outbound.clone());

    for (command, content, expected_call) in [
        (BotCommand::Board, "/board", "board:alice"),
        (
            BotCommand::Archive,
            "/archive",
            "archive:alice:/archive:false",
        ),
    ] {
        let msg = telegram_msg("alice", content);
        handle_bot_command(&msg, command, &services).await;
        assert_eq!(
            operations.calls().last().map(String::as_str),
            Some(expected_call),
            "{command:?} must ask the product"
        );
        assert_eq!(
            outbound.replies().last().cloned(),
            Some(("telegram".to_string(), "the product's answer".to_string())),
            "{command:?} must send the product's text"
        );
    }

    for (command, expected_call) in [
        (BotCommand::Clear, "clear:alice"),
        (BotCommand::Update, "update:alice"),
    ] {
        let msg = telegram_msg("alice", "/command");
        handle_bot_command(&msg, command, &services).await;
        assert_eq!(
            operations.calls().last().map(String::as_str),
            Some(expected_call),
            "{command:?} must ask the product"
        );
    }
    // `/clear` and `/update` deliver their own answer through the product, so the channel sent
    // nothing for them: only the two text commands above appear here.
    assert_eq!(outbound.replies().len(), 2);
}

/// A model picker is refused, not opened, for an account that does not hold its tool — the same
/// grant the agent's catalogue reads — and the refusal names the capability rather than the tool.
#[tokio::test]
async fn a_model_picker_is_refused_without_its_tool() {
    use crate::channels::telegram::commands::{BotCommand, handle_bot_command};

    // The product words the refusal; the channel only sends it.
    let refusal = "This command needs image generation, which is not granted to your account.";
    let operations = Arc::new(RecordingOperations {
        media_model_refusal: Some(refusal),
        ..RecordingOperations::answering("unused")
    });
    let outbound = Arc::new(RecordingOutbound::default());
    let services = recording_services(operations.clone(), outbound.clone());

    for (command, kind) in [
        (BotCommand::ImageModels, GenerationKind::Image),
        (BotCommand::VideoModels, GenerationKind::Video),
    ] {
        let msg = telegram_msg("alice", "/models");
        handle_bot_command(&msg, command, &services).await;
        assert!(
            operations
                .calls()
                .iter()
                .any(|call| call == &format!("granted:alice:{kind:?}")),
            "{command:?} must ask the product whether its tool is granted"
        );
        assert_eq!(
            outbound.replies().last().cloned(),
            Some((NAME.to_string(), refusal.to_string())),
            "{command:?} must send the product's refusal verbatim"
        );
    }
}

/// The channel answers its own control plane through the interface: a command is handled and
/// awaited, a button action is handled in a task of its own, and everything else — ordinary
/// content, a command that opened with the urgent mark, a rich message, a bare button press — is
/// left to the agent.
#[tokio::test]
async fn the_channel_answers_only_its_own_control_input() {
    let operations = Arc::new(RecordingOperations::answering("the product's answer"));
    let outbound = Arc::new(RecordingOutbound::default());
    let channel = TelegramChannel::new_with(
        "token-a".into(),
        CLOUD_API_BASE.into(),
        false,
        recording_services(operations.clone(), outbound.clone()),
    );

    assert!(
        channel
            .handle_control(&telegram_msg("alice", "/board"))
            .await
    );
    assert_eq!(
        outbound.replies().last().cloned(),
        Some((NAME.to_string(), "the product's answer".to_string())),
        "a command is answered on the channel it arrived on"
    );

    // An action payload is answered in a task of its own, so a slow model write never holds the
    // caller's dispatch loop.
    let mut action = telegram_msg("alice", "__act__set_image_model|the-model");
    action.origin = Some(
        MessageOrigin::conversation("chat")
            .message(7)
            .interaction("1"),
    );
    assert!(channel.handle_control(&action).await);
    until("the spawned action reaches the product", || async {
        operations
            .calls()
            .iter()
            .any(|call| call == "model:alice:the-model")
    })
    .await;

    let mut urgent = telegram_msg("alice", "/clear");
    urgent.urgent = true;
    let mut rich = telegram_msg("alice", "/clear");
    rich.rich = true;
    let mut press = telegram_msg("alice", "anything");
    press.origin = Some(MessageOrigin::conversation("chat").interaction("1"));
    for message in [urgent, rich, press, telegram_msg("alice", "hello")] {
        assert!(
            !channel.handle_control(&message).await,
            "{:?} is not control input and must reach the agent",
            message.content
        );
    }
}

/// The join between the product's dispatch and this transport: a real channel registered under its
/// own name answers a command the dispatch hands it, and the same content on another surface is
/// that surface's, never this transport's.
#[tokio::test]
#[serial_test::serial(channel_registry)]
async fn the_dispatch_hands_a_command_to_the_registered_transport() {
    // The mirror checks keep a spy under this name for the process's life and serialize on their
    // own lock, so hold it: neither check may see the other's channel.
    let _mirror = acquire_mirror_lock().await;
    let registry =
        crate::channels::CHANNEL_REGISTRY.get_or_init(crate::channels::ChannelRegistry::default);
    let operations = Arc::new(RecordingOperations::answering("the product's answer"));
    let outbound = Arc::new(RecordingOutbound::default());
    let channel: Arc<dyn Channel> = Arc::new(TelegramChannel::new_with(
        "token-a".into(),
        CLOUD_API_BASE.into(),
        false,
        recording_services(operations.clone(), outbound),
    ));
    // `replace`, not `register`: the spy may already hold the name.
    let previous = registry.replace(Arc::clone(&channel));

    assert!(
        crate::channels::dispatch_control_input(&telegram_msg("alice", "/board")).await,
        "a command that arrived on this transport is answered"
    );
    assert_eq!(
        operations.calls().last().map(String::as_str),
        Some("board:alice")
    );
    assert!(
        !crate::channels::dispatch_control_input(&test_msg("alice", "/board", "gui", "chat")).await,
        "another channel's content is never read as this transport's command"
    );

    // Put back what was there: the mirror checks keep using it. The test channel is then retired
    // from the name's replaced list, so `get_or_last` cannot hand it out for the rest of the
    // process.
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
