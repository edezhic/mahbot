//! A Telegram Bot API 10.1 `rich_message` flattened to plain text.
//!
//! A rich message carries no plain `text`, so a reader that only looks at `text` sees an empty
//! message; this module walks `rich_message.blocks` in reading order.
//!
//! **Invariant:** nothing emitted here is mistaken for a delivered file: an article's picture is
//! described in words — `(picture: A cat)` — never as `[IMAGE: …]` / `[FILE: …]`.
//!
//! An unrendered block type or malformed shape is skipped silently, so one block from a newer Bot
//! API never fails the whole message; an article with no readable block yields `None` and falls
//! through to the normal nothing-readable handling when it is the message's only content.

use crate::channels::contract::none_if_empty;
use serde_json::{Map, Value};

/// How deep a block tree may nest: past this a block is skipped.
const MAX_DEPTH: usize = 16;

/// The message's article in reading order; `None` when empty.
pub(crate) fn article_text(message: &Value) -> Option<String> {
    let blocks = message.get("rich_message")?.get("blocks")?.as_array()?;
    none_if_empty(flatten_blocks(blocks, 0).trim())
}

/// A block list in array order, a blank line between blocks.
fn flatten_blocks(blocks: &[Value], depth: usize) -> String {
    blocks
        .iter()
        .filter_map(|block| flatten_block(block, depth))
        // Only the tail is trimmed: a leading indent is a nested list's nesting.
        .map(|text| text.trim_end().to_string())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// One block as text; `None` for an unrendered type or a block past [`MAX_DEPTH`].
fn flatten_block(block: &Value, depth: usize) -> Option<String> {
    if depth > MAX_DEPTH {
        return None;
    }
    let fields = block.as_object()?;
    let kind = fields.get("type")?.as_str()?;
    let text = || fields.get("text").map_or_else(String::new, flatten_text);
    let blocks = || {
        fields
            .get("blocks")
            .and_then(Value::as_array)
            .map_or_else(String::new, |blocks| flatten_blocks(blocks, depth + 1))
    };
    Some(match kind {
        // A heading is its own line of plain words: no `#` or `**` is ever emitted.
        "paragraph" | "heading" | "pre" | "footer" => text(),
        // A divider and an anchor say nothing.
        "divider" | "anchor" => String::new(),
        "mathematical_expression" => string_field(fields, "expression"),
        "list" => fields
            .get("items")
            .and_then(Value::as_array)
            .map_or_else(String::new, |items| flatten_list(items, depth)),
        // A quotation's body is blocks or text; read whichever it has.
        "blockquote" | "expandable_blockquote" | "pullquote" => {
            let body = if fields.contains_key("blocks") {
                blocks()
            } else {
                text()
            };
            with_note(&body, credit(fields))
        }
        "collage" | "slideshow" => with_note(&blocks(), caption_text(fields.get("caption"))),
        "table" => table_text(fields),
        "details" => {
            let summary = fields.get("summary").map_or_else(String::new, flatten_text);
            join_blocks(&summary, &blocks())
        }
        "map" => media_line("map", fields.get("caption")),
        "buttons" => buttons_line(fields.get("buttons")),
        "photo" => media_line("picture", fields.get("caption")),
        "video" => media_line("video", fields.get("caption")),
        "animation" => media_line("animation", fields.get("caption")),
        "audio" => media_line("audio", fields.get("caption")),
        "voice_note" => media_line("voice message", fields.get("caption")),
        "document" => media_line("document", fields.get("caption")),
        // `thinking` cannot arrive here; an unknown type is not ours to guess at.
        _ => return None,
    })
}

fn string_field(fields: &Map<String, Value>, name: &str) -> String {
    fields
        .get(name)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn credit(fields: &Map<String, Value>) -> Option<String> {
    fields.get("credit").and_then(plain)
}

/// Body text with a note on a following line.
fn with_note(body: &str, note: Option<String>) -> String {
    match note {
        Some(note) if body.trim().is_empty() => note,
        Some(note) => format!("{}\n{note}", body.trim_end()),
        None => body.to_string(),
    }
}

/// Two passages a blank line apart.
fn join_blocks(first: &str, second: &str) -> String {
    let (first, second) = (first.trim(), second.trim());
    match (first.is_empty(), second.is_empty()) {
        (true, _) => second.to_string(),
        (false, true) => first.to_string(),
        (false, false) => format!("{first}\n\n{second}"),
    }
}

/// A rich-text run as plain text.
fn flatten_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Array(parts) => parts.iter().map(flatten_text).collect(),
        Value::Object(fields) => flatten_text_object(fields),
        _ => String::new(),
    }
}

/// A typed rich-text object: a wrapper is its text, and so is a run whose address is its own text.
fn flatten_text_object(fields: &Map<String, Value>) -> String {
    let text = || fields.get("text").map_or_else(String::new, flatten_text);
    match fields.get("type").and_then(Value::as_str) {
        Some("url") => match fields.get("url").and_then(Value::as_str) {
            Some(url) if !url.is_empty() => link_text(&text(), url),
            _ => text(),
        },
        Some("custom_emoji") => string_field(fields, "alternative_text"),
        Some("mathematical_expression") => string_field(fields, "expression"),
        // An in-document anchor is a jump target, not an address and not a word.
        Some("anchor") => String::new(),
        Some("button") => fields.get("button").map_or_else(String::new, button_text),
        // An unknown type keeps its text.
        _ => text(),
    }
}

/// A link's text with its address kept.
fn link_text(text: &str, url: &str) -> String {
    if text.is_empty() || text == url {
        url.to_string()
    } else {
        format!("{text} ({url})")
    }
}

fn button_text(button: &Value) -> String {
    let text = button.get("text").map_or_else(String::new, flatten_text);
    match button.get("url").and_then(Value::as_str) {
        Some(url) if !url.is_empty() => link_text(&text, url),
        _ => text,
    }
}

fn flatten_list(items: &[Value], depth: usize) -> String {
    items
        .iter()
        .filter_map(|item| flatten_item(item, depth))
        .collect::<Vec<_>>()
        .join("\n")
}

/// One list item: its mark, then its own blocks, the rest on following lines.
fn flatten_item(item: &Value, depth: usize) -> Option<String> {
    let fields = item.as_object()?;
    let indent = "  ".repeat(depth);
    let marker = list_marker(fields);
    let blocks: &[Value] = fields
        .get("blocks")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice);
    let mut head: Option<String> = None;
    let mut tail: Vec<String> = Vec::new();
    for block in blocks {
        // A nested list is one level deeper.
        let nested = block.get("type").and_then(Value::as_str) == Some("list");
        let Some(text) = flatten_block(block, depth + usize::from(nested)) else {
            continue;
        };
        let text = text.trim_end();
        if text.trim().is_empty() {
            continue;
        }
        if nested {
            tail.push(text.to_string());
            continue;
        }
        let text = text.trim_start().replace('\n', &format!("\n{indent}"));
        match head {
            None => head = Some(format!("{indent}{marker} {text}")),
            Some(_) => tail.push(format!("{indent}{text}")),
        }
    }
    let head = head.unwrap_or_else(|| format!("{indent}{marker}"));
    if tail.is_empty() {
        Some(head)
    } else {
        Some(format!("{head}\n{}", tail.join("\n\n")))
    }
}

/// The mark an item starts with: its checkbox, the server's label, else a dash.
fn list_marker(fields: &Map<String, Value>) -> String {
    if fields.get("has_checkbox").and_then(Value::as_bool) == Some(true) {
        let checked = fields.get("is_checked").and_then(Value::as_bool) == Some(true);
        return if checked { "[x]" } else { "[ ]" }.to_string();
    }
    match fields.get("label").and_then(Value::as_str).map(str::trim) {
        Some(label) if !label.is_empty() => label.to_string(),
        _ => "-".to_string(),
    }
}

fn caption_parts(caption: Option<&Value>) -> (Option<String>, Option<String>) {
    let Some(caption) = caption else {
        return (None, None);
    };
    // Only a `RichBlockCaption` object (the one shape with no `type`) splits into text and credit.
    if !caption.is_object() || caption.get("type").is_some() {
        return (plain(caption), None);
    }
    (
        caption.get("text").and_then(plain),
        caption.get("credit").and_then(plain),
    )
}

fn caption_text(caption: Option<&Value>) -> Option<String> {
    match caption_parts(caption) {
        (Some(text), Some(credit)) => Some(format!("{text} — {credit}")),
        (text, credit) => text.or(credit),
    }
}

fn plain(value: &Value) -> Option<String> {
    none_if_empty(flatten_text(value).trim())
}

/// A media block said in plain words where it stands — never as a delivered-file marker.
fn media_line(kind: &str, caption: Option<&Value>) -> String {
    match caption_parts(caption) {
        (Some(text), Some(credit)) => format!("({kind}: {text} — {credit})"),
        (Some(text), None) => format!("({kind}: {text})"),
        (None, Some(credit)) => format!("({kind} — {credit})"),
        (None, None) => format!("({kind})"),
    }
}

fn buttons_line(buttons: Option<&Value>) -> String {
    buttons
        .and_then(Value::as_array)
        .map_or_else(String::new, |buttons| {
            buttons
                .iter()
                .map(button_text)
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
}

fn table_text(fields: &Map<String, Value>) -> String {
    let mut lines: Vec<String> = fields
        .get("cells")
        .and_then(Value::as_array)
        .map(|rows| rows.iter().map(table_row).collect())
        .unwrap_or_default();
    if let Some(caption) = caption_text(fields.get("caption")) {
        lines.push(caption);
    }
    lines.join("\n")
}

fn table_row(row: &Value) -> String {
    row.as_array().map_or_else(String::new, |cells| {
        cells
            .iter()
            .map(table_cell)
            .collect::<Vec<_>>()
            .join(" | ")
            .trim_end()
            .to_string()
    })
}

fn table_cell(cell: &Value) -> String {
    cell.get("text").and_then(plain).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{MAX_DEPTH, article_text};
    use serde_json::{Value, json};

    fn message(blocks: &Value) -> Value {
        json!({ "rich_message": { "blocks": blocks } })
    }

    #[test]
    fn an_ordered_list_keeps_the_labels_the_server_sent() {
        let blocks = json!([{
            "type": "list",
            "items": [
                {"label": "1.", "blocks": [{"type": "paragraph", "text": "First"}]},
                {"label": "2.", "blocks": [{"type": "paragraph", "text": "Second"}]}
            ]
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("1. First\n2. Second")
        );
    }

    #[test]
    fn a_nested_item_keeps_its_parent_on_the_mark_line() {
        let blocks = json!([{
            "type": "list",
            "items": [{
                "label": "•",
                "blocks": [
                    {"type": "paragraph", "text": "Parent"},
                    {"type": "list", "items": [
                        {"label": "•", "blocks": [{"type": "paragraph", "text": "Child"}]},
                        {"label": "•", "blocks": [{"type": "paragraph", "text": "Sibling"}]}
                    ]}
                ]
            }]
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("• Parent\n  • Child\n  • Sibling")
        );
    }

    #[test]
    fn an_item_with_two_paragraphs_keeps_its_mark_with_the_first() {
        let blocks = json!([{
            "type": "list",
            "items": [{
                "label": "2.",
                "blocks": [
                    {"type": "paragraph", "text": "First thought"},
                    {"type": "paragraph", "text": "Second thought"}
                ]
            }]
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("2. First thought\nSecond thought")
        );
    }

    #[test]
    fn a_task_list_shows_its_check_marks_instead_of_its_labels() {
        let blocks = json!([{
            "type": "list",
            "items": [
                {
                    "label": "•",
                    "has_checkbox": true,
                    "is_checked": true,
                    "blocks": [{"type": "paragraph", "text": "Done"}]
                },
                {
                    "label": "•",
                    "has_checkbox": true,
                    "is_checked": false,
                    "blocks": [{"type": "paragraph", "text": "Todo"}]
                }
            ]
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("[x] Done\n[ ] Todo")
        );
    }

    #[test]
    fn a_blockquote_puts_its_credit_on_a_new_line() {
        let blocks = json!([{
            "type": "blockquote",
            "blocks": [{"type": "paragraph", "text": "Quoted"}],
            "credit": "The Author"
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Quoted\nThe Author")
        );
    }

    /// An expandable quotation carries its body as blocks, a pull quotation as text.
    #[test]
    fn both_quotation_shapes_keep_their_body_and_credit() {
        let blocks = json!([
            {
                "type": "expandable_blockquote",
                "blocks": [{"type": "paragraph", "text": "Expandable body"}],
                "credit": "The Author"
            },
            {
                "type": "pullquote",
                "text": [{"type": "bold", "text": "Pulled"}, " body"],
                "credit": "The Author"
            }
        ]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Expandable body\nThe Author\n\nPulled body\nThe Author")
        );
    }

    #[test]
    fn a_table_is_rendered_row_by_row_with_its_caption_after() {
        let blocks = json!([{
            "type": "table",
            "cells": [
                [{"text": "Name", "is_header": true}, {"text": "Score"}],
                [{"text": "Ada"}, {"text": "9"}],
                [{"text": "Bob"}, {}]
            ],
            "caption": "Scores"
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Name | Score\nAda | 9\nBob |\nScores")
        );
    }

    #[test]
    fn details_render_their_summary_then_their_blocks() {
        let blocks = json!([{
            "type": "details",
            "summary": "Why",
            "blocks": [{"type": "paragraph", "text": "Because"}],
            "is_open": false
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Why\n\nBecause")
        );
    }

    #[test]
    fn a_photo_says_picture_and_carries_its_caption_and_credit() {
        let photo =
            |caption: Value| message(&json!([{"type": "photo", "photo": [], "caption": caption}]));
        assert_eq!(
            article_text(&photo(json!({"text": "A cat"}))).as_deref(),
            Some("(picture: A cat)")
        );
        assert_eq!(
            article_text(&photo(json!({"text": "A cat", "credit": "The Author"}))).as_deref(),
            Some("(picture: A cat — The Author)")
        );
        assert_eq!(
            article_text(&photo(json!({"credit": "The Author"}))).as_deref(),
            Some("(picture — The Author)")
        );
        assert_eq!(
            article_text(&message(&json!([{"type": "photo", "photo": []}]))).as_deref(),
            Some("(picture)")
        );
    }

    #[test]
    fn every_media_block_says_what_it_is_in_plain_words() {
        let blocks = json!([
            {"type": "document", "document": {}, "caption": {"text": "invoice.pdf"}},
            {"type": "voice_note", "voice_note": {}},
            {"type": "video", "video": {}},
            {"type": "animation", "animation": {}},
            {"type": "audio", "audio": {}},
            {"type": "map", "location": {}}
        ]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some(
                "(document: invoice.pdf)\n\n(voice message)\n\n(video)\n\n(animation)\n\n(audio)\n\n(map)"
            )
        );
    }

    #[test]
    fn a_collage_flattens_its_blocks_then_its_caption_and_credit() {
        let blocks = json!([{
            "type": "collage",
            "blocks": [{"type": "photo"}, {"type": "video"}],
            "caption": {"text": "Trip", "credit": "Ada"}
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("(picture)\n\n(video)\nTrip — Ada")
        );
    }

    #[test]
    fn a_link_keeps_its_address() {
        let blocks = json!([{
            "type": "paragraph",
            "text": [
                {"type": "bold", "text": "Read "},
                {"type": "url", "text": "the docs", "url": "https://example.com/docs"}
            ]
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Read the docs (https://example.com/docs)")
        );
    }

    #[test]
    fn a_link_whose_text_is_its_address_is_the_address_alone() {
        let blocks = json!([{
            "type": "paragraph",
            "text": {"type": "url", "text": "https://example.com", "url": "https://example.com"}
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("https://example.com")
        );
    }

    #[test]
    fn a_buttons_block_joins_its_buttons_with_their_addresses() {
        let blocks = json!([{
            "type": "buttons",
            "buttons": [
                {"text": "Open", "url": "https://example.com"},
                {"text": "Call back", "callback_data": "cb"}
            ]
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Open (https://example.com) | Call back")
        );
    }

    #[test]
    fn a_button_inside_text_keeps_its_address() {
        let blocks = json!([{
            "type": "paragraph",
            "text": {"type": "button", "button": {"text": "Go", "url": "https://go.example"}}
        }]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("Go (https://go.example)")
        );
    }

    #[test]
    fn an_unknown_block_is_skipped_and_the_rest_still_arrives() {
        let blocks = json!([
            {"type": "paragraph", "text": "before"},
            {"type": "hologram", "text": "not ours to guess"},
            42,
            {"type": "paragraph"},
            {"type": "paragraph", "text": "after"}
        ]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some("before\n\nafter")
        );
    }

    #[test]
    fn a_deeply_nested_article_is_bounded() {
        // Past `MAX_DEPTH` a block is skipped, so neither text nor recursion grows with nesting.
        let mut block = json!({"type": "paragraph", "text": "bottom"});
        for _ in 0..(MAX_DEPTH * 8) {
            block = json!({"type": "details", "summary": "more", "blocks": [block]});
        }
        let text = article_text(&message(&json!([block]))).expect("the outer blocks still read");
        assert!(
            text.chars().count() < 4096,
            "the cap must bound the text, got {} characters",
            text.chars().count()
        );
    }

    #[test]
    fn a_full_report_reads_in_order() {
        let blocks = json!([
            {"type": "heading", "text": "Quarterly report", "size": 1},
            {"type": "paragraph", "text": "Revenue grew."},
            {"type": "list", "items": [
                {"label": "1.", "blocks": [{"type": "paragraph", "text": "Hire two engineers."}]},
                {"label": "2.", "blocks": [{"type": "paragraph", "text": "Ship the beta."}]}
            ]},
            {"type": "heading", "text": "Recommendation", "size": 2},
            {"type": "paragraph", "text": [
                {"type": "bold", "text": "Approve "},
                {"type": "url", "text": "the plan", "url": "https://example.com/plan"}
            ]},
            {"type": "heading", "text": "Criteria", "size": 3},
            {"type": "list", "items": [
                {
                    "has_checkbox": true,
                    "is_checked": true,
                    "blocks": [{"type": "paragraph", "text": "Cost"}]
                },
                {
                    "has_checkbox": true,
                    "is_checked": false,
                    "blocks": [{"type": "paragraph", "text": "Risk"}]
                }
            ]},
            {"type": "photo", "photo": [], "caption": {"text": "A cat"}}
        ]);
        assert_eq!(
            article_text(&message(&blocks)).as_deref(),
            Some(
                "Quarterly report\n\nRevenue grew.\n\n1. Hire two engineers.\n2. Ship the beta.\n\nRecommendation\n\nApprove the plan (https://example.com/plan)\n\nCriteria\n\n[x] Cost\n[ ] Risk\n\n(picture: A cat)"
            )
        );
    }
}
