//! Converts single newlines (CommonMark soft breaks) into hard breaks, without touching code.
//!
//! A Shift+Enter newline is a *soft break* to the renderer (iced_widget, via the selectable viewer)
//! and shows as a space; two trailing spaces make it a *hard break*.
//!
//! Code-aware: pulldown-cmark (the renderer's own parser) locates exactly the `SoftBreak` events,
//! which occur only in prose paragraphs — never in code blocks or spans (a `CodeBlock`/`Code`
//! event); paragraph gaps and existing hard breaks are left as-is.
//!
//! The module also owns [`escape_html_blocks`], the `<`-escape both chat views run before the parse
//! so angle-bracket text renders literally instead of being dropped as HTML.

use std::borrow::Cow;
use std::ops::Range;

use crate::util::markdown::iced_markdown_options;

/// Escape `<` → `&lt;` only in the regions the parser classifies as HTML (`Event::Html`,
/// `Event::InlineHtml`), so angle-bracket tag blocks render as literal text instead of being
/// dropped. Deliberately `<`-only: `util::escape_html` also escapes `>` (breaking blockquotes) and
/// `&` (double-encoding entities).
pub(crate) fn escape_html_blocks(text: &str) -> Cow<'_, str> {
    if !text.contains('<') {
        return Cow::Borrowed(text);
    }
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for (event, range) in
        pulldown_cmark::Parser::new_ext(text, iced_markdown_options()).into_offset_iter()
    {
        match event {
            pulldown_cmark::Event::Html(_) | pulldown_cmark::Event::InlineHtml(_) => {
                ranges.push(range);
            }
            _ => {}
        }
    }
    if ranges.is_empty() {
        return Cow::Borrowed(text);
    }
    // Ranges arrive in document order and disjoint; merge overlapping or adjacent ones so
    // multi-line HTML blocks collapse.
    ranges.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = merged.last_mut() {
            if range.start <= last.end {
                last.end = last.end.max(range.end);
                continue;
            }
        }
        merged.push(range);
    }
    let mut out = String::with_capacity(text.len() + merged.len() * 4);
    let mut pos = 0;
    for range in &merged {
        out.push_str(&text[pos..range.start]);
        out.push_str(&text[range.clone()].replace('<', "&lt;"));
        pos = range.end;
    }
    out.push_str(&text[pos..]);
    Cow::Owned(out)
}

/// Convert prose soft breaks into hard breaks, leaving code text untouched; borrows when there is
/// nothing to insert.
pub(crate) fn hard_breaks(text: &str) -> Cow<'_, str> {
    if !text.contains('\n') && !text.contains('\r') {
        return Cow::Borrowed(text);
    }

    // Normalize CRLF / CR to LF: CommonMark treats a lone '\r' as a line ending too, and a CRLF
    // must not split into a paragraph gap.
    let normalized: Cow<'_, str> = if text.contains('\r') {
        Cow::Owned(text.replace("\r\n", "\n").replace('\r', "\n"))
    } else {
        Cow::Borrowed(text)
    };
    let src = normalized.as_ref();

    let positions = soft_break_positions(src);
    if positions.is_empty() {
        return normalized;
    }

    // CommonMark turns "line \n" into a hard break; the trailing spaces are consumed, so only the
    // line break shows.
    let mut out = String::with_capacity(src.len() + positions.len() * 2);
    let mut last = 0usize;
    for pos in positions {
        out.push_str(&src[last..pos]);
        out.push_str("  ");
        last = pos;
    }
    out.push_str(&src[last..]);
    Cow::Owned(out)
}

/// Byte offsets of the `SoftBreak` events: single newlines inside prose paragraphs, with code and
/// block boundaries excluded by construction.
fn soft_break_positions(src: &str) -> Vec<usize> {
    let mut positions = Vec::new();
    for (event, range) in
        pulldown_cmark::Parser::new_ext(src, iced_markdown_options()).into_offset_iter()
    {
        if let pulldown_cmark::Event::SoftBreak = event {
            positions.push(range.start);
        }
    }
    positions
}

#[cfg(test)]
mod tests {
    use super::hard_breaks;

    #[test]
    fn hard_breaks_cases() {
        let cases: &[(&str, &str, &str)] = &[
            ("prose soft break", "foo\nbar", "foo  \nbar"),
            ("several prose soft breaks", "a\nb\nc", "a  \nb  \nc"),
            ("paragraph gap preserved", "foo\n\nbar", "foo\n\nbar"),
            (
                "soft break before a paragraph gap",
                "a\nb\n\npara2",
                "a  \nb\n\npara2",
            ),
            (
                "fenced code untouched",
                "x\n```\ncode\n\nnext\n```\ny",
                "x\n```\ncode\n\nnext\n```\ny",
            ),
            (
                "indented code untouched",
                "    code\n    line2\nplain",
                "    code\n    line2\nplain",
            ),
            (
                "inline code span untouched",
                "foo `a\nb` bar",
                "foo `a\nb` bar",
            ),
            ("crlf normalized", "foo\r\nbar", "foo  \nbar"),
            ("cr normalized", "foo\rbar", "foo  \nbar"),
        ];
        for &(name, input, expected) in cases {
            assert_eq!(hard_breaks(input).as_ref(), expected, "case {name}");
        }
    }
}
