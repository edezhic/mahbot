//! Session transcript message collapse measurement.
//!
//! The sessions page collapses messages rendering more than [`MAX_PREVIEW_LINES`] wrapped lines
//! into a short plain-text preview with a toggle; this measures that — a flat wrapped-line count of
//! the display text at body metrics and the actual content width.
//!
//! The measurement errs toward collapsing: a safety margin narrows the width, so markdown structure
//! the flat model cannot see (list/quote indentation) forces an extra wrap; headings measure at
//! their rendered size; fenced code lines count as one source line each, delimiters included; and
//! media markers are extracted into attachments before measuring, so a base64 data-URI cannot skew
//! the count.
//!
//! Preview extraction is BiDi-safe: cosmic-text lays glyphs out in visual order, so an RTL run can
//! appear with decreasing byte offsets — each segment is the logical span (min start .. max end) of
//! its glyphs, never a `start > end` slice.
//!
//! Shaping is chunked per source line with early exit once the budget is exceeded; every preview
//! line is capped to what fits the width, so the preview renders as at most 3 visual lines.

use std::path::Path;
use std::sync::Arc;

use cosmic_text::{Attrs, AttrsList, BufferLine, Family, LineEnding, Shaping, Wrap};
use iced::advanced::graphics::text::cosmic_text;

use crate::gui::media_markers;
use crate::gui::text_rendering::with_font_system;
#[cfg(test)]
use crate::gui::theme::MARKDOWN_TEXT_SIZE;

/// Line budget: a message rendering more wrapped lines than this collapses to a
/// [`MAX_PREVIEW_LINES`]-line preview.
pub(crate) const MAX_PREVIEW_LINES: u32 = 3;

/// Safety margin (px) subtracted from the width before measuring: the flat measurement cannot see
/// list/quote indentation, so lines near the boundary wrap in the real render but not here.
pub(crate) const WRAP_SAFETY_MARGIN_PX: f32 = 36.0;

/// Hard safety bound on the characters per preview line: a giant unbreakable word renders as one
/// overflowing line. The width-aware [`preview_line_char_budget`] cap applies separately to
/// unwrapped fence/code lines, which would otherwise spill past the 3-line budget.
const MAX_PREVIEW_LINE_CHARS: usize = 600;

/// Markdown heading sizes relative to the measurement body size, matching iced 0.14's
/// `markdown::Settings` scale (h1 = 2.0× … h5/h6 = body), derived from the caller's `font_size` so
/// heading wrap stays in lockstep with the renderer's scaled headings.
const fn heading_sizes(font_size: f32) -> [f32; 6] {
    [
        font_size * 2.0,
        font_size * 1.75,
        font_size * 1.5,
        font_size * 1.25,
        font_size,
        font_size,
    ]
}

/// Tab width used when shaping (matches cosmic-text's default).
const TAB_WIDTH: u16 = 4;

/// Upper bound (bytes) on the shaped prefix of one source line: a laid line holds at most `avail`
/// characters (1 px/char worst case) and a character at most 4 bytes, so `need * avail * 4` cannot
/// fit in fewer than `need` lines. The +4 covers the char-boundary floor of the cut.
fn shape_ceiling(avail: f32, need: u32) -> usize {
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let per_line = (avail as usize).max(1) * 4;
    per_line.saturating_mul(need as usize).saturating_add(4)
}

/// Maximum characters per preview line, from the body font's glyph advance so it tracks the real
/// rendered width. The ellipsis counts inside the cap, so a capped line cannot wrap to a 4th.
fn preview_line_char_budget(
    font_sys: &mut cosmic_text::FontSystem,
    attrs: &Attrs,
    avail: f32,
    size: f32,
) -> usize {
    let mut probe = BufferLine::new(
        "M",
        LineEnding::None,
        AttrsList::new(attrs),
        Shaping::Advanced,
    );
    let advance = probe
        .shape(font_sys, TAB_WIDTH)
        .layout(size, Some(1_000.0), Wrap::None, None, None)
        .first()
        .map_or(0.0, |l| l.w);
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let budget = (avail / advance.max(1.0)) as usize;
    budget.max(1)
}

pub(crate) struct MessageMeasure {
    pub(crate) width_bucket: u32,
    pub(crate) wrapped_lines: u32,
    pub(crate) preview: Option<String>,
    pub(crate) source: Arc<str>,
    /// The media-placeholder-reduced text the measurement actually used, so a width-bucket change
    /// re-measures via [`re_measure`] without re-running media preprocessing on every resize. A
    /// [`BodyText::Plain`] body's processed text is its source.
    pub(crate) processed: Arc<str>,
    /// Body font size in px the measurement was computed at; [`re_measure`] carries it forward.
    pub(crate) font_size: f32,
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn width_bucket(width: f32) -> u32 {
    (width.max(0.0) / 16.0) as u32
}

#[derive(Clone, Copy)]
pub(crate) enum BodyText<'a> {
    Markdown(Option<&'a Path>),
    Plain,
}

/// Measure the wrapped line count of a body at `width`, producing a [`MAX_PREVIEW_LINES`]-line
/// plain-text preview when the message exceeds the budget. [`BodyText`] says how the text is drawn:
/// a markdown body measures [`media_markers::Preprocessed::display_text`], a plain one its raw
/// text. The source is owned as [`Arc<str>`] so a width-bucket change re-measures without copying
/// it.
pub(crate) fn measure_message(
    display_text: impl Into<Arc<str>>,
    body: BodyText<'_>,
    width: f32,
    font_size: f32,
) -> MessageMeasure {
    let source = display_text.into();
    let processed: Arc<str> = match body {
        BodyText::Markdown(workspace) => media_markers::preprocess(&source, workspace)
            .display_text()
            .into(),
        BodyText::Plain => source.clone(),
    };
    measure_processed(source, processed, width, font_size)
}

pub(crate) fn re_measure(cached: &MessageMeasure, width: f32) -> MessageMeasure {
    measure_processed(
        cached.source.clone(),
        cached.processed.clone(),
        width,
        cached.font_size,
    )
}

#[expect(clippy::too_many_lines)]
fn measure_processed(
    source: Arc<str>,
    processed: Arc<str>,
    width: f32,
    font_size: f32,
) -> MessageMeasure {
    let bucket = width_bucket(width);
    let text = &processed;
    let avail = (width - WRAP_SAFETY_MARGIN_PX).max(1.0);

    let attrs = Attrs::new().family(Family::Name("JetBrains Mono"));
    let mut total_lines = 0u32;
    let mut preview = String::new();
    let mut preview_lines = 0u32;
    let mut fence: Option<(u8, usize)> = None;

    with_font_system(|font_sys| {
        let preview_line_chars = preview_line_char_budget(font_sys, &attrs, avail, font_size);
        let mut line = BufferLine::new(
            "",
            LineEnding::None,
            AttrsList::new(&attrs),
            Shaping::Advanced,
        );

        let mut lines = text.split('\n').peekable();
        while let Some(src_line) = lines.next() {
            let next_line = lines.peek().copied();
            if total_lines > MAX_PREVIEW_LINES {
                break;
            }

            match fence {
                Some((open_ch, open_count)) => {
                    let closing = fence_delimiter(src_line)
                        .is_some_and(|(ch, count)| ch == open_ch && count >= open_count)
                        && fence_has_only_trailing_whitespace(src_line);
                    if closing {
                        fence = None;
                    }
                    count_source_line(
                        src_line,
                        &mut total_lines,
                        &mut preview,
                        &mut preview_lines,
                        preview_line_chars,
                    );
                }
                None => {
                    if let Some((ch, count)) = fence_delimiter(src_line) {
                        fence = Some((ch, count));
                        count_source_line(
                            src_line,
                            &mut total_lines,
                            &mut preview,
                            &mut preview_lines,
                            preview_line_chars,
                        );
                    } else {
                        let size = heading_size(src_line, font_size)
                            .or_else(|| setext_heading_size(src_line, next_line, font_size))
                            .unwrap_or(font_size);
                        // A line over `shape_ceiling(avail, need)` bytes definitely wraps past the
                        // budget, so a bounded prefix proves the collapse; shaping a 200KB tool
                        // result in full would jank the UI thread.
                        let need = MAX_PREVIEW_LINES + 1 - total_lines;
                        let ceiling = shape_ceiling(avail, need);
                        let shaped_src = if src_line.len() > ceiling {
                            &src_line[..src_line.floor_char_boundary(ceiling)]
                        } else {
                            src_line
                        };
                        line.reset_new(
                            shaped_src,
                            LineEnding::None,
                            AttrsList::new(&attrs),
                            Shaping::Advanced,
                        );
                        let laid = line.shape(font_sys, TAB_WIDTH).layout(
                            size,
                            Some(avail),
                            Wrap::Word,
                            None,
                            None,
                        );
                        let truncated = src_line.len() > ceiling;
                        // The prefix did not prove the collapse (fewer than `need` lines), so the
                        // rest can only add wrapped lines — err toward collapsing.
                        let line_count = if truncated && laid.len() < need as usize {
                            need
                        } else {
                            u32::try_from(laid.len()).unwrap_or(u32::MAX)
                        };
                        total_lines = total_lines.saturating_add(line_count);
                        for laid_line in laid {
                            if preview_lines >= MAX_PREVIEW_LINES {
                                break;
                            }
                            let (glyph_start, glyph_end) = laid_line
                                .glyphs
                                .iter()
                                .fold((usize::MAX, 0usize), |(s, e), g| {
                                    (s.min(g.start), e.max(g.end))
                                });
                            if preview_lines > 0 {
                                preview.push('\n');
                            }
                            if glyph_start <= glyph_end && glyph_start < shaped_src.len() {
                                // The shaper's offsets are byte offsets and its cluster rule is not
                                // a `str`-slice guarantee, so both ends are snapped to characters.
                                let start = shaped_src.floor_char_boundary(glyph_start);
                                let end =
                                    shaped_src.ceil_char_boundary(glyph_end.min(shaped_src.len()));
                                // A fitting line is already bounded by the width; only an
                                // overflowing one needs a cap. It hits unbreakable words, which
                                // would render far past the width, while capping lines with break
                                // opportunities would truncate an RTL phrase mid-word.
                                let segment = &shaped_src[start..end];
                                let cap = if laid_line.w > avail
                                    && !segment.chars().any(char::is_whitespace)
                                {
                                    preview_line_chars
                                } else {
                                    MAX_PREVIEW_LINE_CHARS
                                };
                                preview.push_str(&crate::util::truncate(segment, cap));
                            }
                            preview_lines += 1;
                        }
                    }
                }
            }
        }
    });

    MessageMeasure {
        width_bucket: bucket,
        wrapped_lines: total_lines,
        preview: (total_lines > MAX_PREVIEW_LINES).then_some(preview),
        source,
        processed,
        font_size,
    }
}

/// Append one source line to the running preview, counted as a single rendered line.
/// `preview_line_chars` caps it to what fits the width.
fn count_source_line(
    src_line: &str,
    total_lines: &mut u32,
    preview: &mut String,
    preview_lines: &mut u32,
    preview_line_chars: usize,
) {
    *total_lines += 1;
    if *preview_lines < MAX_PREVIEW_LINES {
        if *preview_lines > 0 {
            preview.push('\n');
        }
        preview.push_str(&crate::util::truncate(
            src_line.trim_end(),
            preview_line_chars,
        ));
        *preview_lines += 1;
    }
}

fn fence_delimiter(line: &str) -> Option<(u8, usize)> {
    let trimmed = line.trim_start();
    let ch = *trimmed.as_bytes().first()?;
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let count = trimmed.bytes().take_while(|&b| b == ch).count();
    (count >= 3).then_some((ch, count))
}

/// A closing fence line holds only the delimiter run plus trailing whitespace (pulldown-cmark).
fn fence_has_only_trailing_whitespace(line: &str) -> bool {
    let trimmed = line.trim_start();
    let Some(&ch) = trimmed.as_bytes().first() else {
        return false;
    };
    let run = trimmed.bytes().take_while(|&b| b == ch).count();
    trimmed[run..].chars().all(char::is_whitespace)
}

/// ATX heading line → rendered font size, scaled from `font_size`; `None` otherwise. CommonMark
/// allows up to three spaces of indentation, stripped before the `#` scan, so an indented heading
/// is not under-counted at body size.
fn heading_size(line: &str, font_size: f32) -> Option<f32> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let hashes = bytes.iter().take_while(|&&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    (bytes.get(hashes) == Some(&b' ')).then(|| heading_sizes(font_size)[hashes - 1])
}

/// Setext heading line → rendered font size: a paragraph line immediately followed by a line of `=`
/// (H1) or `-` (H2). The underline is consumed by the parser, so the title measures at heading
/// size, while the underline still counts as one source line — over-counting in the safe direction.
/// A `-`/`=` line after a blank line is a thematic break, which the next-line check handles.
fn setext_heading_size(current: &str, next: Option<&str>, font_size: f32) -> Option<f32> {
    if current.is_empty() {
        return None;
    }
    let underline = next?.trim_end();
    if underline.is_empty() {
        return None;
    }
    let body = underline.trim_start_matches(' ');
    if underline.len() - body.len() > 3 {
        return None;
    }
    let ch = *body.as_bytes().first()?;
    if ch != b'=' && ch != b'-' {
        return None;
    }
    body.bytes()
        .all(|b| b == ch)
        // pulldown-cmark maps `=` to H1 and `-` to H2; `heading_sizes` is ordered H1..H6.
        .then(|| heading_sizes(font_size)[usize::from(ch == b'-')])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::UnwrapPoison;
    use std::sync::OnceLock;

    fn ensure_fonts_loaded() {
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| {
            let mut guard = iced::advanced::graphics::text::font_system()
                .write()
                .unwrap_poison();
            guard.load_font(std::borrow::Cow::Borrowed(include_bytes!(
                "../JetBrainsMono-Regular.ttf"
            )));
            guard.load_font(std::borrow::Cow::Borrowed(include_bytes!(
                "../JetBrainsMono-Italic.ttf"
            )));
        });
    }

    const TEST_WIDTH: f32 = 500.0;

    fn measure(text: &str) -> MessageMeasure {
        ensure_fonts_loaded();
        measure_message(
            text,
            BodyText::Markdown(None),
            TEST_WIDTH,
            MARKDOWN_TEXT_SIZE,
        )
    }

    #[test]
    fn mixed_direction_wrap_never_panics() {
        // Regression: a reversed RTL run alone on a wrapped line is stored in visual order with
        // decreasing byte offsets, and the old `first().start..last().end` slice panicked during
        // layout, aborting the GUI. Scanning a range of prefix lengths lands at least one wrap
        // there; the measurement must not panic.
        for n in 40..75 {
            let text = format!("{} שלום עולם", "x".repeat(n));
            let _ = measure(&text);
        }
    }

    #[test]
    fn mixed_direction_collapsing_message_preview_keeps_logical_order() {
        for n in 45..70 {
            let text = format!("{} שלום עולם {}", "x".repeat(n), "pad ".repeat(50));
            let m = measure(&text);
            assert!(m.wrapped_lines > 3, "n={n}: {} lines", m.wrapped_lines);
            let preview = m.preview.expect("n={n}: long message must collapse");
            let flat: String = preview.chars().filter(|c| !c.is_whitespace()).collect();
            assert!(
                flat.contains("שלוםעולם"),
                "n={n}: preview must keep the RTL phrase in logical order: {preview:?}"
            );
        }
    }
}
