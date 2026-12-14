//! Shared text rendering helpers for the editor and diff widgets: font metrics, gutter geometry,
//! colour conversion and rich-span merging.

use std::sync::Arc;

use iced::advanced::graphics::text::Raw as TextRaw;
use iced::advanced::graphics::text::cosmic_text;
use iced::advanced::layout::Layout;
use iced::advanced::mouse;
use iced::advanced::renderer;
use iced::{Color, Point, Rectangle};

use crate::util::UnwrapPoison;

use super::theme;

/// Font metrics for the editor buffer and the diff viewer.
#[must_use]
pub fn font_metrics() -> cosmic_text::Metrics {
    cosmic_text::Metrics::relative(theme::TEXT_14, 1.3)
}

/// File size past which tree-sitter highlighting is skipped: parsing a bigger file would block the
/// UI thread. Both widgets share the one value so it cannot drift.
pub(crate) const MAX_HIGHLIGHT_SIZE: usize = 10 * 1024 * 1024; // 10 MB

/// Gutter size, matching the diff page styling (JetBrains Mono 11px).
pub(crate) const GUTTER_FONT_SIZE: f32 = theme::TEXT_11;

/// Cap on visual lines per source line, against a no-whitespace megabyte.
pub(crate) const MAX_VISUAL_LINES_PER_SOURCE: usize = 10_000;

/// Run `f` on the global font system, releasing the guard afterwards — the one way to reach it,
/// without repeating the `write().unwrap_poison()` boilerplate.
pub(crate) fn with_font_system<R>(f: impl FnOnce(&mut cosmic_text::FontSystem) -> R) -> R {
    let mut guard = iced::advanced::graphics::text::font_system()
        .write()
        .unwrap_poison();
    f(guard.raw())
}

/// Shape (or re-shape) a [`cosmic_text::Buffer`] for a viewport.
///
/// [`set_scroll`] runs **before** [`set_size`] / [`shape_until_scroll`] when `scroll_y` is `Some` —
/// cosmic_text requires that order and it **must not** be inverted; `None` leaves the scroll alone
/// (draw fallbacks). `scroll_x` is the horizontal scroll, recorded on the buffer; callers that do
/// not scroll horizontally pass `0.0`.
///
/// [`set_scroll`]: cosmic_text::Buffer::set_scroll [`set_size`]: cosmic_text::Buffer::set_size
/// [`shape_until_scroll`]: cosmic_text::Buffer::shape_until_scroll [`layout`]:
/// iced::advanced::widget::Widget::layout
pub(crate) fn reshape_and_shape(
    buffer: &mut cosmic_text::Buffer,
    font_sys: &mut cosmic_text::FontSystem,
    scroll_y: Option<f32>,
    scroll_x: f32,
    text_area_width: f32,
    text_area_height: f32,
) {
    // set_scroll MUST precede shape_until_scroll / set_size
    if let Some(scroll_y) = scroll_y {
        buffer.set_scroll(cosmic_text::Scroll {
            line: 0,
            vertical: scroll_y,
            horizontal: scroll_x,
        });
    }
    buffer.set_size(font_sys, Some(text_area_width), Some(text_area_height));
    // Shape even if set_size was a no-op (size unchanged)
    buffer.shape_until_scroll(font_sys, false);
}

/// Total height of a buffer, wrapped lines included, capped per line at
/// [`MAX_VISUAL_LINES_PER_SOURCE`].
#[expect(clippy::cast_precision_loss)]
pub(crate) fn compute_total_height(
    buffer: &mut cosmic_text::Buffer,
    font_sys: &mut cosmic_text::FontSystem,
    metrics: cosmic_text::Metrics,
) -> f32 {
    let mut total_visual_lines: f32 = 0.0;
    for i in 0..buffer.lines.len() {
        let visual_count = buffer
            .line_layout(font_sys, i)
            .map_or(1, |ll| ll.len().min(MAX_VISUAL_LINES_PER_SOURCE));
        total_visual_lines += visual_count as f32;
    }
    total_visual_lines * metrics.line_height
}

/// The text area inside `bounds`: past the gutter, its 4px gap and the padding.
pub(crate) fn text_area_rect(
    bounds: Rectangle,
    h_padding: f32,
    v_padding: f32,
    gutter_width: f32,
) -> Rectangle {
    let x = bounds.x + h_padding + gutter_width + 4.0; // 4px gap
    let y = bounds.y + v_padding;
    let width = (bounds.width - (x - bounds.x) - h_padding).max(0.0);
    let height = (bounds.height - v_padding * 2.0).max(0.0);
    Rectangle {
        x,
        y,
        width,
        height,
    }
}

/// `(line, line_start_byte)` for a byte offset ≤ `text.len()`.
pub(crate) fn byte_line_and_start(text: &str, offset: usize) -> (usize, usize) {
    let prefix = &text[..offset];
    let line = prefix.bytes().filter(|&b| b == b'\n').count();
    let line_start = prefix.rfind('\n').map_or(0, |p| p + 1);
    (line, line_start)
}

/// Cursor position relative to the buffer origin, or `None` when outside the text area.
///
/// [`mouse::Cursor::position_in`] already subtracts `bounds.x`/`bounds.y`; subtracting them again
/// would double-count the layout position.
pub(crate) fn cursor_to_buffer_coords(
    layout: Layout<'_>,
    cursor: mouse::Cursor,
    gutter_width: f32,
    h_padding: f32,
    v_padding: f32,
) -> Option<(f32, f32)> {
    let bounds = layout.bounds();
    let pos = cursor.position_in(bounds)?;
    let buf_x = pos.x - h_padding - gutter_width - 4.0;
    let buf_y = pos.y - v_padding;
    if buf_x < 0.0 || buf_y < 0.0 {
        None
    } else {
        Some((buf_x, buf_y))
    }
}

pub(crate) fn gutter_clip_rect(
    bounds: Rectangle,
    h_padding: f32,
    v_padding: f32,
    gutter_width: f32,
    text_area_height: f32,
) -> Rectangle {
    Rectangle {
        x: bounds.x + h_padding,
        y: bounds.y + v_padding,
        width: gutter_width,
        height: text_area_height,
    }
}

/// A [`LayoutRun`]'s highlight background, clipped to the text area.
#[expect(clippy::too_many_arguments)]
pub(crate) fn draw_highlight_background<Renderer>(
    renderer: &mut Renderer,
    text_clip: Rectangle,
    text_x: f32,
    text_y: f32,
    run: &cosmic_text::LayoutRun,
    x_offset: f32,
    width: f32,
    color: Color,
) where
    Renderer: iced::advanced::Renderer,
{
    let rect = Rectangle {
        x: text_x + x_offset,
        y: text_y + run.line_top,
        width,
        height: run.line_height,
    };
    if let Some(clipped) = text_clip.intersection(&rect) {
        renderer.fill_quad(
            renderer::Quad {
                bounds: clipped,
                border: iced::Border::default(),
                ..renderer::Quad::default()
            },
            color,
        );
    }
}

/// Fill the widget background.
pub(crate) fn draw_background<Renderer>(renderer: &mut Renderer, bounds: Rectangle, color: Color)
where
    Renderer: iced::advanced::Renderer,
{
    renderer.fill_quad(
        renderer::Quad {
            bounds,
            border: iced::Border::default(),
            ..renderer::Quad::default()
        },
        color,
    );
}

/// Draw buffer glyphs through `fill_raw`; a white multiplier preserves per-glyph colours.
pub(crate) fn draw_buffer_text<Renderer>(
    renderer: &mut Renderer,
    buffer: &Arc<cosmic_text::Buffer>,
    position: Point,
    clip_bounds: Rectangle,
) where
    Renderer: iced::advanced::graphics::text::Renderer,
{
    renderer.fill_raw(TextRaw {
        buffer: Arc::downgrade(buffer),
        position,
        color: Color::WHITE,
        clip_bounds,
    });
}

/// Highlight backgrounds for the runs `filter` selects: it returns the `(line, byte_index)` cursor
/// pair for [`LayoutRun::highlight`], or `None` to skip the run.
///
/// `stop_after_first` breaks after the first drawn highlight (the bracket-match path). `visible_y`
/// skips runs outside `(top, bottom)` and stops below it — runs come in ascending y, so per-frame
/// cost follows the visible content. It is in the same absolute space as `text_y`/`text_clip`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn draw_run_highlights<Renderer, F>(
    renderer: &mut Renderer,
    buffer: &cosmic_text::Buffer,
    text_clip: Rectangle,
    text_x: f32,
    text_y: f32,
    color: Color,
    stop_after_first: bool,
    visible_y: Option<(f32, f32)>,
    mut filter: F,
) where
    Renderer: iced::advanced::Renderer,
    F: FnMut(&cosmic_text::LayoutRun) -> Option<((usize, usize), (usize, usize))>,
{
    for run in buffer.layout_runs() {
        if let Some((top, bottom)) = visible_y {
            let run_top = text_y + run.line_top;
            let run_bottom = run_top + run.line_height;
            if run_bottom <= top {
                continue;
            }
            if run_top >= bottom {
                break;
            }
        }
        let Some(((start_line, start_idx), (end_line, end_idx))) = filter(&run) else {
            continue;
        };
        let start = cosmic_text::Cursor {
            line: start_line,
            index: start_idx,
            ..cosmic_text::Cursor::default()
        };
        let end = cosmic_text::Cursor {
            line: end_line,
            index: end_idx,
            ..cosmic_text::Cursor::default()
        };
        if let Some((x_offset, width)) = run.highlight(start, end) {
            draw_highlight_background(
                renderer, text_clip, text_x, text_y, &run, x_offset, width, color,
            );
            if stop_after_first {
                break;
            }
        }
    }
}

/// An [`iced::Color`] as [`cosmic_text::Color`] (u8 RGB).
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(crate) fn iced_color_to_cosmic(c: Color) -> cosmic_text::Color {
    let r = (c.r * 255.0).round() as u8;
    let g = (c.g * 255.0).round() as u8;
    let b = (c.b * 255.0).round() as u8;
    cosmic_text::Color::rgb(r, g, b)
}

/// Push a `(text, attrs)` span, merging it into the last entry when the attributes match and the
/// slices are **contiguous** — fewer spans for [`cosmic_text::Buffer::set_rich_text`]. A
/// non-contiguous slice is pushed separately, so no attribute leaks onto the gap.
///
/// # Correctness
///
/// Both slices must come from the same `text`: the contiguity check uses pointer arithmetic, which
/// is undefined behaviour across allocations.
fn push_or_merge<'a>(
    text: &'a str,
    result: &mut Vec<(&'a str, cosmic_text::Attrs<'a>)>,
    new_text: &'a str,
    new_attrs: cosmic_text::Attrs<'a>,
) {
    if let Some(last) = result.last_mut() {
        if last.1 == new_attrs {
            // Byte offsets relative to `text`.
            let start = (last.0.as_ptr() as usize) - (text.as_ptr() as usize);
            let last_end = start + last.0.len();
            let new_start = (new_text.as_ptr() as usize) - (text.as_ptr() as usize);
            // Merge only when the new slice follows the last one in `text`.
            if last_end == new_start {
                let end = new_start + new_text.len();
                last.0 = &text[start..end];
                return;
            }
        }
    }
    result.push((new_text, new_attrs));
}

/// Rich spans covering every byte of `text`: gaps between `spans` take `base_attrs`, each span its
/// own. `spans` must be sorted by start byte and non-overlapping — the diff widget sorts its
/// `span_data` first, the editor emits per-line spans in order.
///
/// # UTF-8 safety
///
/// Offsets may land *inside* a multi-byte char when the highlight source diverges from `text`, and
/// slicing there would panic. Both endpoints are floor-aligned (never the end, which could overlap
/// the next span) so the list stays contiguous; a zero-width span is skipped and only its
/// character's colour shifts (cosmetic).
pub(crate) fn fill_rich_spans<'a>(
    text: &'a str,
    spans: impl IntoIterator<Item = (usize, usize, cosmic_text::Attrs<'a>)>,
    base_attrs: &cosmic_text::Attrs<'a>,
) -> Vec<(&'a str, cosmic_text::Attrs<'a>)> {
    let mut result: Vec<(&str, cosmic_text::Attrs)> = Vec::new();
    let mut byte_pos = 0usize;
    for (raw_start, raw_end, attrs) in spans {
        // `floor_char_boundary` clamps past `len`; `.max(byte_pos)` keeps the list monotonic.
        let start = text.floor_char_boundary(raw_start).max(byte_pos);
        let end = text.floor_char_boundary(raw_end);

        // Fill the gap with the base attributes.
        if start > byte_pos {
            push_or_merge(
                text,
                &mut result,
                &text[byte_pos..start],
                base_attrs.clone(),
            );
            byte_pos = start;
        }
        // A zero-width span is skipped; the character stays covered.
        if end > start {
            push_or_merge(text, &mut result, &text[start..end], attrs);
            byte_pos = end;
        }
    }
    if byte_pos < text.len() {
        push_or_merge(text, &mut result, &text[byte_pos..], base_attrs.clone());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn red() -> cosmic_text::Attrs<'static> {
        cosmic_text::Attrs::new().color(cosmic_text::Color::rgb(255, 0, 0))
    }

    fn spans(
        ranges: &[(usize, usize)],
        attrs: &cosmic_text::Attrs<'static>,
    ) -> Vec<(usize, usize, cosmic_text::Attrs<'static>)> {
        ranges
            .iter()
            .map(|&(lo, hi)| (lo, hi, attrs.clone()))
            .collect()
    }

    /// `out` covers `text` contiguously on char boundaries.
    fn assert_rich_spans_cover(case: &str, text: &str, out: &[(&str, cosmic_text::Attrs)]) {
        let mut cursor = 0usize;
        for (slice, _) in out {
            let start = (slice.as_ptr() as usize) - (text.as_ptr() as usize);
            let end = start + slice.len();
            assert_eq!(start, cursor, "case {case}: gap before byte {cursor}");
            assert!(text.is_char_boundary(start), "case {case}: start {start}");
            assert!(text.is_char_boundary(end), "case {case}: end {end}");
            cursor = end;
        }
        assert_eq!(cursor, text.len(), "case {case}: spans cover all bytes");
    }

    type CoverCase<'a> = (&'a str, &'a str, &'a [(usize, usize)]);

    #[test]
    fn fill_rich_spans_keeps_multibyte_coverage() {
        // "—" is 3 UTF-8 bytes and "é" is 2, so spans land inside and across them.
        let cases: &[CoverCase] = &[
            ("spans inside a multibyte char", "ab—cdé", &[(3, 6), (8, 9)]),
            (
                "collapsed multibyte span keeps coverage",
                "ab—cd",
                &[(3, 4)],
            ),
            // Mirrors the reported crash: "end byte index ... is not a char boundary".
            ("end inside a multibyte char", "a—", &[(0, 3)]),
            (
                "fills leading and trailing multibyte gaps",
                "—x—",
                &[(1, 4)],
            ),
        ];
        let base = cosmic_text::Attrs::new();
        for &(name, text, ranges) in cases {
            let out = fill_rich_spans(text, spans(ranges, &red()), &base);
            assert_rich_spans_cover(name, text, &out);
        }
    }

    type ClampCase<'a> = (
        &'a str,
        &'a str,
        &'a [(usize, usize)],
        Option<&'a [&'a str]>,
    );

    #[test]
    fn fill_rich_spans_clamps_out_of_range_spans_and_leaves_ascii_untouched() {
        // (case, text, spans, emitted slices when the whole output is pinned)
        let cases: &[ClampCase] = &[
            (
                "clamps out of range spans",
                "a—b",
                &[(2, 100), (200, 300)],
                None,
            ),
            (
                "does not change ascii behaviour",
                "hello world",
                &[(0, 5), (6, 11)],
                Some(&["hello", " ", "world"]),
            ),
        ];
        let base = cosmic_text::Attrs::new();
        for &(name, text, ranges, expected) in cases {
            let out = fill_rich_spans(text, spans(ranges, &red()), &base);
            assert_rich_spans_cover(name, text, &out);
            if let Some(expected) = expected {
                let slices: Vec<&str> = out.iter().map(|(slice, _)| *slice).collect();
                assert_eq!(slices, expected, "case {name}");
            }
        }
    }
}
