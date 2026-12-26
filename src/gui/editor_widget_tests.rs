//! Editor widget tests.

use super::*;

#[test]
fn test_enter_at_end_of_highlighted_file_no_trailing_newline() {
    // Enter at the end of a file with no trailing newline used to clamp the cursor to (0, 0).
    let buf = EditorBuffer::with_text("fn main() {}", Some(HighlightLanguage::Rust));
    assert_eq!(buf.line_count(), 1);
    let content_len = "fn main() {}".chars().count();
    buf.move_to(0, content_len);
    buf.perform_action(EditorAction::Enter);
    assert_eq!(buf.text(), "fn main() {}\n");
    let cursor = buf.cursor();
    assert_eq!(cursor.line, 1);
    assert_eq!(cursor.column, 0);
}

#[test]
fn test_line_col_roundtrip() {
    let text = "hello\nworld\nfoo";
    for (line, line_text) in text.lines().enumerate() {
        for (col, _) in line_text.chars().enumerate() {
            let offset = line_col_to_byte_offset(text, line, col);
            let (rl, rc) = byte_offset_to_line_col(text, offset);
            assert_eq!(rl, line, "line mismatch at ({line},{col})");
            assert_eq!(rc, col, "col mismatch at ({line},{col})");
        }
        let col = line_text.chars().count();
        let offset = line_col_to_byte_offset(text, line, col);
        let (rl, rc) = byte_offset_to_line_col(text, offset);
        assert_eq!(rl, line, "line mismatch at end of line {line}");
        assert_eq!(rc, col, "col mismatch at end of line {line}");
    }
}

#[test]
fn test_select_to_duplicate_endpoint_cases() {
    let cases = [
        ("duplicate_endpoint", "hello world", 0, 5, "hello"),
        ("same_endpoint", "hello", 2, 3, "l"),
    ];
    for &(name, text, start_col, end_col, expected) in &cases {
        let buf = EditorBuffer::with_text(text, None);
        buf.move_to(0, start_col);
        buf.perform_action(EditorAction::SelectTo {
            line: 0,
            col: end_col,
        });
        assert!(
            buf.cursor().selection.is_some(),
            "case {name}: first SelectTo"
        );
        // Repeated SelectTo at the drag endpoint must not collapse an existing selection.
        buf.perform_action(EditorAction::SelectTo {
            line: 0,
            col: end_col,
        });
        assert_eq!(
            buf.selection(),
            Some(expected.to_string()),
            "case {name}: duplicate SelectTo"
        );
    }
}

#[test]
fn test_masked_render_buffer_builds_dots_without_reborrow() {
    // Regression: `layout()` re-borrowed the buffer while the RefMut was held, panicking on the
    // masked path; the masked render path must derive the text from the already-held RefMut.
    let buf = EditorBuffer::with_text("secret\npassword", None);
    let mbuffer = with_font_system(|font_sys| {
        let buffer = buf.borrow_buffer_mut();
        let mb = build_masked_render_buffer(font_sys, &buffer, false, 0.0, 0.0, 300.0, 100.0);
        assert_eq!(buffer_text(&buffer), "secret\npassword");
        mb
    });
    assert_eq!(buffer_text(&mbuffer), "••••••\n••••••••");
}

#[test]
fn test_masked_render_buffer_single_line_does_not_wrap() {
    // The configuration that triggered that panic: the dots must not wrap.
    let buf = EditorBuffer::with_text("hunter2", None);
    let mbuffer = with_font_system(|font_sys| {
        let buffer = buf.borrow_buffer_mut();
        build_masked_render_buffer(font_sys, &buffer, true, 0.0, 0.0, 100.0, 30.0)
    });
    assert_eq!(buffer_text(&mbuffer), "•••••••");
}

#[test]
#[expect(clippy::too_many_lines)]
fn test_cursor_move_boundaries_and_selection() {
    // Each case starts from `start` in "ab\ncd\nef" and applies one Move.
    type Case = (
        &'static str,
        (usize, usize),
        CursorMove,
        bool,
        (usize, usize),
        Option<(usize, usize)>,
    );
    let cases: &[Case] = &[
        (
            "left at doc start",
            (0, 0),
            CursorMove::Left,
            false,
            (0, 0),
            None,
        ),
        (
            "left wraps to previous line",
            (1, 0),
            CursorMove::Left,
            false,
            (0, 2),
            None,
        ),
        (
            "right at doc end",
            (2, 2),
            CursorMove::Right,
            false,
            (2, 2),
            None,
        ),
        (
            "right wraps to next line",
            (0, 2),
            CursorMove::Right,
            false,
            (1, 0),
            None,
        ),
        (
            "up at first line",
            (0, 1),
            CursorMove::Up,
            false,
            (0, 1),
            None,
        ),
        (
            "down at last line",
            (2, 1),
            CursorMove::Down,
            false,
            (2, 1),
            None,
        ),
        (
            "up keeps column",
            (2, 1),
            CursorMove::Up,
            false,
            (1, 1),
            None,
        ),
        (
            "down keeps column",
            (0, 1),
            CursorMove::Down,
            false,
            (1, 1),
            None,
        ),
        ("home", (1, 2), CursorMove::Home, false, (1, 0), None),
        ("end", (1, 0), CursorMove::End, false, (1, 2), None),
        (
            "word left",
            (0, 2),
            CursorMove::WordLeft,
            false,
            (0, 0),
            None,
        ),
        (
            "word right to next line start",
            (0, 0),
            CursorMove::WordRight,
            false,
            (1, 0),
            None,
        ),
        (
            "word left at doc start",
            (0, 0),
            CursorMove::WordLeft,
            false,
            (0, 0),
            None,
        ),
        (
            "word right at doc end",
            (2, 2),
            CursorMove::WordRight,
            false,
            (2, 2),
            None,
        ),
        (
            "doc start",
            (2, 2),
            CursorMove::DocStart,
            false,
            (0, 0),
            None,
        ),
        ("doc end", (0, 0), CursorMove::DocEnd, false, (2, 2), None),
        (
            "page up clamps to top",
            (2, 1),
            CursorMove::PageUp,
            false,
            (0, 1),
            None,
        ),
        (
            "page down clamps to bottom",
            (0, 1),
            CursorMove::PageDown,
            false,
            (2, 1),
            None,
        ),
        (
            "extend right anchors",
            (1, 1),
            CursorMove::Right,
            true,
            (1, 2),
            Some((1, 1)),
        ),
        (
            "extend left anchors",
            (1, 1),
            CursorMove::Left,
            true,
            (1, 0),
            Some((1, 1)),
        ),
        (
            "extend at boundary keeps no selection",
            (0, 0),
            CursorMove::Left,
            true,
            (0, 0),
            None,
        ),
    ];
    for &(name, (line, col), direction, select, (want_line, want_col), want_anchor) in cases {
        let buf = EditorBuffer::with_text("ab\ncd\nef", None);
        buf.move_to(line, col);
        buf.perform_action(EditorAction::Move { direction, select });
        let cursor = buf.cursor();
        assert_eq!(
            (cursor.line, cursor.column),
            (want_line, want_col),
            "{name}"
        );
        let anchor = cursor.selection.map(|sel| (sel.line, sel.column));
        assert_eq!(anchor, want_anchor, "{name}");
    }

    // Extending twice keeps the original anchor.
    let buf = EditorBuffer::with_text("ab\ncd", None);
    buf.move_to(1, 1);
    buf.perform_action(EditorAction::Move {
        direction: CursorMove::Left,
        select: true,
    });
    buf.perform_action(EditorAction::Move {
        direction: CursorMove::Up,
        select: true,
    });
    let cursor = buf.cursor();
    assert_eq!((cursor.line, cursor.column), (0, 0));
    let anchor = cursor.selection.expect("selection should persist");
    assert_eq!((anchor.line, anchor.column), (1, 1));
}

#[test]
fn test_cursor_follows_focus_state() {
    let state = EditorWidgetState::default();
    assert!(!EditorWidget::owns_keyboard(&state));
    let focused = EditorWidgetState {
        is_focused: true,
        ..EditorWidgetState::default()
    };
    assert!(EditorWidget::owns_keyboard(&focused));
    let blurred = EditorWidgetState {
        is_focused: true,
        is_window_focused: false,
        ..EditorWidgetState::default()
    };
    assert!(!EditorWidget::owns_keyboard(&blurred));
}

#[test]
fn mouse_interaction_gated_on_cursor_bounds() {
    // Regression for modal click-outside-to-close: `Text` reported unconditionally makes iced
    // `Stack` levitate the cursor over the backdrop, which then swallows the click.
    let bounds = Rectangle::new(Point::new(10.0, 10.0), Size::new(100.0, 40.0));

    let inside = mouse::Cursor::Available(Point::new(50.0, 30.0));
    assert_eq!(
        editor_mouse_interaction(inside, bounds),
        mouse::Interaction::Text
    );

    let outside = mouse::Cursor::Available(Point::new(300.0, 300.0));
    assert_eq!(
        editor_mouse_interaction(outside, bounds),
        mouse::Interaction::default()
    );

    let levitating = mouse::Cursor::Levitating(Point::new(50.0, 30.0));
    assert_eq!(
        editor_mouse_interaction(levitating, bounds),
        mouse::Interaction::default()
    );

    assert_eq!(
        editor_mouse_interaction(mouse::Cursor::Unavailable, bounds),
        mouse::Interaction::default()
    );
}
