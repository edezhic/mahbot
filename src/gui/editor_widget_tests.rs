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
fn test_multiline_indent_preserves_selection() {
    let buf = EditorBuffer::with_text("- item one\n- item two\n- item three", None);
    buf.move_to(0, 0);
    buf.perform_action(EditorAction::SelectTo { line: 1, col: 100 });
    assert!(buf.cursor().selection.is_some());

    buf.perform_action(EditorAction::Indent);
    assert_eq!(buf.text(), "\t- item one\n\t- item two\n- item three");
    assert!(
        buf.cursor().selection.is_some(),
        "selection should survive first indent"
    );
    assert_eq!(
        buf.selection(),
        Some("\t- item one\n\t- item two".to_string())
    );

    buf.perform_action(EditorAction::Indent);
    assert_eq!(buf.text(), "\t\t- item one\n\t\t- item two\n- item three");
    assert!(
        buf.cursor().selection.is_some(),
        "selection should survive second indent"
    );

    buf.perform_action(EditorAction::Unindent);
    assert_eq!(buf.text(), "\t- item one\n\t- item two\n- item three");
    assert!(
        buf.cursor().selection.is_some(),
        "selection should survive unindent"
    );
}

#[test]
fn test_multiline_unindent_mixed_whitespace() {
    let buf = EditorBuffer::with_text(" a\nb\n\tc", None);
    buf.move_to(0, 0);
    buf.perform_action(EditorAction::SelectTo { line: 2, col: 100 });

    buf.perform_action(EditorAction::Unindent);
    assert_eq!(buf.text(), "a\nb\nc");
    assert!(buf.cursor().selection.is_some());

    // Lines with no leading whitespace are a no-op.
    buf.perform_action(EditorAction::Unindent);
    assert_eq!(buf.text(), "a\nb\nc");
    assert!(buf.cursor().selection.is_some());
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
fn test_line_helpers_preserve_crlf_on_move_down() {
    let text = "a\r\nb\r\nc";
    let mut lines = logical_lines(text);
    swap_lines_with_endings(&mut lines, 1, 2);
    fix_line_endings(
        &mut lines,
        has_trailing_newline(text),
        detect_line_ending(text),
    );
    assert_eq!(reassemble_lines(&lines), "a\r\nc\r\nb");
}

#[test]
fn test_line_ranges_matches_line_indexing() {
    let cases: &[(&str, &[(usize, usize)])] = &[
        ("", &[(0, 0)]),
        ("a", &[(0, 1)]),
        ("a\n", &[(0, 2), (2, 2)]),
        ("a\nb", &[(0, 2), (2, 3)]),
        ("a\r\nb\r\n", &[(0, 3), (3, 6), (6, 6)]),
    ];
    for &(text, expected) in cases {
        assert_eq!(line_ranges(text), expected, "line_ranges({text:?})");
    }
}

#[test]
fn test_multiline_toggle_line_comment_roundtrip() {
    let original = "fn a() {}\n    fn b() {}\n";
    let buf = EditorBuffer::with_text(original, Some(HighlightLanguage::Rust));
    buf.move_to(0, 0);
    buf.perform_action(EditorAction::SelectTo { line: 1, col: 100 });

    buf.perform_action(EditorAction::ToggleLineComment);
    assert_eq!(buf.text(), "// fn a() {}\n    // fn b() {}\n");
    assert_eq!(buf.cursor().line, 0);
    assert_eq!(buf.cursor().column, 3);

    buf.perform_action(EditorAction::SelectTo { line: 1, col: 100 });
    buf.perform_action(EditorAction::ToggleLineComment);
    assert_eq!(buf.text(), original);
}

#[test]
fn test_move_lines_preserves_trailing_newline() {
    let cases: &[(&str, usize, usize, bool, Option<(&str, usize)>)] = &[
        ("a\nb\n", 0, 0, false, Some(("b\na\n", 1))),
        ("a\nb\n", 1, 1, true, Some(("b\na\n", 0))),
        ("a\nb\n", 0, 0, true, None),
        ("a\nb\n", 1, 1, false, None),
        ("a\nb\n", 2, 2, true, None),
        ("a\nb\n", 2, 2, false, None),
        ("a\n\n", 0, 0, false, Some(("\na\n", 1))),
        ("a\nb", 0, 0, false, Some(("b\na", 1))),
        ("a\nb\nc\n", 0, 1, false, Some(("c\na\nb\n", 1))),
        ("a\nb\nc\n", 1, 2, true, Some(("b\nc\na\n", 0))),
        ("a\nb\nc\n", 1, 2, false, None),
    ];
    for &(text, start, end, up, expected) in cases {
        let got = move_lines(text, start, end, up);
        assert_eq!(
            got.as_ref().map(|(t, c)| (t.as_str(), *c)),
            expected,
            "move_lines({text:?}, {start}..={end}, up={up})"
        );
    }
}

#[test]
fn test_move_lines_preserves_crlf_trailing_newline() {
    let cases: &[(&str, usize, usize, bool, Option<&str>)] = &[
        ("a\r\nb\r\n", 0, 0, false, Some("b\r\na\r\n")),
        ("a\r\nb\r\n", 1, 1, true, Some("b\r\na\r\n")),
        ("a\r\nb\r\n", 1, 1, false, None),
        ("a\r\nb\r\n", 2, 2, true, None),
        ("a\r\nb", 0, 0, false, Some("b\r\na")),
    ];
    for &(text, start, end, up, expected) in cases {
        let got = move_lines(text, start, end, up);
        assert_eq!(
            got.as_ref().map(|(t, _)| t.as_str()),
            expected,
            "move_lines({text:?}, {start}..={end}, up={up})"
        );
    }
}

#[test]
fn test_move_line_down_preserves_trailing_newline() {
    let buf = EditorBuffer::with_text("a\nb\n", None);
    buf.move_to(0, 0);
    buf.perform_action(EditorAction::MoveLineDown);
    assert_eq!(buf.text(), "b\na\n");
    assert_eq!(buf.cursor().line, 1);

    buf.perform_action(EditorAction::MoveLineUp);
    assert_eq!(buf.text(), "a\nb\n");
    assert_eq!(buf.cursor().line, 0);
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
    let buf = EditorBuffer::with_text("", None);
    let field = EditorWidget::new(&buf).single_line(true).id("field");
    let state = EditorWidgetState::default();
    assert!(!field.owns_keyboard(&state));
    let focused = EditorWidgetState {
        is_focused: true,
        ..EditorWidgetState::default()
    };
    assert!(field.owns_keyboard(&focused));
    // Masked fields still show the caret when focused; the IME predicate would suppress it.
    let masked = EditorWidget::new(&buf)
        .single_line(true)
        .masked(true)
        .id("pw");
    assert!(masked.owns_keyboard(&focused));
    let blurred = EditorWidgetState {
        is_focused: true,
        is_window_focused: false,
        ..EditorWidgetState::default()
    };
    assert!(!field.owns_keyboard(&blurred));
    let code = EditorWidget::new(&buf);
    assert!(code.owns_keyboard(&EditorWidgetState::default()));
    assert!(
        !code
            .ignore_keyboard(true)
            .owns_keyboard(&EditorWidgetState::default())
    );
    assert!(
        !EditorWidget::new(&buf)
            .code_mode(false)
            .owns_keyboard(&EditorWidgetState::default())
    );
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
