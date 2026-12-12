//! Editor widget tests: buffer, cursor, selection and rendering primitives.

use super::*;

#[test]
fn test_enter_at_end_of_highlighted_file_no_trailing_newline() {
    // Enter at the end of a highlighted file with *no* trailing newline — the bug would clamp
    // the cursor to (line=0, col=0).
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
        // Repeated SelectTo at the drag endpoint (duplicate CursorMoved) must not collapse an
        // existing selection.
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
    // Regression for the Settings-page panic: `layout()` called `self.buffer.text()` (re-borrowing
    // the RefCell via `borrow()`) while the `borrow_buffer_mut()` RefMut was held, panicking on the
    // masked (password) path with "already mutably borrowed". The masked render path must derive
    // the text from the already-held RefMut.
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
    // Password fields are single-line: the masked dots must not wrap (matching the real single-line
    // layout) — this is the exact widget configuration that triggered the original panic.
    let buf = EditorBuffer::with_text("hunter2", None);
    let mbuffer = with_font_system(|font_sys| {
        let buffer = buf.borrow_buffer_mut();
        build_masked_render_buffer(font_sys, &buffer, true, 0.0, 0.0, 100.0, 30.0)
    });
    assert_eq!(buffer_text(&mbuffer), "•••••••");
}

#[test]
fn test_cursor_follows_focus_state() {
    let buf = EditorBuffer::with_text("", None);
    let field = EditorWidget::new(&buf).single_line(true).id("field");
    let state = EditorWidgetState::default();
    assert!(!field.should_draw_cursor(&state));
    let focused = EditorWidgetState {
        is_focused: true,
        ..EditorWidgetState::default()
    };
    assert!(field.should_draw_cursor(&focused));
    // Masked fields still show the caret when focused (the IME `is_active_surface` predicate would
    // suppress them, but the caret must not be).
    let masked = EditorWidget::new(&buf)
        .single_line(true)
        .masked(true)
        .id("pw");
    assert!(masked.should_draw_cursor(&focused));
    let blurred = EditorWidgetState {
        is_focused: true,
        is_window_focused: false,
        ..EditorWidgetState::default()
    };
    assert!(!field.should_draw_cursor(&blurred));
    let code = EditorWidget::new(&buf);
    assert!(code.should_draw_cursor(&EditorWidgetState::default()));
    assert!(
        !code
            .ignore_keyboard(true)
            .should_draw_cursor(&EditorWidgetState::default())
    );
    // A focus-less *non-code* field is not an active surface, so it must not blink its caret
    // either.
    assert!(
        !EditorWidget::new(&buf)
            .code_mode(false)
            .should_draw_cursor(&EditorWidgetState::default())
    );
}

#[test]
fn mouse_interaction_gated_on_cursor_bounds() {
    // Regression for modal click-outside-to-close: the editor must report `Text` only while the
    // cursor is over its own bounds. Reporting it unconditionally makes iced `Stack` levitate the
    // cursor over a modal's backdrop `mouse_area`, which then bails on the Levitating cursor and
    // never delivers the click.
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
