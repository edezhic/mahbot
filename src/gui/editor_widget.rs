//! A [`cosmic_text::Buffer`]-backed text buffer with cursor and selection tracking, plus the iced
//! widget that renders and edits it; shared by every GUI text surface.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};

use cosmic_text::Scroll;
use iced::Color;
use iced::advanced::graphics::text::cosmic_text;
use iced::advanced::input_method;
use iced::mouse::ScrollDelta;

use super::highlight::{self, FileHighlights, HighlightLanguage};
use super::text_rendering::{
    GUTTER_FONT_SIZE, byte_line_and_start, compute_total_height, cursor_to_buffer_coords,
    draw_background, draw_buffer_text, draw_run_highlights, fill_rich_spans, font_metrics,
    gutter_clip_rect, iced_color_to_cosmic, reshape_and_shape, text_area_rect, with_font_system,
};
use crate::util::UnwrapPoison;
use crate::util::is_word_char;

const PAGE_SCROLL_LINES: usize = 40;

/// Vertical overflow below this is not scrollable: layout arithmetic on an exactly fitting box
/// leaves a fraction of a pixel behind.
const MIN_SCROLL_OVERFLOW: f32 = 0.5;

#[derive(Debug, Clone)]
pub struct CursorState {
    pub line: usize,
    pub column: usize,
    pub selection: Option<Box<CursorState>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CursorMove {
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    WordLeft,
    WordRight,
    DocStart,
    DocEnd,
    PageUp,
    PageDown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnterBehavior {
    Submit,
    Newline,
}

#[derive(Debug, Clone)]
pub enum EditorAction {
    Insert(char),
    Enter,
    /// Submit the field (bare Enter in submit mode); not an edit action.
    Submit,
    Backspace,
    Delete,
    Paste(String),
    /// A paste with attachments enabled; `refused` names what could not attach. Not an edit action.
    PasteAttachments {
        attachments: Vec<super::attachment::Attachment>,
        refused: Vec<String>,
    },
    MoveTo {
        line: usize,
        col: usize,
    },
    SelectTo {
        line: usize,
        col: usize,
    },
    Move {
        direction: CursorMove,
        select: bool,
    },
    DeleteWordBack,
    DeleteWordForward,
    SelectAll,
    SelectWordAt {
        line: usize,
        col: usize,
    },
    Indent,
    Unindent,
    ToggleLineComment,
    JumpToMatchingBracket,
    DeleteLine,
    DuplicateLine,
    MoveLineUp,
    MoveLineDown,
    /// Undo the last edit; handled by the parent's undo stack.
    Undo,
    /// Redo a previously undone edit; handled by the parent's undo stack.
    Redo,
    /// Single-line Tab: focus moves next; the page maps it to `focus_next()`.
    FocusNext,
    /// Single-line Shift+Tab: focus moves previous; the page maps it to `focus_previous()`.
    FocusPrevious,
}

impl EditorAction {
    #[must_use]
    pub const fn is_edit_action(&self) -> bool {
        matches!(
            self,
            Self::Insert(_)
                | Self::Enter
                | Self::Backspace
                | Self::Delete
                | Self::Paste(_)
                | Self::Indent
                | Self::Unindent
                | Self::DeleteWordBack
                | Self::DeleteWordForward
                | Self::ToggleLineComment
                | Self::DeleteLine
                | Self::DuplicateLine
                | Self::MoveLineUp
                | Self::MoveLineDown
        )
    }

    /// [`is_edit_action`](Self::is_edit_action) plus undo/redo, which restore prior text.
    #[must_use]
    pub const fn changes_text(&self) -> bool {
        self.is_edit_action() || matches!(self, Self::Undo | Self::Redo)
    }

    #[must_use]
    const fn is_cursor_movement(&self) -> bool {
        matches!(
            self,
            Self::Move { .. }
                | Self::SelectWordAt { .. }
                | Self::JumpToMatchingBracket
                | Self::MoveLineUp
                | Self::MoveLineDown
        )
    }
}

/// Manual cursor and selection tracking over [`cosmic_text::Buffer`], mutable through `&self`
/// (interior mutability) so it works throughout Iced's widget tree.
pub struct EditorBuffer {
    buffer: RefCell<cosmic_text::Buffer>,
    cursor_line: Cell<usize>,
    cursor_col: Cell<usize>,
    sel_line: Cell<usize>,
    sel_col: Cell<usize>,
    has_selection: Cell<bool>,
    /// Syntax-highlighting language; applied when text is within `MAX_HIGHLIGHT_SIZE`.
    language: Option<HighlightLanguage>,
    /// File extension for fallback comment-prefix lookup when `language` has no line syntax.
    file_extension: RefCell<Option<String>>,
    /// Single-line field: `\n`/`\r` are never inserted and Enter becomes submit/no-op.
    single_line: Cell<bool>,
}

/// Strip `\n`/`\r` from `text` for single-line mode.
fn sanitize_single_line(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains('\n') || text.contains('\r') {
        std::borrow::Cow::Owned(text.chars().filter(|c| !matches!(c, '\n' | '\r')).collect())
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

fn mask_text(text: &str) -> String {
    text.chars()
        .map(|c| if matches!(c, '\n' | '\r') { c } else { '•' })
        .collect()
}

/// A masked (all-`•`) render buffer preserving the character count and line structure, so the dots
/// align 1:1 with the real buffer. It takes a `&cosmic_text::Buffer` so it can never re-borrow the
/// `RefCell`.
fn build_masked_render_buffer(
    font_sys: &mut cosmic_text::FontSystem,
    source: &cosmic_text::Buffer,
    single_line: bool,
    scroll_y: f32,
    scroll_x: f32,
    text_area_width: f32,
    text_area_height: f32,
) -> cosmic_text::Buffer {
    let masked_text = mask_text(&buffer_text(source));
    let mut mbuffer = cosmic_text::Buffer::new(font_sys, font_metrics());
    EditorBuffer::set_buffer_text_highlighted(&mut mbuffer, font_sys, &masked_text, None);
    if single_line {
        mbuffer.set_wrap(font_sys, cosmic_text::Wrap::None);
    }
    reshape_and_shape(
        &mut mbuffer,
        font_sys,
        Some(scroll_y),
        scroll_x,
        text_area_width,
        text_area_height,
    );
    mbuffer
}

impl EditorBuffer {
    /// Tree-sitter highlighting when `language` is set and the text fits; else default attributes.
    #[must_use]
    pub fn with_text(text: &str, language: Option<HighlightLanguage>) -> Self {
        let buffer = with_font_system(|font_sys| {
            let mut buffer = cosmic_text::Buffer::new(font_sys, font_metrics());
            Self::set_buffer_text_highlighted(&mut buffer, font_sys, text, language);
            buffer
        });
        Self {
            buffer: RefCell::new(buffer),
            cursor_line: Cell::new(0),
            cursor_col: Cell::new(0),
            sel_line: Cell::new(0),
            sel_col: Cell::new(0),
            has_selection: Cell::new(false),
            language,
            file_extension: RefCell::new(None),
            single_line: Cell::new(false),
        }
    }

    pub fn from_file(text: &str, path: impl AsRef<std::path::Path>) -> Self {
        let path_ref = path.as_ref();
        let language = path_ref.to_str().and_then(HighlightLanguage::from_path);
        let content = Self::with_text(text, language);
        content.set_file_extension(path_ref.extension().and_then(|e| e.to_str()));
        content.set_single_line(false);
        content
    }

    /// Set the file extension (without the dot) for fallback comment-prefix lookup.
    fn set_file_extension(&self, ext: Option<&str>) {
        *self.file_extension.borrow_mut() = ext.map(String::from);
    }

    #[must_use]
    fn file_extension(&self) -> Option<String> {
        self.file_extension.borrow().clone()
    }

    pub fn text(&self) -> String {
        buffer_text(&self.buffer.borrow())
    }

    pub fn set_text(&self, text: &str) {
        let text = if self.single_line.get() {
            sanitize_single_line(text).to_string()
        } else {
            text.to_string()
        };
        let language = self.language;
        with_font_system(|font_sys| {
            let mut buffer = self.buffer.borrow_mut();
            Self::set_buffer_text_highlighted(&mut buffer, font_sys, &text, language);
        });
        self.cursor_line.set(0);
        self.cursor_col.set(0);
        self.sel_line.set(0);
        self.sel_col.set(0);
        self.has_selection.set(false);
    }

    pub fn clear(&self) {
        self.set_text("");
    }

    #[must_use]
    fn is_empty(&self) -> bool {
        self.buffer
            .borrow()
            .lines
            .iter()
            .all(|line| line.text().is_empty())
    }

    /// Single-line mode: existing newlines are stripped and later insertions filtered.
    pub fn set_single_line(&self, single_line: bool) {
        if self.single_line.get() == single_line {
            return;
        }
        self.single_line.set(single_line);
        if single_line {
            let text = self.text();
            if text.contains('\n') || text.contains('\r') {
                self.set_text(&text);
            }
        }
    }

    fn line_count(&self) -> usize {
        self.buffer.borrow().lines.len()
    }

    fn line_char_len(&self, line: usize) -> usize {
        self.buffer
            .borrow()
            .lines
            .get(line)
            .map_or(0, |l| l.text().chars().count())
    }

    pub fn cursor(&self) -> CursorState {
        let has_real_selection = self.has_selection.get()
            && (self.sel_line.get() != self.cursor_line.get()
                || self.sel_col.get() != self.cursor_col.get());
        let selection = if has_real_selection {
            Some(Box::new(CursorState {
                line: self.sel_line.get(),
                column: self.sel_col.get(),
                selection: None,
            }))
        } else {
            None
        };
        CursorState {
            line: self.cursor_line.get(),
            column: self.cursor_col.get(),
            selection,
        }
    }

    pub fn move_to(&self, line: usize, col: usize) {
        self.set_cursor_pos(line, col);
        self.has_selection.set(false);
    }

    fn set_cursor_pos(&self, line: usize, col: usize) {
        let max_line = self.line_count().saturating_sub(1);
        let line = line.min(max_line);
        let col = self.clamp_col_to_line(line, col);
        self.cursor_line.set(line);
        self.cursor_col.set(col);
    }

    pub fn selection(&self) -> Option<String> {
        if !self.has_selection.get() {
            return None;
        }
        let (start_line, start_col, end_line, end_col) = self.selection_range();
        let text_buf = self.text();
        let start_offset = line_col_to_byte_offset(&text_buf, start_line, start_col);
        let end_offset = line_col_to_byte_offset(&text_buf, end_line, end_col);
        match start_offset.cmp(&end_offset) {
            std::cmp::Ordering::Less => Some(text_buf[start_offset..end_offset].to_string()),
            std::cmp::Ordering::Greater => Some(text_buf[end_offset..start_offset].to_string()),
            std::cmp::Ordering::Equal => None,
        }
    }

    fn select_all(&self) {
        let line_count = self.line_count();
        if line_count == 0 {
            return;
        }
        let last_line = line_count - 1;
        let last_line_len = self.line_char_len(last_line);
        self.cursor_line.set(last_line);
        self.cursor_col.set(last_line_len);
        self.sel_line.set(0);
        self.sel_col.set(0);
        self.has_selection.set(true);
    }

    pub fn perform_action(&self, action: EditorAction) {
        match action {
            EditorAction::Insert(c) => self.do_insert(c),
            EditorAction::Enter => self.do_enter(),
            EditorAction::Submit
            | EditorAction::Undo
            | EditorAction::Redo
            | EditorAction::FocusNext
            | EditorAction::FocusPrevious
            | EditorAction::PasteAttachments { .. } => {
                // Submit belongs to the parent; Undo/Redo to `common::apply_editor_action`; focus
                // actions never touch the buffer; pasted attachments belong to the page.
            }
            EditorAction::Backspace => self.do_backspace(),
            EditorAction::Delete => self.do_delete(),
            EditorAction::Paste(s) => self.do_paste(&s),
            EditorAction::MoveTo { line, col } => self.move_to(line, col),
            EditorAction::SelectTo { line, col } => {
                if !self.has_selection.get() {
                    self.sel_line.set(self.cursor_line.get());
                    self.sel_col.set(self.cursor_col.get());
                }
                let max_line = self.line_count().saturating_sub(1);
                let line = line.min(max_line);
                let col = self.clamp_col_to_line(line, col);
                if line == self.cursor_line.get() && col == self.cursor_col.get() {
                    // A duplicate SelectTo at the current endpoint must not clear a real selection.
                    if self.has_selection.get()
                        && (self.sel_line.get() != self.cursor_line.get()
                            || self.sel_col.get() != self.cursor_col.get())
                    {
                        return;
                    }
                    self.has_selection.set(false);
                    return;
                }
                self.cursor_line.set(line);
                self.cursor_col.set(col);
                self.has_selection.set(true);
                self.normalize_selection();
            }
            EditorAction::SelectAll => self.select_all(),
            EditorAction::SelectWordAt { line, col } => {
                let text_buf = self.text();
                let byte_offset = line_col_to_byte_offset(&text_buf, line, col);
                let (word_start, word_end) = word_bounds_at(&text_buf, byte_offset);
                if word_start == word_end {
                    self.move_to(line, col);
                } else {
                    let (anchor_line, anchor_col) = byte_offset_to_line_col(&text_buf, word_start);
                    let (cursor_line, cursor_col) = byte_offset_to_line_col(&text_buf, word_end);
                    self.sel_line.set(anchor_line);
                    self.sel_col.set(anchor_col);
                    self.cursor_line.set(cursor_line);
                    self.cursor_col.set(cursor_col);
                    self.has_selection.set(true);
                    self.normalize_selection();
                }
            }
            EditorAction::Indent => self.do_indent(),
            EditorAction::Unindent => self.do_unindent(),
            EditorAction::Move { direction, select } => match direction {
                CursorMove::Left => self.do_move_left(select),
                CursorMove::Right => self.do_move_right(select),
                CursorMove::Up => self.do_move_up(select),
                CursorMove::Down => self.do_move_down(select),
                CursorMove::Home => self.do_move_home(select),
                CursorMove::End => self.do_move_end(select),
                CursorMove::WordLeft => self.do_move_word_left(select),
                CursorMove::WordRight => self.do_move_word_right(select),
                CursorMove::DocStart => self.do_move_doc_start(select),
                CursorMove::DocEnd => self.do_move_doc_end(select),
                CursorMove::PageUp => self.do_move_page_up(select),
                CursorMove::PageDown => self.do_move_page_down(select),
            },
            EditorAction::DeleteWordBack => self.do_delete_word_back(),
            EditorAction::DeleteWordForward => self.do_delete_word_forward(),
            EditorAction::ToggleLineComment => self.do_toggle_line_comment(),
            EditorAction::JumpToMatchingBracket => self.do_jump_to_matching_bracket(),
            EditorAction::DeleteLine => self.do_delete_line(),
            EditorAction::DuplicateLine => self.do_duplicate_line(),
            EditorAction::MoveLineUp => self.do_move_line(true),
            EditorAction::MoveLineDown => self.do_move_line(false),
        }
    }

    fn borrow_buffer(&self) -> std::cell::Ref<'_, cosmic_text::Buffer> {
        self.buffer.borrow()
    }

    fn borrow_buffer_mut(&self) -> std::cell::RefMut<'_, cosmic_text::Buffer> {
        self.buffer.borrow_mut()
    }

    fn clamp_col_to_line(&self, line: usize, col: usize) -> usize {
        self.line_char_len(line).min(col)
    }

    fn set_buffer_text_highlighted(
        buffer: &mut cosmic_text::Buffer,
        font_sys: &mut cosmic_text::FontSystem,
        text: &str,
        language: Option<HighlightLanguage>,
    ) {
        if let Some(lang) = language {
            if let Some(highlights) = highlight::parse_highlights(text, lang) {
                let base_attrs =
                    cosmic_text::Attrs::new().family(cosmic_text::Family::Name("JetBrains Mono"));
                let spans = build_rich_spans(text, &highlights, &base_attrs);
                buffer.set_rich_text(
                    font_sys,
                    spans,
                    &base_attrs,
                    cosmic_text::Shaping::Advanced,
                    None,
                );
                // `set_rich_text` appends no empty line for a trailing newline, which would make
                // Enter at end-of-file insert *before* the last line; mirror `set_text`.
                if text.ends_with('\n')
                    && buffer
                        .lines
                        .last()
                        .is_some_and(|l| l.ending() != cosmic_text::LineEnding::None)
                {
                    buffer.lines.push(cosmic_text::BufferLine::new(
                        "",
                        cosmic_text::LineEnding::None,
                        cosmic_text::AttrsList::new(&base_attrs),
                        cosmic_text::Shaping::Advanced,
                    ));
                }
                return;
            }
        }
        buffer.set_text(
            font_sys,
            text,
            &cosmic_text::Attrs::new().family(cosmic_text::Family::Name("JetBrains Mono")),
            cosmic_text::Shaping::Advanced,
            None,
        );
    }

    const fn selection_range(&self) -> (usize, usize, usize, usize) {
        let cl = self.cursor_line.get();
        let cc = self.cursor_col.get();
        let sl = self.sel_line.get();
        let sc = self.sel_col.get();
        if cl < sl || (cl == sl && cc < sc) {
            (cl, cc, sl, sc)
        } else {
            (sl, sc, cl, cc)
        }
    }

    /// Clamp the selection to valid line boundaries; `None` when the start line is past the end.
    fn clamped_selection_range(&self) -> Option<(usize, usize, usize, usize)> {
        let (sl, sc, el, ec) = self.selection_range();
        let line_count = self.line_count();
        if sl >= line_count {
            return None;
        }
        let el = el.min(line_count.saturating_sub(1));
        Some((sl, sc, el, ec))
    }

    /// `(start_line, end_line)`, or the cursor line when there is no selection; `None` when empty.
    fn selected_line_range(&self) -> Option<(usize, usize)> {
        if self.line_count() == 0 {
            return None;
        }

        if self.has_selection.get() {
            let (sl, _sc, el, _ec) = self.clamped_selection_range()?;
            Some((sl, el))
        } else {
            let line = self.cursor_line.get();
            Some((line, line))
        }
    }

    /// Delete the selection and return the removed byte range; `None` with no selection.
    fn delete_selection_get_range(&self) -> Option<(usize, usize)> {
        if !self.has_selection.get() {
            return None;
        }
        let text_buf = self.text();
        let (sl, sc, el, ec) = self.selection_range();
        let start_off = line_col_to_byte_offset(&text_buf, sl, sc);
        let end_off = line_col_to_byte_offset(&text_buf, el, ec);
        self.has_selection.set(false);
        self.cursor_line.set(sl);
        self.cursor_col.set(sc);
        Some((start_off, end_off))
    }

    fn delete_if_selected(&self) -> bool {
        if let Some((start, end)) = self.delete_selection_get_range() {
            self.edit_text(|text| {
                let mut new_text = text.to_string();
                new_text.replace_range(start..end, "");
                let (line, col) = byte_offset_to_line_col(&new_text, start);
                (new_text, Some((line, col)))
            });
            true
        } else {
            false
        }
    }

    /// Apply an edit replacing a byte range; the closure may return a new `(line, col)` cursor.
    fn edit_text(&self, f: impl FnOnce(&str) -> (String, Option<(usize, usize)>)) {
        let text_buf = self.text();
        let (new_text, new_cursor) = f(&text_buf);
        if new_text == text_buf {
            return;
        }
        // set_rich_text may reshape the buffer internals, so save and restore the cursor.
        let saved_line = self.cursor_line.get();
        let saved_col = self.cursor_col.get();
        let saved_has_sel = self.has_selection.get();
        let saved_sel_line = self.sel_line.get();
        let saved_sel_col = self.sel_col.get();

        let language = self.language;
        with_font_system(|font_sys| {
            let mut buffer = self.buffer.borrow_mut();
            Self::set_buffer_text_highlighted(&mut buffer, font_sys, &new_text, language);
        });

        self.cursor_line.set(saved_line);
        self.cursor_col.set(saved_col);
        self.has_selection.set(saved_has_sel);
        self.sel_line.set(saved_sel_line);
        self.sel_col.set(saved_sel_col);

        if let Some((line, col)) = new_cursor {
            let max_line = self.line_count().saturating_sub(1);
            let line = line.min(max_line);
            let col = self.clamp_col_to_line(line, col);
            self.cursor_line.set(line);
            self.cursor_col.set(col);
            self.has_selection.set(false);
        }
    }

    fn do_insert(&self, c: char) {
        if self.single_line.get() && matches!(c, '\n' | '\r') {
            return;
        }
        let sel_range = self.delete_selection_get_range();
        self.edit_text(|text| {
            let mut new_text = text.to_string();
            if let Some((start, end)) = sel_range {
                new_text.replace_range(start..end, &c.to_string());
            } else {
                let offset =
                    line_col_to_byte_offset(text, self.cursor_line.get(), self.cursor_col.get());
                new_text.insert(offset, c);
            }
            let (new_line, new_col) = if c == '\n' {
                (self.cursor_line.get() + 1, 0)
            } else {
                (self.cursor_line.get(), self.cursor_col.get() + 1)
            };
            (new_text, Some((new_line, new_col)))
        });
    }

    /// Insert a newline at the cursor, preserving the leading whitespace. No-op in single-line
    /// mode.
    fn do_enter(&self) {
        if self.single_line.get() {
            return;
        }
        let sel_range = self.delete_selection_get_range();

        let current_line = self.cursor_line.get();
        let leading_ws = self
            .buffer
            .borrow()
            .lines
            .get(current_line)
            .map(|l| {
                let line_text = l.text();
                let ws_len = line_text
                    .chars()
                    .take_while(|c| *c == ' ' || *c == '\t')
                    .count();
                line_text[..ws_len].to_string()
            })
            .unwrap_or_default();

        let ws_len = leading_ws.chars().count();
        self.edit_text(|text| {
            let mut new_text = text.to_string();
            if let Some((start, end)) = sel_range {
                new_text.replace_range(start..end, &format!("\n{leading_ws}"));
            } else {
                let offset = line_col_to_byte_offset(text, current_line, self.cursor_col.get());
                new_text.insert_str(offset, &format!("\n{leading_ws}"));
            }
            (new_text, Some((current_line + 1, ws_len)))
        });
    }

    fn do_backspace(&self) {
        if self.delete_if_selected() {
            return;
        }

        let (cl, cc) = (self.cursor_line.get(), self.cursor_col.get());
        if cl == 0 && cc == 0 {
            return; // Nothing to delete
        }
        self.edit_text(|text| {
            let offset = line_col_to_byte_offset(text, cl, cc);
            if offset == 0 {
                return (text.to_string(), None);
            }
            let prev_boundary = text.floor_char_boundary(offset.saturating_sub(1));
            let deleted = &text[prev_boundary..offset];
            let mut new_text = text.to_string();
            new_text.replace_range(prev_boundary..offset, "");

            let (new_line, new_col) = if deleted == "\n" {
                let new_cl = cl.saturating_sub(1);
                let prev_line_text = self.line_char_len(new_cl);
                (new_cl, prev_line_text)
            } else {
                (cl, cc.saturating_sub(1))
            };
            (new_text, Some((new_line, new_col)))
        });
    }

    fn do_delete(&self) {
        if self.delete_if_selected() {
            return;
        }

        let (cl, cc) = (self.cursor_line.get(), self.cursor_col.get());
        self.edit_text(|text| {
            let offset = line_col_to_byte_offset(text, cl, cc);
            if offset >= text.len() {
                return (text.to_string(), None);
            }
            let next_boundary = text[offset..]
                .chars()
                .next()
                .map_or(offset, |c| offset + c.len_utf8());
            let mut new_text = text.to_string();
            new_text.replace_range(offset..next_boundary, "");
            (new_text, None) // cursor stays the same
        });
    }

    fn do_paste(&self, s: &str) {
        let s = if self.single_line.get() {
            sanitize_single_line(s).into_owned()
        } else {
            s.to_string()
        };
        let sel_range = self.delete_selection_get_range();
        self.edit_text(move |text| {
            let mut new_text = text.to_string();
            let new_offset = if let Some((start, end)) = sel_range {
                new_text.replace_range(start..end, &s);
                start + s.len()
            } else {
                let offset =
                    line_col_to_byte_offset(text, self.cursor_line.get(), self.cursor_col.get());
                new_text.insert_str(offset, &s);
                offset + s.len()
            };
            let (line, col) = byte_offset_to_line_col(&new_text, new_offset);
            (new_text, Some((line, col)))
        });
    }

    fn do_indent(&self) {
        if self.has_selection.get() {
            let Some((sl, _sc, el, _ec)) = self.clamped_selection_range() else {
                return;
            };

            self.edit_text(|text| {
                let mut new_text = text.to_string();
                for line_idx in sl..=el {
                    let offset = line_col_to_byte_offset(&new_text, line_idx, 0);
                    new_text.insert(offset, '\t');
                }
                (new_text, None)
            });

            let cl = self.cursor_line.get();
            let cc = self.cursor_col.get();
            if (sl..=el).contains(&cl) && cc > 0 {
                self.cursor_col.set(cc + 1);
            }
            if self.has_selection.get() {
                let anchor_line = self.sel_line.get();
                let anchor_col = self.sel_col.get();
                if (sl..=el).contains(&anchor_line) && anchor_col > 0 {
                    self.sel_col.set(anchor_col + 1);
                }
            }
        } else {
            let offset = line_col_to_byte_offset(
                &self.text(),
                self.cursor_line.get(),
                self.cursor_col.get(),
            );
            self.edit_text(|text| {
                let mut new_text = text.to_string();
                new_text.insert(offset, '\t');
                (
                    new_text,
                    Some((self.cursor_line.get(), self.cursor_col.get() + 1)),
                )
            });
        }
    }

    /// Remove leading whitespace from the current line, or outdent every selected line.
    fn do_unindent(&self) {
        if self.has_selection.get() {
            let Some((sl, _sc, el, _ec)) = self.clamped_selection_range() else {
                return;
            };

            let mut modified_lines: Vec<usize> = Vec::new();
            self.edit_text(|text| {
                let mut new_text = text.to_string();

                // Bottom-up, so byte offsets of earlier lines stay valid.
                for line_idx in (sl..=el).rev() {
                    let line_text = new_text.lines().nth(line_idx).unwrap_or("").to_string();
                    let leading_count = line_text
                        .chars()
                        .take_while(|c| *c == ' ' || *c == '\t')
                        .count();
                    if leading_count == 0 {
                        continue;
                    }
                    modified_lines.push(line_idx);
                    let remove_count = 1.min(leading_count);
                    let remove_bytes = line_text[..remove_count].len();
                    let line_start = line_col_to_byte_offset(&new_text, line_idx, 0);
                    new_text.replace_range(line_start..line_start + remove_bytes, "");
                }

                (new_text, None)
            });

            let adjust_col = |line: usize, col: usize| {
                if modified_lines.contains(&line) && col > 0 {
                    col - 1
                } else {
                    col
                }
            };
            let cl = self.cursor_line.get();
            self.cursor_col.set(adjust_col(cl, self.cursor_col.get()));
            if self.has_selection.get() {
                let anchor_line = self.sel_line.get();
                self.sel_col
                    .set(adjust_col(anchor_line, self.sel_col.get()));
            }
        } else {
            let cl = self.cursor_line.get();
            let line_text = self
                .buffer
                .borrow()
                .lines
                .get(cl)
                .map(|l| l.text().to_string())
                .unwrap_or_default();

            let leading_spaces = line_text
                .chars()
                .take_while(|c| *c == ' ' || *c == '\t')
                .count();
            if leading_spaces == 0 {
                return;
            }

            let remove_count = 1.min(leading_spaces);
            let remove_bytes = line_text[..remove_count].len();

            self.edit_text(|text| {
                let mut new_text = text.to_string();
                let line_start = line_col_to_byte_offset(text, cl, 0);
                new_text.replace_range(line_start..line_start + remove_bytes, "");
                let new_col = self.cursor_col.get().saturating_sub(1);
                (new_text, Some((cl, new_col)))
            });
        }
    }

    /// With `extend_selection` the current position becomes the anchor; `compute` returns the
    /// target `(line, col)` or `None` to abort.
    fn with_cursor_movement(
        &self,
        extend_selection: bool,
        compute: impl FnOnce() -> Option<(usize, usize)>,
    ) {
        if extend_selection {
            let anchor = (self.cursor_line.get(), self.cursor_col.get());
            if let Some((line, col)) = compute() {
                if !self.has_selection.get() {
                    self.sel_line.set(anchor.0);
                    self.sel_col.set(anchor.1);
                    self.has_selection.set(true);
                }
                self.set_cursor_pos(line, col);
                self.normalize_selection();
            }
        } else if let Some((line, col)) = compute() {
            self.move_to(line, col);
        }
    }

    fn do_move_left(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let (line, col) = (self.cursor_line.get(), self.cursor_col.get());
            if col > 0 {
                Some((line, col - 1))
            } else if line > 0 {
                let prev_line = line - 1;
                let prev_len = self.line_char_len(prev_line);
                Some((prev_line, prev_len))
            } else {
                None
            }
        });
    }

    fn do_move_right(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let (line, col) = (self.cursor_line.get(), self.cursor_col.get());
            let max_line = self.line_count().saturating_sub(1);
            let line_len = self.line_char_len(line);
            if col < line_len {
                Some((line, col + 1))
            } else if line < max_line {
                Some((line + 1, 0))
            } else {
                None
            }
        });
    }

    fn do_move_up(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let (line, col) = (self.cursor_line.get(), self.cursor_col.get());
            if line > 0 {
                Some((line - 1, col))
            } else {
                None
            }
        });
    }

    fn do_move_down(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let (line, col) = (self.cursor_line.get(), self.cursor_col.get());
            let max_line = self.line_count().saturating_sub(1);
            if line < max_line {
                Some((line + 1, col))
            } else {
                None
            }
        });
    }

    fn do_move_home(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let line = self.cursor_line.get();
            Some((line, 0))
        });
    }

    fn do_move_end(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let line = self.cursor_line.get();
            let line_len = self.line_char_len(line);
            Some((line, line_len))
        });
    }

    fn do_move_word_left(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let text = self.text();
            let offset =
                line_col_to_byte_offset(&text, self.cursor_line.get(), self.cursor_col.get());
            if offset == 0 {
                None
            } else {
                Some(byte_offset_to_line_col(
                    &text,
                    find_word_start(&text, offset),
                ))
            }
        });
    }

    fn do_move_word_right(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let text = self.text();
            let offset =
                line_col_to_byte_offset(&text, self.cursor_line.get(), self.cursor_col.get());
            if offset >= text.len() {
                None
            } else {
                Some(byte_offset_to_line_col(&text, find_word_end(&text, offset)))
            }
        });
    }

    fn do_move_doc_start(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || Some((0, 0)));
    }

    fn do_move_doc_end(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let max_line = self.line_count().saturating_sub(1);
            let line_len = self.line_char_len(max_line);
            Some((max_line, line_len))
        });
    }

    fn do_move_page_up(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let line = self.cursor_line.get();
            let col = self.cursor_col.get();
            let page_lines = PAGE_SCROLL_LINES;
            Some((line.saturating_sub(page_lines), col))
        });
    }

    fn do_move_page_down(&self, extend_selection: bool) {
        self.with_cursor_movement(extend_selection, || {
            let line = self.cursor_line.get();
            let max_line = self.line_count().saturating_sub(1);
            let col = self.cursor_col.get();
            let page_lines = PAGE_SCROLL_LINES;
            Some((line.saturating_add(page_lines).min(max_line), col))
        });
    }

    fn normalize_selection(&self) {
        if self.has_selection.get()
            && self.sel_line.get() == self.cursor_line.get()
            && self.sel_col.get() == self.cursor_col.get()
        {
            self.has_selection.set(false);
        }
    }

    fn do_delete_word_back(&self) {
        if self.delete_if_selected() {
            return;
        }

        // At the document start there is nothing to delete; checking the position avoids
        // allocating `self.text()`.
        if self.cursor_line.get() == 0 && self.cursor_col.get() == 0 {
            return;
        }

        let (cl, cc) = (self.cursor_line.get(), self.cursor_col.get());
        self.edit_text(|text| {
            let offset = line_col_to_byte_offset(text, cl, cc);
            let word_start = find_word_start(text, offset);
            let mut new_text = text.to_string();
            new_text.replace_range(word_start..offset, "");
            let (line, col) = byte_offset_to_line_col(&new_text, word_start);
            (new_text, Some((line, col)))
        });
    }

    fn do_delete_word_forward(&self) {
        if self.delete_if_selected() {
            return;
        }

        let (cl, cc) = (self.cursor_line.get(), self.cursor_col.get());
        self.edit_text(|text| {
            let offset = line_col_to_byte_offset(text, cl, cc);
            if offset >= text.len() {
                return (text.to_string(), None);
            }
            let word_end = find_word_end(text, offset);
            let mut new_text = text.to_string();
            new_text.replace_range(offset..word_end, "");
            (new_text, None)
        });
    }

    /// Comments every line the selection touches with the language's prefix; indentation is kept.
    fn do_toggle_line_comment(&self) {
        let ext = self.file_extension();
        let Some(prefix) = line_comment_prefix(self.language, ext.as_deref()) else {
            return; // No comment syntax for this language.
        };

        let Some((start_line, end_line)) = self.selected_line_range() else {
            return;
        };

        let text = self.text();
        let mut replacements: Vec<(usize, usize, String)> = Vec::new();
        let mut first_toggled_col = None;

        for line_idx in start_line..=end_line {
            let Some((ls, le)) = line_byte_range(&text, line_idx) else {
                continue;
            };
            let line_slice = &text[ls..le];
            let (body, ending) = split_line_body_and_ending(line_slice);
            let trimmed = body.trim_start();
            let leading_ws_len = body.len() - trimmed.len();
            let leading_ws = &body[..leading_ws_len];

            let (new_body, toggled_col) = if let Some(stripped) = trimmed.strip_prefix(prefix) {
                let after_comment = stripped.strip_prefix(' ').unwrap_or(stripped);
                (format!("{leading_ws}{after_comment}"), Some(leading_ws_len))
            } else {
                (
                    format!("{leading_ws}{prefix} {trimmed}"),
                    Some(leading_ws_len + prefix.len() + 1),
                )
            };

            if line_idx == start_line {
                first_toggled_col = toggled_col;
            }
            replacements.push((ls, le, format!("{new_body}{ending}")));
        }

        let target_line = start_line;
        let target_col = first_toggled_col.unwrap_or(0);

        self.edit_text(|text| {
            let mut new_text = text.to_string();
            for (ls, le, replacement) in replacements.into_iter().rev() {
                new_text.replace_range(ls..le, &replacement);
            }
            (new_text, Some((target_line, target_col)))
        });
    }

    fn do_jump_to_matching_bracket(&self) {
        let text = self.text();
        let (cl, cc) = (self.cursor_line.get(), self.cursor_col.get());
        if let Some(pair) = find_matching_bracket(&text, cl, cc) {
            // On the opening bracket jump to the close, on the closing one jump to the open.
            let ((ol, oc), (close_l, close_c)) = pair;
            let at_open = cl == ol && (cc == oc || cc == oc + 1);
            let at_close = cl == close_l && cc == close_c;

            if at_open {
                self.move_to(close_l, close_c);
            } else if at_close {
                self.move_to(ol, oc + 1);
            }
            // Otherwise jump to the end farther from the cursor.
            else {
                let open_dist = cl.abs_diff(ol) + cc.abs_diff(oc);
                let close_dist = cl.abs_diff(close_l) + cc.abs_diff(close_c);
                if open_dist <= close_dist {
                    self.move_to(close_l, close_c);
                } else {
                    self.move_to(ol, oc + 1);
                }
            }
        }
    }

    /// The cursor lands on the line that followed the deleted content, or the new last line.
    fn do_delete_line(&self) {
        let line_count = self.line_count();
        if line_count == 0 {
            return;
        }

        let Some((start_line, end_line)) = self.selected_line_range() else {
            return;
        };

        // Replace from the start of start_line to the start of the line after end_line.
        self.edit_text(|text| {
            let mut new_text = text.to_string();
            let start_off = line_col_to_byte_offset(text, start_line, 0);
            let end_off = if end_line + 1 < line_count {
                line_col_to_byte_offset(text, end_line + 1, 0)
            } else {
                text.len()
            };

            // On the last line, remove the preceding newline too to preserve file structure.
            let adjusted_end = if end_line + 1 >= line_count && start_line > 0 {
                let prev_line_end = line_col_to_byte_offset(text, start_line, 0).saturating_sub(1);
                if prev_line_end > 0
                    && text.as_bytes().get(prev_line_end) == Some(&b'\n')
                    && text.as_bytes().get(prev_line_end.saturating_sub(1)) == Some(&b'\r')
                {
                    start_off - 2
                } else if text.as_bytes().get(prev_line_end) == Some(&b'\n') {
                    start_off.saturating_sub(1)
                } else {
                    start_off
                }
            } else {
                start_off
            };

            if line_count == 1 {
                new_text.clear();
                return (new_text, Some((0, 0)));
            }

            new_text.replace_range(adjusted_end..end_off, "");

            let new_line_count = new_text.lines().count().max(1);
            let target_line = start_line.min(new_line_count.saturating_sub(1));
            (new_text, Some((target_line, 0)))
        });
    }

    /// The copy goes after the last selected line, cursor on the first duplicate.
    fn do_duplicate_line(&self) {
        let line_count = self.line_count();
        if line_count == 0 {
            return;
        }

        let Some((start_line, end_line)) = self.selected_line_range() else {
            return;
        };

        self.edit_text(|text| {
            let mut new_text = text.to_string();
            let line_ending = detect_line_ending(text).as_str();

            let duplicated: String = if end_line + 1 < line_count {
                let start_off = line_col_to_byte_offset(text, start_line, 0);
                let end_off = line_col_to_byte_offset(text, end_line + 1, 0);
                text[start_off..end_off].to_string()
            } else {
                let start_off = line_col_to_byte_offset(text, start_line, 0);
                let dup_text = text[start_off..].to_string();
                // Prepend a newline so the duplicate lands on a line of its own.
                if !text.ends_with(line_ending) {
                    format!("{line_ending}{dup_text}")
                } else {
                    dup_text
                }
            };

            let insert_off = if end_line + 1 < line_count {
                line_col_to_byte_offset(text, end_line + 1, 0)
            } else {
                text.len()
            };

            new_text.insert_str(insert_off, &duplicated);

            let target_line = end_line + 1;
            (new_text, Some((target_line, 0)))
        });
    }

    /// Move the current line (or selected lines) up or down by one; no-op at the boundaries.
    fn do_move_line(&self, up: bool) {
        let Some((start_line, end_line)) = self.selected_line_range() else {
            return;
        };
        self.edit_text(|text| match move_lines(text, start_line, end_line, up) {
            Some((new_text, cursor_line)) => (new_text, Some((cursor_line, 0))),
            None => (text.to_string(), None),
        });
    }
}

impl super::common::UndoableText for EditorBuffer {
    fn text(&self) -> String {
        EditorBuffer::text(self)
    }

    fn cursor(&self) -> CursorState {
        EditorBuffer::cursor(self)
    }

    fn set_text(&mut self, text: &str) {
        EditorBuffer::set_text(self, text);
    }

    fn move_to(&mut self, line: usize, col: usize) {
        EditorBuffer::move_to(self, line, col);
    }
}

/// Scan bound when finding matching brackets, so a large file cannot drop frames.
const BRACKET_SCAN_LIMIT: usize = 20_000;

/// The opening and closing bracket positions, as `(line, col)`.
pub type BracketPair = ((usize, usize), (usize, usize));

/// Checks the character *before* the cursor for `(`, `[`, `{` and the one *at* it for `)`, `]`,
/// `}`, scanning outward with a depth counter bounded by `BRACKET_SCAN_LIMIT`.
#[must_use]
pub fn find_matching_bracket(
    text: &str,
    cursor_line: usize,
    cursor_col: usize,
) -> Option<BracketPair> {
    let offset = line_col_to_byte_offset(text, cursor_line, cursor_col);
    let bytes = text.as_bytes();

    if offset > 0 {
        let c = bytes[offset - 1];
        let (open, close) = match c {
            b'(' => (b'(', b')'),
            b'[' => (b'[', b']'),
            b'{' => (b'{', b'}'),
            _ => (0, 0),
        };

        if open != 0 {
            let mut depth = 1u32;
            let search_end = (offset + BRACKET_SCAN_LIMIT).min(bytes.len());
            for (i, &b) in bytes[offset..search_end].iter().enumerate() {
                let abs_i = offset + i;
                if b == open {
                    depth += 1;
                } else if b == close {
                    depth -= 1;
                    if depth == 0 {
                        let (line, col) = byte_offset_to_line_col(text, abs_i);
                        return Some(((cursor_line, cursor_col.saturating_sub(1)), (line, col)));
                    }
                }
            }
            return None;
        }
    }

    if let Some(&c) = bytes.get(offset) {
        let (open, close) = match c {
            b')' => (b'(', b')'),
            b']' => (b'[', b']'),
            b'}' => (b'{', b'}'),
            _ => return None,
        };
        let mut depth = 1u32;
        let search_start = offset.saturating_sub(BRACKET_SCAN_LIMIT);
        for (rev_i, &b) in bytes[search_start..offset].iter().rev().enumerate() {
            let abs_i = offset - 1 - rev_i;
            if b == close {
                depth += 1;
            } else if b == open {
                depth -= 1;
                if depth == 0 {
                    let (line, col) = byte_offset_to_line_col(text, abs_i);
                    return Some(((line, col), (cursor_line, cursor_col)));
                }
            }
        }
    }

    None
}

/// `None` for languages with no standard line-comment syntax (JSON, HTML, Markdown) and unknown
/// languages with no extension hint.
#[must_use]
fn line_comment_prefix(lang: Option<HighlightLanguage>, ext: Option<&str>) -> Option<&'static str> {
    if let Some(lang) = lang {
        return match lang {
            HighlightLanguage::Rust
            | HighlightLanguage::JavaScript
            | HighlightLanguage::TypeScript
            | HighlightLanguage::TSX
            | HighlightLanguage::Go
            | HighlightLanguage::C
            | HighlightLanguage::Css => Some("//"),
            HighlightLanguage::Python
            | HighlightLanguage::Ruby
            | HighlightLanguage::Bash
            | HighlightLanguage::Toml => Some("#"),
            HighlightLanguage::Sql => Some("--"),
            HighlightLanguage::Json | HighlightLanguage::Html | HighlightLanguage::Markdown => {
                return None;
            }
        };
    }

    if let Some(ext) = ext {
        return match ext {
            "yaml" | "yml" | "dockerfile" | "makefile" | "mak" | "cmake" => Some("#"),
            _ => None,
        };
    }

    None
}

/// Covers every byte of `text` with no gaps; gaps between captures take the default colour, and the
/// spans borrow from `text`.
fn build_rich_spans<'a>(
    text: &'a str,
    highlights: &FileHighlights,
    base_attrs: &cosmic_text::Attrs<'a>,
) -> Vec<(&'a str, cosmic_text::Attrs<'a>)> {
    let mut spans = Vec::new();
    let mut byte_pos = 0usize;

    for line_spans in &highlights.spans {
        let line_start = byte_pos;
        let line_end = text[byte_pos..]
            .find('\n')
            .map_or(text.len(), |nl| byte_pos + nl + 1);

        for span in line_spans {
            let s = line_start + span.start;
            let e = (line_start + span.end).min(line_end);
            if e > s {
                let color = iced_color_to_cosmic(span.highlight_class.color());
                spans.push((s, e, base_attrs.clone().color(color)));
            }
        }

        byte_pos = line_end;
    }

    fill_rich_spans(text, spans, base_attrs)
}

/// Join a buffer's lines with newlines into full text.
fn buffer_text(buffer: &cosmic_text::Buffer) -> String {
    let mut result = String::with_capacity(buffer.lines.iter().map(|l| l.text().len() + 1).sum());
    for (i, line) in buffer.lines.iter().enumerate() {
        if i > 0 {
            result.push('\n');
        }
        result.push_str(line.text());
    }
    result
}

/// Convert a character-based `(line, column)` to a byte offset into `text`.
fn line_col_to_byte_offset(text: &str, line: usize, col: usize) -> usize {
    let mut current_line = 0;
    let mut byte_offset = 0;
    for c in text.chars() {
        if current_line == line {
            break;
        }
        if c == '\n' {
            current_line += 1;
        }
        byte_offset += c.len_utf8();
    }
    for (current_col, c) in text[byte_offset..].chars().enumerate() {
        if current_col == col || c == '\n' {
            break;
        }
        byte_offset += c.len_utf8();
    }
    byte_offset
}

fn line_byte_range(text: &str, line_idx: usize) -> Option<(usize, usize)> {
    if text.is_empty() {
        return (line_idx == 0).then_some((0, 0));
    }
    let mut current = 0usize;
    let mut start = 0usize;
    for (i, b) in text.bytes().enumerate() {
        if b == b'\n' {
            if current == line_idx {
                return Some((start, i + 1));
            }
            current += 1;
            start = i + 1;
        }
    }
    if current == line_idx {
        return Some((start, text.len()));
    }
    None
}

fn split_line_body_and_ending(line: &str) -> (&str, &str) {
    if let Some(body) = line.strip_suffix("\r\n") {
        (body, "\r\n")
    } else if let Some(body) = line.strip_suffix('\n') {
        (body, "\n")
    } else {
        (line, "")
    }
}

fn logical_lines(text: &str) -> Vec<(String, String)> {
    let mut lines = Vec::new();
    let mut idx = 0;
    while let Some((ls, le)) = line_byte_range(text, idx) {
        // The post-loop range is empty: the phantom line after a trailing newline. Excluding it
        // keeps a trailing newline from being treated as a movable empty line.
        if ls == le {
            break;
        }
        let (body, ending) = split_line_body_and_ending(&text[ls..le]);
        lines.push((body.to_string(), ending.to_string()));
        idx += 1;
    }
    if lines.is_empty() {
        lines.push((String::new(), String::new()));
    }
    lines
}

/// Move lines `start_line..=end_line` up or down by one, returning the new text and the target
/// cursor line; `None` when the move is a no-op (empty text, boundary, or trailing phantom line).
fn move_lines(text: &str, start_line: usize, end_line: usize, up: bool) -> Option<(String, usize)> {
    let mut lines = logical_lines(text);
    if start_line >= lines.len() {
        return None;
    }
    let end_line = end_line.min(lines.len() - 1);
    let (swap_line, insert_at) = if up {
        if start_line == 0 {
            return None;
        }
        let above = start_line - 1;
        (above, above)
    } else {
        if end_line + 1 >= lines.len() {
            return None;
        }
        (end_line + 1, start_line + 1)
    };
    if start_line == end_line {
        swap_lines_with_endings(&mut lines, start_line, swap_line);
    } else {
        let block: Vec<_> = lines.drain(start_line..=end_line).collect();
        lines.splice(insert_at..insert_at, block);
    }
    fix_line_endings(
        &mut lines,
        has_trailing_newline(text),
        detect_line_ending(text),
    );
    Some((reassemble_lines(&lines), insert_at))
}

fn reassemble_lines(lines: &[(String, String)]) -> String {
    let mut out = String::new();
    for (body, ending) in lines {
        out.push_str(body);
        out.push_str(ending);
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LineEnding {
    Lf,
    Crlf,
}

impl LineEnding {
    #[must_use]
    fn as_str(self) -> &'static str {
        match self {
            LineEnding::Lf => "\n",
            LineEnding::Crlf => "\r\n",
        }
    }
}

#[must_use]
fn has_trailing_newline(text: &str) -> bool {
    text.ends_with('\n')
}

/// Detect LF vs CRLF by scanning the first 64 KiB.
#[must_use]
pub(crate) fn detect_line_ending(text: &str) -> LineEnding {
    let bytes = text.as_bytes();
    let limit = bytes.len().min(65536);
    let has_crlf = bytes[..limit].windows(2).any(|w| w == b"\r\n");
    if has_crlf {
        LineEnding::Crlf
    } else {
        LineEnding::Lf
    }
}

fn swap_lines_with_endings(lines: &mut [(String, String)], i: usize, j: usize) {
    let end_i = lines[i].1.clone();
    let end_j = lines[j].1.clone();
    lines.swap(i, j);
    lines[i].1 = end_i;
    lines[j].1 = end_j;
}

fn fix_line_endings(
    lines: &mut [(String, String)],
    had_trailing: bool,
    default_ending: LineEnding,
) {
    if lines.is_empty() {
        return;
    }
    let default_str = default_ending.as_str();
    let last_idx = lines.len() - 1;
    for line in &mut lines[..last_idx] {
        if line.1.is_empty() {
            line.1 = default_str.to_string();
        }
    }
    if had_trailing {
        if lines[last_idx].1.is_empty() {
            lines[last_idx].1 = default_str.to_string();
        }
    } else {
        lines[last_idx].1.clear();
    }
}

/// Convert a byte offset into a `(line, column)`, the column character-based.
pub(crate) fn byte_offset_to_line_col(text: &str, offset: usize) -> (usize, usize) {
    let offset = offset.min(text.len());
    let (line, line_start) = byte_line_and_start(text, offset);
    (line, text[line_start..offset].chars().count())
}

/// Convert a character-based column to a byte offset in that line (for `cosmic_text::Cursor`).
fn char_col_to_byte_offset_in_line(line_text: &str, char_col: usize) -> usize {
    line_text.chars().take(char_col).map(char::len_utf8).sum()
}

fn byte_col_to_char_col_in_line(line_text: &str, byte_col: usize) -> usize {
    line_text[..byte_col.min(line_text.len())].chars().count()
}

/// Byte range of the character at `char_col`, empty at the line end past EOF.
fn char_col_to_byte_range_in_line(line_text: &str, char_col: usize) -> (usize, usize) {
    let start = char_col_to_byte_offset_in_line(line_text, char_col);
    let end = line_text[start..]
        .chars()
        .next()
        .map_or(start, |c| start + c.len_utf8());
    (start, end)
}

fn find_word_start(text: &str, offset: usize) -> usize {
    let offset = offset.min(text.len());
    let mut pos = offset;

    while pos > 0 {
        match text[..pos].chars().last() {
            Some(ch) if !is_word_char(ch) => pos -= ch.len_utf8(),
            _ => break,
        }
    }

    while pos > 0 {
        let c = text[..pos].chars().last();
        match c {
            Some(ch) if is_word_char(ch) => {
                pos -= ch.len_utf8();
            }
            _ => break,
        }
    }

    pos
}

fn find_word_end(text: &str, offset: usize) -> usize {
    let len = text.len();
    if offset >= len {
        return len;
    }

    let mut pos = offset;

    let char_at = |p: usize| text[p..].chars().next().map(|c| (c, c.len_utf8()));

    while let Some((ch, ch_len)) = char_at(pos) {
        if !is_word_char(ch) {
            break;
        }
        pos += ch_len;
        if pos >= len {
            return len;
        }
    }

    while let Some((ch, ch_len)) = char_at(pos) {
        if is_word_char(ch) || ch.is_whitespace() {
            break;
        }
        pos += ch_len;
        if pos >= len {
            return len;
        }
    }

    while let Some((ch, ch_len)) = char_at(pos) {
        if !ch.is_whitespace() {
            break;
        }
        pos += ch_len;
        if pos >= len {
            return len;
        }
    }

    pos
}

/// Grows both ways over word characters, is one character on punctuation, zero-width on whitespace.
fn word_bounds_at(text: &str, byte_offset: usize) -> (usize, usize) {
    let len = text.len();

    if byte_offset >= len {
        return (len, len);
    }

    let first_char = text[byte_offset..].chars().next().unwrap();

    if first_char == '\n' {
        return (byte_offset, byte_offset);
    }

    if is_word_char(first_char) {
        let mut start = byte_offset;
        loop {
            if start == 0 {
                break;
            }
            let c = text[..start].chars().last().unwrap();
            if c == '\n' || !is_word_char(c) {
                break;
            }
            start -= c.len_utf8();
        }

        let mut end = byte_offset + first_char.len_utf8();
        while end < len {
            let c = text[end..].chars().next().unwrap();
            if c == '\n' || !is_word_char(c) {
                break;
            }
            end += c.len_utf8();
        }

        (start, end)
    } else if first_char.is_whitespace() {
        (byte_offset, byte_offset)
    } else {
        (byte_offset, byte_offset + first_char.len_utf8())
    }
}

use std::sync::Arc;

use iced::advanced::graphics::text::{self as graphics_text};
use iced::advanced::layout::{self, Layout};
use iced::advanced::mouse;
use iced::advanced::renderer;
use iced::advanced::widget::{self, Tree, Widget};
use iced::advanced::{Shell, graphics};
use iced::keyboard::{self, key};
use iced::window;
use iced::{Event, Length, Point, Rectangle, Size};

use std::time::Duration;

use super::theme;

/// `None` when the mouse is outside the text area (in the gutter or padding).
fn hit_test(
    buffer: &EditorBuffer,
    layout: Layout<'_>,
    cursor: mouse::Cursor,
    gutter_width: f32,
    padding: f32,
    scroll_x: f32,
) -> Option<(usize, usize)> {
    let (buf_x, buf_y) = cursor_to_buffer_coords(layout, cursor, gutter_width, padding, padding)?;
    let buf = buffer.borrow_buffer();
    // `buf_x` is viewport-relative while glyph positions are unscrolled, so add `scroll_x`.
    let hit = buf.hit(buf_x + scroll_x, buf_y)?;
    let line_text = buf.lines.get(hit.line).map_or("", |l| l.text());
    let col = byte_col_to_char_col_in_line(line_text, hit.index);
    Some((hit.line, col))
}

/// The visual row containing `cursor_col` on a wrapped line, else the line's last run.
fn find_cursor_run<'a>(
    runs: impl Iterator<Item = cosmic_text::LayoutRun<'a>>,
    cursor_line: usize,
    cursor_col: usize,
) -> Option<cosmic_text::LayoutRun<'a>> {
    let mut last_for_line: Option<cosmic_text::LayoutRun<'a>> = None;
    for run in runs {
        if run.line_i != cursor_line {
            if last_for_line.is_some() {
                break; // Past the target line's runs
            }
            continue;
        }
        // `start`/`end` are bytes, `cursor_col` characters; `<=` keeps a boundary cursor with the
        // previous run.
        if let (Some(first), Some(last)) = (run.glyphs.first(), run.glyphs.last()) {
            let first_char = byte_col_to_char_col_in_line(run.text, first.start);
            let last_char = byte_col_to_char_col_in_line(run.text, last.end);
            if cursor_col >= first_char && cursor_col <= last_char {
                return Some(run);
            }
        }
        last_for_line = Some(run);
    }
    last_for_line
}

struct EditorWidgetState {
    /// Must live across frames for fill_raw to work.
    buffer_for_render: Option<Arc<cosmic_text::Buffer>>,
    last_blink: std::time::Instant,
    scroll_y: f32,
    max_scroll_y: f32,
    /// Current horizontal scroll offset in pixels — single-line mode only.
    scroll_x: f32,
    /// Maximum horizontal scroll offset in pixels — single-line mode only.
    max_scroll_x: f32,
    gutter_width: f32,
    mouse_held: bool,
    /// Auto-scroll-to-cursor; wheel scrolling disables it, keyboard movement re-enables it.
    auto_scroll_enabled: bool,
    last_click_time: Option<std::time::Instant>,
    /// (line, col) of the last click, for the double-click proximity check.
    last_click_pos: Option<(usize, usize)>,
    /// Text of the most recent IME Commit, suppressing the duplicate `KeyPressed.text` some
    /// platforms send after it.
    ime_commit_suppress: Option<String>,
    /// Last active buffer key; a change resets scroll and interaction state.
    last_buffer_key: Option<String>,
    /// Current keyboard modifiers, for shift+click selection.
    modifiers: keyboard::Modifiers,
    /// Whether this widget is focused (only meaningful with a focus id).
    is_focused: bool,
    is_window_focused: bool,
    /// Keyed on non-empty `Preedit` content, not `Opened`: while true every `KeyPressed` is skipped
    /// so composition keystrokes do not leak into the buffer.
    is_composing: bool,
    /// The preedit text reported via `request_input_method`; `None` when no composition is active.
    preedit: Option<input_method::Preedit>,
}

impl Default for EditorWidgetState {
    fn default() -> Self {
        Self {
            buffer_for_render: None,
            last_blink: std::time::Instant::now(),
            scroll_y: 0.0,
            max_scroll_y: 0.0,
            scroll_x: 0.0,
            max_scroll_x: 0.0,
            gutter_width: 0.0,
            mouse_held: false,
            auto_scroll_enabled: true,
            last_click_time: None,
            last_click_pos: None,
            ime_commit_suppress: None,
            last_buffer_key: None,
            is_focused: false,
            modifiers: keyboard::Modifiers::empty(),
            is_window_focused: true,
            is_composing: false,
            preedit: None,
        }
    }
}

impl iced::advanced::widget::operation::focusable::Focusable for EditorWidgetState {
    fn is_focused(&self) -> bool {
        self.is_focused
    }

    fn focus(&mut self) {
        self.is_focused = true;
    }

    fn unfocus(&mut self) {
        self.is_focused = false;
        // The OS may deliver no `Closed`, so clear the composition here — a stale `is_composing`
        // would suppress every keystroke on refocus.
        self.is_composing = false;
        self.preedit = None;
    }
}

/// A custom Iced widget rendering an [`EditorBuffer`] with line numbers, highlighting, selection
/// and cursor.
pub struct EditorWidget<'a> {
    buffer: &'a EditorBuffer,
    padding: f32,
    /// Skip all keyboard processing (another panel or the find bar has focus).
    ignore_keyboard: bool,
    /// Find highlights, set fresh each frame; an empty `Vec` hides them.
    matches: Option<Vec<(usize, usize, usize)>>,
    /// The focused match's index, drawn in a stronger colour.
    match_current_idx: usize,
    bracket_pair: Option<((usize, usize), (usize, usize))>,
    /// Active buffer identity; a change resets widget scroll and interaction state.
    buffer_key: Option<&'a str>,
    single_line: bool,
    masked: bool,
    show_gutter: bool,
    code_mode: bool,
    enter: EnterBehavior,
    placeholder: Option<Cow<'a, str>>,
    /// Minimum height for auto-sizing prose modes; `None` fills the container.
    min_height: Option<f32>,
    /// Maximum height for auto-sizing prose modes; `None` fills the container.
    max_height: Option<f32>,
    /// Fill colour; `None` draws a transparent background.
    background: Option<Color>,
    /// When set, the widget is click-to-focus and processes keyboard/IME only while focused.
    focus_id: Option<iced::widget::Id>,
    /// Paste may attach the clipboard's files or image data; plain text pastes as always.
    attachments_on_paste: bool,
    /// The page names its own shortcuts, so the widget keeps no list.
    passthrough: fn(&keyboard::Key, keyboard::Modifiers, key::Physical) -> bool,
}

impl<'a> EditorWidget<'a> {
    pub const fn new(buffer: &'a EditorBuffer) -> Self {
        Self {
            buffer,
            padding: 8.0,
            ignore_keyboard: false,
            matches: None,
            match_current_idx: 0,
            bracket_pair: None,
            buffer_key: None,
            single_line: false,
            masked: false,
            show_gutter: true,
            code_mode: true,
            enter: EnterBehavior::Newline,
            placeholder: None,
            min_height: None,
            max_height: None,
            background: Some(theme::BG_BASE),
            focus_id: None,
            attachments_on_paste: false,
            passthrough: |_, _, _| false,
        }
    }

    #[must_use]
    pub const fn background(mut self, background: Option<Color>) -> Self {
        self.background = background;
        self
    }

    /// Click-to-focus; each field in one view needs a unique id.
    #[must_use]
    pub fn id(mut self, id: impl Into<iced::widget::Id>) -> Self {
        self.focus_id = Some(id.into());
        self
    }

    /// Read clipboard files or images as attachments on paste; a paste that finds none falls back
    /// to the text clipboard.
    #[must_use]
    pub const fn attachments_on_paste(mut self, on: bool) -> Self {
        self.attachments_on_paste = on;
        self
    }

    /// Every dashboard field passes [`super::is_dashboard_shortcut`], the same predicate the
    /// listener filters on, so the two cannot drift.
    #[must_use]
    pub const fn keyboard_passthrough(
        mut self,
        passthrough: fn(&keyboard::Key, keyboard::Modifiers, key::Physical) -> bool,
    ) -> Self {
        self.passthrough = passthrough;
        self
    }

    /// Copied files first, then text, then image data: a spreadsheet cell or word-processor
    /// selection puts both on the pasteboard and the text is what was meant.
    fn paste_clipboard(
        clipboard: &mut dyn iced::advanced::Clipboard,
        shell: &mut iced::advanced::Shell<'_, EditorAction>,
    ) {
        use iced::advanced::clipboard::Kind;

        // Copied files are unambiguous and cost no decoding.
        let (files, refused) = super::pasteboard::read_files();
        if !files.is_empty() || !refused.is_empty() {
            shell.publish(EditorAction::PasteAttachments {
                attachments: files,
                refused,
            });
            return;
        }
        if let Some(text) = clipboard
            .read(Kind::Standard)
            .filter(|text| !text.is_empty())
        {
            shell.publish(EditorAction::Paste(text));
            return;
        }
        let refused = match super::pasteboard::read_image() {
            Ok(Some(image)) => {
                shell.publish(EditorAction::PasteAttachments {
                    attachments: vec![image],
                    refused: Vec::new(),
                });
                return;
            }
            Ok(None) if super::pasteboard::can_read() => return,
            Ok(None) => vec![super::pasteboard::UNSUPPORTED.to_string()],
            Err(warning) => vec![warning],
        };
        shell.publish(EditorAction::PasteAttachments {
            attachments: Vec::new(),
            refused,
        });
    }

    #[must_use]
    pub const fn padding(mut self, padding: f32) -> Self {
        self.padding = padding;
        self
    }

    #[must_use]
    pub const fn ignore_keyboard(mut self, ignore: bool) -> Self {
        self.ignore_keyboard = ignore;
        self
    }

    /// `current_idx` is drawn stronger; an empty `Vec` hides all highlights.
    #[must_use]
    pub fn matches(mut self, matches: Vec<(usize, usize, usize)>, current_idx: usize) -> Self {
        self.matches = if matches.is_empty() {
            None
        } else {
            Some(matches)
        };
        self.match_current_idx = current_idx;
        self
    }

    /// `pair` is `((open_line, open_col), (close_line, close_col))`; `None` hides the highlight.
    #[must_use]
    pub const fn bracket_pair(mut self, pair: Option<((usize, usize), (usize, usize))>) -> Self {
        self.bracket_pair = pair;
        self
    }

    #[must_use]
    pub const fn buffer_key(mut self, key: Option<&'a str>) -> Self {
        self.buffer_key = key;
        self
    }

    #[must_use]
    pub const fn single_line(mut self, single_line: bool) -> Self {
        self.single_line = single_line;
        self
    }

    /// Mask the glyphs with `•` (copy still returns plaintext).
    #[must_use]
    pub const fn masked(mut self, masked: bool) -> Self {
        self.masked = masked;
        self
    }

    #[must_use]
    pub const fn show_gutter(mut self, show_gutter: bool) -> Self {
        self.show_gutter = show_gutter;
        self
    }

    #[must_use]
    pub const fn code_mode(mut self, code_mode: bool) -> Self {
        self.code_mode = code_mode;
        self
    }

    #[must_use]
    pub const fn enter(mut self, enter: EnterBehavior) -> Self {
        self.enter = enter;
        self
    }

    #[must_use]
    pub fn placeholder(mut self, placeholder: impl Into<Cow<'a, str>>) -> Self {
        self.placeholder = Some(placeholder.into());
        self
    }

    /// With `max_height` the widget lays out at `(total_height + 2·padding).clamp(min, max)` with
    /// internal scroll instead of filling its container.
    #[must_use]
    pub const fn min_height(mut self, min_height: f32) -> Self {
        self.min_height = Some(min_height);
        self
    }

    /// With `min_height` the widget lays out at `(total_height + 2·padding).clamp(min, max)` with
    /// internal scroll instead of filling its container.
    #[must_use]
    pub const fn max_height(mut self, max_height: f32) -> Self {
        self.max_height = Some(max_height);
        self
    }

    /// Active iff the window is focused, the widget is not masked or ignoring the keyboard, and
    /// focused or the full-page editor; only the active surface reports `Enabled`.
    fn is_active_surface(&self, state: &EditorWidgetState) -> bool {
        if !state.is_window_focused || self.masked || self.ignore_keyboard {
            return false;
        }
        match self.focus_id {
            Some(_) => state.is_focused,
            None => self.code_mode,
        }
    }

    /// Only the keyboard-owning surface draws it: a focused focus-id field, or the code editor.
    fn should_draw_cursor(&self, state: &EditorWidgetState) -> bool {
        if !state.is_window_focused || self.ignore_keyboard {
            return false;
        }
        match self.focus_id {
            Some(_) => state.is_focused,
            None => self.code_mode,
        }
    }

    /// Only valid during [`window::Event::RedrawRequested`], when `request_input_method` is
    /// honored.
    fn input_method<'b>(
        &self,
        state: &'b EditorWidgetState,
        bounds: Rectangle,
    ) -> input_method::InputMethod<&'b str> {
        if !self.is_active_surface(state) {
            return input_method::InputMethod::Disabled;
        }

        let text_rect = text_area_rect(bounds, self.padding, self.padding, state.gutter_width);
        let cursor = state.buffer_for_render.as_deref().map_or_else(
            || {
                let metrics = font_metrics();
                Rectangle::new(
                    Point::new(text_rect.x, text_rect.y),
                    Size::new(1.0, metrics.line_height),
                )
            },
            |buffer| {
                let geo = TextGeometry {
                    clip: text_rect,
                    x: text_rect.x - state.scroll_x,
                    y: text_rect.y,
                };
                ime_caret_rect(buffer, &geo, self.buffer)
            },
        );

        input_method::InputMethod::Enabled {
            cursor,
            purpose: input_method::Purpose::Normal,
            preedit: state.preedit.as_ref().map(input_method::Preedit::as_ref),
        }
    }

    /// `layout()` runs after events but scroll handling only calls `invalidate_layout()`, so the
    /// buffer still has the pre-scroll shape when the next event arrives; without this reshape,
    /// hit-tests use stale positions.
    ///
    /// # Panics `f` must not re-borrow the contents (`borrow`/`text`); `cursor()` is safe.
    fn with_viewport_shaped<R>(
        &self,
        layout: &Layout<'_>,
        state: &EditorWidgetState,
        f: impl FnOnce(&mut cosmic_text::Buffer) -> R,
    ) -> R {
        let text_rect = text_area_rect(
            layout.bounds(),
            self.padding,
            self.padding,
            state.gutter_width,
        );
        let (scroll_y, scroll_x) = (state.scroll_y, state.scroll_x);
        with_font_system(|font_sys| {
            let mut buffer = self.buffer.borrow_buffer_mut();
            reshape_and_shape(
                &mut buffer,
                font_sys,
                Some(scroll_y),
                scroll_x,
                text_rect.width,
                text_rect.height,
            );
            f(&mut buffer)
        })
    }
}

/// Single-line fields never wrap and are one visual line tall; multi-line prose clamps to
/// `[min_height, max_height]`; the code editor fills its container.
fn autosize_height(
    single_line: bool,
    line_height: f32,
    content_height: f32,
    padding: f32,
    min_height: Option<f32>,
    max_height: Option<f32>,
    container_height: f32,
) -> f32 {
    let single_line_h = if single_line {
        Some(line_height + 2.0 * padding)
    } else {
        None
    };
    let eff_min = min_height.or(single_line_h);
    let eff_max = max_height.or(single_line_h);
    if eff_min.is_some() || eff_max.is_some() {
        let max_h = eff_max.map_or(container_height, |h| h.min(container_height));
        // Guard against min > max (clamp panics) when the container is tighter than min_height.
        let min_h = eff_min.unwrap_or(0.0).min(max_h);
        (content_height + 2.0 * padding).clamp(min_h, max_h)
    } else {
        container_height
    }
}

impl<Theme, Renderer> Widget<EditorAction, Theme, Renderer> for EditorWidget<'_>
where
    Renderer: iced::advanced::Renderer + graphics::text::Renderer + iced::advanced::text::Renderer,
{
    fn size(&self) -> Size<Length> {
        Size::new(
            Length::Fill,
            if self.single_line {
                Length::Shrink
            } else {
                Length::Fill
            },
        )
    }

    fn state(&self) -> widget::tree::State {
        widget::tree::State::Some(Box::new(EditorWidgetState::default()))
    }

    fn tag(&self) -> widget::tree::Tag {
        widget::tree::Tag::of::<EditorWidgetState>()
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout<'_>,
        _renderer: &Renderer,
        operation: &mut dyn iced::advanced::widget::Operation,
    ) {
        if let Some(id) = &self.focus_id {
            let state = tree.state.downcast_mut::<EditorWidgetState>();
            operation.focusable(Some(id), layout.bounds(), state);
        }
    }

    #[expect(clippy::cast_precision_loss)]
    #[expect(clippy::too_many_lines)]
    fn layout(
        &mut self,
        tree: &mut Tree,
        _renderer: &Renderer,
        limits: &layout::Limits,
    ) -> layout::Node {
        let mut bounds = limits.max();

        let state = tree.state.downcast_mut::<EditorWidgetState>();

        let current_key = self.buffer_key.map(str::to_string);
        if state.last_buffer_key != current_key {
            state.scroll_y = 0.0;
            state.scroll_x = 0.0;
            state.auto_scroll_enabled = true;
            state.mouse_held = false;
            state.last_click_time = None;
            state.last_click_pos = None;
            state.last_buffer_key = current_key;
        }

        let line_count = self.buffer.line_count();
        let gutter_width = if self.show_gutter {
            let digits = (line_count.max(1).ilog10() + 1).min(6) as f32;
            digits * 5.0 + 10.0
        } else {
            0.0
        };
        state.gutter_width = gutter_width;

        let text_rect = text_area_rect(
            Rectangle::new(Point::ORIGIN, bounds),
            self.padding,
            self.padding,
            gutter_width,
        );
        let text_area_width = text_rect.width;
        let mut text_area_height = text_rect.height;

        let mut guard = graphics_text::font_system().write().unwrap_poison();
        let font_sys = guard.raw();
        let mut buffer = self.buffer.borrow_buffer_mut();

        // Single-line fields never wrap: a long value is one overflowing run, scrolled
        // horizontally. Otherwise restore the default wrap and clear `scroll_x`, so a buffer reused
        // from a single-line frame cannot leak its scroll state.
        if self.single_line {
            buffer.set_wrap(font_sys, cosmic_text::Wrap::None);
        } else {
            buffer.set_wrap(font_sys, cosmic_text::Wrap::WordOrGlyph);
            state.scroll_x = 0.0;
            state.max_scroll_x = 0.0;
        }

        reshape_and_shape(
            &mut buffer,
            font_sys,
            Some(state.scroll_y),
            state.scroll_x,
            text_area_width,
            text_area_height,
        );

        let metrics = font_metrics();
        // Count visual lines, wrapped ones included, or scrolling stops short of long files; each
        // source line is capped at MAX_VISUAL_LINES_PER_SOURCE.
        let total_height = compute_total_height(&mut buffer, font_sys, metrics);

        let desired_h = autosize_height(
            self.single_line,
            metrics.line_height,
            total_height,
            self.padding,
            self.min_height,
            self.max_height,
            bounds.height,
        );
        if (desired_h - bounds.height).abs() > f32::EPSILON {
            bounds.height = desired_h;
            // Re-shape for the new height so the scroll range uses the visible area.
            let text_rect = text_area_rect(
                Rectangle::new(Point::ORIGIN, bounds),
                self.padding,
                self.padding,
                gutter_width,
            );
            text_area_height = text_rect.height;
            reshape_and_shape(
                &mut buffer,
                font_sys,
                Some(state.scroll_y),
                state.scroll_x,
                text_area_width,
                text_area_height,
            );
        }

        let cursor = self.buffer.cursor();
        let old_scroll_y = state.scroll_y;
        let old_scroll_x = state.scroll_x;
        if state.auto_scroll_enabled {
            let mut cursor_in_view = false;
            if let Some(run) = find_cursor_run(buffer.layout_runs(), cursor.line, cursor.column) {
                let cursor_top = run.line_top;
                let cursor_bottom = run.line_top + run.line_height;
                if cursor_top < 0.0 {
                    state.scroll_y = (state.scroll_y + cursor_top).max(0.0);
                }
                if cursor_bottom > text_area_height {
                    state.scroll_y =
                        (state.scroll_y + cursor_bottom - text_area_height).min(state.max_scroll_y);
                }
                cursor_in_view = true;
            }
            if !cursor_in_view {
                let est_y = cursor.line as f32 * metrics.line_height;
                if est_y < state.scroll_y {
                    state.scroll_y = est_y;
                } else if est_y >= state.scroll_y + text_area_height {
                    state.scroll_y = (est_y - text_area_height + metrics.line_height).max(0.0);
                }
            }
        }

        // Single-line fields never wrap, so long values overflow horizontally: track the widest
        // shaped line and auto-scroll to keep the cursor visible. A no-op otherwise.
        if self.single_line {
            let mut max_content_width: f32 = 0.0;
            for i in 0..buffer.lines.len() {
                if let Some(layout) = buffer.line_layout(font_sys, i) {
                    for line in layout {
                        if let Some(last) = line.glyphs.last() {
                            max_content_width = max_content_width.max(last.x + last.w);
                        }
                    }
                }
            }
            state.max_scroll_x = (max_content_width - text_area_width).max(0.0);

            if state.auto_scroll_enabled {
                if let Some(run) = find_cursor_run(buffer.layout_runs(), cursor.line, cursor.column)
                {
                    let cursor_x = run
                        .glyphs
                        .iter()
                        .find(|g| cursor.column < byte_col_to_char_col_in_line(run.text, g.end))
                        .map_or_else(
                            || run.glyphs.last().map_or(0.0, |last| last.x + last.w),
                            |g| g.x,
                        );
                    if cursor_x < state.scroll_x {
                        state.scroll_x = cursor_x;
                    }
                    let caret_w = 2.0;
                    if cursor_x + caret_w > state.scroll_x + text_area_width {
                        state.scroll_x = cursor_x + caret_w - text_area_width;
                    }
                }
            }
            state.scroll_x = state.scroll_x.clamp(0.0, state.max_scroll_x);
        }

        // `total_height` is unchanged by the clamp: wrapping depends only on the text width.
        let overflow = total_height - text_area_height;
        state.max_scroll_y = if overflow > MIN_SCROLL_OVERFLOW {
            overflow
        } else {
            0.0
        };
        state.scroll_y = state.scroll_y.clamp(0.0, state.max_scroll_y);

        if (state.scroll_y - old_scroll_y).abs() > f32::EPSILON
            || (state.scroll_x - old_scroll_x).abs() > f32::EPSILON
        {
            buffer.set_scroll(Scroll {
                line: 0,
                vertical: state.scroll_y,
                horizontal: state.scroll_x,
            });
            buffer.shape_until_scroll(font_sys, false);
        }

        // In masked mode the shaped buffer is a separate all-`•` buffer; see
        // `build_masked_render_buffer`.
        let render_buffer = if self.masked {
            build_masked_render_buffer(
                font_sys,
                &buffer,
                self.single_line,
                state.scroll_y,
                state.scroll_x,
                text_area_width,
                text_area_height,
            )
        } else {
            buffer.clone()
        };

        // Stored as an Arc so it stays alive across frames during rendering.
        let arc = Arc::new(render_buffer);
        state.buffer_for_render = Some(arc);
        drop(buffer);
        drop(guard);

        layout::Node::new(bounds)
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        _theme: &Theme,
        _style: &renderer::Style,
        layout: Layout<'_>,
        _cursor: mouse::Cursor,
        _viewport: &Rectangle,
    ) {
        let state = tree.state.downcast_ref::<EditorWidgetState>();
        let bounds = layout.bounds();
        let gutter_width = state.gutter_width;

        let text_rect = text_area_rect(bounds, self.padding, self.padding, gutter_width);
        let text_x = text_rect.x;
        let text_y = text_rect.y;
        let text_area_width = text_rect.width;
        let text_area_height = text_rect.height;

        let buffer_for_draw = state.buffer_for_render.clone().unwrap_or_else(|| {
            with_font_system(|font_sys| {
                let mut buffer = self.buffer.borrow_buffer_mut();
                reshape_and_shape(
                    &mut buffer,
                    font_sys,
                    None,
                    state.scroll_x,
                    text_area_width,
                    text_area_height,
                );
                Arc::new(buffer.clone())
            })
        });

        let text_geo = TextGeometry {
            clip: text_rect,
            // Single-line mode scrolls horizontally: shift the render origin left so the overflow
            // scrolls inside the fixed clip rectangle.
            x: text_x - state.scroll_x,
            y: text_y,
        };

        if let Some(background) = self.background {
            draw_background(renderer, bounds, background);
        }
        if self.show_gutter {
            draw_line_numbers(
                renderer,
                &buffer_for_draw,
                bounds,
                self.padding,
                text_y,
                gutter_width,
                text_area_height,
            );
        }
        draw_find_match_highlights(
            renderer,
            &buffer_for_draw,
            &text_geo,
            self.matches.as_ref(),
            self.match_current_idx,
        );
        draw_bracket_match_highlights(renderer, &buffer_for_draw, &text_geo, self.bracket_pair);
        draw_selection(renderer, &buffer_for_draw, &text_geo, self.buffer);
        draw_buffer_text(
            renderer,
            &buffer_for_draw,
            Point::new(text_geo.x, text_geo.y),
            text_geo.clip,
        );
        if let Some(ref placeholder) = self.placeholder {
            if self.buffer.is_empty() {
                draw_placeholder(renderer, placeholder.as_ref(), &text_geo);
            }
        }
        if self.should_draw_cursor(state) {
            draw_cursor(renderer, &buffer_for_draw, &text_geo, state, self.buffer);
        }
    }

    #[expect(clippy::too_many_lines)]
    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _renderer: &Renderer,
        clipboard: &mut dyn iced::advanced::Clipboard,
        shell: &mut Shell<'_, EditorAction>,
        _viewport: &Rectangle,
    ) {
        let state = tree.state.downcast_mut::<EditorWidgetState>();

        match event {
            // Text taller than the box owns the wheel; a field that fits leaves it to the page.
            Event::Mouse(iced::mouse::Event::WheelScrolled { delta }) => {
                if state.max_scroll_y == 0.0 || cursor.position_in(layout.bounds()).is_none() {
                    return;
                }
                let line_height = font_metrics().line_height;
                let pixel_delta = match delta {
                    ScrollDelta::Lines { y, .. } => y * line_height,
                    ScrollDelta::Pixels { y, .. } => *y,
                };
                state.scroll_y = (state.scroll_y - pixel_delta).clamp(0.0, state.max_scroll_y);
                state.auto_scroll_enabled = false;
                shell.invalidate_layout();
                shell.request_redraw();
                shell.capture_event();
            }

            Event::Mouse(iced::mouse::Event::ButtonPressed(iced::mouse::Button::Left)) => {
                // Focusable fields: a click inside focuses this widget, one elsewhere unfocuses it.
                if self.focus_id.is_some() {
                    let inside = cursor.position_in(layout.bounds()).is_some();
                    state.is_focused = inside;
                    if inside {
                        // The field takes the text-selection shortcuts, so a transcript block must
                        // not also select or copy.
                        super::selectable::deactivate();
                    }
                }
                self.with_viewport_shaped(&layout, state, |_| ());

                if let Some((line, col)) = hit_test(
                    self.buffer,
                    layout,
                    cursor,
                    state.gutter_width,
                    self.padding,
                    state.scroll_x,
                ) {
                    state.mouse_held = true;
                    state.last_blink = std::time::Instant::now();
                    state.auto_scroll_enabled = true;

                    let now = state.last_blink;
                    let is_double_click = match (state.last_click_time, state.last_click_pos) {
                        (Some(last_time), Some((last_line, last_col))) => {
                            now.duration_since(last_time).as_millis() < 500
                                && line == last_line
                                && col.abs_diff(last_col) <= 2
                        }
                        _ => false,
                    };

                    state.last_click_time = Some(now);
                    state.last_click_pos = Some((line, col));

                    if is_double_click {
                        if state.modifiers.shift() {
                            // Shift+double-click: extend the selection to the clicked word.
                            let text_buf = self.buffer.text();
                            let byte_offset = line_col_to_byte_offset(&text_buf, line, col);
                            let (word_start, word_end) = word_bounds_at(&text_buf, byte_offset);
                            if word_start != word_end {
                                let (start_line, start_col) =
                                    byte_offset_to_line_col(&text_buf, word_start);
                                let (end_line, end_col) =
                                    byte_offset_to_line_col(&text_buf, word_end);

                                let cur = self.buffer.cursor();
                                let anchor_byte = cur.selection.as_ref().map_or_else(
                                    || line_col_to_byte_offset(&text_buf, cur.line, cur.column),
                                    |a| line_col_to_byte_offset(&text_buf, a.line, a.column),
                                );

                                if anchor_byte < word_start {
                                    shell.publish(EditorAction::SelectTo {
                                        line: end_line,
                                        col: end_col,
                                    });
                                } else if anchor_byte >= word_end {
                                    shell.publish(EditorAction::SelectTo {
                                        line: start_line,
                                        col: start_col,
                                    });
                                } else {
                                    // Anchor inside the word: select it whole, relying on Iced
                                    // draining queued `publish()` messages in order.
                                    shell.publish(EditorAction::MoveTo {
                                        line: start_line,
                                        col: start_col,
                                    });
                                    shell.publish(EditorAction::SelectTo {
                                        line: end_line,
                                        col: end_col,
                                    });
                                }
                            } else {
                                shell.publish(EditorAction::SelectTo { line, col });
                            }
                        } else {
                            shell.publish(EditorAction::SelectWordAt { line, col });
                        }
                        // Clear mouse_held so CursorMoved events cannot truncate the word
                        // selection.
                        state.mouse_held = false;
                    } else if state.modifiers.shift() {
                        shell.publish(EditorAction::SelectTo { line, col });
                    } else {
                        shell.publish(EditorAction::MoveTo { line, col });
                    }
                } else {
                    state.mouse_held = false;
                    state.last_click_time = None;
                    state.last_click_pos = None;
                }
                shell.request_redraw();
            }

            Event::Mouse(iced::mouse::Event::ButtonReleased(iced::mouse::Button::Left)) => {
                state.mouse_held = false;

                // Between ButtonPressed (MoveTo) and ButtonReleased, CursorMoved fires for no real
                // movement and publishes SelectTo with anchor == cursor, which would suppress the
                // caret. ASSUMPTION: Iced 0.14 drains `shell.publish()` between platform events.
                let cursor_state = self.buffer.cursor();
                if let Some(ref anchor) = cursor_state.selection {
                    if anchor.line == cursor_state.line && anchor.column == cursor_state.column {
                        shell.publish(EditorAction::MoveTo {
                            line: cursor_state.line,
                            col: cursor_state.column,
                        });
                    }
                }

                shell.request_redraw();
            }

            Event::Mouse(iced::mouse::Event::CursorMoved { .. }) if state.mouse_held => {
                if let Some((line, col)) = hit_test(
                    self.buffer,
                    layout,
                    cursor,
                    state.gutter_width,
                    self.padding,
                    state.scroll_x,
                ) {
                    shell.publish(EditorAction::SelectTo { line, col });
                    shell.request_redraw();
                }
            }

            Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
                state.modifiers = *modifiers;
            }

            Event::Keyboard(keyboard::Event::KeyPressed {
                key: key_press,
                modifiers,
                physical_key,
                text,
                ..
            }) => {
                // Skip keyboard processing when another UI element has keyboard focus.
                if self.ignore_keyboard {
                    // Find/replace inputs, the tree panel and modal overlays block every editor
                    // key.
                    return;
                }
                // With a focus id, only process keys while focused, so fields do not steal each
                // other's keystrokes.
                if self.focus_id.is_some() && !state.is_focused {
                    return;
                }
                // A focused input owns the keyboard: capture the event so it never reaches a widget
                // beneath it. The page's own shortcuts stay uncaptured.
                if self.focus_id.is_some()
                    && !(self.passthrough)(key_press, *modifiers, *physical_key)
                {
                    shell.capture_event();
                }
                // An active IME composition owns the keyboard: skipping key handling keeps
                // intermediate keystrokes out of the buffer; the result arrives via `Commit`.
                if state.is_composing {
                    return;
                }
                // Any keyboard cursor movement re-enables auto-scroll
                if is_cursor_movement_key(key_press) {
                    state.auto_scroll_enabled = true;
                    state.last_blink = std::time::Instant::now();
                }

                // On macOS only Cmd triggers clipboard shortcuts; Ctrl+C/X/V are control
                // characters.
                if super::detect_keyboard_mods(*modifiers).is_text_platform_mod() {
                    if let Some(latin) = key_press.to_latin(*physical_key) {
                        match latin {
                            'c' | 'x' => {
                                if let Some(text) = self.buffer.selection() {
                                    clipboard
                                        .write(iced::advanced::clipboard::Kind::Standard, text);
                                    if latin == 'x' {
                                        shell.publish(EditorAction::Delete);
                                    }
                                }
                                return;
                            }
                            'v' => {
                                if self.attachments_on_paste {
                                    Self::paste_clipboard(clipboard, shell);
                                    shell.invalidate_layout();
                                    shell.request_redraw();
                                    return;
                                }
                                if let Some(text) =
                                    clipboard.read(iced::advanced::clipboard::Kind::Standard)
                                {
                                    shell.publish(EditorAction::Paste(text));
                                    shell.invalidate_layout();
                                    shell.request_redraw();
                                }
                                return;
                            }
                            _ => {}
                        }
                    }
                }

                // On wrapped lines ArrowUp/Down move one visual row, Shift+Up/Down extending it.
                {
                    let platform_mod =
                        super::detect_keyboard_mods(*modifiers).is_nav_platform_mod();
                    let alt = modifiers.alt();
                    let shift = modifiers.shift();
                    let is_arrow_up = matches!(key_press, key::Key::Named(key::Named::ArrowUp));
                    let is_arrow_down = matches!(key_press, key::Key::Named(key::Named::ArrowDown));

                    if (is_arrow_up || is_arrow_down) && !platform_mod && !alt {
                        let result = self.with_viewport_shaped(&layout, state, |buffer| {
                            let cursor = self.buffer.cursor();
                            let metrics = font_metrics();

                            let cursor_run =
                                find_cursor_run(buffer.layout_runs(), cursor.line, cursor.column);

                            if let Some(run) = cursor_run {
                                let cursor_x = run
                                    .glyphs
                                    .iter()
                                    .find(|g| {
                                        cursor.column
                                            < byte_col_to_char_col_in_line(run.text, g.end)
                                    })
                                    .map_or_else(
                                        || run.glyphs.last().map_or(0.0, |last| last.x + last.w),
                                        |g| g.x,
                                    );

                                // Target y is one line above/below the current visual row
                                let target_y = if is_arrow_up {
                                    run.line_top - 1.0
                                } else {
                                    run.line_top + run.line_height + 1.0
                                };

                                buffer.hit(cursor_x, target_y).map(|hit| {
                                    let line_text =
                                        buffer.lines.get(hit.line).map_or("", |l| l.text());
                                    let col = byte_col_to_char_col_in_line(line_text, hit.index);
                                    (hit.line, col)
                                })
                            } else {
                                // Cursor not in any shaped run — use estimated y position
                                #[expect(clippy::cast_precision_loss)]
                                let est_y =
                                    cursor.line as f32 * metrics.line_height - state.scroll_y;
                                let run_h = metrics.line_height;
                                let target_y = if is_arrow_up {
                                    est_y - 1.0
                                } else {
                                    est_y + run_h + 1.0
                                };
                                buffer.hit(0.0, target_y).map(|hit| {
                                    let line_text =
                                        buffer.lines.get(hit.line).map_or("", |l| l.text());
                                    let col = byte_col_to_char_col_in_line(line_text, hit.index);
                                    (hit.line, col)
                                })
                            }
                        });

                        if let Some((target_line, target_col)) = result {
                            publish_move_or_select(shell, shift, target_line, target_col);
                            return;
                        }
                        // `None` from hit() falls through to logical line movement (and
                        // auto-scroll).
                    }
                }

                // On wrapped lines Cmd+Left/Right are two-press: first to the visual row boundary,
                // then to the logical line start/end.
                {
                    let platform_mod =
                        super::detect_keyboard_mods(*modifiers).is_nav_platform_mod();
                    let alt = modifiers.alt();
                    let shift = modifiers.shift();
                    let is_cmd_left = platform_mod
                        && !alt
                        && matches!(key_press, key::Key::Named(key::Named::ArrowLeft));
                    let is_cmd_right = platform_mod
                        && !alt
                        && matches!(key_press, key::Key::Named(key::Named::ArrowRight));

                    if is_cmd_left || is_cmd_right {
                        let result = self.with_viewport_shaped(&layout, state, |buffer| {
                            let cursor = self.buffer.cursor();
                            let cursor_run =
                                find_cursor_run(buffer.layout_runs(), cursor.line, cursor.column);

                            cursor_run.map(|run| {
                                let first = run.glyphs.first();
                                let last = run.glyphs.last();
                                let line_text =
                                    buffer.lines.get(cursor.line).map_or("", |l| l.text());
                                let line_len = line_text.chars().count();

                                // Visual row boundary columns (character-based).
                                let visual_start: usize = first.map_or(0, |g| {
                                    byte_col_to_char_col_in_line(line_text, g.start)
                                });
                                let visual_end: usize = last.map_or(line_len, |g| {
                                    byte_col_to_char_col_in_line(line_text, g.end)
                                });

                                if is_cmd_left {
                                    // At the visual row start, go to column 0 of the logical line.
                                    if cursor.column == visual_start {
                                        (cursor.line, 0)
                                    } else {
                                        (cursor.line, visual_start)
                                    }
                                } else {
                                    // At the visual row end, go to the logical line end.
                                    if cursor.column == visual_end {
                                        (cursor.line, line_len)
                                    } else {
                                        (cursor.line, visual_end)
                                    }
                                }
                            })
                        });

                        if let Some((target_line, target_col)) = result {
                            publish_move_or_select(shell, shift, target_line, target_col);
                            return;
                        }
                        // `None` falls through to logical line movement (and auto-scroll).
                    }
                }

                // `text` is the primary source for insertion (dead keys, IME, AltGr); skip it right
                // after an IME Commit, since some platforms send both.

                // With a platform modifier held this is a shortcut: skip character insertion so the
                // event reaches `map_key_to_action()` and the subscription handler. On macOS only
                // Cmd is that modifier; elsewhere Ctrl and Cmd are, but Ctrl+Alt (AltGr) is
                // excluded.
                if !super::detect_keyboard_mods(*modifiers).is_text_platform_mod() {
                    if let Some(committed) = text {
                        if !committed.is_empty() {
                            if let Some(ref suppress) = state.ime_commit_suppress {
                                if committed.as_ref() == suppress {
                                    state.ime_commit_suppress = None;
                                    return;
                                }
                                state.ime_commit_suppress = None;
                            }
                            let committed: &str = committed.as_ref();
                            if committed.chars().count() == 1 {
                                let c = committed.chars().next().unwrap();
                                if !c.is_control() {
                                    shell.publish(EditorAction::Insert(c));
                                    shell.invalidate_layout();
                                    shell.request_redraw();
                                    return;
                                }
                                // Control characters (Backspace, Enter, Tab, Escape, maybe Delete)
                                // fall through to `map_key_to_action`, which maps these Named keys.
                            } else {
                                // Multi-codepoint grapheme clusters (emoji ZWJ sequences, flags,
                                // etc.) use Paste.
                                shell.publish(EditorAction::Paste(committed.to_string()));
                                shell.invalidate_layout();
                                shell.request_redraw();
                                return;
                            }
                        }
                    }
                }

                let action = map_key_to_action(
                    key_press,
                    *modifiers,
                    *physical_key,
                    text.is_some(),
                    self.single_line,
                    self.code_mode,
                    self.enter,
                );
                if let Some(ref action) = action {
                    // Cursor movement re-enables auto-scroll (catches emacs shortcuts).
                    let is_cursor_move = action.is_cursor_movement();
                    if is_cursor_move {
                        state.auto_scroll_enabled = true;
                        state.last_blink = std::time::Instant::now();
                    }
                    shell.publish(action.clone());
                    // Invalidate layout so layout()'s auto-scroll brings the cursor into view.
                    shell.invalidate_layout();
                    // Request redraw to refresh the blink state after a keystroke.
                    shell.request_redraw();
                }
            }

            Event::InputMethod(ime_event) => {
                // Only the active surface consumes IME events.
                if !self.is_active_surface(state) {
                    return;
                }
                match ime_event {
                    input_method::Event::Opened => {
                        // IME enabled but no composition yet: do NOT set `is_composing`. On Wayland
                        // this arrives synchronously and would suppress all ASCII text.
                        state.preedit = Some(input_method::Preedit::new());
                        shell.request_redraw();
                    }
                    input_method::Event::Closed => {
                        state.is_composing = false;
                        state.preedit = None;
                        shell.request_redraw();
                    }
                    input_method::Event::Preedit(content, selection) => {
                        // An empty preedit means the composition was cleared — before a `Commit` or
                        // as a cancellation.
                        let empty = content.is_empty();
                        state.is_composing = !empty;
                        state.preedit = if empty {
                            None
                        } else {
                            Some(input_method::Preedit {
                                content: content.clone(),
                                selection: selection.clone(),
                                text_size: Some(iced::Pixels(font_metrics().font_size)),
                            })
                        };
                        shell.request_redraw();
                    }
                    input_method::Event::Commit(committed) => {
                        state.is_composing = false;
                        // Clear preedit defensively: not every platform sends the empty-Preedit-
                        // before-Commit ordering iced relies on.
                        state.preedit = None;
                        if committed.is_empty() {
                            return;
                        }
                        state.ime_commit_suppress = Some(committed.clone());
                        if committed.chars().count() == 1 {
                            let c = committed.chars().next().unwrap();
                            if !c.is_control() {
                                shell.publish(EditorAction::Insert(c));
                            }
                        } else {
                            shell.publish(EditorAction::Paste(committed.clone()));
                        }
                        shell.invalidate_layout();
                        shell.request_redraw();
                    }
                }
            }

            Event::Window(window::Event::Focused) => {
                state.is_window_focused = true;
                shell.request_redraw();
            }

            // Clear the modifiers and IME state when the OS window loses focus, so the next click
            // starts from a clean baseline and no stale composition persists.
            Event::Window(window::Event::Unfocused) => {
                state.is_window_focused = false;
                state.is_composing = false;
                state.preedit = None;
                state.modifiers = keyboard::Modifiers::empty();
            }

            Event::Window(window::Event::RedrawRequested(_)) => {
                let now = std::time::Instant::now();
                let elapsed_ms =
                    u64::try_from(now.duration_since(state.last_blink).as_millis()).unwrap_or(0);
                let ms_into_cycle = elapsed_ms % 1000;
                // 500 ms visible, 500 ms hidden.
                let ms_until_toggle = if ms_into_cycle < 500 {
                    500 - ms_into_cycle
                } else {
                    1000 - ms_into_cycle
                };
                let next = now + Duration::from_millis(ms_until_toggle + 1);
                // `request_redraw_at` arms the wake-up and draw() evaluates the blink state; adding
                // `request_redraw()` would cancel the schedule and re-arm a per-frame loop. A
                // hidden window draws nothing, so its blink is not armed; the first frame after it
                // returns re-arms it.
                if !super::app_window::hidden() {
                    shell.request_redraw_at(window::RedrawRequest::At(next));
                }
                // Clear composition state when this widget is no longer the active surface, or a
                // stale `is_composing` would suppress every typed character.
                if !self.is_active_surface(state) {
                    state.is_composing = false;
                    state.preedit = None;
                }
                // Report the IME request so the runtime may open the OS input method; only the
                // active surface reports `Enabled`, and `InputMethod::merge` keeps the first.
                shell.request_input_method(&self.input_method(state, layout.bounds()));
            }

            _ => {}
        }
    }

    fn mouse_interaction(
        &self,
        _tree: &Tree,
        layout: Layout<'_>,
        cursor: mouse::Cursor,
        _viewport: &Rectangle,
        _renderer: &Renderer,
    ) -> mouse::Interaction {
        editor_mouse_interaction(cursor, layout.bounds())
    }
}

/// Interaction reported by [`EditorWidget`] at a cursor position. The editor claims
/// [`mouse::Interaction::Text`] only over its own bounds: claiming it unconditionally would
/// levitate the cursor over a modal backdrop and break click-outside-to-close.
fn editor_mouse_interaction(cursor: mouse::Cursor, bounds: Rectangle) -> mouse::Interaction {
    if cursor.is_over(bounds) {
        mouse::Interaction::Text
    } else {
        mouse::Interaction::default()
    }
}

/// Publish a MoveTo/SelectTo action and refresh layout/redraw so auto-scroll shows the cursor.
fn publish_move_or_select(
    shell: &mut Shell<'_, EditorAction>,
    shift: bool,
    line: usize,
    col: usize,
) {
    if shift {
        shell.publish(EditorAction::SelectTo { line, col });
    } else {
        shell.publish(EditorAction::MoveTo { line, col });
    }
    shell.invalidate_layout();
    shell.request_redraw();
}

/// Geometry for the text-drawing functions, derived from the computed `text_rect` and shared by all
/// five `draw_*` functions.
struct TextGeometry {
    clip: Rectangle,
    x: f32,
    y: f32,
}

fn draw_line_numbers<Renderer>(
    renderer: &mut Renderer,
    buffer: &cosmic_text::Buffer,
    bounds: Rectangle,
    padding: f32,
    text_y: f32,
    gutter_width: f32,
    text_area_height: f32,
) where
    Renderer: iced::advanced::text::Renderer,
{
    let number_color = theme::TEXT_MUTED;
    let number_clip = gutter_clip_rect(bounds, padding, padding, gutter_width, text_area_height);

    let mut last_line_i = usize::MAX;
    for run in buffer.layout_runs() {
        // Only draw the first run per line (avoid duplicates for wrapped lines)
        if run.line_i == last_line_i {
            continue;
        }
        last_line_i = run.line_i;
        let num = run.line_i + 1;
        let num_str = num.to_string();
        let num_text = iced::advanced::text::Text {
            content: num_str,
            bounds: Size::new(gutter_width, run.line_height),
            size: iced::Pixels(GUTTER_FONT_SIZE),
            line_height: iced::advanced::text::LineHeight::Relative(1.3),
            font: renderer.default_font(),
            align_x: iced::alignment::Horizontal::Right.into(),
            align_y: iced::alignment::Vertical::Center,
            shaping: iced::advanced::text::Shaping::Advanced,
            wrapping: iced::advanced::text::Wrapping::None,
        };
        renderer.fill_text(
            num_text,
            Point::new(
                bounds.x + padding + gutter_width,
                text_y + run.line_top + run.line_height / 2.0,
            ),
            number_color,
            number_clip,
        );
    }
}

fn draw_placeholder<Renderer>(renderer: &mut Renderer, text: &str, geo: &TextGeometry)
where
    Renderer: iced::advanced::text::Renderer,
{
    let metrics = font_metrics();
    let placeholder_text = iced::advanced::text::Text {
        content: text.to_string(),
        // A hint is one line, shaped at the width it wraps at; only the clip decides how much
        // shows.
        bounds: Size::new(f32::MAX, metrics.line_height),
        size: iced::Pixels(metrics.font_size),
        line_height: iced::advanced::text::LineHeight::Relative(1.3),
        font: renderer.default_font(),
        align_x: iced::alignment::Horizontal::Left.into(),
        align_y: iced::alignment::Vertical::Center,
        shaping: iced::advanced::text::Shaping::Advanced,
        wrapping: iced::advanced::text::Wrapping::None,
    };
    renderer.fill_text(
        placeholder_text,
        Point::new(geo.x, geo.y + metrics.line_height / 2.0),
        theme::TEXT_MUTED,
        geo.clip,
    );
}

/// Draw find-match backgrounds before selection, so the selection teal appears on top.
fn draw_find_match_highlights<Renderer>(
    renderer: &mut Renderer,
    buffer: &cosmic_text::Buffer,
    geo: &TextGeometry,
    matches: Option<&Vec<(usize, usize, usize)>>,
    match_current_idx: usize,
) where
    Renderer: iced::advanced::Renderer,
{
    // Before selection (teal) and before fill_raw's text, so they read as background tints.
    if let Some(matches) = matches {
        for (i, &(match_line, col_start, col_end)) in matches.iter().enumerate() {
            let color = if i == match_current_idx {
                theme::FIND_MATCH_CURRENT
            } else {
                theme::FIND_MATCH_DIM
            };
            let filter = move |run: &cosmic_text::LayoutRun| {
                (run.line_i == match_line)
                    .then_some(((match_line, col_start), (match_line, col_end)))
            };
            draw_run_highlights(
                renderer, buffer, geo.clip, geo.x, geo.y, color, false, None, filter,
            );
        }
    }
}

fn draw_bracket_match_highlights<Renderer>(
    renderer: &mut Renderer,
    buffer: &cosmic_text::Buffer,
    geo: &TextGeometry,
    bracket_pair: Option<((usize, usize), (usize, usize))>,
) where
    Renderer: iced::advanced::Renderer,
{
    // Draw a subtle background under both the opening and closing bracket.
    if let Some(((open_line, open_col), (close_line, close_col))) = bracket_pair {
        for &(b_line, b_col) in &[(open_line, open_col), (close_line, close_col)] {
            let line_text = buffer.lines.get(b_line).map_or("", |l| l.text());
            let (byte_start, byte_end) = char_col_to_byte_range_in_line(line_text, b_col);
            // One character per bracket; break after the first matching run.
            let filter = move |run: &cosmic_text::LayoutRun| {
                (run.line_i == b_line).then_some(((b_line, byte_start), (b_line, byte_end)))
            };
            draw_run_highlights(
                renderer,
                buffer,
                geo.clip,
                geo.x,
                geo.y,
                theme::BRACKET_MATCH,
                true,
                None,
                filter,
            );
        }
    }
}

fn draw_selection<Renderer>(
    renderer: &mut Renderer,
    buffer: &cosmic_text::Buffer,
    geo: &TextGeometry,
    editor_buffer: &EditorBuffer,
) where
    Renderer: iced::advanced::Renderer,
{
    let cursor_state = editor_buffer.cursor();
    if let Some(anchor) = cursor_state.selection.as_ref() {
        let start = (cursor_state.line, cursor_state.column);
        let end = (anchor.line, anchor.column);
        let (sel_start, sel_end) = if start < end {
            (start, end)
        } else {
            (end, start)
        };

        let sel_start_byte = buffer.lines.get(sel_start.0).map_or(0, |l| {
            char_col_to_byte_offset_in_line(l.text(), sel_start.1)
        });
        let sel_end_byte = buffer
            .lines
            .get(sel_end.0)
            .map_or(0, |l| char_col_to_byte_offset_in_line(l.text(), sel_end.1));

        let filter = move |_run: &cosmic_text::LayoutRun| {
            Some(((sel_start.0, sel_start_byte), (sel_end.0, sel_end_byte)))
        };
        draw_run_highlights(
            renderer,
            buffer,
            geo.clip,
            geo.x,
            geo.y,
            theme::ACCENT_DIM,
            false,
            None,
            filter,
        );
    }
}

/// Compute the caret rectangle at `(line, col)` in the text area, accounting for internal scroll.
/// `fallback_x` is used when no layout run is found: the drawn caret passes `0.0` (outside the
/// clip) and the IME request `geo.x`.
fn cursor_rect(
    buffer: &cosmic_text::Buffer,
    geo: &TextGeometry,
    line: usize,
    col: usize,
    fallback_x: f32,
) -> Rectangle {
    let metrics = font_metrics();
    if let Some(run) = find_cursor_run(buffer.layout_runs(), line, col) {
        let found_x = run
            .glyphs
            .iter()
            .find(|g| col < byte_col_to_char_col_in_line(run.text, g.end))
            .map(|g| g.x);
        Rectangle {
            x: geo.x + found_x.unwrap_or_else(|| run.glyphs.last().map_or(0.0, |l| l.x + l.w)),
            y: geo.y + run.line_top,
            width: 1.5,
            height: run.line_height,
        }
    } else {
        Rectangle {
            x: fallback_x,
            y: geo.y,
            width: 1.5,
            height: metrics.line_height,
        }
    }
}

/// Anchor for the IME request: the caret, or the selection start when one is active.
fn ime_caret_rect(
    buffer: &cosmic_text::Buffer,
    geo: &TextGeometry,
    editor_buffer: &EditorBuffer,
) -> Rectangle {
    let cursor_state = editor_buffer.cursor();
    let (line, col) = if let Some(anchor) = cursor_state.selection.as_ref() {
        let start = (cursor_state.line, cursor_state.column);
        let end = (anchor.line, anchor.column);
        if start < end { start } else { end }
    } else {
        (cursor_state.line, cursor_state.column)
    };
    cursor_rect(buffer, geo, line, col, geo.x)
}

fn draw_cursor<Renderer>(
    renderer: &mut Renderer,
    buffer: &cosmic_text::Buffer,
    geo: &TextGeometry,
    state: &EditorWidgetState,
    editor_buffer: &EditorBuffer,
) where
    Renderer: iced::advanced::Renderer,
{
    let now = std::time::Instant::now();
    let blink_on = now.duration_since(state.last_blink).as_millis() % 1000 < 500;
    let cursor_state = editor_buffer.cursor();
    let has_selection = cursor_state.selection.is_some();

    if blink_on && !has_selection {
        let caret = cursor_rect(buffer, geo, cursor_state.line, cursor_state.column, 0.0);
        if let Some(clipped) = geo.clip.intersection(&caret) {
            renderer.fill_quad(
                renderer::Quad {
                    bounds: clipped,
                    border: iced::Border::default(),
                    ..renderer::Quad::default()
                },
                theme::TEXT_PRIMARY,
            );
        }
    }
}

/// Whether the key is a cursor-movement key (arrows, Home, End, PageUp, PageDown).
const fn is_cursor_movement_key(key: &key::Key) -> bool {
    matches!(
        key,
        key::Key::Named(
            key::Named::ArrowLeft
                | key::Named::ArrowRight
                | key::Named::ArrowUp
                | key::Named::ArrowDown
                | key::Named::Home
                | key::Named::End
                | key::Named::PageUp
                | key::Named::PageDown
        )
    )
}

/// Map a key + modifiers to an [`EditorAction`]. `has_text` is true when the event carried text
/// (dead key / IME / AltGr), used only to tell AltGr from shortcuts on non-macOS.
#[expect(clippy::too_many_lines)]
fn map_key_to_action(
    key: &key::Key,
    modifiers: keyboard::Modifiers,
    physical_key: key::Physical,
    has_text: bool,
    single_line: bool,
    code_mode: bool,
    enter: EnterBehavior,
) -> Option<EditorAction> {
    // On macOS platform shortcuts use Cmd only; Ctrl is emacs-style. Elsewhere both trigger them.
    let km = super::detect_keyboard_mods(modifiers);
    let platform_mod = km.is_nav_platform_mod();
    let shift = modifiers.shift();
    let alt = modifiers.alt();

    // On non-macOS AltGr (Ctrl+Alt) produces text, so it is character input, not a shortcut.
    let altgr_active = km.altgr_active && has_text;

    let mv = |dir, sel| {
        Some(EditorAction::Move {
            direction: dir,
            select: sel,
        })
    };

    match key {
        key::Key::Named(named) => {
            match (named, platform_mod, shift, alt) {
                (key::Named::ArrowUp | key::Named::Home, true, s, false) => {
                    mv(CursorMove::DocStart, s)
                }
                (key::Named::ArrowDown | key::Named::End, true, s, false) => {
                    mv(CursorMove::DocEnd, s)
                }
                (key::Named::ArrowLeft, false, s, false) => mv(CursorMove::Left, s),
                (key::Named::ArrowRight, false, s, false) => mv(CursorMove::Right, s),
                (key::Named::ArrowUp, false, s, false) => mv(CursorMove::Up, s),
                (key::Named::ArrowDown, false, s, false) => mv(CursorMove::Down, s),
                (key::Named::Home, false, s, false) | (key::Named::ArrowLeft, true, s, false) => {
                    mv(CursorMove::Home, s)
                }
                (key::Named::End, false, s, false) | (key::Named::ArrowRight, true, s, false) => {
                    mv(CursorMove::End, s)
                }

                (key::Named::PageUp, false, s, false) => mv(CursorMove::PageUp, s),
                (key::Named::PageDown, false, s, false) => mv(CursorMove::PageDown, s),

                (key::Named::ArrowLeft, false, s, true) => mv(CursorMove::WordLeft, s),
                (key::Named::ArrowRight, false, s, true) => mv(CursorMove::WordRight, s),

                // Alt+Up/Down → move line up/down (no selection variant — always moves)
                (key::Named::ArrowUp, false, false, true) if code_mode => {
                    Some(EditorAction::MoveLineUp)
                }
                (key::Named::ArrowDown, false, false, true) if code_mode => {
                    Some(EditorAction::MoveLineDown)
                }

                (key::Named::Backspace, false, false, false) => Some(EditorAction::Backspace),
                (key::Named::Delete, false, false, false) => Some(EditorAction::Delete),
                (key::Named::Backspace, true, false, false) => Some(EditorAction::DeleteWordBack),
                (key::Named::Delete, true, false, false) => Some(EditorAction::DeleteWordForward),

                // Enter/Shift+Enter depend on the mode: single-line fields submit, multi-line ones
                // insert or submit per `enter`; Shift+Enter always inserts in multi-line submit
                // mode.
                (key::Named::Enter, false, shift, false) => {
                    if single_line {
                        if shift {
                            None
                        } else if enter == EnterBehavior::Submit {
                            Some(EditorAction::Submit)
                        } else {
                            None
                        }
                    } else {
                        match enter {
                            EnterBehavior::Submit if shift => Some(EditorAction::Enter),
                            EnterBehavior::Submit => Some(EditorAction::Submit),
                            EnterBehavior::Newline => Some(EditorAction::Enter),
                        }
                    }
                }

                // Space — defensive: some platforms may deliver space as Named
                (key::Named::Space, false, false, false) => Some(EditorAction::Insert(' ')),

                // Tab / Shift+Tab. macOS Ctrl+Tab belongs to the page's tab switching, so the
                // control() guard keeps it from Indent; single-line fields emit a focus-only
                // action.
                (key::Named::Tab, false, false, false)
                    if !modifiers.control() && single_line && !code_mode =>
                {
                    Some(EditorAction::FocusNext)
                }
                (key::Named::Tab, false, true, false)
                    if !modifiers.control() && single_line && !code_mode =>
                {
                    Some(EditorAction::FocusPrevious)
                }
                (key::Named::Tab, false, false, false)
                    if !modifiers.control() && !single_line && code_mode =>
                {
                    Some(EditorAction::Indent)
                }
                (key::Named::Tab, false, true, false)
                    if !modifiers.control() && !single_line && code_mode =>
                {
                    Some(EditorAction::Unindent)
                }

                _ => None,
            }
        }
        key::Key::Unidentified => None,
        key::Key::Character(ch) => {
            // Match on `to_latin()` so any keyboard layout (Cyrillic, Greek) works.
            let latin = key.to_latin(physical_key);

            // Mac-specific emacs shortcuts (Ctrl, not Cmd). Code-only.
            #[cfg(target_os = "macos")]
            {
                let ctrl = modifiers.control();
                if ctrl && !modifiers.command() && code_mode {
                    match latin {
                        Some('f') => return mv(CursorMove::Right, false),
                        Some('b') => return mv(CursorMove::Left, false),
                        Some('a') => return mv(CursorMove::Home, false),
                        Some('e') => return mv(CursorMove::End, false),
                        Some('h') => return Some(EditorAction::Backspace),
                        Some('d') => return Some(EditorAction::Delete),
                        Some('n') => return mv(CursorMove::Down, false),
                        Some('p') => return mv(CursorMove::Up, false),
                        _ => {}
                    }
                }
            }

            // SelectAll via platform mod + A; `!altgr_active` keeps AltGr+A from triggering it.
            if !altgr_active && latin == Some('a') && platform_mod && !shift {
                return Some(EditorAction::SelectAll);
            }

            if code_mode && !altgr_active && latin == Some('/') && platform_mod && !shift {
                return Some(EditorAction::ToggleLineComment);
            }

            if code_mode && !altgr_active && latin == Some('\\') && platform_mod && shift {
                return Some(EditorAction::JumpToMatchingBracket);
            }

            if code_mode && !altgr_active && latin == Some('k') && platform_mod && shift {
                return Some(EditorAction::DeleteLine);
            }

            if code_mode && !altgr_active && latin == Some('d') && platform_mod && shift {
                return Some(EditorAction::DuplicateLine);
            }

            // Undo / Redo via platform mod + Z / Shift+Z, non-code mode only (the code editor has
            // its own subscription-driven undo).
            if !code_mode && !altgr_active && latin == Some('z') {
                if km.is_shortcut_platform_mod() {
                    if shift {
                        return Some(EditorAction::Redo);
                    }
                    return Some(EditorAction::Undo);
                }
            }

            // Character input with no non-Shift modifier: use the event's character, not
            // `key.to_latin()`, which maps Cyrillic/Greek/CJK to their physical Latin keys.
            // `!modifiers.control()` keeps macOS Ctrl-only combos from falling through; elsewhere
            // `platform_mod` already covers it.
            if !platform_mod && !modifiers.control() {
                if let Some(c) = ch.chars().next() {
                    if !c.is_control() {
                        return Some(EditorAction::Insert(c));
                    }
                }
            }

            None
        }
    }
}

#[cfg(test)]
#[path = "editor_widget_tests.rs"]
mod tests;
