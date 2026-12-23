//! Commit diff page — view a commit's changes with syntax highlighting.
//!
//! Both sides are read via git (`run_git_show`), and files are parsed in their entirety for
//! correct multi-line tree-sitter token coloring.
//!
//! An auto-sizing tree on the left filters the scrollable diff panel on the right.
use super::diff_widget::{self, DiffBufferWidget, DiffFileBuffer};
use super::highlight::{FileHighlights, HighlightLanguage, parse_highlights};

use crate::git::commands::{
    git_is_installed, resolve_git_top_level, run_git_commit_message, run_git_show,
    run_git_show_diff,
};
use crate::git::diff_parse::{DiffContent, DiffFileStatus, DiffLineKind, parse_git_diff};

use iced::widget::Id;
use iced::widget::{Space, column, container, row, text};
use iced::{Alignment, Color, Element, Length, Task, keyboard};

use iced_fonts::lucide;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use super::theme;
use super::widgets::{self, FileTree, TreeNavDirection};

const MAX_DIFF_LINES: usize = 20000;
const MAX_HUNKS: usize = 1000;

/// `None` matches every file.
///
/// Applied identically in `compute_truncation_index`, `build_diff_content` and
/// `diff_widget::build_file_buffers`, so truncation boundaries and rendered content agree.
pub(super) fn file_matches_selection(file: &DiffFile, selected_file: Option<&str>) -> bool {
    selected_file.is_none_or(|sel| file.path == sel)
}

/// The first [`DiffFile`] that would exceed either `max_hunks` or `max_lines`, or `None` when all
/// files fit or `limits` is `None`.
///
/// Truncation is **file-boundary only** — no mid-hunk or mid-file cut-off. Binary files consume
/// no capacity but occupy array positions, which the index accounts for. The `selected_file` filter
/// is the renderers' own, through [`file_matches_selection`].
pub(super) fn compute_truncation_index(
    diff_files: &[DiffFile],
    selected_file: Option<&str>,
    limits: Option<(usize, usize)>,
) -> Option<usize> {
    let (max_hunks, max_lines) = limits?;
    let mut total_hunks = 0usize;
    let mut total_lines = 0usize;

    for (idx, file) in diff_files.iter().enumerate() {
        if !file_matches_selection(file, selected_file) {
            continue;
        }

        if !file.has_parseable_content() {
            continue;
        }

        let file_hunks = file.hunks.len();
        let file_lines: usize = file.hunks.iter().map(|h| h.lines.len()).sum();

        if total_hunks + file_hunks > max_hunks || total_lines + file_lines > max_lines {
            return Some(idx);
        }

        total_hunks += file_hunks;
        total_lines += file_lines;
    }

    None
}

const FILE_HEADER_COLOR: Color = theme::STATUS_WARNING;
const RENAME_COLOR: Color = theme::ACCENT_LIGHT;

#[derive(Debug, Clone)]
pub enum DiffMessage {
    DiffLoaded(u64, Result<Vec<DiffFile>, String>),
    ToggleDir(String),
    SelectFile(String),
    TreeFocusToggled,
    TreeNavUp,
    TreeNavDown,
    TreeNavEnter,
    TreeNavLeft,
    TreeNavRight,
    TreeScrolled(f32, f32),
    CommitInWorkspace { path: String, hash: String },
    CommitMessageFetched(String, Option<String>),
    ClearCommitState,
}

#[derive(Debug, Clone)]
pub struct DiffFile {
    dfile: crate::git::diff_parse::DiffFile,
    pub old_highlights: Option<FileHighlights>,
    pub new_highlights: Option<FileHighlights>,
    pub add_count: usize,
    pub remove_count: usize,
}

impl std::ops::Deref for DiffFile {
    type Target = crate::git::diff_parse::DiffFile;

    fn deref(&self) -> &Self::Target {
        &self.dfile
    }
}

impl DiffFile {
    #[must_use]
    pub fn from_parsed(
        dfile: crate::git::diff_parse::DiffFile,
        old_highlights: Option<FileHighlights>,
        new_highlights: Option<FileHighlights>,
    ) -> Self {
        let (add_count, remove_count) = count_lines(&dfile);
        Self {
            dfile,
            old_highlights,
            new_highlights,
            add_count,
            remove_count,
        }
    }
}

enum CountsSlot {
    Binary,
    Stats { added: i64, removed: i64 },
    Unchanged,
}

#[expect(clippy::cast_possible_wrap)] // usize line counts → i64 for diff_stats_row
fn counts_slot(file: Option<&DiffFile>) -> CountsSlot {
    match file {
        Some(f) if f.content == DiffContent::Binary => CountsSlot::Binary,
        Some(f) if f.add_count > 0 || f.remove_count > 0 => CountsSlot::Stats {
            added: f.add_count as i64,
            removed: f.remove_count as i64,
        },
        _ => CountsSlot::Unchanged,
    }
}

fn diff_pane_container<'a>(
    content: impl Into<Element<'a, DiffMessage>>,
) -> Element<'a, DiffMessage> {
    container(content)
        .padding([theme::PAD_8, theme::PAD_12])
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::base_container_style)
        .into()
}

pub struct DiffState {
    error: Option<String>,
    generation: u64,
    diff_files: Vec<DiffFile>,
    diff_loading: bool,
    diff_has_loaded: bool,
    status_message: Option<String>,
    file_tree: FileTree,
    selected_file: Option<String>,
    file_buffers: Vec<DiffFileBuffer>,
    current_commit_ref: Option<String>,
    current_commit_message: Option<String>,
    /// The next successful [`DiffMessage::DiffLoaded`] expands every directory, then clears this.
    tree_auto_expand_pending: bool,
}

impl DiffState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            error: None,
            generation: 0,
            diff_files: Vec::new(),
            diff_loading: false,
            diff_has_loaded: false,
            status_message: None,
            file_tree: FileTree::new(Id::new("diff_tree_panel")),
            selected_file: None,
            file_buffers: Vec::new(),
            current_commit_ref: None,
            current_commit_message: None,
            tree_auto_expand_pending: false,
        }
    }

    /// Callers that also set `diff_loading`, `diff_has_loaded` or `generation` do so after this.
    fn clear_diff_state(&mut self) {
        self.error = None;
        self.status_message = None;
        self.file_tree.nodes.clear();
        self.file_tree.expanded_dirs.clear();
        self.selected_file = None;
        self.diff_files.clear();
        self.file_buffers.clear();
        self.current_commit_ref = None;
        self.current_commit_message = None;
        self.tree_auto_expand_pending = true;
    }

    #[must_use]
    pub fn commit_message(&self) -> Option<&str> {
        self.current_commit_message.as_deref()
    }

    #[must_use]
    pub fn commit_short_hash(&self) -> Option<&str> {
        self.current_commit_ref
            .as_deref()
            .map(|h| h.get(..7).unwrap_or(h))
    }

    pub fn subscription() -> iced::Subscription<DiffMessage> {
        // Ctrl+B toggles tree focus; arrow/Enter are ignored unless it is focused. The closure must
        // stay non-capturing: iced validates that in release builds. Escape-dismiss is deliberately
        // NOT wired, so do not re-add the variant without mapping it here.
        keyboard::listen().filter_map(|event| {
            use keyboard::Key;
            let (key, modifiers, physical_key) = super::parse_key_press(event)?;
            let km = super::detect_keyboard_mods(modifiers);
            if !km.altgr_active && km.is_cmd && key.to_latin(physical_key) == Some('b') {
                return Some(DiffMessage::TreeFocusToggled);
            }
            match &key {
                Key::Named(named) => match named {
                    keyboard::key::Named::ArrowUp => Some(DiffMessage::TreeNavUp),
                    keyboard::key::Named::ArrowDown => Some(DiffMessage::TreeNavDown),
                    keyboard::key::Named::ArrowLeft => Some(DiffMessage::TreeNavLeft),
                    keyboard::key::Named::ArrowRight => Some(DiffMessage::TreeNavRight),
                    keyboard::key::Named::Enter => Some(DiffMessage::TreeNavEnter),
                    _ => None,
                },
                _ => None,
            }
        })
    }

    /// Sets `diff_loading` and increments the generation counter, which drops stale results.
    fn spawn_diff_load(&mut self, path: PathBuf, hash: String) -> Task<DiffMessage> {
        self.diff_loading = true;
        self.generation = self.generation.wrapping_add(1);
        let generation_num = self.generation;
        Task::perform(
            async move { load_commit_diff(&path, &hash).await },
            move |r| DiffMessage::DiffLoaded(generation_num, r),
        )
    }

    /// Show `hash` of the repository at `path`.
    fn show_commit(&mut self, path: PathBuf, hash: String) -> Task<DiffMessage> {
        self.clear_diff_state();
        self.current_commit_ref = Some(hash.clone());
        self.diff_has_loaded = false;

        let msg_path = path.clone();
        let msg_hash = hash.clone();
        let msg_hash_for_git = hash.clone();
        let msg_task = Task::perform(
            async move {
                run_git_commit_message(&msg_path, &msg_hash_for_git)
                    .await
                    .ok()
            },
            move |msg| DiffMessage::CommitMessageFetched(msg_hash, msg),
        );

        Task::batch([self.spawn_diff_load(path, hash), msg_task])
    }

    #[expect(clippy::too_many_lines)]
    pub fn update(&mut self, msg: DiffMessage) -> Task<DiffMessage> {
        match msg {
            DiffMessage::DiffLoaded(generation_num, result) => {
                if generation_num != self.generation {
                    return Task::none();
                }
                self.diff_loading = false;
                self.diff_has_loaded = true;
                self.error = None;
                self.status_message = None;
                match result {
                    Ok(files) => {
                        if files.is_empty() {
                            self.status_message =
                                Some("No files changed in this commit.".to_string());
                        }
                        self.file_tree.nodes = build_tree(&files);
                        // First load for this commit; a later load does not reset it.
                        if self.tree_auto_expand_pending {
                            collect_dir_paths(
                                &self.file_tree.nodes,
                                &mut self.file_tree.expanded_dirs,
                            );
                            self.tree_auto_expand_pending = false;
                        }
                        if let Some(ref sel) = self.selected_file {
                            if !files.iter().any(|f| f.path == *sel) {
                                self.selected_file = None;
                            }
                        }
                        self.diff_files = files;
                        self.rebuild_file_buffers();
                        self.file_tree.rebuild_visible();
                    }
                    Err(e) => {
                        self.error = Some(e);
                        self.diff_files = Vec::new();
                        self.file_tree.nodes = Vec::new();
                        self.selected_file = None;
                        self.file_tree.rebuild_visible();
                    }
                }
                Task::none()
            }
            DiffMessage::CommitInWorkspace { path, hash } => {
                self.show_commit(PathBuf::from(path), hash)
            }
            DiffMessage::CommitMessageFetched(hash, msg) => {
                if self.current_commit_ref.as_deref() == Some(&hash) {
                    self.current_commit_message = msg;
                }
                Task::none()
            }
            DiffMessage::ClearCommitState => {
                self.current_commit_ref = None;
                self.current_commit_message = None;
                // A load still in flight belongs to the closed view; its result is dropped.
                self.generation = self.generation.wrapping_add(1);
                self.diff_loading = false;
                Task::none()
            }
            DiffMessage::ToggleDir(path) => {
                self.file_tree.tree_focused = true;
                if self.file_tree.expanded_dirs.contains(&path) {
                    self.file_tree.expanded_dirs.remove(&path);
                    return self
                        .file_tree
                        .collapse_dir_and_keep_focus::<DiffMessage>(&path);
                }
                self.file_tree.expanded_dirs.insert(path.clone());
                self.file_tree.rebuild_visible();
                self.file_tree.focus_path(&path);
                Task::none()
            }
            DiffMessage::SelectFile(path) => {
                // Focus the tree, so arrow keys navigate it instead of the diff pane.
                self.file_tree.tree_focused = true;
                self.file_tree.focus_path(&path);
                if self.selected_file.as_deref() == Some(&path) {
                    self.selected_file = None;
                } else {
                    self.selected_file = Some(path);
                }
                self.rebuild_file_buffers();
                Task::none()
            }
            DiffMessage::TreeFocusToggled => {
                self.file_tree.tree_focused = !self.file_tree.tree_focused;
                if self.file_tree.tree_focused && self.file_tree.visible_tree_nodes.is_empty() {
                    self.file_tree.rebuild_visible();
                }
                if !self.file_tree.tree_focused || self.file_tree.visible_tree_nodes.is_empty() {
                    self.file_tree.tree_focused = false;
                }
                Task::none()
            }
            DiffMessage::TreeScrolled(scroll_y, viewport_h) => {
                self.file_tree.scroll_y = scroll_y;
                self.file_tree.viewport_h = Some(viewport_h);
                Task::none()
            }
            DiffMessage::TreeNavUp => self
                .file_tree
                .nav_and_scroll::<DiffMessage>(TreeNavDirection::Up),
            DiffMessage::TreeNavDown => self
                .file_tree
                .nav_and_scroll::<DiffMessage>(TreeNavDirection::Down),
            DiffMessage::TreeNavEnter => {
                let Some((_idx, path, is_dir)) = self.file_tree.focused_tree_node() else {
                    return Task::none();
                };
                if self.file_tree.focused_is_expanded_dir() {
                    self.file_tree.expanded_dirs.remove(&path);
                    return self
                        .file_tree
                        .collapse_dir_and_keep_focus::<DiffMessage>(&path);
                }
                if is_dir {
                    self.file_tree.expanded_dirs.insert(path.clone());
                    return self
                        .file_tree
                        .expand_dir_and_focus_first_child::<DiffMessage>(&path);
                }
                Task::done(DiffMessage::SelectFile(path))
            }
            DiffMessage::TreeNavLeft => {
                let Some((_idx, path, _)) = self.file_tree.focused_tree_node() else {
                    return Task::none();
                };

                if self.file_tree.focused_is_expanded_dir() {
                    self.file_tree.expanded_dirs.remove(&path);
                    return self
                        .file_tree
                        .collapse_dir_and_keep_focus::<DiffMessage>(&path);
                }

                self.file_tree.focus_parent::<DiffMessage>()
            }
            DiffMessage::TreeNavRight => {
                let Some((idx, path, is_dir)) = self.file_tree.focused_tree_node() else {
                    return Task::none();
                };

                if !is_dir {
                    return Task::none();
                }

                if !self.file_tree.expanded_dirs.contains(&path) {
                    self.file_tree.expanded_dirs.insert(path.clone());
                    return self
                        .file_tree
                        .expand_dir_and_focus_first_child::<DiffMessage>(&path);
                }

                self.file_tree.focus_next_row::<DiffMessage>(idx)
            }
        }
    }

    pub fn view(&self) -> Element<'_, DiffMessage> {
        if let Some(ref err) = self.error {
            widgets::error_banner(err)
        } else if let Some(ref s) = self.status_message {
            diff_pane_container(text(s).size(theme::TEXT_13).color(theme::TEXT_SECONDARY))
        } else if self.diff_loading && !self.diff_has_loaded {
            diff_pane_container(widgets::loading_text())
        } else {
            self.build_split_view()
        }
    }

    fn build_split_view(&self) -> Element<'_, DiffMessage> {
        let tree_panel = self.build_tree_panel();
        let diff_panel = self.build_diff_content();

        row![tree_panel, diff_panel]
            .spacing(0)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn build_tree_panel(&self) -> Element<'_, DiffMessage> {
        let nodes = &self.file_tree.nodes;
        let count = nodes.len();
        let elements: Vec<Element<'_, DiffMessage>> = nodes
            .iter()
            .enumerate()
            .map(|(i, n)| self.render_tree_node(n, 0, 0, i == count - 1))
            .collect();
        // Natural width of every row: guide (depth*2 chars at 14px) + icon + 4px gap + name, plus
        // the ± counts.
        let row_widths = widgets::collect_tree_row_widths(
            &self.file_tree.nodes,
            &self.file_tree.expanded_dirs,
            |node, depth| {
                let guide_chars = depth * 2;
                if node.is_dir {
                    widgets::tree_row_natural_width(
                        guide_chars,
                        widgets::TREE_ICON_SIZE,
                        &node.name,
                        widgets::TREE_FONT_SIZE,
                        None,
                        None,
                    )
                } else {
                    // File rows always render a counts slot, even when it is empty.
                    let (add_label, rem_label) = match counts_slot(
                        self.diff_files.iter().find(|f| f.path == node.full_path),
                    ) {
                        CountsSlot::Binary => ("binary".to_string(), String::new()),
                        CountsSlot::Stats { added, removed } => (
                            if added > 0 {
                                format!("+{added}")
                            } else {
                                String::new()
                            },
                            if removed > 0 {
                                format!("\u{2212}{removed}")
                            } else {
                                String::new()
                            },
                        ),
                        CountsSlot::Unchanged => (String::new(), String::new()),
                    };
                    widgets::tree_row_natural_width(
                        guide_chars,
                        widgets::TREE_ICON_SIZE,
                        &node.name,
                        widgets::TREE_FONT_SIZE,
                        None,
                        Some((add_label.as_str(), rem_label.as_str())),
                    )
                }
            },
        );
        widgets::build_tree_panel(&self.file_tree, elements, &row_widths, 0.0, |viewport| {
            DiffMessage::TreeScrolled(viewport.absolute_offset().y, viewport.bounds().height)
        })
    }

    fn render_tree_node<'a>(
        &'a self,
        node: &'a widgets::TreeNode,
        depth: usize,
        ancestor_mask: u64,
        is_last: bool,
    ) -> Element<'a, DiffMessage> {
        widgets::render_tree_node(
            node.is_dir,
            || self.render_dir_node(node, depth, ancestor_mask, is_last),
            || self.render_file_node(node, depth, ancestor_mask, is_last),
        )
    }

    fn render_dir_node<'a>(
        &'a self,
        node: &'a widgets::TreeNode,
        depth: usize,
        ancestor_mask: u64,
        is_last: bool,
    ) -> Element<'a, DiffMessage> {
        let is_expanded = self.file_tree.expanded_dirs.contains(&node.full_path);
        let icon: iced::widget::Text<'static, iced::Theme, iced::Renderer> = if is_expanded {
            lucide::folder_open()
        } else {
            lucide::folder()
        };
        let icon_color = if is_expanded {
            theme::ACCENT_LIGHT
        } else {
            theme::TEXT_MUTED
        };

        let guide = widgets::tree_guide_prefix(ancestor_mask, depth, is_last);
        let icon_element: Element<'_, DiffMessage> =
            icon.size(widgets::TREE_ICON_SIZE).color(icon_color).into();
        let name_element: Element<'_, DiffMessage> = text(&node.name)
            .size(widgets::TREE_FONT_SIZE)
            .color(theme::TEXT_SECONDARY)
            .into();

        let header_row = widgets::tree_row(guide, icon_element, name_element, None);

        let full_path = node.full_path.clone();
        let is_focused = widgets::tree_node_focused(&self.file_tree, &node.full_path);

        let header_btn = widgets::tree_node_button(
            header_row,
            is_focused,
            Some(DiffMessage::ToggleDir(full_path)),
        );

        let mut col = column![header_btn].spacing(0);
        if is_expanded {
            for elem in widgets::render_tree_children(
                &node.children,
                depth,
                ancestor_mask,
                is_last,
                |child, d, mask, last| self.render_tree_node(child, d, mask, last),
            ) {
                col = col.push(elem);
            }
        }
        col.into()
    }

    fn render_file_node<'a>(
        &'a self,
        node: &'a widgets::TreeNode,
        depth: usize,
        ancestor_mask: u64,
        is_last: bool,
    ) -> Element<'a, DiffMessage> {
        let file = self.diff_files.iter().find(|f| f.path == node.full_path);
        let is_selected = self.selected_file.as_deref() == Some(&node.full_path);

        let guide = widgets::tree_guide_prefix(ancestor_mask, depth, is_last);

        let (icon, icon_color) = if let Some(f) = file {
            if f.status == DiffFileStatus::Renamed {
                (lucide::arrow_right(), RENAME_COLOR)
            } else if f.status == DiffFileStatus::Added {
                (lucide::file_plus(), FILE_HEADER_COLOR)
            } else if f.status == DiffFileStatus::Deleted {
                (lucide::file_minus(), FILE_HEADER_COLOR)
            } else if f.content == DiffContent::Binary {
                (lucide::file(), theme::TEXT_MUTED)
            } else {
                (lucide::file_text(), FILE_HEADER_COLOR)
            }
        } else {
            (lucide::file_text(), FILE_HEADER_COLOR)
        };

        let counts: Element<'_, DiffMessage> = match counts_slot(file) {
            CountsSlot::Binary => text("binary")
                .size(theme::TEXT_10)
                .color(theme::TEXT_SECONDARY)
                .into(),
            CountsSlot::Stats { added, removed } => {
                widgets::diff_stats_row(added, removed, 10.0).into()
            }
            CountsSlot::Unchanged => text("").size(theme::TEXT_10).into(),
        };

        let name_color = if is_selected {
            theme::TEXT_PRIMARY
        } else {
            theme::TEXT_SECONDARY
        };
        let name_weight = if is_selected {
            iced::font::Weight::Bold
        } else {
            iced::font::Weight::Normal
        };

        let icon_element: Element<'_, DiffMessage> =
            icon.size(widgets::TREE_ICON_SIZE).color(icon_color).into();
        let name_element: Element<'_, DiffMessage> = text(&node.name)
            .size(widgets::TREE_FONT_SIZE)
            .color(name_color)
            .font(iced::Font {
                weight: name_weight,
                ..theme::FONT_REGULAR
            })
            .into();

        let btn_row = widgets::tree_row(guide, icon_element, name_element, Some(counts));

        let full_path = node.full_path.clone();
        let is_focused = widgets::tree_node_focused(&self.file_tree, &node.full_path);

        widgets::tree_node_button(
            btn_row,
            is_selected || is_focused,
            Some(DiffMessage::SelectFile(full_path)),
        )
    }

    #[expect(clippy::too_many_lines)]
    fn build_diff_content(&self) -> Element<'_, DiffMessage> {
        if self.diff_files.is_empty() {
            return widgets::page_bare(widgets::vscroll(column![]));
        }

        let truncate_at = compute_truncation_index(
            &self.diff_files,
            self.selected_file.as_deref(),
            Some((MAX_HUNKS, MAX_DIFF_LINES)),
        );
        let mut rows: Vec<Element<'_, DiffMessage>> = Vec::new();
        let mut truncated = false;
        let mut buffer_idx = 0usize;

        for (idx, file) in self.diff_files.iter().enumerate() {
            if !file_matches_selection(file, self.selected_file.as_deref()) {
                continue;
            }

            if let Some(limit) = truncate_at {
                if idx >= limit {
                    truncated = true;
                    break;
                }
            }

            let (header_label, header_icon) = if file.status == DiffFileStatus::Renamed {
                (
                    format!(
                        "Rename: {} \u{2192} {}",
                        file.old_path.as_deref().unwrap_or("?"),
                        file.path
                    ),
                    lucide::arrow_right::<iced::Theme, iced::Renderer>(),
                )
            } else if file.status == DiffFileStatus::Added {
                (
                    format!("New file: {}", file.path),
                    lucide::file_plus::<iced::Theme, iced::Renderer>(),
                )
            } else if file.status == DiffFileStatus::Deleted {
                (
                    format!("Deleted: {}", file.path),
                    lucide::file_minus::<iced::Theme, iced::Renderer>(),
                )
            } else {
                (
                    file.path.clone(),
                    lucide::file_text::<iced::Theme, iced::Renderer>(),
                )
            };

            // The band spans the content width, so it sits at the uniform 8px inset.
            rows.push(
                container(
                    row![
                        header_icon.size(theme::TEXT_12).color(FILE_HEADER_COLOR),
                        Space::new().width(theme::SPACE_6),
                        text(header_label)
                            .size(theme::TEXT_12)
                            .color(FILE_HEADER_COLOR),
                    ]
                    .align_y(Alignment::Center),
                )
                .width(Length::Fill)
                .padding([theme::PAD_6, theme::PAD_4])
                .style(move |_t: &iced::Theme| iced::widget::container::Style {
                    background: Some(iced::Background::Color(theme::DIFF_FILE_HEADER_BG)),
                    ..Default::default()
                })
                .into(),
            );

            match file.content {
                DiffContent::Binary => {
                    rows.push(
                        container(
                            text(format!("Binary file: {}", file.path))
                                .size(theme::TEXT_13)
                                .color(theme::TEXT_MUTED),
                        )
                        .padding([theme::PAD_2, theme::PAD_4])
                        .into(),
                    );
                    continue;
                }
                DiffContent::Parseable => {}
            }

            if let Some(buf) = self.file_buffers.get(buffer_idx) {
                buffer_idx += 1;

                rows.push(iced::Element::new(DiffBufferWidget::new(buf)));
            }
        }

        if truncated {
            rows.push(
                container(
                    text(format!(
                        "\u{26a0} Diff truncated (max {MAX_DIFF_LINES} lines / {MAX_HUNKS} hunks)",
                    ))
                    .size(theme::TEXT_12)
                    .color(theme::STATUS_WARNING),
                )
                .padding([theme::PAD_8, theme::PAD_4])
                .into(),
            );
        }

        widgets::page_bare(widgets::vscroll(
            column(rows).spacing(0).width(Length::Fill),
        ))
    }

    fn rebuild_file_buffers(&mut self) {
        if self.diff_files.is_empty() {
            self.file_buffers.clear();
            return;
        }
        self.file_buffers = diff_widget::build_file_buffers(
            &self.diff_files,
            self.selected_file.as_deref(),
            Some((MAX_HUNKS, MAX_DIFF_LINES)),
        );
    }
}

async fn load_commit_diff(root: &Path, hash: &str) -> Result<Vec<DiffFile>, String> {
    if !git_is_installed().await {
        return Err("Git is not installed.".to_string());
    }
    let Some(root) = resolve_git_top_level(root) else {
        return Err("This workspace is not a git repository.".to_string());
    };

    let diff_output = run_git_show_diff(&root, hash)
        .await
        .map_err(|e| format!("Failed to run git diff: {e}"))?;
    let parsed = parse_git_diff(&diff_output);
    let mut files: Vec<DiffFile> = Vec::with_capacity(parsed.len());
    for dfile in parsed {
        let (old_hl, new_hl) = if dfile.has_parseable_content() {
            compute_highlights(&dfile, &root, hash).await
        } else {
            (None, None)
        };
        files.push(DiffFile::from_parsed(dfile, old_hl, new_hl));
    }
    Ok(files)
}

fn count_lines(dfile: &crate::git::diff_parse::DiffFile) -> (usize, usize) {
    let mut add = 0;
    let mut remove = 0;
    for hunk in &dfile.hunks {
        for line in &hunk.lines {
            match line.kind {
                DiffLineKind::Added => add += 1,
                DiffLineKind::Removed => remove += 1,
                DiffLineKind::Context => {}
            }
        }
    }
    (add, remove)
}

async fn compute_highlights(
    dfile: &crate::git::diff_parse::DiffFile,
    repo_root: &Path,
    commit_ref: &str,
) -> (Option<FileHighlights>, Option<FileHighlights>) {
    let lang = HighlightLanguage::from_path(&dfile.path);
    let Some(lang) = lang else {
        return (None, None);
    };

    // Parsers are built in the async task, off the UI thread; old and new run concurrently to
    // overlap I/O.
    let (old_hl, new_hl) = tokio::join!(
        compute_old_highlights(dfile, repo_root, lang, commit_ref),
        compute_new_highlights(dfile, repo_root, lang, commit_ref),
    );

    (old_hl, new_hl)
}

async fn compute_old_highlights(
    dfile: &crate::git::diff_parse::DiffFile,
    repo_root: &Path,
    lang: HighlightLanguage,
    commit_ref: &str,
) -> Option<FileHighlights> {
    if dfile.status == DiffFileStatus::Added {
        return None;
    }

    let old_path = dfile.old_path.as_deref().unwrap_or(&dfile.path);
    let show_ref = format!("{commit_ref}~1");
    let content = run_git_show(repo_root, old_path, &show_ref).await?;

    parse_highlights(&content, lang)
}

async fn compute_new_highlights(
    dfile: &crate::git::diff_parse::DiffFile,
    repo_root: &Path,
    lang: HighlightLanguage,
    commit_ref: &str,
) -> Option<FileHighlights> {
    if dfile.status == DiffFileStatus::Deleted {
        return None;
    }

    // Historical commit: read from git, NOT from disk — the working-tree path may not match.
    let content = run_git_show(repo_root, &dfile.path, commit_ref).await?;

    parse_highlights(&content, lang)
}

fn build_tree(files: &[DiffFile]) -> Vec<widgets::TreeNode> {
    let mut roots = Vec::new();
    for file in files {
        let components: Vec<&str> = file.path.split('/').collect();
        insert_tree_path(&mut roots, &components, "");
    }
    FileTree::sort_nodes(&mut roots);
    roots
}

fn tree_node(name: &str, path: String, is_dir: bool) -> widgets::TreeNode {
    widgets::TreeNode {
        name: name.to_string(),
        full_path: path,
        is_dir,
        children: Vec::new(),
    }
}

/// Insert `components` under `nodes`, creating intermediate directories along the accumulated
/// `parent_path`. A file sharing a name with a directory becomes a self-named child inside it,
/// regardless of which one was inserted first.
fn insert_tree_path(nodes: &mut Vec<widgets::TreeNode>, components: &[&str], parent_path: &str) {
    let Some((name, rest)) = components.split_first() else {
        return;
    };
    let is_dir = !rest.is_empty();
    let path = if parent_path.is_empty() {
        (*name).to_string()
    } else {
        format!("{parent_path}/{name}")
    };
    let idx = if let Some(idx) = nodes.iter().position(|node| node.name == *name) {
        let node = &mut nodes[idx];
        if is_dir != node.is_dir {
            if is_dir {
                node.is_dir = true;
            }
            node.children.push(tree_node(name, path.clone(), false));
        }
        idx
    } else {
        nodes.push(tree_node(name, path.clone(), is_dir));
        nodes.len() - 1
    };
    if is_dir {
        insert_tree_path(&mut nodes[idx].children, rest, &path);
    }
}

fn collect_dir_paths(nodes: &[widgets::TreeNode], paths: &mut HashSet<String>) {
    for node in nodes {
        if node.is_dir {
            paths.insert(node.full_path.clone());
            collect_dir_paths(&node.children, paths);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_tree_shapes_nested_paths_sorting_and_collisions() {
        let file = |path: &str| {
            DiffFile::from_parsed(
                crate::git::diff_parse::DiffFile::new(
                    path.to_string(),
                    Vec::new(),
                    DiffFileStatus::Modified,
                ),
                None,
                None,
            )
        };
        let shape = |nodes: &[widgets::TreeNode]| {
            fn walk(nodes: &[widgets::TreeNode], depth: usize, out: &mut Vec<String>) {
                for node in nodes {
                    out.push(format!(
                        "{}{} dir={} path={}",
                        "  ".repeat(depth),
                        node.name,
                        node.is_dir,
                        node.full_path
                    ));
                    walk(&node.children, depth + 1, out);
                }
            }
            let mut out = Vec::new();
            walk(nodes, 0, &mut out);
            out
        };
        let expected = [
            "baz dir=true path=baz",
            "  baz dir=false path=baz",
            "  qux.txt dir=false path=baz/qux.txt",
            "foo dir=true path=foo",
            "  bar.txt dir=false path=foo/bar.txt",
            "  foo dir=false path=foo",
            "src dir=true path=src",
            "  gui dir=true path=src/gui",
            "    diff.rs dir=false path=src/gui/diff.rs",
            "  main.rs dir=false path=src/main.rs",
            "README.md dir=false path=README.md",
        ];
        let paths = [
            "src/gui/diff.rs",
            "README.md",
            "src/main.rs",
            "foo",
            "foo/bar.txt",
            "baz/qux.txt",
            "baz",
        ];

        let files: Vec<DiffFile> = paths.iter().map(|path| file(path)).collect();
        assert_eq!(shape(&build_tree(&files)), expected);

        let reversed: Vec<DiffFile> = paths.iter().rev().map(|path| file(path)).collect();
        assert_eq!(
            shape(&build_tree(&reversed)),
            expected,
            "file/directory collisions must not depend on insertion order"
        );
    }

    #[tokio::test]
    async fn load_commit_diff_loads_changed_file_from_temp_repo() {
        let (_dir, repo_path) = crate::util::test::init_temp_repo();
        std::fs::write(repo_path.join("test.txt"), b"line1\nline2 changed\nline3\n").unwrap();
        std::fs::write(repo_path.join("added.txt"), b"new\n").unwrap();
        crate::git::commands::run_git_command(&repo_path, &["add", "-A"])
            .await
            .unwrap();
        crate::git::commands::run_git_command(&repo_path, &["commit", "-q", "-m", "Change"])
            .await
            .unwrap();
        let hash = crate::git::commands::run_git_command(&repo_path, &["rev-parse", "HEAD"])
            .await
            .unwrap();
        let hash = hash.trim();

        let files = load_commit_diff(&repo_path, hash).await.unwrap();
        let modified = files
            .iter()
            .find(|f| f.path == "test.txt")
            .expect("modified file listed");
        assert_eq!(modified.status, DiffFileStatus::Modified);
        assert_eq!((modified.add_count, modified.remove_count), (1, 1));
        let added = files
            .iter()
            .find(|f| f.path == "added.txt")
            .expect("added file listed");
        assert_eq!(added.status, DiffFileStatus::Added);
        assert_eq!((added.add_count, added.remove_count), (1, 0));
        assert_eq!(files.len(), 2);
    }
}
