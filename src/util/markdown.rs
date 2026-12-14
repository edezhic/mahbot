//! Markdown classification behind the desktop's chat render: iced's parser options, and the one
//! pass finding the code regions (where a media marker is text, not an attachment) and the pictures
//! drawn in place of syntax.

use std::ops::Range;

/// iced's `markdown::parse` options: every classification must use this exact set to agree with the
/// real parse; keep in sync if iced changes.
pub(crate) fn iced_markdown_options() -> pulldown_cmark::Options {
    pulldown_cmark::Options::ENABLE_YAML_STYLE_METADATA_BLOCKS
        | pulldown_cmark::Options::ENABLE_PLUSES_DELIMITED_METADATA_BLOCKS
        | pulldown_cmark::Options::ENABLE_TABLES
        | pulldown_cmark::Options::ENABLE_STRIKETHROUGH
        | pulldown_cmark::Options::ENABLE_TASKLISTS
}

pub(crate) struct MarkdownScan {
    /// Byte ranges drawn as source code.
    pub code: Vec<Range<usize>>,
    /// Markdown pictures (`![alt](url)`) and their destinations.
    pub pictures: Vec<(Range<usize>, String)>,
}

/// The one `into_offset_iter` pass over `text` with iced's options.
#[must_use]
pub(crate) fn scan(text: &str) -> MarkdownScan {
    let mut code = Vec::new();
    let mut pictures = Vec::new();
    let mut block: Option<usize> = None;
    let mut picture: Option<(usize, String)> = None;
    for (event, range) in
        pulldown_cmark::Parser::new_ext(text, iced_markdown_options()).into_offset_iter()
    {
        match event {
            pulldown_cmark::Event::Code(_) => code.push(range),
            pulldown_cmark::Event::Start(pulldown_cmark::Tag::CodeBlock(_)) => {
                block = Some(range.start);
            }
            pulldown_cmark::Event::End(pulldown_cmark::TagEnd::CodeBlock) => {
                if let Some(start) = block.take() {
                    code.push(start..range.end);
                }
            }
            pulldown_cmark::Event::Start(pulldown_cmark::Tag::Image { dest_url, .. }) => {
                picture = Some((range.start, dest_url.into_string()));
            }
            pulldown_cmark::Event::End(pulldown_cmark::TagEnd::Image) => {
                if let Some((start, dest)) = picture.take() {
                    pictures.push((start..range.end, dest));
                }
            }
            _ => {}
        }
    }
    MarkdownScan { code, pictures }
}
