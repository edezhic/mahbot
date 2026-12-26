//! One line about what an active card's agent on the Agents page is doing now, from its newest
//! step's narration else its reasoning, as whole sentences within the card's budget. Markdown is
//! stripped first, but code characters — an underscore inside an identifier or a `__dunder__` name
//! — stay.

use crate::util::markdown::iced_markdown_options;

/// Character budget of the line: one record, ellipsis included.
const MAX_LINE_CHARS: usize = 200;

/// How much text is scanned for sentences and kept as hover: this runs per render.
const MAX_SCAN_CHARS: usize = 2_000;

const MIN_SENTENCE_CHARS: usize = 20;

const CLOSERS: [char; 7] = ['"', '\'', '”', '’', '»', ')', ']'];

pub(crate) struct Line<'a> {
    pub(crate) text: String,
    /// The step's reasoning, cut to [`MAX_SCAN_CHARS`], as hover text; blank is none.
    pub(crate) hover: Option<&'a str>,
}

/// The line of a step: its narration when that yields a line, else its reasoning. `None` when the
/// step carries no usable text, and the caller keeps its line.
pub(crate) fn line_for_step<'a>(
    narration: &'a str,
    reasoning: Option<&'a str>,
) -> Option<Line<'a>> {
    // The whole block is never copied into the hover: the tooltip shows the prefix the picker read.
    let hover = reasoning
        .map(bounded_prefix)
        .filter(|reasoning| !reasoning.trim().is_empty());
    let text = match pick_line(bounded_prefix(narration)) {
        // A narration that strips to nothing (a rule, an image marker, an emoji) is not text for
        // the reader: use the reasoning instead of holding an older line.
        Some(text) => text,
        None => pick_line(hover?)?,
    };
    Some(Line { text, hover })
}

/// The line for one block already cut to [`MAX_SCAN_CHARS`]: whole sentences packed up to
/// [`MAX_LINE_CHARS`], and — when none qualifies — the last complete sentence.
fn pick_line(text: &str) -> Option<String> {
    let plain = plain_text(text);
    let (sentences, fragment) = split_sentences(&plain);
    let mut readable = sentences
        .iter()
        .copied()
        .filter(|s| s.chars().count() >= MIN_SENTENCE_CHARS);
    let line = match readable.next() {
        Some(first) if first.chars().count() > MAX_LINE_CHARS => cut_at_word(first),
        Some(first) => {
            let mut line = first.to_string();
            for next in readable {
                if line.chars().count() + 1 + next.chars().count() > MAX_LINE_CHARS {
                    break;
                }
                line.push(' ');
                line.push_str(next);
            }
            line
        }
        None => cut_at_word(sentences.last().copied().unwrap_or(fragment)),
    };
    (!line.is_empty() && line.chars().any(char::is_alphanumeric)).then_some(line)
}

fn bounded_prefix(text: &str) -> &str {
    match text.char_indices().nth(MAX_SCAN_CHARS) {
        Some((cut, _)) => &text[..cut],
        None => text,
    }
}

/// A markdown block's text with its syntax stripped; fenced and indented code goes whole, since
/// source is not a status line.
fn plain_text(text: &str) -> String {
    use pulldown_cmark::{Event, Tag, TagEnd};
    let mut out = String::with_capacity(text.len());
    let mut boundary = false;
    let mut code_block = false;
    for (event, span) in
        pulldown_cmark::Parser::new_ext(text, iced_markdown_options()).into_offset_iter()
    {
        match event {
            Event::Start(Tag::CodeBlock(_)) => code_block = true,
            Event::End(TagEnd::CodeBlock) => code_block = false,
            _ if code_block => {}
            Event::Text(text) | Event::Code(text) => {
                push_separator(&mut out, &mut boundary);
                out.push_str(&text);
            }
            // pulldown-cmark cannot tell `__init__` from `__strong__`, but the source span can: a
            // `__` pair around one unspaced word is an identifier and keeps its markers.
            Event::Start(Tag::Strong) | Event::End(TagEnd::Strong)
                if dunder_markers(&text[span.clone()]) =>
            {
                push_separator(&mut out, &mut boundary);
                out.push_str("__");
            }
            // An inline boundary is not a word break: `**parser**'s` is one word.
            Event::Start(
                Tag::Emphasis
                | Tag::Strong
                | Tag::Strikethrough
                | Tag::Link { .. }
                | Tag::Image { .. },
            )
            | Event::End(
                TagEnd::Emphasis
                | TagEnd::Strong
                | TagEnd::Strikethrough
                | TagEnd::Link
                | TagEnd::Image,
            ) => {}
            _ => boundary = true,
        }
    }
    let mut plain = String::with_capacity(out.len());
    for word in out.split(is_separator) {
        let word = word.trim_start_matches(BULLETS);
        if word.is_empty() {
            continue;
        }
        if !plain.is_empty() {
            plain.push(' ');
        }
        plain.push_str(word);
    }
    plain
}

fn dunder_markers(span: &str) -> bool {
    span.strip_circumfix("__", "__").is_some_and(|body| {
        !body.is_empty() && !body.contains(|c: char| c.is_whitespace() || c == '`')
    })
}

fn push_separator(out: &mut String, boundary: &mut bool) {
    if std::mem::take(boundary) && !out.is_empty() {
        out.push(' ');
    }
}

/// Bullet glyphs typed as decoration, not a list marker.
const BULLETS: &[char] = &['•', '·', '‣', '∙', '▪', '●', '◦'];

/// Characters the line never shows: whitespace, controls, and the format characters providers leak.
fn is_separator(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(
            c,
            '\u{00ad}' | '\u{200b}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}' | '\u{feff}'
        )
}

fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// Plain text split into whole sentences and the trailing fragment without a terminator.
fn split_sentences(text: &str) -> (Vec<&str>, &str) {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut sentences = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < chars.len() {
        if !is_terminator(chars[i].1) {
            i += 1;
            continue;
        }
        let mut end = i + 1;
        while end < chars.len() && is_terminator(chars[end].1) {
            end += 1;
        }
        while end < chars.len() && CLOSERS.contains(&chars[end].1) {
            end += 1;
        }
        let ends_block = end == chars.len() || chars[end].1.is_whitespace();
        if ends_block && ends_sentence(&chars, i) {
            let sentence = &text[byte_at(&chars, text, start)..byte_at(&chars, text, end)];
            sentences.push(sentence.trim());
            start = end;
        }
        i = end;
    }
    (sentences, text[byte_at(&chars, text, start)..].trim())
}

fn byte_at(chars: &[(usize, char)], text: &str, index: usize) -> usize {
    chars.get(index).map_or(text.len(), |&(byte, _)| byte)
}

/// Whether the terminator at `i` really ends a sentence: never inside a dotted abbreviation, and a
/// `.` behind a token holding a dot only before a new sentence or nothing. A decimal needs no
/// handling here — the caller only asks before whitespace or the end.
fn ends_sentence(chars: &[(usize, char)], i: usize) -> bool {
    if chars[i].1 != '.' {
        return true;
    }
    let mut start = i;
    while start > 0 && !chars[start - 1].1.is_whitespace() {
        start -= 1;
    }
    let token: String = chars[start..i].iter().map(|&(_, c)| c).collect();
    if is_dotted_abbreviation(&token) {
        return false;
    }
    if !token.contains('.') {
        return true;
    }
    // A file name closing the block ends its sentence; only a following word tells them apart.
    let Some(next) = chars[i + 1..]
        .iter()
        .map(|&(_, c)| c)
        .find(|c| !c.is_whitespace() && !CLOSERS.contains(c))
    else {
        return true;
    };
    !next.is_lowercase()
}

fn is_dotted_abbreviation(token: &str) -> bool {
    let mut letters = 0;
    let mut letter_next = true;
    for c in token.chars() {
        match (letter_next, c) {
            (true, _) if c.is_alphabetic() => letters += 1,
            (false, '.') => {}
            _ => return false,
        }
        letter_next = !letter_next;
    }
    letters >= 2 && !letter_next
}

/// A line trimmed to [`MAX_LINE_CHARS`]: cut at its last word boundary with "…", never inside an
/// identifier on `/`, `_` or `-`. No whitespace at all is char-cut: the budget is a hard ceiling.
fn cut_at_word(text: &str) -> String {
    let text = text.trim();
    if text.chars().count() <= MAX_LINE_CHARS {
        return text.to_string();
    }
    let room = MAX_LINE_CHARS - 1;
    let mut boundary = None;
    let mut hard = text.len();
    for (index, (byte, c)) in text.char_indices().enumerate() {
        if index == room {
            hard = byte;
            break;
        }
        if c.is_whitespace() {
            boundary = Some(byte);
        }
    }
    let head =
        text[..boundary.unwrap_or(hard)].trim_end_matches([' ', ',', ';', ':', '…', '/', '_', '-']);
    format!("{head}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRIFT: &str = "The parser struct is missing the offset field.";
    const FIELD: &str = "The parser needs the field.";
    const EDITING: &str = "Now editing the parser";
    const SPLIT_HEAD: &str = "I edited src/gui/agents/active/mod.rs and left e.g. the parser.";
    const TAIL: &str = "Then I ran 0.5 of the tests.";

    fn line(narration: &str, reasoning: Option<&str>) -> String {
        line_for_step(narration, reasoning)
            .expect("the step carries text")
            .text
    }

    #[test]
    fn lines_pack_whole_sentences_within_the_budget() {
        let cases: &[(&str, &str, Option<&str>, &str)] = &[
            (
                "heading",
                "Now the `Mem` struct:",
                None,
                "Now the Mem struct:",
            ),
            (
                "bare acknowledgement skipped",
                "",
                Some("Good. The parser struct is missing the offset field, so the columns drift."),
                "The parser struct is missing the offset field, so the columns drift.",
            ),
            (
                "whole sentences packed",
                "",
                Some(
                    "The parser drifts on every column of the offset table. I will add the missing \
                     offset field to the struct definition. Then the whole test suite runs again to \
                     prove the columns line up. Finally the installer is rebuilt and shipped.",
                ),
                "The parser drifts on every column of the offset table. I will add the missing \
                 offset field to the struct definition. Then the whole test suite runs again to prove \
                 the columns line up.",
            ),
            (
                "file name ends a sentence",
                "",
                Some("All good. See src/gui/agents/label.rs."),
                "See src/gui/agents/label.rs.",
            ),
        ];
        for &(name, narration, reasoning, expected) in cases {
            assert_eq!(line(narration, reasoning), expected, "case {name}");
        }

        // One char over the budget costs the ellipsis.
        let exact = "a".repeat(MAX_LINE_CHARS);
        assert_eq!(line("", Some(&exact)), exact, "case exactly the budget");
        let over = "a".repeat(MAX_LINE_CHARS + 1);
        let clipped = format!("{}…", "a".repeat(MAX_LINE_CHARS - 1));
        assert_eq!(line("", Some(&over)), clipped, "case one over");
        // A long sentence is cut at its last whitespace: no word is broken.
        let text = "I'll restructure the installer so the archive is unpacked once and the binaries \
            are proven before the swap, which keeps a failed attempt from leaving a half-installed copy \
            behind, and the previous install stays intact until the new one is proven to run.";
        let cut = line("", Some(text));
        assert!(cut.ends_with('…'));
        assert!(cut.chars().count() <= MAX_LINE_CHARS, "the ellipsis counts");
        let kept = cut.trim_end_matches('…');
        assert!(text.starts_with(kept), "kept prefix verbatim");
        assert!(text[kept.len()..].starts_with(' '), "cut on a space");
    }

    type NarrationCase<'a> = (
        &'a str,
        &'a str,
        Option<&'a str>,
        Option<&'a str>,
        Option<&'a str>,
    );

    #[test]
    fn narration_leads_and_its_step_reasoning_is_the_hover_text() {
        let cases: &[NarrationCase] = &[
            (
                "narration leads",
                EDITING,
                Some(FIELD),
                Some(EDITING),
                Some(FIELD),
            ),
            (
                "stripped narration falls through",
                "---",
                Some(DRIFT),
                Some(DRIFT),
                Some(DRIFT),
            ),
            ("no text at all", "", None, None, None),
            ("whitespace only", "  \n\t", Some("   "), None, None),
        ];
        for &(name, narration, reasoning, text, hover) in cases {
            let step = line_for_step(narration, reasoning);
            let shown = step.as_ref().map(|l| l.text.as_str());
            assert_eq!(shown, text, "case {name}: text");
            assert_eq!(
                step.as_ref().and_then(|l| l.hover),
                hover,
                "case {name}: hover"
            );
        }

        let long = format!("{DRIFT}{}", "😀".repeat(MAX_SCAN_CHARS));
        let step = line_for_step("", Some(&long)).expect("the step carries text");
        let hover = step.hover.expect("the step carries hover text");
        assert!(
            hover.chars().count() <= MAX_SCAN_CHARS,
            "hover is bounded in characters, got {}",
            hover.chars().count()
        );
        assert!(
            hover.len() > MAX_SCAN_CHARS,
            "the multibyte fixture exercises the character bound, not a byte one"
        );

        // Abbreviations, file names and decimals do not split sentences.
        let text = format!("{SPLIT_HEAD} {TAIL}");
        let (sentences, fragment) = split_sentences(&text);
        assert_eq!(sentences, [SPLIT_HEAD, TAIL]);
        assert_eq!(fragment, "");
    }
}
