//! The compact directory-listing format: directories first, files with sizes, then an extension
//! summary; `read` and the shell's `ls` profile share it.

use std::collections::HashMap;
use std::fmt::Write;

pub(crate) struct ListingEntry {
    /// Entry name, without directory mark or link target.
    pub name: String,
    pub is_dir: bool,
    /// The size as rendered, `?` when it could not be measured — the way `ls` prints a file it
    /// cannot stat; a directory carries none.
    pub size: Option<String>,
}

/// A byte count in decimal units.
#[expect(clippy::cast_precision_loss)]
pub(crate) fn human_readable_size(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.1}G", bytes as f64 / 1_000_000_000.0)
    } else if bytes >= 1_000_000 {
        format!("{:.1}M", bytes as f64 / 1_000_000.0)
    } else if bytes >= 1_000 {
        format!("{:.1}K", bytes as f64 / 1_000.0)
    } else {
        format!("{bytes}B")
    }
}

/// Directories first, files with sizes, then counts and the five commonest extensions; caller order
/// holds; empty renders `(empty)`.
pub(crate) fn format_listing(entries: &[ListingEntry]) -> String {
    let mut dirs: Vec<&str> = Vec::new();
    let mut files: Vec<(&str, &str)> = Vec::new();
    let mut ext_counts: HashMap<String, usize> = HashMap::new();

    for entry in entries {
        if entry.is_dir {
            dirs.push(&entry.name);
            continue;
        }
        let ext = entry
            .name
            .rsplit_once('.')
            .map_or_else(|| "no ext".to_string(), |(_, ext)| format!(".{ext}"));
        *ext_counts.entry(ext).or_insert(0) += 1;
        files.push((&entry.name, entry.size.as_deref().unwrap_or("?")));
    }

    if dirs.is_empty() && files.is_empty() {
        return "(empty)\n".to_string();
    }

    let mut listing = String::new();

    for dir in &dirs {
        let _ = writeln!(listing, "{dir}/");
    }

    for (name, size) in &files {
        let _ = writeln!(listing, "{name}  {size}");
    }

    let _ = write!(
        listing,
        "Summary: {} files, {} dirs",
        files.len(),
        dirs.len()
    );
    if !ext_counts.is_empty() {
        let mut sorted: Vec<_> = ext_counts.iter().collect();
        // Ties break by name: `HashMap` order would make the five shown unstable.
        sorted.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let parts: Vec<String> = sorted
            .iter()
            .take(5)
            .map(|(ext, count)| format!("{count} {ext}"))
            .collect();
        let _ = write!(listing, " ({})", parts.join(", "));
        if sorted.len() > 5 {
            let _ = write!(listing, ", +{} more", sorted.len() - 5);
        }
    }
    listing.push('\n');

    listing
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, size: u64) -> ListingEntry {
        ListingEntry {
            name: name.to_string(),
            is_dir: false,
            size: Some(human_readable_size(size)),
        }
    }

    #[test]
    fn directories_group_first_with_a_trailing_mark() {
        let listing = format_listing(&[
            file("main.rs", 2048),
            ListingEntry {
                name: "src".to_string(),
                is_dir: true,
                size: None,
            },
            file(".gitignore", 512),
        ]);
        assert_eq!(
            listing,
            "src/\nmain.rs  2.0K\n.gitignore  512B\nSummary: 2 files, 1 dirs (1 .gitignore, 1 .rs)\n"
        );
    }
}
