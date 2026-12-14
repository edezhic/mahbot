//! An `Exec` field value for the launcher and autostart entries.

use std::path::Path;

/// A quoted `Exec` argument: reserved characters escaped and `%` doubled — it starts a field code,
/// so a literal one is `%%`.
#[cfg_attr(not(all(unix, not(target_os = "macos"))), expect(dead_code))]
pub(crate) fn exec_argument(path: &Path) -> String {
    let path = path.to_string_lossy();
    let mut argument = String::with_capacity(path.len() + 2);
    argument.push('"');
    for character in path.chars() {
        match character {
            '"' | '\\' | '$' | '`' => {
                argument.push('\\');
                argument.push(character);
            }
            '%' => argument.push_str("%%"),
            _ => argument.push(character),
        }
    }
    argument.push('"');
    argument
}
