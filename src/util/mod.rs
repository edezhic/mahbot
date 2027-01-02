pub(crate) mod catalog_cache;
pub(crate) mod control_token;
pub(crate) mod desktop_entry;
pub(crate) mod disk;
#[cfg(target_os = "linux")]
pub(crate) mod display_server;
pub(crate) mod error;
pub(crate) mod excerpt;
pub(crate) mod folder_name;
pub(crate) mod highlightable;
pub mod http;
pub(crate) mod json;
pub(crate) mod leftover_channels;
pub mod lock;
pub(crate) mod macros;
pub(crate) mod managed_bin;
pub(crate) mod markdown;
pub(crate) mod model_state;
pub(crate) mod model_text;
pub(crate) mod owner_path;
#[cfg(any(target_os = "linux", windows))]
pub(crate) mod proc_table;
pub(crate) mod provenance;
#[cfg(windows)]
pub(crate) mod registry;
#[cfg(test)]
pub(crate) mod test;
#[cfg(windows)]
pub(crate) mod token;
pub(crate) mod upload_bridge;

use directories::UserDirs;
use regex::Regex;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context as _, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use chrono::{DateTime, Utc};
use tracing::error;

// The product's spelling of the shared vocabulary defined in `crate::channels::contract`: aliases
// keep every product call site on its own import path. `UnwrapPoison` and `truncate` are `pub` (the
// crate's published surface); the rest are the crate's own.
pub(crate) use crate::channels::contract::{
    DATA_URI_OMITTED_PREFIX, DELIVERABLE_IMAGE_EXTENSIONS, INBOUND_IMAGE_MAX_INPUT_BYTES,
    RECORDED_PATH_MAX_CHARS, canonical_or_self, caseless_name_key, escape_html, extension_of,
    file_name_or_path, has_extension, image_format_native_label, is_http_url, is_video_extension,
    name_stem, neutralized_name, none_if_empty, normalize_reply_text, safe_file_name,
    strip_http_scheme, strip_verbatim_prefix, truncate_bytes, video_extension, video_mime_type,
    with_block_in_place,
};
use crate::channels::contract::{MEDIA_MARKER_RE, MediaMarkerKind, parse_media_marker};
pub use crate::channels::contract::{UnwrapPoison, truncate};
pub use model_text::ModelText;

/// The note a picture leaves behind when it is not delivered: the marker's byte size, so the model
/// can see a picture was attached here and how big it was.
#[must_use]
pub(crate) fn data_uri_omitted_note(marker: &str) -> String {
    format!(
        "[IMAGE:{DATA_URI_OMITTED_PREFIX} ({} bytes)>]",
        marker.len()
    )
}

/// Whether a marker path is an inline `data:image/…` payload, ignoring surrounding whitespace.
///
/// A cheap prefix gate, not a payload check — the provider's decode-validated gate is
/// [`is_native_data_uri`](crate::channels::contract::media_target::is_native_data_uri).
#[must_use]
pub(crate) fn is_data_image_uri(path: &str) -> bool {
    path.trim().starts_with("data:image/")
}

/// Strip unbounded data-URI payloads from `[IMAGE:...]` media markers, replacing them with a
/// byte-count placeholder.
///
/// Data URIs are the only unbounded payloads in history, and stripping them keeps compaction dumps
/// under the read tool's file-size cap; a path-based marker stays verbatim because the file it
/// points at stays openable. A non-IMAGE kind carrying a `data:image/` path is a malformed marker,
/// left alone.
pub(crate) fn strip_data_uris(text: &str) -> String {
    MEDIA_MARKER_RE
        .replace_all(text, |caps: &regex::Captures| {
            let (kind, path) = parse_media_marker(caps);
            if kind == MediaMarkerKind::Image && is_data_image_uri(path) {
                data_uri_omitted_note(caps.get_match().as_str())
            } else {
                caps.get_match().as_str().to_string()
            }
        })
        .into_owned()
}

/// Collapse every run of whitespace, line breaks included, to a single space and trim the ends.
pub(crate) fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// A string reduced to what a file name may hold: every character but ASCII alphanumerics and
/// `-_.` becomes `_`.
#[must_use]
pub(crate) fn safe_file_component(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub(crate) fn listed<T: std::fmt::Display>(values: &[T], conjunction: &str) -> String {
    match values {
        [] => String::new(),
        [only] => only.to_string(),
        [rest @ .., last] => format!(
            "{} {conjunction} {last}",
            rest.iter()
                .map(std::string::ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Render rows as a two-column table: two-space indent, first column padded to the widest.
pub(crate) fn aligned_rows<K: AsRef<str>, V: AsRef<str>>(
    rows: impl IntoIterator<Item = (K, V)>,
) -> String {
    let rows: Vec<(K, V)> = rows.into_iter().collect();
    let width = rows
        .iter()
        .map(|(left, _)| left.as_ref().chars().count())
        .max()
        .unwrap_or_default();
    let mut out = String::new();
    for (left, right) in rows {
        let _ = writeln!(out, "  {:<width$}  {}", left.as_ref(), right.as_ref());
    }
    out
}

#[cfg(test)]
mod aligned_rows_tests {
    use super::aligned_rows;

    #[test]
    fn pads_to_the_widest_first_column() {
        assert_eq!(
            aligned_rows([("a", "one"), ("longer", "two")]),
            "  a       one\n  longer  two\n"
        );
        assert_eq!(aligned_rows(Vec::<(&str, &str)>::new()), "");
        // Padding counts characters, not bytes.
        assert_eq!(
            aligned_rows([("é", "one"), ("wide", "two")]),
            "  é     one\n  wide  two\n"
        );
    }
}

#[cfg(test)]
mod data_uri_strip_tests {
    use super::{DATA_URI_OMITTED_PREFIX, strip_data_uris};

    #[test]
    fn strips_only_image_data_uris() {
        assert_eq!(
            strip_data_uris("[IMAGE:data:image/jpeg;base64,AAAA]"),
            format!("[IMAGE:{DATA_URI_OMITTED_PREFIX} (35 bytes)>]")
        );
        assert_eq!(
            strip_data_uris("[IMAGE: data:image/png;base64,AAAA]"),
            format!("[IMAGE:{DATA_URI_OMITTED_PREFIX} (35 bytes)>]")
        );
        assert_eq!(strip_data_uris("[IMAGE:/tmp/x.png]"), "[IMAGE:/tmp/x.png]");
        assert_eq!(
            strip_data_uris("[AUDIO:data:image/png;base64,AAAA]"),
            "[AUDIO:data:image/png;base64,AAAA]"
        );
    }
}

/// Provenance tag on each synthetic User-role image message, so a model can tell it from an upload.
pub(crate) const INJECTED_IMAGE_TAG: &str = "<injected-tool-result-image>";

/// Compose the synthetic User-role message carrying the images one round attached: the provenance
/// tag, then one marker per picture in the order they were attached.
///
/// One message per round, not per image: the provider-input-image strip rewrites only the most
/// recent User-role message, so batching keeps every image of the round clearable when the provider
/// rejects one.
#[must_use]
pub(crate) fn injected_image_user_message(markers: &[String]) -> String {
    let mut message = String::from(INJECTED_IMAGE_TAG);
    for marker in markers {
        message.push('\n');
        message.push_str(marker);
    }
    message
}

/// Cut `text` to at most `max_chars` characters, marking the cut with an ellipsis.
#[must_use]
pub(crate) fn cut_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    match max_chars.checked_sub(1) {
        Some(room) => {
            let end = text
                .char_indices()
                .nth(room)
                .map_or(text.len(), |(index, _)| index);
            format!("{}…", &text[..end])
        }
        None => String::new(),
    }
}

/// Word character classification shared by the shell grep engine's `-w` handling and editor word
/// navigation. A deliberate one-sided divergence must split this helper rather than silently change
/// the other subsystem.
#[must_use]
pub(crate) fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Milliseconds since the Unix epoch, `0` if the clock is set before it. The `u64` cast cannot
/// truncate: it carries timestamps ~500 million years out.
#[must_use]
#[expect(clippy::cast_possible_truncation)]
pub(crate) fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

#[must_use]
#[cfg(unix)]
pub(crate) fn process_alive(pid: u32) -> bool {
    // `kill(0, 0)` probes the caller's process group, so 0 is never a process.
    if pid == 0 {
        return false;
    }
    let Ok(pid) = i32::try_from(pid) else {
        return false;
    };
    // SAFETY: signal 0 sends nothing — it asks whether the process exists and touches no memory.
    if unsafe { libc::kill(pid, 0) } == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// See the unix definition: [`OpenProcess`] with a query-only right answers existence.
#[must_use]
#[cfg(windows)]
pub(crate) fn process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: a plain open by pid, asking only to query; no code in the target runs.
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return false;
    }
    // SAFETY: `process` came from the `OpenProcess` above and is not used again.
    unsafe { CloseHandle(process) };
    true
}

/// Put a freshly forked child into its own session and process group via `setsid(2)`. Valid only
/// as a `pre_exec` closure: called in the parent it would detach the running process from its
/// controlling terminal.
#[cfg(unix)]
pub(crate) fn setsid_in_child() -> std::io::Result<()> {
    // SAFETY: `setsid` is async-signal-safe and is the only call between fork and exec; the child
    // is freshly forked, so it is not a process group leader.
    if unsafe { libc::setsid() } == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Elapsed working time as the Agents page shows it: `42s`, `3m 07s`, or `2h 05m`.
#[must_use]
pub(crate) fn format_elapsed(now: DateTime<Utc>, since: DateTime<Utc>) -> String {
    let secs = now.signed_duration_since(since).num_seconds().max(0);
    if secs < 60 {
        format!("{secs}s")
    } else if secs < 3600 {
        format!("{}m {:02}s", secs / 60, secs % 60)
    } else {
        format!("{}h {:02}m", secs / 3600, (secs % 3600) / 60)
    }
}

#[must_use]
pub(crate) fn millis_i64(elapsed: std::time::Duration) -> i64 {
    i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX)
}

/// Parse an env var as a whole number of seconds, falling back to `default_secs`. `0` is an
/// immediate timeout — deliberate for tests.
#[must_use]
pub(crate) fn env_duration_secs(name: &str, default_secs: u64) -> std::time::Duration {
    duration_secs(std::env::var(name).ok().as_deref(), default_secs)
}

#[must_use]
pub(crate) fn duration_secs(raw: Option<&str>, default_secs: u64) -> std::time::Duration {
    let secs = raw
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default_secs);
    std::time::Duration::from_secs(secs)
}

#[cfg(test)]
mod duration_secs_tests {
    use super::*;

    #[test]
    fn a_knob_is_whole_seconds_with_the_default_for_anything_unreadable() {
        assert_eq!(duration_secs(None, 7), std::time::Duration::from_secs(7));
        assert_eq!(
            duration_secs(Some("3"), 7),
            std::time::Duration::from_secs(3)
        );
        assert_eq!(duration_secs(Some("0"), 7), std::time::Duration::ZERO);
        assert_eq!(
            duration_secs(Some("soon"), 7),
            std::time::Duration::from_secs(7)
        );
        assert_eq!(
            duration_secs(Some("-1"), 7),
            std::time::Duration::from_secs(7)
        );
    }
}

#[cfg(all(test, any(unix, windows)))]
mod process_alive_tests {
    use super::process_alive;

    #[test]
    fn pid_zero_is_never_a_process() {
        assert!(!process_alive(0));
    }
}

#[must_use]
pub(crate) fn hex_string(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut acc, b| {
            let _ = write!(acc, "{b:02x}");
            acc
        })
}

/// Verify a file's SHA-256 against the hex digest it is pinned to, streaming it rather than loading
/// it.
///
/// `aws-lc-rs` uses the machine's SHA-256 instructions: the speech model check runs over gigabytes
/// once per start, where a portable digest runs at a fifth of the speed.
pub(crate) fn verify_sha256(path: &Path, expected: &str) -> Result<()> {
    use std::io::Read as _;

    let mut hasher = aws_lc_rs::digest::Context::new(&aws_lc_rs::digest::SHA256);
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("Failed to open {} for SHA256 verification", path.display()))?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex_string(hasher.finish().as_ref());
    if actual != expected {
        anyhow::bail!(
            "SHA256 mismatch for {}: expected {expected}, got {actual}",
            path.display()
        );
    }
    Ok(())
}

#[must_use]
pub(crate) fn process_identity(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        Some(crate::util::proc_table::stat_fields(pid)?.start_ticks)
    }
    #[cfg(target_os = "macos")]
    {
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = libc::c_int::try_from(std::mem::size_of::<libc::proc_bsdinfo>()).ok()?;
        let read = unsafe {
            libc::proc_pidinfo(
                libc::c_int::try_from(pid).ok()?,
                libc::PROC_PIDTBSDINFO,
                0,
                std::ptr::addr_of_mut!(info).cast::<libc::c_void>(),
                size,
            )
        };
        if read != size {
            return None;
        }
        Some(info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec)
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
        use windows_sys::Win32::System::Threading::{
            GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut creation = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut exit = creation;
        let mut kernel = creation;
        let mut user = creation;
        let asked = unsafe {
            GetProcessTimes(
                handle,
                &raw mut creation,
                &raw mut exit,
                &raw mut kernel,
                &raw mut user,
            )
        };
        unsafe { CloseHandle(handle) };
        let start = (u64::from(creation.dwHighDateTime) << 32) | u64::from(creation.dwLowDateTime);
        (asked != 0).then_some(start)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = pid;
        None
    }
}

#[must_use]
pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

#[must_use]
pub(crate) fn base64_decode(s: &str) -> Option<Vec<u8>> {
    STANDARD.decode(s).ok()
}

/// Expand a leading `~` or `~/…` against the home directory; `~user…` is left as written.
#[must_use]
pub(crate) fn expand_tilde(path: &str) -> PathBuf {
    let rest = match path.strip_prefix('~') {
        Some(rest) if rest.is_empty() || rest.starts_with('/') => rest,
        _ => return PathBuf::from(path),
    };
    match std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
        Ok(home) => PathBuf::from(home).join(rest.trim_start_matches('/')),
        Err(_) => PathBuf::from(path),
    }
}

#[cfg(windows)]
#[must_use]
pub(crate) fn wide_path(path: &Path) -> Option<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt as _;
    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    (!wide.contains(&0)).then_some(wide)
}

/// Whether `candidate` is `base` itself or lies below it, compared after both sides have dropped
/// the Windows verbatim prefix — that strip is what makes a canonicalized candidate and a stored
/// base comparable.
#[must_use]
pub(crate) fn is_within(candidate: &Path, base: &Path) -> bool {
    strip_verbatim_prefix(candidate).starts_with(strip_verbatim_prefix(base))
}
/// Canonicalize `path`'s deepest existing ancestor, returning it with the missing tail below it.
/// `None` when no ancestor resolves. The tail is returned as-is — it may still hold `.` or `..`
/// components — and the canonical ancestor has the Windows verbatim prefix stripped.
#[must_use]
pub(crate) fn canonical_ancestor_and_tail(path: &Path) -> Option<(PathBuf, PathBuf)> {
    let components: Vec<_> = path.components().collect();
    for keep in (1..=components.len()).rev() {
        let prefix: PathBuf = components[..keep].iter().collect();
        if let Ok(canonical) = std::fs::canonicalize(&prefix) {
            let tail: PathBuf = components[keep..].iter().collect();
            return Some((strip_verbatim_prefix(&canonical), tail));
        }
    }
    None
}

/// Whether this process may create a file in `dir`: `access(2)` answers it, as a shell's `[ -w dir
/// ]` does, and nothing is written.
#[cfg(unix)]
#[must_use]
pub(crate) fn dir_is_writable(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt as _;

    let Ok(path) = std::ffi::CString::new(dir.as_os_str().as_bytes()) else {
        return false;
    };
    // SAFETY: `path` is a valid NUL-terminated C string that outlives the call and `access` only
    // reads it.
    unsafe { libc::access(path.as_ptr(), libc::W_OK) == 0 }
}

#[must_use]
pub(crate) fn strip_suffix_ignoring_case<'a>(s: &'a str, suffix: &str) -> Option<&'a str> {
    let cut = s.len().checked_sub(suffix.len())?;
    s.get(cut..)
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
        .then(|| &s[..cut])
}

/// Write a JSON record to `path` atomically: the whole payload to a sibling `json.tmp`, then a
/// rename, so a reader never sees a torn file and a crash leaves the previous record in place. The
/// caller owns the lock that serializes writers: two sharing the one `.tmp` could publish a torn
/// file.
pub(crate) fn write_json_record(path: &Path, json: &str) -> std::io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&tmp, json)?;
    std::fs::rename(tmp, path)
}

#[must_use]
pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        msg.to_string()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Write `text` followed by one newline to stdout. A failed write is discarded.
///
/// **Policy — a notice is never a panic.** The prints that belong to a launch go through these two
/// rather than the standard macros, which panic on a write that really fails (a closed pipe, a full
/// disk). The CLIs that always run with wired stdio still print through the macros. The `mahbot`
/// command lines print through these too: their exit code, not the delivered text, reports
/// whether the operation was carried out, so a closed pipe must not turn it into a crash. A
/// windowed launch may have no streams at all, and a detached launch prints into the capture the
/// service installs ([`crate::trace`]).
#[doc(hidden)]
pub fn print_stdout(text: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stdout(), "{text}");
}

#[doc(hidden)]
pub fn print_stderr(text: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr(), "{text}");
}

pub(crate) fn log_join_failures(
    results: Vec<Result<(), tokio::task::JoinError>>,
    panic_log: &str,
    cancelled_log: &str,
) {
    for result in results {
        if let Err(e) = result {
            if e.is_panic() {
                let payload = e.into_panic();
                error!(error = %panic_message(&*payload), "{panic_log}");
            } else {
                error!("{cancelled_log}");
            }
        }
    }
}

/// Character trigger for failure-detail dumps (error chains, raw verdict responses): retry-exhaustion
/// chains embed up to 13 per-attempt errors, so the sandwich keeps the head (outermost context) and
/// tail (last attempt's cause).
pub(crate) const FAILURE_DETAIL_CAP: usize = 24_000;

/// Canonical mask+truncate failure-comment detail: mask model control tokens, then
/// sandwich-truncate at [`FAILURE_DETAIL_CAP`]. The mask runs before the cut, so a truncation never
/// leaves half a token behind. Adjacent sites deliberately diverge (an early return, a
/// truncate-then-mask raw dump) and are intentionally not unified here.
#[must_use]
pub(crate) fn failure_detail(text: &str, label: &str) -> String {
    let text = control_token::neutralize(text);
    truncate_sandwich(text.as_ref(), FAILURE_DETAIL_CAP, label)
}

/// The line a line-count cut puts in place of the dropped lines — `"... (N lines omitted)"` —
/// `verb` being "omitted" for a head/tail cut or "truncated" for a head-only cap.
#[must_use]
pub(crate) fn omitted_lines(omitted: usize, verb: &str) -> String {
    format!("... ({omitted} lines {verb})")
}

pub(crate) fn push_line(body: &mut String, line: &str) {
    if !body.is_empty() {
        body.push('\n');
    }
    body.push_str(line);
}

/// Where a capture stopped before the end of a stream: a sentence rather than an ellipsis, so a
/// reader sees that the middle is missing instead of taking the gap for the program's own text.
pub(crate) const TRUNCATED_MIDDLE: &str =
    "... (the middle of this output was not captured: it exceeded the capture limit)";

/// Truncate a string using a head/tail "sandwich": the first ~2/3 and last ~1/3 of `max_chars`
/// with an omission marker between them, or the input unchanged if it fits.
///
/// `max_chars` is a trigger, not a bound: head + tail + marker exceeds it by the marker's own
/// length. Both cuts land on character boundaries, so no character is ever split.
#[must_use]
pub(crate) fn truncate_sandwich(s: &str, max_chars: usize, label: &str) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        return s.to_string();
    }
    let head_chars = max_chars * 2 / 3;
    let tail_chars = max_chars / 3;
    let head_end = s
        .char_indices()
        .nth(head_chars)
        .map_or(s.len(), |(index, _)| index);
    let tail_start = s
        .char_indices()
        .nth(count - tail_chars)
        .map_or(s.len(), |(index, _)| index);
    debug_assert!(
        head_end <= tail_start,
        "sandwich cuts overlap: head_end={head_end} tail_start={tail_start} max_chars={max_chars}"
    );
    let omitted = count - head_chars - tail_chars;
    format!(
        "{}... ({} characters omitted at {label} truncation)\n{}",
        &s[..head_end],
        omitted,
        &s[tail_start..]
    )
}

pub(crate) const TOOL_OUTPUT_BUDGET_CHARS: usize = 5_000;

#[must_use]
pub(crate) fn truncate_tool_output(output: &str) -> String {
    truncate_sandwich(output, TOOL_OUTPUT_BUDGET_CHARS, "tool output")
}

fn mime_for_raster_bytes(bytes: &[u8]) -> Option<String> {
    let label = image_format_native_label(image::guess_format(bytes).ok()?)?;
    Some(format!("image/{}", label.to_ascii_lowercase()))
}

pub(crate) async fn local_image_to_data_uri(path: &std::path::Path) -> anyhow::Result<String> {
    let bytes = tokio::fs::read(path).await?;
    Ok(data_uri_of(path, &bytes))
}

fn base64_data_uri(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", STANDARD.encode(bytes))
}

fn data_uri_of(path: &std::path::Path, bytes: &[u8]) -> String {
    let mime = mime_for_raster_bytes(bytes).unwrap_or_else(|| mime_for_extension(path).to_owned());
    base64_data_uri(&mime, bytes)
}

/// Longest-side cap for each bounded-JPEG re-encode in this module, aspect-preserving.
pub(crate) const INBOUND_IMAGE_MAX_SIDE: u32 = 1024;
const INBOUND_IMAGE_JPEG_QUALITY: u8 = 85;

pub(crate) struct CompressedImageMeta {
    pub data_uri: String,
    pub sizes: RasterSizes,
    pub format: String,
}

/// Read a local image file and return a bounded-JPEG data URI plus both sizes of the picture
/// (longest side [`INBOUND_IMAGE_MAX_SIDE`], EXIF orientation applied): the encoded copy's
/// dimensions and the file's own, both from the one decode, so neither can disagree.
pub(crate) async fn local_image_to_compressed_data_uri_with_meta(
    path: &std::path::Path,
) -> anyhow::Result<CompressedImageMeta> {
    // Metadata-first cap check, as the reference-image path does: refuse over-cap files BEFORE the
    // read, so a huge file never enters memory just to be refused.
    let meta = tokio::fs::metadata(path)
        .await
        .with_context(|| format!("Failed to access inbound image {}", path.display()))?;
    if !meta.is_file() {
        anyhow::bail!("Inbound image {} is not a regular file", path.display());
    }
    if meta.len() > INBOUND_IMAGE_MAX_INPUT_BYTES {
        anyhow::bail!(
            "Inbound image {} is {} bytes — over the {} MiB decode cap, so it is not compressed",
            path.display(),
            meta.len(),
            INBOUND_IMAGE_MAX_INPUT_BYTES / (1024 * 1024),
        );
    }
    let bytes = tokio::fs::read(path).await?;
    let (out, sizes, format) = with_block_in_place(|| compress_inbound_image(&bytes))?;
    Ok(CompressedImageMeta {
        data_uri: jpeg_data_uri(&out),
        sizes,
        format,
    })
}

/// A decoded raster's two sizes. They differ only when the longest side had to be downscaled.
pub(crate) struct RasterSizes {
    /// The file's own pixels, post-EXIF — what the user receives.
    pub file_size: (u32, u32),
    /// The encoded JPEG copy's pixels — what the model is given.
    pub copy_size: (u32, u32),
}

/// One bounded compression step for inbound photos: decode, apply EXIF orientation, downscale the
/// longest side to [`INBOUND_IMAGE_MAX_SIDE`], flatten alpha onto white and re-encode as JPEG.
/// Returns the bytes, both sizes and the uppercase source label.
fn compress_inbound_image(bytes: &[u8]) -> anyhow::Result<(Vec<u8>, RasterSizes, String)> {
    let format = match image::guess_format(bytes) {
        Ok(f) => image_format_native_label(f).unwrap_or("IMAGE"),
        Err(_) => "IMAGE",
    };
    let (out, sizes) = compress_jpeg_core(
        bytes,
        "inbound",
        |w, h| {
            let longest = w.max(h);
            #[expect(clippy::cast_precision_loss)]
            let scale = INBOUND_IMAGE_MAX_SIDE as f32 / longest as f32;
            scale
        },
        INBOUND_IMAGE_JPEG_QUALITY,
    )?;
    Ok((out, sizes, format.to_string()))
}

fn compress_jpeg_core(
    bytes: &[u8],
    label: &str,
    scale_for: impl FnOnce(u32, u32) -> f32,
    quality: u8,
) -> anyhow::Result<(Vec<u8>, RasterSizes)> {
    use image::GenericImageView;
    let format = native_image_format(bytes).ok_or_else(|| {
        anyhow::anyhow!(
            "{label} image is not one of the formats this tool decodes (PNG, JPEG, WebP)"
        )
    })?;
    let mut img = image::ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .decode()
        .with_context(|| format!("Failed to decode {label} image"))?;
    // EXIF orientation is metadata, not pixels: the reader returns the stored pixels, so the
    // rotation is applied here.
    if let Some(orientation) = exif_orientation(bytes) {
        img.apply_orientation(orientation);
    }
    let (w, h) = img.dimensions();
    let file_size = (w, h);
    let scale = scale_for(w, h);
    let img = if scale < 1.0 {
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let nw = (w as f32 * scale).round().max(1.0) as u32;
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let nh = (h as f32 * scale).round().max(1.0) as u32;
        img.resize(nw, nh, image::imageops::FilterType::Triangle)
    } else {
        img
    };
    let rgb = flatten_alpha_onto_white(&img);
    let copy_size = rgb.dimensions();
    let mut out = Vec::new();
    {
        let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
        encoder
            .encode(
                rgb.as_raw(),
                rgb.width(),
                rgb.height(),
                image::ExtendedColorType::Rgb8,
            )
            .with_context(|| format!("Failed to encode compressed {label} image"))?;
    }
    Ok((
        out,
        RasterSizes {
            file_size,
            copy_size,
        },
    ))
}

/// Input-size ceiling for the reference-image compression path, aligned with the video tool's
/// 50 MB clip cap: over-cap files are read fully before compression, so this bounds pathological
/// inputs.
const MAX_REFERENCE_INPUT_BYTES: u64 = 50 * 1024 * 1024;

/// Combined ceiling across all references of one request: the per-image ceiling does not bound a
/// total, and the fail-open path would otherwise hold up to 16 × 50 MB in memory.
const MAX_TOTAL_REFERENCE_INPUT_BYTES: u64 = 100 * 1024 * 1024;

/// Bound on a reference-image read: guards the metadata→read window where a path swapped to a FIFO
/// could otherwise block forever. The tool call errors visibly instead of hanging.
const REFERENCE_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_mins(1);

#[must_use]
pub(crate) fn jpeg_data_uri(bytes: &[u8]) -> String {
    base64_data_uri("image/jpeg", bytes)
}

/// Compression ladder: (downscale factor, JPEG quality) steps, mildest first. A same-format PNG
/// re-encode can GROW the file, so every step crosses to JPEG with alpha flattened.
const REFERENCE_COMPRESSION_LADDER: &[(f32, u8)] = &[
    (1.0, 85),
    (1.0, 70),
    (1.0, 55),
    (0.75, 70),
    (0.5, 70),
    (0.5, 45),
];

/// A validated reference image: under-cap ones pass through, over-cap ones climb the ladder.
pub(crate) struct ReferenceImage {
    data_uri: String,
    /// Original file bytes kept for later ladder steps; holding them avoids a re-read. Emptied by
    /// `release_source_bytes`, so empty means the image is final.
    source_bytes: Vec<u8>,
    next_step: usize,
}

impl ReferenceImage {
    #[must_use]
    pub(crate) fn data_uri(&self) -> &str {
        &self.data_uri
    }

    #[must_use]
    pub(crate) fn has_compression_left(&self) -> bool {
        !self.source_bytes.is_empty() && self.next_step < REFERENCE_COMPRESSION_LADDER.len()
    }

    /// Apply the next compression step (used by the aggregate body budget). The guard keeps a
    /// caller from stepping past the ladder.
    pub(crate) fn compress_more(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.has_compression_left(),
            "Reference image compression is already final"
        );
        let out =
            with_block_in_place(|| compress_reference_step(&self.source_bytes, self.next_step))?;
        self.next_step += 1;
        self.data_uri = jpeg_data_uri(&out);
        Ok(())
    }

    pub(crate) fn release_source_bytes(&mut self) {
        self.source_bytes = Vec::new();
    }
}

/// Load a reference image for generation: validate existence, the input-size ceiling and
/// regular-file-ness from metadata BEFORE any read; then the format (by extension AND content);
/// then compress until it fits.
pub(crate) async fn load_reference_image(
    path: &std::path::Path,
    max_bytes: u64,
) -> anyhow::Result<ReferenceImage> {
    let meta = tokio::fs::metadata(path)
        .await
        .with_context(|| format!("Failed to access reference image {}", path.display()))?;
    if !meta.is_file() {
        anyhow::bail!(
            "Reference image {} is not a regular file — refusing to read it.",
            path.display(),
        );
    }
    if meta.len() > MAX_REFERENCE_INPUT_BYTES {
        anyhow::bail!(
            "Reference image {} is limited to 50 MB, got {} bytes. Use a smaller image.",
            path.display(),
            meta.len(),
        );
    }
    // Extension gate before reading: HEIC/HEIF, GIF, BMP and unknown files are rejected without a
    // read.
    check_reference_extension(path)?;
    let bytes = tokio::time::timeout(REFERENCE_READ_TIMEOUT, tokio::fs::read(path))
        .await
        .map_err(|_| anyhow::anyhow!("Timed out reading reference image {}", path.display()))?
        .map_err(|e| anyhow::anyhow!("Failed to read reference image {}: {e}", path.display()))?;

    // Content sniff: catches mislabeled or undecodable files the extension gate let through, so
    // undecoded bytes never reach the provider.
    let format = sniff_reference_content(path, &bytes)?;

    if bytes.len() as u64 <= max_bytes {
        return Ok(ReferenceImage {
            data_uri: base64_data_uri(format.to_mime_type(), &bytes),
            source_bytes: bytes,
            next_step: 0,
        });
    }

    // Over the cap → bounded compression ladder, in-memory only.
    let mut step = 0;
    loop {
        if step >= REFERENCE_COMPRESSION_LADDER.len() {
            // Exact bytes + decimal MB ("1500000 bytes (1.5 MB)"): never confuse MiB with MB.
            #[expect(clippy::cast_precision_loss)]
            let cap = format!(
                "{} bytes ({:.1} MB)",
                max_bytes,
                max_bytes as f64 / 1_000_000.0
            );
            anyhow::bail!(
                "Reference image {} is {} bytes and cannot be compressed under the {} cap \
                 after {} bounded steps. Use a smaller or simpler image.",
                path.display(),
                bytes.len(),
                cap,
                step,
            );
        }
        let out = with_block_in_place(|| compress_reference_step(&bytes, step))?;
        if out.len() as u64 <= max_bytes {
            return Ok(ReferenceImage {
                data_uri: jpeg_data_uri(&out),
                source_bytes: bytes,
                next_step: step + 1,
            });
        }
        step += 1;
    }
}

pub(crate) async fn check_reference_total_input(paths: &[PathBuf]) -> anyhow::Result<()> {
    let mut total: u64 = 0;
    for path in paths {
        total += tokio::fs::metadata(path)
            .await
            .with_context(|| format!("Failed to access reference image {}", path.display()))?
            .len();
    }
    if total > MAX_TOTAL_REFERENCE_INPUT_BYTES {
        anyhow::bail!(
            "Combined reference images are limited to 100 MB, got {total} bytes total. \
             Use fewer or smaller images.",
        );
    }
    Ok(())
}

/// Deliberately its own list rather than [`DELIVERABLE_IMAGE_EXTENSIONS`]: a widening of the
/// delivery set must not silently widen this gate.
fn check_reference_extension(path: &Path) -> anyhow::Result<()> {
    let ext = extension_of(path);
    if !matches!(ext.as_deref(), Some("png" | "jpg" | "jpeg" | "webp")) {
        anyhow::bail!(
            "Reference image {}: unsupported format ({}). Only PNG, JPEG, or WebP \
             images are accepted.",
            path.display(),
            ext.as_deref().unwrap_or("unknown extension"),
        );
    }
    Ok(())
}

/// Content-sniff the actual image format, accepting only PNG/JPEG/WebP.
fn sniff_reference_content(path: &Path, bytes: &[u8]) -> anyhow::Result<image::ImageFormat> {
    let format = image::guess_format(bytes).map_err(|_| {
        anyhow::anyhow!(
            "Reference image {}: content is not a decodable image (PNG/JPEG/WebP). \
             HEIC/HEIF and other unsupported formats are not accepted.",
            path.display(),
        )
    })?;
    if image_format_native_label(format).is_none() {
        anyhow::bail!(
            "Reference image {}: unsupported image format ({format:?}). Only PNG, JPEG, \
             or WebP images are accepted.",
            path.display(),
        );
    }
    Ok(format)
}

/// One bounded compression step: decode, optionally downscale, flatten alpha, re-encode as JPEG.
fn compress_reference_step(bytes: &[u8], step: usize) -> anyhow::Result<Vec<u8>> {
    // Both call sites guarantee `step < REFERENCE_COMPRESSION_LADDER.len()`.
    let (scale, quality) = REFERENCE_COMPRESSION_LADDER[step];
    let (out, _) = compress_jpeg_core(bytes, "reference", |_, _| scale, quality)?;
    Ok(out)
}

/// Read the EXIF orientation tag without decoding pixels (the decoder's header-only
/// `orientation()`).
pub(crate) fn exif_orientation(bytes: &[u8]) -> Option<image::metadata::Orientation> {
    use image::ImageDecoder as _;
    match raster_decoder(bytes)?.orientation().ok()? {
        image::metadata::Orientation::NoTransforms => None,
        orientation => Some(orientation),
    }
}

/// The format of a raster the product decodes — PNG, JPEG or WebP, sniffed from content. A
/// dependency's features compile the `image` crate's other codecs in; the product never decodes
/// them.
pub(crate) fn native_image_format(bytes: &[u8]) -> Option<image::ImageFormat> {
    image::guess_format(bytes)
        .ok()
        .filter(|format| image_format_native_label(*format).is_some())
}

/// A header-only decoder over `bytes`, its format sniffed from the content — never from the
/// extension, which a generated picture may get wrong.
fn raster_decoder(bytes: &[u8]) -> Option<impl image::ImageDecoder + '_> {
    let format = native_image_format(bytes)?;
    image::ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .into_decoder()
        .ok()
}

/// A raster picture's own pixel size, read from its bytes: content-sniffed and post-EXIF, so a
/// caller states the same figure the attachment annotation does.
fn raster_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    use image::ImageDecoder as _;
    let mut decoder = raster_decoder(bytes)?;
    let dimensions = decoder.dimensions();
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    Some(oriented_dimensions(dimensions, orientation))
}

pub(crate) async fn local_raster_dimensions(path: &std::path::Path) -> Option<(u32, u32)> {
    if tokio::fs::metadata(path).await.ok()?.len() > INBOUND_IMAGE_MAX_INPUT_BYTES {
        return None;
    }
    raster_dimensions(&tokio::fs::read(path).await.ok()?)
}

/// Apply an EXIF orientation to a size alone: `image` has no size-only form of
/// `DynamicImage::apply_orientation`, so the quarter-turn tags are listed here.
fn oriented_dimensions(
    (width, height): (u32, u32),
    orientation: image::metadata::Orientation,
) -> (u32, u32) {
    use image::metadata::Orientation;
    match orientation {
        Orientation::Rotate90
        | Orientation::Rotate270
        | Orientation::Rotate90FlipH
        | Orientation::Rotate270FlipH => (height, width),
        _ => (width, height),
    }
}

fn flatten_alpha_onto_white(img: &image::DynamicImage) -> image::RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let mut rgb = image::RgbImage::new(rgba.width(), rgba.height());
    for (x, y, px) in rgba.enumerate_pixels() {
        let [r, g, b, a] = px.0;
        let alpha = f32::from(a) / 255.0;
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let blend = |c: u8| (f32::from(c) * alpha + 255.0 * (1.0 - alpha)).round() as u8;
        rgb.put_pixel(x, y, image::Rgb([blend(r), blend(g), blend(b)]));
    }
    rgb
}

/// The containers a sound rides in, as the managed ffmpeg reads them: a name decides only that a
/// file is a recording. Which codec it holds comes from its bytes.
pub(crate) const AUDIO_EXTENSIONS: &[&str] = &[
    "wav", "mp3", "ogg", "oga", "m4a", "m4b", "aac", "flac", "opus", "wma", "aiff", "aif", "amr",
    "caf", "ac3",
];

/// Recognized image extensions — what the product calls an image by name: the delivery picture set
/// plus heic/heif, passed to a provider unmangled.
pub(crate) const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "heic", "heif"];

/// The extensions a file is read as text by, whatever its bytes say. Shared by the document
/// converter and the read tool, so the two cannot disagree about what a `.txt` is.
pub(crate) const PLAIN_TEXT_EXTENSIONS: &[&str] = &[
    "md", "markdown", "txt", "text", "rst", "adoc", "org", "csv", "json", "yaml", "yml", "toml",
    "log",
];

/// The product-level cap on one file wherever the product bounds one. Not a transfer limit.
pub(crate) const FILE_MAX_BYTES: u64 = 50 * 1024 * 1024;

#[must_use]
pub(crate) fn is_audio_extension(path: &std::path::Path) -> bool {
    has_extension(path, AUDIO_EXTENSIONS)
}

#[must_use]
pub(crate) fn is_image_extension(path: &std::path::Path) -> bool {
    has_extension(path, IMAGE_EXTENSIONS)
}

pub(crate) fn mime_for_extension(path: &std::path::Path) -> &'static str {
    match extension_of(path).as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("heic") => "image/heic",
        Some("heif") => "image/heif",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("m4a") => "audio/mp4",
        Some("ogg" | "oga") => "audio/ogg",
        Some("flac") => "audio/flac",
        Some("pdf") => "application/pdf",
        Some("json") => "application/json",
        Some("txt" | "md" | "rs" | "toml" | "yaml" | "yml") => "text/plain",
        Some("zip") => "application/zip",
        Some(ext) => video_mime_type(ext).unwrap_or("application/octet-stream"),
        None => "application/octet-stream",
    }
}

/// Reveal a path in the platform's file manager: Finder, Explorer, or the containing folder on
/// Linux. The launchers' outcome is never trusted.
pub(crate) fn reveal_in_file_manager(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open Finder: {e}"))?;
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = std::process::Command::new("explorer");
        cmd.arg("/select,").arg(path);
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        cmd.creation_flags(windows_sys::Win32::System::Threading::CREATE_NO_WINDOW);
        cmd.spawn()
            .map_err(|e| format!("Could not open Explorer: {e}"))?;
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let parent = path
            .parent()
            .ok_or_else(|| format!("No containing folder: {}", path.display()))?;
        std::process::Command::new("xdg-open")
            .arg(parent)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| format!("Could not open the file manager: {e}"))?;
    }

    Ok(())
}

#[must_use]
pub(crate) fn suffixed_name(name: &str, n: u32) -> String {
    let stem = name_stem(name);
    let ext = name.strip_prefix(stem).unwrap_or_default();
    format!("{}{ext}", numbered(stem, n))
}

/// How many suffixes a taken name is moved through before a caller gives up.
pub(crate) const MAX_NAME_SUFFIXES: u32 = 1000;

fn numbered(name: &str, n: u32) -> String {
    if n <= 1 {
        name.to_string()
    } else {
        format!("{name}_{n}")
    }
}

/// The first leaf under `dir` that `claim` accepts, walking `leaf`'s attempts in order. The claim
/// IS the collision check — a check-then-act probe would let two concurrent callers overwrite each
/// other.
async fn claim_unique<T>(
    dir: &Path,
    leaf: impl Fn(u32) -> String,
    mut claim: impl AsyncFnMut(PathBuf) -> std::io::Result<T>,
) -> std::io::Result<(PathBuf, T)> {
    let mut counter = 1u32;
    loop {
        let candidate = dir.join(leaf(counter));
        match claim(candidate.clone()).await {
            Ok(value) => return Ok((candidate, value)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => counter += 1,
            Err(e) => return Err(e),
        }
    }
}

/// Create a NEW empty file `dir`/`name`, disambiguating with a `_<n>` counting suffix when the name
/// is taken, and return the open handle with its path — the collision check is [`claim_unique`]'s.
///
/// Whatever is written through the handle must be FLUSHED before the path is handed on: a
/// `tokio::fs::File` reports a write complete once its last chunk reached the blocking pool.
pub(crate) async fn create_unique_file(
    dir: &Path,
    name: &str,
) -> std::io::Result<(tokio::fs::File, PathBuf)> {
    let (path, file) = claim_unique(
        dir,
        |n| suffixed_name(name, n),
        async |candidate| {
            tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(candidate)
                .await
        },
    )
    .await?;
    Ok((file, path))
}

pub(crate) async fn create_unique_dir(dir: &Path, name: &str) -> std::io::Result<PathBuf> {
    let (path, ()) = claim_unique(
        dir,
        |n| numbered(name, n),
        async |candidate| tokio::fs::create_dir(candidate).await,
    )
    .await?;
    Ok(path)
}

/// Write `bytes` into a newly created unique file `dir`/`name` and answer its path.
pub(crate) async fn write_unique_file(
    dir: &Path,
    name: &str,
    bytes: &[u8],
) -> std::io::Result<PathBuf> {
    let (mut file, path) = create_unique_file(dir, name).await?;
    let written = async {
        tokio::io::AsyncWriteExt::write_all(&mut file, bytes).await?;
        tokio::io::AsyncWriteExt::flush(&mut file).await
    }
    .await;
    if let Err(e) = written {
        drop(file);
        let _ = tokio::fs::remove_file(&path).await;
        return Err(e);
    }
    Ok(path)
}

/// Strip common ANSI escape codes (colors, bold, underline, cursor movement) from a string.
#[must_use]
pub(crate) fn strip_ansi_escapes(input: &str) -> String {
    static RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"\x1B\[[0-9;]*[a-zA-Z]|\x1B\][0-9;]*[^\x1B]*\x1B\\|\x1B[\(\)\[\]KM]|\x1B\][0-9;]*\x07",
        )
        .unwrap()
    });
    RE.replace_all(input, "").to_string()
}

/// Extract a provider error detail string from an error-body JSON value with a conservative cascade
/// over the fields providers actually use: the wrapped shape (`{"error": {...}}` / `{"error":
/// "msg"}`), the bare error object and a bare JSON string.
///
/// `message` first, then `metadata.raw` (OpenRouter forwards the upstream body here when the
/// top-level message is generic, and the raw text is often itself JSON), then
/// `metadata.provider_error_code`, then `code`/`type`.
#[must_use]
pub(crate) fn extract_provider_error_detail(error: &serde_json::Value) -> Option<String> {
    if let serde_json::Value::String(s) = error
        && !s.trim().is_empty()
    {
        return Some(s.clone());
    }

    match error.get("error") {
        Some(serde_json::Value::String(s)) if !s.trim().is_empty() => return Some(s.clone()),
        Some(inner) if !inner.is_null() => {
            if let Some(detail) = extract_provider_error_detail(inner) {
                return Some(detail);
            }
        }
        _ => {}
    }

    let text = |v: Option<&serde_json::Value>| -> Option<String> {
        v.and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };

    if let Some(msg) = text(error.get("message")) {
        return Some(msg);
    }
    if let Some(raw) = text(error.get("metadata").and_then(|m| m.get("raw"))) {
        if let Ok(raw_json) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(detail) = extract_provider_error_detail(&raw_json)
        {
            return Some(detail);
        }
        return Some(raw);
    }
    if let Some(code) = text(
        error
            .get("metadata")
            .and_then(|m| m.get("provider_error_code")),
    ) {
        return Some(code);
    }
    if let Some(code) = text(error.get("code")) {
        return Some(code);
    }
    text(error.get("type"))
}

pub(crate) fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.is_file() && std::fs::metadata(path).is_ok_and(|m| m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"))
    }
}

#[must_use]
pub(crate) fn cargo_bin_dir() -> Option<PathBuf> {
    if let Ok(cargo_home) = std::env::var("CARGO_HOME")
        && !cargo_home.is_empty()
    {
        return Some(PathBuf::from(cargo_home).join("bin"));
    }

    let dirs = UserDirs::new()?;
    Some(dirs.home_dir().join(".cargo").join("bin"))
}

/// Strip surrounding double-quotes and unescape C-style escapes: if the input starts and ends with
/// `"`, the quotes go and [`unescape_c_style`] runs on the inner content; otherwise it is returned
/// as-is.
#[must_use]
pub(crate) fn unquote_c_style(raw: &str) -> Option<String> {
    if let Some(inner) = raw.strip_circumfix('"', '"') {
        unescape_c_style(inner)
    } else {
        Some(raw.to_string())
    }
}

/// Unescape C-style escape sequences from a git path name, as git's `unquote_c_style` does:
/// `\"`/`\\`, `\t` `\n` `\a` `\b` `\f` `\r` `\v`, and `\0`–`\3` plus 1–3 octal digits.
///
/// Malformed escapes return `None`: a dangling `\`, an unrecognized escape letter, and `\4`–`\7`
/// followed by a digit. Octal bytes go through `String::from_utf8_lossy`, so multi-byte characters
/// stay intact.
fn unescape_c_style(input: &str) -> Option<String> {
    let mut result = Vec::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i: usize = 0;

    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 1; // consume backslash
            if i >= bytes.len() {
                tracing::warn!(
                    input = %input,
                    "unescape_c_style: dangling backslash at end of string"
                );
                return None;
            }
            match bytes[i] {
                b'"' => result.push(b'"'),
                b'\\' => result.push(b'\\'),
                b't' => result.push(b'\t'),
                b'n' => result.push(b'\n'),
                b'a' => result.push(0x07),
                b'b' => result.push(0x08),
                b'f' => result.push(0x0c),
                b'r' => result.push(b'\r'),
                b'v' => result.push(0x0b),
                b'0'..=b'3' => {
                    // Octal escape: 1–3 digits. The 0–7 check leaves '8'/'9' unconsumed, so they
                    // emit as literal digits on the next outer iteration.
                    let digits_start = i;
                    i += 1;
                    let mut digit_count = 1;
                    while digit_count < 3 && i < bytes.len() && (b'0'..=b'7').contains(&bytes[i]) {
                        i += 1;
                        digit_count += 1;
                    }
                    let octal_str = std::str::from_utf8(&bytes[digits_start..i]).ok()?;
                    let Ok(byte_val) = u8::from_str_radix(octal_str, 8) else {
                        tracing::warn!(
                            input = %input, octal = %octal_str,
                            "unescape_c_style: invalid octal escape"
                        );
                        return None;
                    };
                    result.push(byte_val);
                    continue; // skip the i += 1 at end of loop
                }
                b'4'..=b'7' => {
                    if i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit() {
                        tracing::warn!(
                            input = %input,
                            ch = %(bytes[i] as char),
                            "unescape_c_style: invalid octal prefix \\4–\\7 followed by digit"
                        );
                        return None;
                    }
                    // Otherwise: literal digit (backslash consumed, no special meaning).
                    result.push(bytes[i]);
                }
                _ => {
                    tracing::warn!(
                        input = %input,
                        ch = %(bytes[i] as char),
                        "unescape_c_style: unrecognized escape sequence"
                    );
                    return None;
                }
            }
        } else {
            result.push(bytes[i]);
        }
        i += 1;
    }

    Some(String::from_utf8_lossy_owned(result))
}

#[cfg(test)]
mod media_mime_tests {
    use super::*;

    #[tokio::test]
    async fn data_uri_mime_follows_bytes_not_extension() {
        let img = image::RgbImage::from_pixel(2, 2, image::Rgb([10, 20, 30]));
        let mut jpeg = Vec::new();
        img.write_to(
            &mut std::io::Cursor::new(&mut jpeg),
            image::ImageFormat::Jpeg,
        )
        .expect("test JPEG must encode");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("photo.png");
        tokio::fs::write(&path, &jpeg).await.unwrap();

        let uri = local_image_to_data_uri(&path).await.unwrap();
        assert!(
            uri.starts_with("data:image/jpeg;base64,"),
            "MIME must come from the actual bytes; ext says png: {uri}"
        );
        assert!(
            uri.ends_with(&STANDARD.encode(&jpeg)),
            "payload bytes must pass through unchanged"
        );
    }
}

#[cfg(test)]
mod truncate_tests {
    use super::*;

    #[test]
    fn sandwich_large_input() {
        let line = "hello world\n".repeat(200_000);
        assert!(
            line.chars().count() > 1_048_576,
            "input should exceed 1M chars"
        );
        let result = truncate_sandwich(&line, 1_048_576, "output");
        assert!(
            result.chars().count() < line.chars().count(),
            "should truncate"
        );
        assert!(
            result.contains("characters omitted at output truncation"),
            "should contain label in omission marker"
        );
        assert!(
            result.starts_with("hello world"),
            "head should be preserved"
        );
        let last_line = result.lines().last().unwrap_or("");
        assert_eq!(last_line, "hello world", "tail should be preserved");
    }

    #[test]
    fn budgets_count_characters_not_bytes() {
        // 60 emoji are 240 bytes but only 60 characters: they fit a 60-character budget whole.
        let text = "😀".repeat(60);
        assert_eq!(text.len(), 240);
        assert_eq!(truncate_sandwich(&text, 60, "output"), text);
        assert_eq!(cut_chars(&text, 60), text);

        // 100 emoji over a 60-character budget: 40 head, 20 tail, 40 omitted characters.
        let over = "😀".repeat(100);
        let result = truncate_sandwich(&over, 60, "output");
        assert!(result.starts_with(&"😀".repeat(40)));
        assert!(result.ends_with(&"😀".repeat(20)));
        assert!(result.contains("40 characters omitted at output truncation"));

        let cut = cut_chars(&over, 10);
        assert_eq!(cut, format!("{}…", "😀".repeat(9)));
    }
}

#[cfg(test)]
mod reference_image_tests {
    use super::*;
    use crate::util::test::noisy_png;

    #[tokio::test]
    async fn over_cap_is_compressed_under_cap() {
        const CAP: u64 = 500_000;
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("big.png");
        let bytes = noisy_png(512, 512);
        assert!(
            bytes.len() as u64 > CAP,
            "noise PNG should exceed the cap (got {} bytes)",
            bytes.len()
        );
        std::fs::write(&path, &bytes).unwrap();

        let img = load_reference_image(&path, CAP).await.unwrap();
        assert!(img.data_uri().starts_with("data:image/jpeg;base64,"));
        let decoded = STANDARD
            .decode(img.data_uri().split(',').nth(1).unwrap())
            .unwrap();
        assert!(decoded.len() as u64 <= CAP);
    }

    #[test]
    fn only_native_formats_are_decoded() {
        // document-engine unifies gif/bmp/tiff/ico codecs into `image`; the product still decodes
        // PNG, JPEG and WebP only.
        for bytes in [
            b"GIF89a\x01\x00\x01\x00\x00\x00\x00;".as_slice(),
            b"BM\x00\x00\x00\x00".as_slice(),
        ] {
            assert!(
                image::guess_format(bytes).is_ok(),
                "fixture sniffs as an image"
            );
            assert!(native_image_format(bytes).is_none());
            assert!(compress_jpeg_core(bytes, "test", |_, _| 1.0, 80).is_err());
            assert!(raster_dimensions(bytes).is_none());
        }
    }
    #[tokio::test]
    async fn a_reference_that_cannot_be_used_is_refused_with_its_reason() {
        let cases: [(&str, &[u8], &str); 2] = [
            (
                "photo.heic",
                b"\x00\x00\x00\x18ftypheic",
                "unsupported format",
            ),
            ("fake.png", b"this is not an image", "not a decodable image"),
        ];
        for (name, bytes, reason) in cases {
            let tmp = tempfile::TempDir::new().unwrap();
            let path = tmp.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            let Err(err) = load_reference_image(&path, 1_500_000).await else {
                panic!("{name} should be rejected");
            };
            assert!(err.to_string().contains(reason), "{name}: {err}");
        }
    }
}

#[cfg(test)]
mod verify_sha256_tests {
    use super::verify_sha256;

    fn digest(data: &[u8]) -> String {
        use sha2::{Digest as _, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(data);
        super::hex_string(&hasher.finalize())
    }

    #[test]
    fn a_file_is_checked_against_its_pin() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        std::fs::write(&path, b"test data").unwrap();
        assert!(verify_sha256(&path, &digest(b"test data")).is_ok());
        assert!(verify_sha256(&path, &digest(b"other data")).is_err());
    }
}

#[cfg(test)]
mod canonical_ancestor_tests {
    use super::*;

    fn canonical_base(dir: &tempfile::TempDir) -> PathBuf {
        strip_verbatim_prefix(&std::fs::canonicalize(dir.path()).unwrap())
    }

    #[test]
    fn missing_tail_rides_on_the_canonical_ancestor() {
        let dir = tempfile::tempdir().unwrap();
        let (canonical, tail) =
            canonical_ancestor_and_tail(&dir.path().join("missing/leaf.txt")).expect("tempdir");
        assert_eq!(canonical, canonical_base(&dir));
        assert_eq!(tail, Path::new("missing/leaf.txt"));
    }

    #[cfg(unix)]
    #[test]
    fn parent_components_stay_in_the_tail() {
        let dir = tempfile::tempdir().unwrap();
        let (canonical, tail) =
            canonical_ancestor_and_tail(&dir.path().join("missing/../leaf.txt")).expect("tempdir");
        assert_eq!(canonical, canonical_base(&dir));
        assert_eq!(tail, Path::new("missing/../leaf.txt"));
    }

    #[test]
    fn no_resolving_ancestor_is_none() {
        let path = Path::new(&format!("mahbot_missing_{}", crate::generate_id())).join("tail");
        assert!(canonical_ancestor_and_tail(&path).is_none());
    }
}
