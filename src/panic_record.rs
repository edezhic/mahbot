//! The record a panic leaves behind: what it said, where it happened, on which thread.
//!
//! The record is one `panic` event in the product's trace file (`<storage root>/trace.log`,
//! [`crate::trace`]), written by the hook itself: it runs before unwinding and, for the fatal kind,
//! before the abort, possibly before the logs store is open and while holding any store or queue
//! lock — so it is one append of one rendered block, and the file is the record
//! ([`crate::trace::delivery`] delivers it into `logs`). Repeats are collapsed per run by
//! [`crate::trace::record_once`]. A panic the interface does not contain keeps its report; one
//! raised before `main` installs the hook — the first thing it does, after the death recorders
//! and the hand-off marker — cannot be recorded, and one whose storage root cannot be resolved
//! goes to the launch's original stream ([`crate::trace::fallback_write`]).

use std::path::PathBuf;

const NOT_TEXT: &str = "<a panic payload that is not text>";

/// Install the process panic hook: every panic leaves a record; an uncontained one keeps its
/// report.
pub fn install() {
    install_at(crate::config::storage_root());
}

/// [`install`] against an explicit root; an unresolvable one sends its message to
/// [`crate::trace::fallback_write`] instead of the record.
fn install_at(root: Option<PathBuf>) {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        // One clock reading for both records, so the panic event's timestamp and the crash record's
        // `panic_time` are the same string.
        let now = chrono::Utc::now();
        crate::trace::crash::record_panic_time(now.timestamp(), now.timestamp_subsec_nanos());
        let stamp = crate::trace::timestamp(now);
        let contained = crate::shutdown::panic_is_contained();
        let message = info.payload_as_str().unwrap_or(NOT_TEXT);
        let location = info
            .location()
            .map_or_else(|| "unknown".to_string(), ToString::to_string);
        let thread = std::thread::current();
        let thread_name = thread
            .name()
            .map_or_else(|| format!("{:?}", thread.id()), str::to_owned);
        match root.as_deref() {
            Some(root) => {
                let event = crate::trace::Event::new(crate::trace::KIND_PANIC)
                    .timestamp(stamp)
                    .field("pid", std::process::id().to_string())
                    .field("thread", thread_name)
                    .field("contained", contained.to_string())
                    .field("location", location.clone())
                    .body(message);
                // Never waits for a lock: this thread may hold the sink or the dedupe map.
                crate::trace::record_once_now(root, &format!("{message}@{location}"), event);
            }
            None => crate::trace::fallback_write(message),
        }
        // The report is the runtime's own: a contained panic says nothing, and an uncontained one
        // must not be printed twice.
        if !contained {
            previous(info);
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    type PanicHook = std::sync::Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Send + Sync>;

    /// Every test installing a hook is `serial(panic_record)`. The guard restores the previous one
    /// even when an assertion fails — a hook left installed would write into a deleted directory.
    struct RestoreHook(Option<PanicHook>);

    impl Drop for RestoreHook {
        fn drop(&mut self) {
            if let Some(previous) = self.0.take() {
                std::panic::set_hook(Box::new(move |info| previous(info)));
            }
        }
    }

    /// Count the panics carrying `marker`, forwarding the rest to the previous hook; the count is
    /// how a test sees what a panic printed.
    fn counting_hook(marker: &'static str, reported: &'static AtomicU32) -> RestoreHook {
        let previous: PanicHook = std::sync::Arc::from(std::panic::take_hook());
        let forwarded = std::sync::Arc::clone(&previous);
        std::panic::set_hook(Box::new(move |info| {
            if info.payload_as_str() == Some(marker) {
                reported.fetch_add(1, Ordering::Relaxed);
            } else {
                forwarded(info);
            }
        }));
        RestoreHook(Some(previous))
    }

    /// Every event in the root's trace file, read through the parser the delivery path uses.
    fn events(root: &std::path::Path) -> Vec<(String, String)> {
        let text = std::fs::read_to_string(crate::trace::path(root)).unwrap_or_default();
        let mut events = Vec::new();
        let mut lines = text.lines();
        while let Some(header) = lines.next() {
            let Some(parsed) = crate::trace::read::parse_header(header.as_bytes()) else {
                continue;
            };
            let body: Vec<&str> = lines.by_ref().take(parsed.lines).collect();
            events.push((header.to_string(), body.join("\n")));
        }
        events
    }

    fn kind(header: &str) -> String {
        crate::trace::read::parse_header(header.as_bytes())
            .map(|parsed| parsed.kind)
            .unwrap_or_default()
    }

    fn fields(header: &str) -> std::collections::HashMap<String, String> {
        crate::trace::read::parse_header(header.as_bytes())
            .map(|parsed| parsed.fields)
            .unwrap_or_default()
    }

    /// The panic events whose body is `message` — another test may have panicked too.
    fn panics_saying(root: &std::path::Path, message: &str) -> Vec<(String, String)> {
        events(root)
            .into_iter()
            .filter(|(header, body)| kind(header) == "panic" && body == message)
            .collect()
    }

    /// A contained panic leaves what it said, where and on which thread, and prints nothing.
    #[test]
    #[serial_test::serial(panic_record)]
    fn a_contained_panic_leaves_a_record_and_no_report() {
        const MARKER: &str = "mahbot: contained-panic record marker";
        static REPORTED: AtomicU32 = AtomicU32::new(0);
        let root = tempfile::TempDir::new().expect("hermetic root");
        let _restore = counting_hook(MARKER, &REPORTED);
        install_at(Some(root.path().to_path_buf()));

        assert!(
            crate::shutdown::contain_panics(|| panic!("{MARKER}")).is_err(),
            "the panic is still returned to the caller"
        );

        assert_eq!(
            REPORTED.load(Ordering::Relaxed),
            0,
            "a contained panic must not reach the report: one document conversion would print a \
             line per failed page"
        );
        let records = panics_saying(root.path(), MARKER);
        assert_eq!(records.len(), 1, "one panic, one event");
        let fields = fields(&records[0].0);
        assert_eq!(
            fields["pid"],
            std::process::id().to_string(),
            "the event must name the process"
        );
        assert_eq!(fields["contained"], "true");
        assert!(
            fields["location"].starts_with(concat!(file!(), ":")),
            "the event must name the place: {}",
            fields["location"]
        );
        assert_eq!(
            fields["thread"],
            std::thread::current().name().unwrap_or_default(),
            "the event must name the thread that panicked"
        );
    }

    /// An uncontained panic keeps its report, and its record says the service did not contain it.
    #[test]
    #[serial_test::serial(panic_record)]
    fn a_panic_the_interface_does_not_contain_still_reports() {
        const MARKER: &str = "mahbot: uncontained-panic record marker";
        static REPORTED: AtomicU32 = AtomicU32::new(0);
        let root = tempfile::TempDir::new().expect("hermetic root");
        let _restore = counting_hook(MARKER, &REPORTED);
        install_at(Some(root.path().to_path_buf()));

        assert!(std::panic::catch_unwind(|| panic!("{MARKER}")).is_err());

        assert_eq!(
            REPORTED.load(Ordering::Relaxed),
            1,
            "an uncontained panic still reaches the report"
        );
        let records = panics_saying(root.path(), MARKER);
        assert_eq!(records.len(), 1);
        assert_eq!(fields(&records[0].0)["contained"], "false");
    }

    /// A panic raised in a loop is one event per distinct panic; the repeats are counted in a
    /// suppressed-count event of their own.
    #[test]
    #[serial_test::serial(panic_record)]
    fn a_repeat_of_one_panic_is_counted_not_written_again() {
        const MARKER: &str = "mahbot: repeated-panic record marker";
        static REPORTED: AtomicU32 = AtomicU32::new(0);
        let root = tempfile::TempDir::new().expect("hermetic root");
        let _restore = counting_hook(MARKER, &REPORTED);
        install_at(Some(root.path().to_path_buf()));

        for _ in 0..3 {
            assert!(crate::shutdown::contain_panics(|| panic!("{MARKER}")).is_err());
        }

        assert_eq!(
            REPORTED.load(Ordering::Relaxed),
            0,
            "a contained panic never prints, however often it happens"
        );
        assert_eq!(
            panics_saying(root.path(), MARKER).len(),
            1,
            "three identical panics are one event"
        );
        crate::trace::flush_suppressed(root.path());
        let suppressed = events(root.path())
            .into_iter()
            .filter(|(header, _)| kind(header) == "suppressed")
            .count();
        assert_eq!(
            suppressed, 1,
            "the repeats are counted in an event of their own"
        );
    }
}
