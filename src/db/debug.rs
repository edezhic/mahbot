//! Read-only SQL diagnostics for mahbot's databases (`mahbot debug --db <name> ["SQL"]`; `--db all`
//! over every live store).
//!
//! The routing is fail-closed: a settled [`Held`](crate::util::lock::InstanceLockState::Held)
//! routes the read through the instance's debug IPC endpoint (`crate::db::ipc`),
//! [`Free`](crate::util::lock::InstanceLockState::Free) opens the store directly with
//! `OpenFlags::ReadOnly | OpenFlags::NoLock`, and
//! [`Unknown`](crate::util::lock::InstanceLockState::Unknown) is never read as "no instance is
//! running" — the CLI refuses and opens nothing. On top of that sit an upfront file-existence check
//! and a SQL validator (mutation-keyword blocklist plus a PRAGMA allowlist,
//! [`validate_read_only`]). One budget ([`crate::db::read_limit`]) bounds the whole command from
//! where it starts reading. The connection layer is not used: it opens read-write and steps
//! asynchronously — the wrong shape for a caller that must never take the store's lock.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use crate::db as turso_mod;
use crate::db::ipc;
use crate::db::read_limit;
use crate::db::read_limit::{Budget, Read};
use crate::db::wal_guard;
use crate::util::lock::InstanceLockState;

/// Row limit per query, matching the IPC bound so the two never drift.
const ROW_LIMIT: usize = ipc::IPC_ROW_LIMIT;

/// Mutation keywords blocked by the read-only validator (whole-word, case-insensitive).
const BLOCKLIST: &[&str] = &[
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "REPLACE", "BEGIN", "COMMIT",
    "ROLLBACK", "VACUUM", "REINDEX", "GRANT", "REVOKE", "ATTACH", "DETACH", "ANALYZE",
];

/// SQL punctuation used for word-boundary tokenization, so `created_at` is not blocked by `CREATE`.
/// Quote characters and comment starts are absent: [`scan_sql`] consumes them.
const SQL_PUNCTUATION: &[char] = &[
    '(', ')', ';', ',', '.', '*', '+', '-', '/', '=', '<', '>', '!', '|', '&', '~', '{', '}', ':',
];

pub async fn run_debug() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    run_debug_with_args(args, None).await
}

fn resolve_home(home_override: Option<PathBuf>) -> Result<PathBuf> {
    match home_override {
        Some(home) => Ok(home),
        None => crate::config::default_config_dir(),
    }
}

/// Write `text` to stdout, mapping a closed pipe (EPIPE) to an ordinary error.
fn write_stdout(text: &str) -> Result<()> {
    use std::io::Write as _;
    let mut out = std::io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(|e| anyhow!("{STDOUT_WRITE_ERROR_PREFIX}{e}"))
}

fn print_line(args: std::fmt::Arguments<'_>) -> Result<()> {
    write_stdout(&format!("{args}\n"))
}

fn parse_db_flag(args: &[String], subcommand: &str) -> Result<Option<String>> {
    match args.get(3).map(String::as_str) {
        Some("--db") => match args.get(4) {
            Some(name) => Ok(Some(name.clone())),
            None => bail!("expected: mahbot debug {subcommand} --db <name>"),
        },
        Some(other) => bail!("invalid {subcommand} argument '{other}'"),
        None => Ok(None),
    }
}

/// Validate a store name against the accepted set; `all_valid` appends the `all` option to the
/// hint.
pub(crate) fn validate_store_name(name: &str, all_valid: bool) -> Result<()> {
    let names = turso_mod::debug_db_names();
    if names.contains(&name) {
        return Ok(());
    }
    let hint = names.join(", ") + if all_valid { ", all" } else { "" };
    bail!("invalid database name '{name}'. Valid names: {hint}");
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FamilyKind {
    Quarantine,
    PreReindex,
}

impl FamilyKind {
    #[must_use]
    fn label(self) -> &'static str {
        match self {
            Self::Quarantine => "quarantine",
            Self::PreReindex => "pre-reindex",
        }
    }
}

#[derive(Debug)]
struct FamilyInfo {
    id: String,
    store: String,
    kind: FamilyKind,
    stamp: String,
    size: u64,
    /// File-set/header classification of a forensic family; never a live-store class.
    class: FamilyClass,
    files: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FamilyClass {
    Complete,
    Partial,
    /// Main DB present but its header is corrupt/empty — queryable, likely fails.
    BadHeader,
    SidecarOnly,
}

impl FamilyClass {
    #[must_use]
    fn label(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Partial => "partial",
            Self::BadHeader => "bad-header",
            Self::SidecarOnly => "sidecar-only",
        }
    }
}

#[derive(Debug)]
pub(crate) struct FamilyMeta {
    pub(crate) store: String,
    pub(crate) kind: FamilyKind,
    pub(crate) stamp: String,
}

/// Parse a forensic-family base file name — the path-safety gate for `--family <id>`:
/// `{store}.db.quarantine-{stamp}-{pid}[-{seq}]` or `{store}.db.pre-reindex-{stamp}-{pid}`, the
/// stamp being `%Y%m%dT%H%M%SZ`. The formats are written by `db::quarantine_family` and by the
/// pre-reindex snapshot in `db::snapshot_store_via_engine` — keep both sides in sync.
pub(crate) fn parse_family_name(name: &str) -> Option<FamilyMeta> {
    let lower = name.to_ascii_lowercase();
    let (kind, marker) = if lower.contains(".quarantine-") {
        (FamilyKind::Quarantine, ".quarantine-")
    } else if lower.contains(".pre-reindex-") {
        (FamilyKind::PreReindex, ".pre-reindex-")
    } else {
        return None;
    };
    let at = lower.find(marker)?;
    let (prefix, tail) = (&name[..at], &name[at + marker.len()..]);
    let store = crate::util::strip_suffix_ignoring_case(prefix, ".db")?;
    if store.is_empty() || store.contains('/') || store.contains('\\') {
        return None;
    }
    let (stamp, pid_rest) = tail.split_once('-')?;
    if !is_family_stamp(stamp) {
        return None;
    }
    let (pid, seq) = match pid_rest.split_once('-') {
        Some((pid, seq)) => (pid, seq),
        None => (pid_rest, ""),
    };
    if pid.is_empty() || pid_rest.ends_with('-') || !pid.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if kind == FamilyKind::PreReindex && !seq.is_empty() {
        return None;
    }
    if !seq.is_empty() && !seq.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(FamilyMeta {
        store: store.to_string(),
        kind,
        stamp: stamp.to_string(),
    })
}

fn is_family_stamp(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 16
        && b[8].eq_ignore_ascii_case(&b'T')
        && b[15].eq_ignore_ascii_case(&b'Z')
        && b[..8].iter().all(u8::is_ascii_digit)
        && b[9..15].iter().all(u8::is_ascii_digit)
}

/// Discover all forensic families under the store directory and classify them. Sorted by (store,
/// kind, stamp).
fn list_families(root: &Path) -> Result<Vec<FamilyInfo>> {
    let db_dir = super::store_dir(root);
    let entries = match std::fs::read_dir(&db_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => {
            return Err(e)
                .with_context(|| format!("failed to read store directory: {}", db_dir.display()));
        }
    };
    let names: Vec<String> = entries
        .map(|e| {
            e.map(|e| e.file_name().to_string_lossy().into_owned())
                .with_context(|| format!("failed to read entry in {}", db_dir.display()))
        })
        .collect::<Result<_>>()?;

    let mut bases: std::collections::BTreeMap<String, FamilyMeta> =
        std::collections::BTreeMap::new();
    for name in &names {
        if let Some(meta) = parse_family_name(name) {
            bases.insert(name.clone(), meta);
        }
    }
    for name in &names {
        if let Some(base) = name.strip_suffix("-wal")
            && !bases.contains_key(base)
            && let Some(meta) = parse_family_name(base)
        {
            bases.insert(base.to_string(), meta);
        }
    }

    let mut families: Vec<FamilyInfo> = bases
        .into_iter()
        .map(|(id, meta)| classify_family(root, id, meta))
        .collect();
    families.sort_by(|a, b| (&a.store, a.kind, &a.stamp).cmp(&(&b.store, b.kind, &b.stamp)));
    Ok(families)
}

/// Expected members of a forensic family — one source of truth for the listing and the Complete
/// check. A pre-reindex snapshot has the same shape: `VACUUM INTO` leaves an empty `-wal` beside
/// the copy.
const FAMILY_MEMBERS: [(&str, &str); 2] = [("", "db"), ("-wal", "wal")];

/// Classify one family's file set by filesystem inspection — it never opens the engine.
fn classify_family(root: &Path, id: String, meta: FamilyMeta) -> FamilyInfo {
    let db_path = super::store_dir(root).join(&id);
    let mut members: Vec<&'static str> = Vec::new();
    let mut size: u64 = 0;
    for (suffix, label) in FAMILY_MEMBERS {
        let path = db_path.with_file_name(format!("{id}{suffix}"));
        if let Ok(md) = std::fs::metadata(&path)
            && md.is_file()
        {
            members.push(label);
            size += md.len();
        }
    }
    let complete = FAMILY_MEMBERS
        .iter()
        .all(|(_, label)| members.contains(label));
    let class = if !members.contains(&"db") {
        FamilyClass::SidecarOnly
    } else if !db_header_ok(&db_path) {
        FamilyClass::BadHeader
    } else if complete {
        FamilyClass::Complete
    } else {
        FamilyClass::Partial
    };
    FamilyInfo {
        id,
        store: meta.store,
        kind: meta.kind,
        stamp: meta.stamp,
        size,
        class,
        files: members.join(","),
    }
}

fn db_header_ok(db_path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(db_path) else {
        return false;
    };
    if meta.len() < wal_guard::DB_HEADER_MIN_SIZE {
        return false; // empty or truncated header
    }
    wal_guard::read_db_header(db_path).is_some_and(|h| wal_guard::db_header_valid(&h))
}

/// `mahbot debug families [--db <name>]` — list all forensic families, never an engine open.
fn run_debug_families(args: &[String], home_override: Option<PathBuf>) -> Result<()> {
    let mahbot_home = resolve_home(home_override)?;
    let mut families = list_families(&mahbot_home)?;
    let filter = parse_db_flag(args, "families")?;
    if let Some(store) = filter {
        families.retain(|fam| fam.store == store);
    }
    for fam in &families {
        print_line(format_args!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}",
            fam.id,
            fam.store,
            fam.kind.label(),
            fam.stamp,
            fam.size,
            fam.class.label(),
            fam.files
        ))?;
    }
    Ok(())
}

/// Read a forensic family read-only in place: it is static, so no IPC routing or live heuristics.
fn execute_family_query(read: Read<'_>, family_id: &str, sql: &str, root: &Path) -> Result<String> {
    parse_family_name(family_id).with_context(|| {
        format!("invalid family id '{family_id}' — list valid ids with `mahbot debug families`")
    })?;
    let db_path = super::store_dir(root).join(family_id);
    if !db_path.exists() {
        if turso_mod::wal_path(&db_path).exists() {
            bail!(
                "forensic family '{family_id}' has no main database file — \
                 the family cannot be queried"
            );
        }
        bail!(
            "forensic family '{family_id}' not found — list valid ids with \
             `mahbot debug families`"
        );
    }
    // The main file must be a regular file — a symlink could redirect the open to a live store.
    let md = std::fs::symlink_metadata(&db_path)
        .with_context(|| format!("cannot stat forensic family '{family_id}'"))?;
    if !md.file_type().is_file() {
        bail!("forensic family '{family_id}' main file is not a regular file — refusing to open");
    }
    let result = open_and_run_readonly(read, &db_path, |read, io, db, path| {
        connect_execute(read, io, db, sql, path)
    });
    match result {
        Ok(output) => Ok(output),
        Err(e) if is_engine_panic_error(&e) => {
            bail!("forensic family '{family_id}' could not be read — {e:#}")
        }
        Err(e) => {
            Err(e).with_context(|| format!("forensic family '{family_id}' could not be read"))
        }
    }
}

fn query_family(read: Read<'_>, family_id: &str, sql: &str, root: &Path) -> Result<()> {
    let output = execute_family_query(read, family_id, sql, root)?;
    write_stdout(&output)
}

/// Testable core of [`run_debug`]; `args` has the shape of `std::env::args()` (`args[0]` the
/// program name, `args[1]` `"debug"`), and `home_override` replaces the `~/.mahbot` storage-root
/// resolution (tests with temporary roots, and the snapshot-copy procedure).
///
/// `--help`/`-h` is intercepted anywhere in the tail rather than only in the verb's position: no
/// family or database id equals either, a SQL argument of exactly `--help` is a comment, and a lone
/// `-h` is a syntax error, so no real invocation is taken from its query.
async fn run_debug_with_args(args: Vec<String>, home_override: Option<PathBuf>) -> Result<()> {
    let tail: Vec<&str> = args.iter().skip(2).map(String::as_str).collect();
    if tail.contains(&"--help") || tail.contains(&"-h") {
        print_usage();
        return Ok(());
    }

    if args.get(2).is_some_and(|a| a == "families") {
        return run_debug_families(&args, home_override);
    }

    if args.get(2).is_some_and(|a| a == "--family") {
        if args.len() < 5 {
            print_usage();
            bail!("expected: mahbot debug --family <id> \"SQL query\"");
        }
        let mahbot_home = resolve_home(home_override)?;
        let sql = &args[4];
        validate_read_only(sql)?;
        let budget = Budget::start();
        let read = Read::direct(&args[3], &budget);
        return query_family(read, &args[3], sql, &mahbot_home);
    }

    if args.len() < 4 {
        print_usage();
        bail!("expected: mahbot debug --db <name> [\"SQL query\"]");
    }

    if args[2] != "--db" {
        eprintln!("Error: expected --db flag, got '{}'", args[2]);
        print_usage();
        bail!("expected --db flag");
    }

    let db_name = &args[3];
    let sql = args.get(4).map(String::as_str);

    let mahbot_home = resolve_home(home_override)?;

    if let Some(sql) = sql {
        validate_read_only(sql)?;
    }

    let db_list = resolve_db_list(db_name, &mahbot_home)?;

    // If the instance holds the lock the CLI must NOT open the live store directly.
    let route_via_channel = route_via_channel(&mahbot_home)?;

    // One read budget for the whole command, never reset per store.
    let budget = Budget::start();
    let mut failures = 0usize;
    for (label, file_path) in &db_list {
        if db_name == "all" {
            print_line(format_args!("=== {label} ==="))?;
        }

        let physical = file_path
            .file_stem()
            .and_then(|s| s.to_str())
            .map_or_else(|| label.clone(), str::to_string);

        let read = if route_via_channel {
            Read::over_channel(label, &budget)
        } else {
            Read::direct(label, &budget)
        };

        let result = if route_via_channel {
            match sql {
                Some(sql) => query_over_ipc(read, &mahbot_home, &physical, sql).await,
                None => dump_over_ipc(read, &mahbot_home, &physical, label).await,
            }
        } else {
            if !file_path.exists() {
                if db_name == "all" {
                    eprintln!(
                        "Warning: database not found, skipping: {}",
                        file_path.display()
                    );
                    failures += 1;
                    continue;
                }
                bail!("database file not found: {}", file_path.display());
            }
            match sql {
                Some(sql) => open_and_query_readonly(read, file_path, sql),
                None => open_and_dump_readonly(read, file_path, label),
            }
        };
        match result {
            Ok(()) => {}
            Err(e) => {
                if db_name == "all" {
                    eprintln!("Error: {e:#}");
                    failures += 1;
                    continue;
                }
                return Err(e);
            }
        }
    }

    // `--db all` must not exit 0 when any store failed: scripts rely on the exit code.
    if db_name == "all" && failures > 0 {
        bail!(
            "{failures} of {} store(s) failed — see the per-store errors above",
            db_list.len()
        );
    }

    Ok(())
}

async fn ipc_query_readonly(
    read: Read<'_>,
    root: &Path,
    store: &str,
    sql: &str,
) -> Result<ipc::QueryResponse> {
    let req = ipc::IpcRequest {
        store: store.to_string(),
        sql: sql.to_string(),
        params: Vec::new(),
        call: None,
    };
    let resp = ipc::ipc_query_with_wait(root, &req, read).await?;
    if let Some(err) = &resp.error {
        bail!("{err}");
    }
    Ok(resp)
}

/// Whether the running instance holds the store, so a read must go through its diagnostic channel.
/// The probe re-checks over a short window, so a self-update handoff — the lock momentarily free
/// between release and re-acquire — never falls through to a concurrent direct open. An unknown
/// lock state refuses and opens nothing.
fn route_via_channel(root: &Path) -> Result<bool> {
    match crate::util::lock::instance_lock_state_settled(root) {
        InstanceLockState::Held => Ok(true),
        InstanceLockState::Free => Ok(false),
        InstanceLockState::Unknown(e) => bail!(
            "{}. Re-run when no instance is running.",
            crate::util::lock::lock_state_unknown(root, &e)
        ),
    }
}

/// Query a live store through the instance's debug IPC endpoint; `physical` is the store name the
/// endpoint keys on.
async fn query_over_ipc(read: Read<'_>, root: &Path, physical: &str, sql: &str) -> Result<()> {
    let out = {
        let _watchdog = read.arm()?;
        let resp = ipc_query_readonly(read, root, physical, sql).await?;
        let rows = resp
            .rows
            .iter()
            .map(|row| row.iter().map(ipc::WireValue::format).collect::<Vec<_>>())
            .collect();
        render_pipe_table(&resp.columns, rows, resp.truncated)
    };
    write_stdout(&out)
}

/// Run one read-only query against the CORE store: through the instance's diagnostic channel when
/// it holds the store, a direct open otherwise; an unknown lock state opens nothing.
pub(crate) async fn query_core(
    root: &Path,
    sql: &str,
    budget: &Budget,
    ending: Ending,
) -> Result<Vec<Vec<String>>> {
    validate_read_only(sql)?;
    if route_via_channel(root)? {
        let read = Read::over_channel("core", budget);
        let _watchdog = (ending == Ending::Watchdog)
            .then(|| read.arm())
            .transpose()?;
        let resp = ipc_query_readonly(read, root, "core", sql).await?;
        Ok(resp
            .rows
            .iter()
            .map(|row| row.iter().map(ipc::WireValue::format).collect())
            .collect())
    } else {
        let path = turso_mod::store_db_path(root, "core");
        let read = Read::direct("core", budget);
        open_and_read(read, &path, ending, |read, io, db, path| {
            rows_readonly(read, io, db, sql, path)
        })
    }
}

/// Schema dump through the instance's debug IPC endpoint, one watchdog for the whole walk.
async fn dump_over_ipc(read: Read<'_>, root: &Path, physical: &str, label: &str) -> Result<()> {
    use std::fmt::Write as _;
    let dump = {
        let _watchdog = read.arm()?;
        let tables_sql = USER_TABLES_SQL.replace("{filter}", turso_mod::USER_OBJECT_FILTER);
        let resp = ipc_query_readonly(read, root, physical, &tables_sql).await?;
        let mut out = format!("== schema dump: {label} ==\n");
        for row in &resp.rows {
            read.check()?;
            let name = row.first().map(ipc::WireValue::format).unwrap_or_default();
            let sql = row.get(1).map(ipc::WireValue::format).unwrap_or_default();
            if name.is_empty() {
                continue;
            }
            let count_sql = format!("SELECT COUNT(*) FROM {}", quote_ident(&name));
            let count_resp = ipc_query_readonly(read, root, physical, &count_sql).await?;
            let count = count_resp
                .rows
                .first()
                .and_then(|r| r.first())
                .map(ipc::WireValue::format)
                .unwrap_or_default();
            writeln!(out, "\n[table] {name}\n{sql}\nrows: {count}\n").expect("writing to a String");
        }
        out
    };
    write_stdout(&dump)
}

const ENGINE_PANIC_PREFIX: &str = "the database engine panicked while reading the store: ";

const STDOUT_WRITE_ERROR_PREFIX: &str = "failed writing to stdout: ";

/// Run a blocking store open/query under [`crate::shutdown::contain_panics`]: turso_core panics on
/// specific corruption shapes.
fn guard_panics<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match crate::shutdown::contain_panics(f) {
        Ok(r) => r,
        Err(payload) => Err(anyhow!(
            "{ENGINE_PANIC_PREFIX}{}",
            crate::util::panic_message(&*payload)
        )),
    }
}

fn is_engine_panic_error(err: &anyhow::Error) -> bool {
    format!("{err:#}").starts_with(ENGINE_PANIC_PREFIX)
}

/// Open a store file read-only with the given engine opts. Only `turso::core` can express `ReadOnly
/// | NoLock`: no create and no whole-file lock, so the open cannot create or mutate files.
pub(crate) fn open_readonly(
    db_path: &Path,
    opts: turso::core::DatabaseOpts,
) -> Result<(
    std::sync::Arc<dyn turso::core::IO>,
    std::sync::Arc<turso::core::Database>,
)> {
    let path_str = db_path
        .to_str()
        .with_context(|| format!("database path must be UTF-8: {}", db_path.display()))?;
    let io: std::sync::Arc<dyn turso::core::IO> =
        std::sync::Arc::new(turso::core::PlatformIO::new()?);
    let db = turso::core::Database::open_file_with_flags(
        io.clone(),
        path_str,
        turso::core::OpenFlags::ReadOnly | turso::core::OpenFlags::NoLock,
        opts,
        None,
        std::sync::Arc::new(turso::core::SqliteDialect),
    )
    .map_err(|e| {
        anyhow!(
            "failed to open database '{}' read-only: {e}",
            db_path.display()
        )
    })?;
    Ok((io, db))
}

/// Connect to an opened store, applying the in-memory temp-store setting and the per-statement
/// limit, which is armed because this connection serves caller-supplied SQL. Temp storage is
/// in memory because turso_core's tempdir creation has no parent-creation or fallback chain: a
/// missing root would fail every eager-temp statement.
pub(crate) fn connect_readonly(
    db: &std::sync::Arc<turso::core::Database>,
    db_path: &Path,
) -> Result<std::sync::Arc<turso::core::Connection>> {
    let conn = db
        .connect()
        .map_err(|e| anyhow!("failed to connect to database '{}': {e}", db_path.display()))?;
    conn.set_query_timeout(crate::db::store::statement_limit());
    conn.execute("PRAGMA temp_store = MEMORY").map_err(|e| {
        anyhow!(
            "failed to set in-memory temp storage on '{}': {e}",
            db_path.display()
        )
    })?;
    Ok(conn)
}

/// Execute `sql` and return all output; a failure leaves stdout untouched (no partial header).
fn connect_execute(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    db: &std::sync::Arc<turso::core::Database>,
    sql: &str,
    db_path: &Path,
) -> Result<String> {
    let conn = connect_readonly(db, db_path)?;
    execute_query_readonly(read, io, &conn, sql, db_path)
}

fn open_and_query_readonly(read: Read<'_>, file_path: &Path, sql: &str) -> Result<()> {
    let output = open_and_run_readonly(read, file_path, |read, io, db, path| {
        connect_execute(read, io, db, sql, path)
    })?;
    write_stdout(&output)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ending {
    Watchdog,
    Cooperative,
}

/// Open a store read-only and run `runner` against it — the one open+limit stack every direct read
/// shares; the watchdog covers the READ alone.
fn open_and_run_readonly<T>(
    read: Read<'_>,
    file_path: &Path,
    runner: impl FnOnce(
        Read<'_>,
        &std::sync::Arc<dyn turso::core::IO>,
        &std::sync::Arc<turso::core::Database>,
        &Path,
    ) -> Result<T>,
) -> Result<T> {
    open_and_read(read, file_path, Ending::Watchdog, runner)
}

fn open_and_read<T>(
    read: Read<'_>,
    file_path: &Path,
    ending: Ending,
    runner: impl FnOnce(
        Read<'_>,
        &std::sync::Arc<dyn turso::core::IO>,
        &std::sync::Arc<turso::core::Database>,
        &Path,
    ) -> Result<T>,
) -> Result<T> {
    guard_panics(|| {
        let _watchdog = match ending {
            Ending::Watchdog => Some(read.arm()?),
            Ending::Cooperative => {
                read.check()?;
                None
            }
        };
        let (io, db) = open_readonly(file_path, turso_mod::experimental_database_opts())?;
        let out = runner(read, &io, &db, file_path)?;
        // A read that came back past the limit is not an answer.
        read.check()?;
        Ok(out)
    })
}

/// [`open_and_run_readonly`] runner for the schema dump: build the dump, then write it once after
/// the watchdog is disarmed.
fn open_and_dump_readonly(read: Read<'_>, file_path: &Path, label: &str) -> Result<()> {
    let dump = open_and_run_readonly(read, file_path, |read, io, db, path| {
        dump_schema(read, io, db, path, label)
    })?;
    write_stdout(&dump)
}

/// Execute a read-only query and return the results as pipe-delimited text, buffered so a mid-query
/// failure never leaks a partial result.
fn execute_query_readonly(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    conn: &std::sync::Arc<turso::core::Connection>,
    sql: &str,
    db_path: &Path,
) -> Result<String> {
    let (columns, rows, has_more) = table_readonly(read, io, conn, sql, db_path)?;
    Ok(render_pipe_table(&columns, rows, has_more))
}

/// One statement's answer: column names, rows, and whether the row cap cut the set.
fn table_readonly(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    conn: &std::sync::Arc<turso::core::Connection>,
    sql: &str,
    db_path: &Path,
) -> Result<(Vec<String>, Vec<Vec<String>>, bool)> {
    let mut stmt = prepare_readonly(conn, sql, db_path)?;

    let col_count = stmt.num_columns();
    if col_count == 0 {
        return Ok((Vec::new(), Vec::new(), false));
    }

    let column_names: Vec<String> = (0..col_count)
        .map(|i| stmt.get_column_name(i).into_owned())
        .collect();
    let (rows, has_more) = step_rows(read, io, db_path, &mut stmt, Some(ROW_LIMIT), |row| {
        format_core_row(row, col_count)
    })?;

    Ok((column_names, rows, has_more))
}

fn rows_readonly(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    db: &std::sync::Arc<turso::core::Database>,
    sql: &str,
    db_path: &Path,
) -> Result<Vec<Vec<String>>> {
    let conn = connect_readonly(db, db_path)?;
    Ok(table_readonly(read, io, &conn, sql, db_path)?.1)
}

/// SQL selecting a store's user tables: `type='table'` with real DDL; the name-prefix exclusion
/// ([`turso_mod::USER_OBJECT_FILTER`]) is required because internal tables carry real DDL too.
const USER_TABLES_SQL: &str = "SELECT name, sql FROM sqlite_master \
     WHERE type = 'table' AND sql IS NOT NULL AND {filter} \
     ORDER BY name";

/// Build the schema-dump text for one store: a block format (DDL contains newlines and pipes),
/// tables ordered by name. Internal catalog artifacts (`sqlite_%`, `__turso_internal_%`) are
/// excluded, and the dump reflects the live stored schema (`sqlite_master`), not source-code
/// constants, which drift over time.
fn dump_schema(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    db: &std::sync::Arc<turso::core::Database>,
    db_path: &Path,
    label: &str,
) -> Result<String> {
    use std::fmt::Write as _;
    let conn = connect_readonly(db, db_path)?;
    let tables_sql = USER_TABLES_SQL.replace("{filter}", turso_mod::USER_OBJECT_FILTER);
    let tables = collect_rows(read, io, &conn, &tables_sql, db_path, |row| {
        let name = format_core_value(row.get_value(0));
        let sql = format_core_value(row.get_value(1));
        (name, sql)
    })?;

    let mut out = format!("== schema dump: {label} ==\n");
    for (name, sql) in tables {
        if name.is_empty() {
            continue;
        }
        let count_sql = format!("SELECT COUNT(*) FROM {}", quote_ident(&name));
        let counts = collect_rows(read, io, &conn, &count_sql, db_path, |row| {
            format_core_value(row.get_value(0))
        })?;
        let count = counts.first().ok_or_else(|| {
            anyhow!(
                "row count query returned no rows on '{}'",
                db_path.display()
            )
        })?;
        write!(out, "\n[table] {name}\n{sql}\nrows: {count}\n")
            .expect("writing to a String cannot fail");
    }
    Ok(out)
}

fn prepare_readonly(
    conn: &std::sync::Arc<turso::core::Connection>,
    sql: &str,
    db_path: &Path,
) -> Result<turso::core::Statement> {
    conn.query(sql)
        .map_err(|e| anyhow!("SQL query failed on '{}': {e}", db_path.display()))?
        .ok_or_else(|| anyhow!("query produced no statement on '{}'", db_path.display()))
}

/// Shared IO/Yield/Busy/Interrupt stepping loop for all read-only queries; `limit` stops stepping
/// with `has_more = true`, that row not collected. An interrupt is always
/// [`crate::db::store::statement_limit`] ending a statement that overran it — nothing else
/// interrupts these connections — so it reports [`crate::db::store::too_heavy_message`], not the
/// engine's bare "interrupted".
fn step_rows<T>(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    db_path: &Path,
    stmt: &mut turso::core::Statement,
    limit: Option<usize>,
    mut collect: impl FnMut(&turso::core::Row) -> T,
) -> Result<(Vec<T>, bool)> {
    let mut rows = Vec::new();
    let mut has_more = false;
    loop {
        // Cooperative half of the command's read limit: end the read on a spent budget.
        read.check()?;
        match stmt
            .step()
            .map_err(|e| anyhow!("SQL query failed on '{}': {e}", db_path.display()))?
        {
            turso::core::StepResult::Done => break,
            turso::core::StepResult::IO
            | turso::core::StepResult::Yield
            | turso::core::StepResult::Sleep { .. } => {
                io.step()
                    .map_err(|e| anyhow!("SQL query failed on '{}': {e}", db_path.display()))?;
            }
            turso::core::StepResult::Row => {
                if limit.is_some_and(|l| rows.len() >= l) {
                    has_more = true;
                    break;
                }
                let row = stmt
                    .row()
                    .ok_or_else(|| anyhow!("row missing after StepResult::Row"))?;
                rows.push(collect(row));
            }
            turso::core::StepResult::Interrupt => bail!(
                "SQL query failed on '{}': {}",
                db_path.display(),
                crate::db::store::too_heavy_message()
            ),
            turso::core::StepResult::Busy => {
                bail!("database busy on '{}'; try again later", db_path.display())
            }
        }
    }
    Ok((rows, has_more))
}

fn collect_rows<T>(
    read: Read<'_>,
    io: &std::sync::Arc<dyn turso::core::IO>,
    conn: &std::sync::Arc<turso::core::Connection>,
    sql: &str,
    db_path: &Path,
    collect: impl FnMut(&turso::core::Row) -> T,
) -> Result<Vec<T>> {
    let mut stmt = prepare_readonly(conn, sql, db_path)?;
    let (rows, _has_more) = step_rows(read, io, db_path, &mut stmt, None, collect)?;
    Ok(rows)
}

fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// The physical database files for the debug CLI, each opened once: after consolidation the domain
/// stores share ONE file.
fn physical_store_list(root: &Path) -> Vec<(String, PathBuf)> {
    turso_mod::iter_checkpoint_stores()
        .map(|(name, _)| (name.to_string(), turso_mod::store_db_path(root, name)))
        .collect()
}

fn resolve_db_list(name: &str, root: &Path) -> Result<Vec<(String, PathBuf)>> {
    if name == "all" {
        return Ok(physical_store_list(root));
    }
    validate_store_name(name, true)?;
    Ok(vec![(
        name.to_string(),
        turso_mod::store_db_path(root, name),
    )])
}

/// Reject SQL containing mutation keywords (whole-word, case-insensitive) or a PRAGMA not on the
/// read-only allowlist ([`turso_mod::READER_PRAGMAS`]); literals, comments and quoted identifiers
/// are stripped first, and anything left in SQL position is matched fail-closed. The reader's own
/// rule ([`turso_mod::reader_refusal`]) comes first, so a query this path accepts is never refused
/// by the reader that serves it.
pub(crate) fn validate_read_only(sql: &str) -> Result<()> {
    if let Some(refusal) = turso_mod::reader_refusal(sql) {
        bail!("query rejected: {refusal}");
    }
    let tokens = scan_sql(sql).map_err(|e| anyhow!("query rejected: {e}"))?;
    for (idx, token) in tokens.iter().enumerate() {
        if !token.quoted {
            let upper = token.text.to_uppercase();
            if BLOCKLIST.contains(&upper.as_str()) {
                bail!("query rejected: contains blocked keyword '{}'", token.text);
            }
        }
        if token.text.eq_ignore_ascii_case("PRAGMA") {
            let Some(name) = tokens.get(idx + 1) else {
                bail!("query rejected: incomplete PRAGMA statement");
            };
            if !turso_mod::READER_PRAGMAS.contains(&name.text.to_lowercase().as_str()) {
                bail!(
                    "query rejected: PRAGMA '{}' is not on the read-only allowlist \
                     (mutating PRAGMAs are blocked; the connection is read-only)",
                    name.text
                );
            }
        }
    }
    Ok(())
}

/// One token from [`scan_sql`]. `quoted` marks a token that came from a quoted identifier — its
/// content never matches the mutation-keyword blocklist.
struct SqlToken {
    text: String,
    quoted: bool,
}

/// Split SQL into whole-word tokens, stripping string literals, comments and quoted identifiers; a
/// quoted identifier still yields one token so PRAGMA names can be resolved.
fn scan_sql(sql: &str) -> Result<Vec<SqlToken>, String> {
    fn flush_word(tokens: &mut Vec<SqlToken>, word: &mut String) {
        if !word.is_empty() {
            tokens.push(SqlToken {
                text: std::mem::take(word),
                quoted: false,
            });
        }
    }

    let chars = sql.chars().collect::<Vec<_>>();
    let mut tokens = Vec::new();
    let mut word = String::new();

    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];

        if c == '-' && chars.get(i + 1) == Some(&'-') {
            flush_word(&mut tokens, &mut word);
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }

        if c == '/' && chars.get(i + 1) == Some(&'*') {
            flush_word(&mut tokens, &mut word);
            i += 2;
            let mut closed = false;
            while i < chars.len() {
                if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err("unterminated /* comment".to_string());
            }
            continue;
        }

        if c == '\'' {
            flush_word(&mut tokens, &mut word);
            i += 1;
            loop {
                if i >= chars.len() {
                    return Err("unterminated string literal".to_string());
                }
                if chars[i] == '\'' {
                    if chars.get(i + 1) == Some(&'\'') {
                        i += 2; // doubled quote == escaped quote
                        continue;
                    }
                    i += 1; // closing quote
                    break;
                }
                i += 1;
            }
            continue;
        }

        if c == '"' || c == '`' {
            flush_word(&mut tokens, &mut word);
            let quote = c;
            i += 1;
            let mut inner = String::new();
            loop {
                if i >= chars.len() {
                    return Err("unterminated quoted identifier".to_string());
                }
                if chars[i] == quote {
                    if chars.get(i + 1) == Some(&quote) {
                        inner.push(quote);
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                inner.push(chars[i]);
                i += 1;
            }
            tokens.push(SqlToken {
                text: inner,
                quoted: true,
            });
            continue;
        }

        if c == '[' {
            flush_word(&mut tokens, &mut word);
            i += 1;
            let mut inner = String::new();
            loop {
                if i >= chars.len() {
                    return Err("unterminated [bracket] identifier".to_string());
                }
                if chars[i] == ']' {
                    i += 1;
                    break;
                }
                inner.push(chars[i]);
                i += 1;
            }
            tokens.push(SqlToken {
                text: inner,
                quoted: true,
            });
            continue;
        }

        if c.is_whitespace() || SQL_PUNCTUATION.contains(&c) {
            flush_word(&mut tokens, &mut word);
            i += 1;
            continue;
        }

        word.push(c);
        i += 1;
    }
    flush_word(&mut tokens, &mut word);
    Ok(tokens)
}

fn format_core_row(row: &turso::core::Row, column_count: usize) -> Vec<String> {
    (0..column_count)
        .map(|idx| format_core_value(row.get_value(idx)))
        .collect()
}

/// Convert a column value to its display form through [`crate::db::format_cell`], the one statement
/// of the pipe-table rules.
fn format_core_value(val: &turso::core::Value) -> String {
    crate::db::format_cell(&crate::db::Value::from(val.clone()))
}

/// Assemble the canonical pipe-table output: a header line, one line per row, and a truncation
/// sentinel.
pub(crate) fn render_pipe_table(
    columns: &[String],
    rows: Vec<Vec<String>>,
    truncated: bool,
) -> String {
    if columns.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    out.push_str(&columns.join("|"));
    out.push('\n');
    for row in rows {
        out.push_str(&row.join("|"));
        out.push('\n');
    }
    if truncated {
        out.push_str(&format_truncation_row(columns.len()));
        out.push('\n');
    }
    out
}

/// A truncation sentinel row that matches the column count, so the pipe table stays aligned:
/// `truncated` per column, and `...` in place of the first and last beyond two.
pub(crate) fn format_truncation_row(column_count: usize) -> String {
    let parts: Vec<&str> = match column_count {
        1 => vec!["truncated"],
        2 => vec!["truncated", "truncated"],
        _ => {
            let mut parts = vec!["..."];
            parts.extend(std::iter::repeat_n("truncated", column_count - 2));
            parts.push("...");
            parts
        }
    };
    parts.join("|")
}

fn print_usage() {
    eprintln!("Usage: mahbot debug --db <name> [\"SQL query\"]");
    eprintln!("       mahbot debug families [--db <name>]");
    eprintln!("       mahbot debug --family <id> \"SQL query\"");
    let names = turso_mod::debug_db_names().join(" | ");
    eprintln!("  -h, --help  print this help and exit 0");
    eprintln!("  --db <name> {names} | all");
    eprintln!("              with a SQL argument: read-only query, pipe-delimited output");
    eprintln!("              without one: schema dump — one block per user table");
    eprintln!("              (`[table] <name>` / DDL / `rows: N`); `all` dumps every live");
    eprintln!("              database in per-store sections (per-store errors; exit 1 if");
    eprintln!("              any store failed)");
    eprintln!("  SQL query   read-only SQL, quoted as a single argument");
    eprintln!("  families    list quarantine/pre-reindex forensic families (--db filters by");
    eprintln!("               store name; a name matching nothing prints an empty list)");
    eprintln!("  --family <id>  read-only SQL against one forensic family (id from `families`)");
    eprintln!("  reads are bounded per command by {}", read_limit::ENV);
    eprintln!();
    eprintln!("Examples:");
    eprintln!("  mahbot debug --db board");
    eprintln!("  mahbot debug --db all");
    eprintln!("  mahbot debug --db board \"SELECT phase, COUNT(*) FROM tickets GROUP BY phase\"");
    eprintln!("  mahbot debug --db all \"SELECT name FROM sqlite_master WHERE type='table'\"");
    eprintln!("  mahbot debug families");
    eprintln!(
        "  mahbot debug --family board.db.quarantine-20260812T120000Z-1234 \"SELECT COUNT(*) FROM tickets\""
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every test that lets a read start under the process-global read limit shares
    // `serial(read_limit)`.

    /// Entry names of a store directory: the no-new-files proof for a read-only open (sorted).
    fn dir_names(dir: &Path) -> std::collections::BTreeSet<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn blocklist_rejects_mutation_keywords() {
        for sql in [
            "DROP TABLE tickets",
            "DELETE FROM logs",
            "INSERT INTO logs VALUES (1)",
            "UPDATE users SET name='x'",
            "VACUUM",
            "BEGIN",
            "ANALYZE",
            "analyze",
            "PRAGMA wal_checkpoint(TRUNCATE)",
        ] {
            assert!(validate_read_only(sql).is_err(), "should reject: {sql}");
        }
    }

    #[test]
    fn safe_queries_pass_validation() {
        for sql in [
            "SELECT * FROM tickets",
            "SELECT created_at FROM logs LIMIT 10",
            "PRAGMA quick_check",
            "PRAGMA integrity_check(1)",
            "PRAGMA table_info(tickets)",
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table'",
            "SELECT * FROM tool_calls WHERE tool_name = 'analyze'",
            "SELECT 'DROP TABLE tickets' AS note",
            "-- DROP TABLE tickets\nSELECT 1",
            "/* DELETE FROM logs */ SELECT 1",
            "SELECT \"UPDATE\" FROM t",
            "SELECT [drop] FROM t",
            "SELECT 'it''s analyze time' FROM t",
        ] {
            assert!(validate_read_only(sql).is_ok(), "should accept: {sql}");
        }
    }

    fn debug_args(tail: &[&str]) -> Vec<String> {
        ["mahbot", "debug"]
            .into_iter()
            .chain(tail.iter().copied())
            .map(str::to_owned)
            .collect()
    }

    #[serial_test::serial(read_limit)]
    #[tokio::test]
    async fn run_debug_reads_one_store_and_the_whole_set_without_creating_anything() {
        let (_store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        let db_dir = dir.path().join("db");
        let before = dir_names(&db_dir);

        let result = run_debug_with_args(
            debug_args(&["--db", "logs", "SELECT COUNT(*) FROM logs"]),
            Some(dir.path().to_path_buf()),
        )
        .await;
        assert!(
            result.is_ok(),
            "direct route: a read-only query must succeed: {result:?}"
        );
        assert_eq!(
            dir_names(&db_dir),
            before,
            "direct route: the read-only open must leave the store directory unchanged"
        );

        let err = run_debug_with_args(debug_args(&["--db", "all"]), Some(dir.path().to_path_buf()))
            .await
            .expect_err("--db all: a missing store must report a failure summary");
        let msg = format!("{err:#}");
        let total = physical_store_list(dir.path()).len();
        assert!(
            msg.contains(&format!("{} of {total} store(s) failed", total - 1)),
            "--db all: must summarize per-store failures, got: {msg}"
        );
    }

    /// A spent budget fails every route before it opens anything; every store the `--db all` walk
    /// reaches counts as failed.
    #[tokio::test]
    async fn run_debug_read_limit_fails_every_route() {
        let _held = read_limit::HeldLimit::ms(0);

        let (_store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        let db_dir = dir.path().join("db");
        let before = dir_names(&db_dir);
        let err = run_debug_with_args(
            debug_args(&["--db", "logs", "SELECT COUNT(*) FROM logs"]),
            Some(dir.path().to_path_buf()),
        )
        .await
        .expect_err("a spent read budget must fail the read");
        let msg = format!("{err:#}");
        assert!(msg.contains("'logs'"), "error must name the store: {msg}");
        assert!(
            msg.contains("0s read limit"),
            "error must name the limit: {msg}"
        );
        assert!(
            msg.contains(read_limit::ENV),
            "error must name the knob: {msg}"
        );
        assert_eq!(
            dir_names(&db_dir),
            before,
            "a spent budget must fail before the store is opened"
        );

        let fam_dir = tempfile::TempDir::new().unwrap();
        let fam_db_dir = fam_dir.path().join("db");
        std::fs::create_dir_all(&fam_db_dir).unwrap();
        let fam = "logs.db.quarantine-20260812T120000Z-4242";
        std::fs::write(fam_db_dir.join(fam), valid_db_bytes()).unwrap();
        let err = run_debug_with_args(
            debug_args(&["--family", fam, "SELECT 1"]),
            Some(fam_dir.path().to_path_buf()),
        )
        .await
        .expect_err("a spent read budget must fail the family read");
        let msg = format!("{err:#}");
        assert!(msg.contains(fam), "error must name the family id: {msg}");
        assert!(
            msg.contains("0s read limit"),
            "error must name the limit: {msg}"
        );

        // `--db all`: never an empty result, never a silent skip.
        let err = run_debug_with_args(debug_args(&["--db", "all"]), Some(dir.path().to_path_buf()))
            .await
            .expect_err("a spent budget must fail --db all");
        let msg = format!("{err:#}");
        let total = physical_store_list(dir.path()).len();
        assert!(
            msg.contains(&format!("{total} of {total} store(s) failed")),
            "must summarize every store as failed, got: {msg}"
        );
    }

    fn valid_db_bytes() -> Vec<u8> {
        let mut b = vec![0u8; 128];
        b[..16].copy_from_slice(b"SQLite format 3\0");
        b[16] = 0x10; // page size 4096 (u16 BE)
        b[17] = 0x00;
        b
    }

    #[serial_test::serial(read_limit)]
    #[tokio::test]
    async fn run_debug_without_an_instance_reads_committed_wal() {
        let (store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        store
            .conn
            .execute_batch(
                "INSERT INTO logs (timestamp, level, target, message) \
                 VALUES ('2026-01-01T00:00:00Z', 'INFO', 'test', 'wal-row')",
            )
            .await
            .expect("insert a committed row");
        // Drop the store WITHOUT checkpointing, so the row lives only in the WAL.
        drop(store);

        assert!(
            matches!(
                crate::util::lock::instance_lock_state_settled(dir.path()),
                InstanceLockState::Free
            ),
            "temp root has no mahbot.lock — no instance must be considered to hold it"
        );
        run_debug_with_args(
            debug_args(&["--db", "logs", "SELECT COUNT(*) FROM logs"]),
            Some(dir.path().to_path_buf()),
        )
        .await
        .expect("direct read of committed WAL rows must succeed");

        let db_path = dir.path().join("db").join("logs.db");
        let budget = Budget::start();
        let read = Read::direct("logs", &budget);
        let out = open_and_run_readonly(read, &db_path, |read, io, db, path| {
            connect_execute(read, io, db, "SELECT COUNT(*) FROM logs", path)
        })
        .expect("direct read-only open must succeed");
        assert_eq!(
            out, "COUNT(*)\n1\n",
            "WAL-only committed row must be visible"
        );
    }

    /// Take the location for a test: an exclusive lock on the standard lock file path.
    fn hold_location(root: &Path) -> std::fs::File {
        let lock = std::fs::File::create(crate::util::lock::lock_file_path(root))
            .expect("create the lock file");
        assert!(
            crate::util::lock::try_flock(&lock).expect("lock the location"),
            "the test must hold the location"
        );
        lock
    }

    /// A held location the CLI cannot reach is refused, never opened.
    #[tokio::test]
    async fn run_debug_refuses_a_held_location_it_cannot_reach() {
        {
            let _held = read_limit::HeldLimit::ms(read_limit::TEST_LIMIT_MS);
            let (_store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
            let _location = hold_location(dir.path());

            let err = run_debug_with_args(
                debug_args(&["--db", "logs", "SELECT COUNT(*) FROM logs"]),
                Some(dir.path().to_path_buf()),
            )
            .await
            .expect_err("a held location without a reachable channel must refuse");
            let msg = format!("{err:#}");
            assert!(msg.contains("instance is running"), "got: {msg}");
            assert!(msg.contains("left untouched"), "got: {msg}");
        }

        let (_store, dir) = crate::open_test_store!(crate::logs::LogStore, "log");
        // A directory where the lock file belongs: the probe cannot open it.
        std::fs::create_dir(crate::util::lock::lock_file_path(dir.path()))
            .expect("occupy the lock file path");

        let err = run_debug_with_args(
            debug_args(&["--db", "logs", "SELECT COUNT(*) FROM logs"]),
            Some(dir.path().to_path_buf()),
        )
        .await
        .expect_err("an undecidable lock probe must refuse");
        let msg = format!("{err:#}");
        assert!(msg.contains("cannot tell whether"), "got: {msg}");
        assert!(msg.contains("left untouched"), "got: {msg}");
    }

    const WATCHDOG_CHILD_ENV: &str = "MAHBOT_DEBUG_READ_WATCHDOG_CHILD";

    /// The child's own read limit in ms: clear of handshake jitter, short enough to stay quick.
    const WATCHDOG_CHILD_LIMIT_MS: u64 = 100;

    /// The child's watchdog grace, 50 ms: clear of the limit, not the production second.
    const WATCHDOG_CHILD_GRACE_MS: u64 = 50;

    /// The grace the watchdog promises, spelled out rather than read from
    /// [`read_limit::WATCHDOG_GRACE_SECS`]; checked against it below, which pins the production
    /// grace.
    const EXPECTED_WATCHDOG_GRACE_SECS: u64 = 1;

    /// The child's fallback — the driver's only hang guard: a watchdog that never fires leaves a
    /// child that wakes up, panics and exits 101, which fails the driver's status assertion instead
    /// of hanging the suite. Derived from the wait it stands in for, so it can never be shorter.
    const WATCHDOG_CHILD_FALLBACK: std::time::Duration = std::time::Duration::from_millis(
        WATCHDOG_CHILD_LIMIT_MS + WATCHDOG_CHILD_GRACE_MS + 24_000,
    );

    /// The watchdog ends a read that never yields by exiting the process with the limit's own
    /// failure. Proven across two processes; the assertions are behaviour, not machine speed.
    #[test]
    fn run_debug_read_limit_watchdog_ends_a_wedged_read() {
        assert_eq!(
            read_limit::WATCHDOG_GRACE_SECS,
            EXPECTED_WATCHDOG_GRACE_SECS,
            "the production grace is what this value pins — re-derive it before changing it"
        );
        let exe = std::env::current_exe().expect("test binary path");
        let mut child = std::process::Command::new(exe)
            .args([
                "--ignored",
                "--nocapture",
                "debug_read_limit_watchdog_child",
            ])
            .env(WATCHDOG_CHILD_ENV, "1")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn the watchdog child");
        let started = std::time::Instant::now();
        let mut release = child.stdin.take().expect("the child's stdin is piped");
        std::io::Write::write_all(&mut release, b"g").expect("release the watchdog child");
        drop(release);
        let output = child
            .wait_with_output()
            .expect("collect the watchdog child's output");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(
            output.status.code(),
            Some(read_limit::WATCHDOG_EXIT_CODE),
            "the watchdog must end the child:\n{text}"
        );
        assert!(text.contains("'logs' was not read"), "got: {text}");
        assert!(text.contains("read limit"), "got: {text}");
        assert!(text.contains(read_limit::ENV), "got: {text}");
        let earliest_cut =
            std::time::Duration::from_millis(WATCHDOG_CHILD_LIMIT_MS + WATCHDOG_CHILD_GRACE_MS);
        assert!(
            started.elapsed() >= earliest_cut,
            "the watchdog must not cut the read before the limit plus its grace \
             ({earliest_cut:?}) has elapsed: {:?}",
            started.elapsed()
        );
    }

    /// Child mode for [`run_debug_read_limit_watchdog_ends_a_wedged_read`]: hold a read that never
    /// yields and let the watchdog end the process.
    #[test]
    #[ignore = "driven by run_debug_read_limit_watchdog_ends_a_wedged_read"]
    fn debug_read_limit_watchdog_child() {
        if std::env::var_os(WATCHDOG_CHILD_ENV).is_none() {
            return;
        }
        let _held =
            read_limit::HeldLimit::ms(WATCHDOG_CHILD_LIMIT_MS).with_grace(WATCHDOG_CHILD_GRACE_MS);
        let mut release = [0u8];
        let _ = std::io::Read::read(&mut std::io::stdin(), &mut release);
        let budget = Budget::start();
        let read = Read::direct("logs", &budget);
        // A test binary's watchdog does not end the process; this child IS the process that proves
        // it does.
        read_limit::enable_process_exit();
        let _watchdog = read.arm().expect("the child's budget must be live");
        std::thread::sleep(WATCHDOG_CHILD_FALLBACK);
        panic!("the read limit's watchdog did not end the process");
    }
}
