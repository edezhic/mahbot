//! Guest capability reports: a guest's Assistant tells the owner that its user needed something the
//! guest toolset does not offer. A report is one-way — written as a durable note row into the admin
//! Assistant's conversation, in the same transaction as its `guest_reports` ledger record, so a
//! restart cannot lose it; nothing comes back to the guest; nothing is granted or promised.
//!
//! The ledger (`guest_reports` in `core.db`) is not an inbox: one row per report holding the
//! account, the local day and a digest of the text — never the text — and every write prunes the
//! days before, so it holds one day at most.
//!
//! Two limits ride on it: a day's cap per guest, and a refusal of a report identical to one the
//! same guest already filed that day (which does not spend the day).

/// The shortest report that says anything.
pub(crate) const MIN_REPORT_CHARS: usize = 15;

/// The longest that stays a report.
pub(crate) const MAX_REPORT_CHARS: usize = 1200;

/// Reports one guest may file per local day; a refusal names the limit it hit.
pub(crate) const DAILY_REPORT_CAP: i64 = 5;
