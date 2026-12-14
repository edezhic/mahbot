//! The per-workspace profile: who staffs the stages the owner can staff, and what each verification
//! role judges by.
//!
//! Stored in the workspace's row: `workspaces.profile` holds what the owner customised,
//! `workspaces.profile_confirmed` that they accepted it; an absent entry follows the shipped
//! default.
//!
//! A slot is staffable dispatch work — development, plus verification's reviewer (may be dropped)
//! and tester (may not) — staffed by [`BUILTIN`], a custom role's name, or [`NONE`].
//!
//! Reading is lenient (an unknown slot, setting, value or deleted role reads as absent; only an
//! unparseable document errors) and writing strict, always through [`apply`] or [`reset`].
//!
//! An unconfirmed profile stops the pipeline; a confirmed one this build cannot read never does.

use crate::Workspace;
use crate::pipeline::board::TicketPhase;
use crate::util::UnwrapPoison;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

/// The staffing value that names a slot's shipped role.
pub(crate) const BUILTIN: &str = "builtin";

/// The staffing value that drops a slot — the reviewer's own.
pub(crate) const NONE: &str = "none";

/// The most a stored profile may occupy: the poll round reads it every tick. Sized so two criteria
/// texts at [`MAX_CRITERIA_BYTES`] always fit, JSON escaping included.
const MAX_STORED_PROFILE_BYTES: usize = 2 * MAX_CRITERIA_BYTES * 6 + 4_096;

/// The most one role's criteria may occupy, in bytes of the trimmed text.
pub(crate) const MAX_CRITERIA_BYTES: usize = 20_480;

/// This build's retired keys: read, dropped on write.
const RETIRED_KEYS: [&str; 3] = ["stages", "pass_threshold", "require_all_checks"];

/// This build's retired slots (analysis and sanitation always run their shipped role): read as
/// absent, dropped on write.
const RETIRED_SLOTS: [&str; 2] = ["analysis", "in_sanitation"];

/// One staffable dispatch point: development plus verification's tester (never dropped) and
/// reviewer (may be).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Slot {
    InDevelopment,
    Reviewer,
    Tester,
}

impl Slot {
    pub(crate) const ALL: [Self; 3] = [Self::InDevelopment, Self::Reviewer, Self::Tester];

    /// The slot's stored token, and the word every surface spells it with.
    #[must_use]
    pub(crate) const fn token(self) -> &'static str {
        match self {
            Self::InDevelopment => "in_development",
            Self::Reviewer => "reviewer",
            Self::Tester => "tester",
        }
    }

    /// The staffable stage words as a refusal spells them.
    #[must_use]
    pub(crate) fn staffable_words() -> String {
        let words: Vec<&str> = Self::ALL.iter().map(|slot| slot.token()).collect();
        let (last, rest) = words.split_last().expect("a profile has slots");
        format!("{} or {last}", rest.join(", "))
    }

    #[must_use]
    pub(crate) const fn stage(self) -> TicketPhase {
        match self {
            Self::InDevelopment => TicketPhase::InDevelopment,
            Self::Reviewer | Self::Tester => TicketPhase::Verification,
        }
    }

    /// The role the slot runs when the owner staffs it with nothing.
    #[must_use]
    pub(crate) const fn builtin(self) -> crate::Role {
        match self {
            Self::InDevelopment => crate::Role::Engineer,
            Self::Reviewer => crate::Role::Reviewer,
            Self::Tester => crate::Role::Qa,
        }
    }

    #[must_use]
    pub(crate) fn parse(token: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|slot| slot.token() == token.trim())
    }

    /// Whether the slot can be left with nobody: only the reviewer.
    #[must_use]
    pub(crate) const fn droppable(self) -> bool {
        matches!(self, Self::Reviewer)
    }

    /// Whether the slot judges by a criteria list: verification's roles alone.
    #[must_use]
    pub(crate) const fn judges_by_criteria(self) -> bool {
        self.criteria_asset().is_some()
    }

    /// The approval list the slot judges by when the owner sets none.
    #[must_use]
    pub(crate) const fn criteria_asset(self) -> Option<&'static str> {
        match self {
            Self::Reviewer => Some("review_criteria.md"),
            Self::Tester => Some("qa_criteria.md"),
            Self::InDevelopment => None,
        }
    }

    /// The shipped approval list a verification slot's role judges by when the owner sets none.
    #[must_use]
    pub(crate) fn shipped_criteria(self) -> String {
        crate::prompt::load_prompt(
            self.criteria_asset()
                .expect("a verification slot has a shipped approval list"),
        )
        .trim()
        .to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Staffing {
    Builtin,
    /// Nobody: the reviewer's own state.
    Dropped,
    Custom(String),
}

impl Staffing {
    /// The stored token: anything but `builtin` or `none` names a custom role.
    fn parse(token: &str) -> Self {
        match token.trim() {
            BUILTIN => Self::Builtin,
            NONE => Self::Dropped,
            name => Self::Custom(name.to_string()),
        }
    }

    #[must_use]
    fn token(&self) -> &str {
        match self {
            Self::Builtin => BUILTIN,
            Self::Dropped => NONE,
            Self::Custom(name) => name,
        }
    }
}

/// Why a stored profile cannot be used; a confirmed workspace runs on the default and is told.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileError(String);

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What the owner customised; every entry is optional, so a later default reaches an unpinned
/// workspace.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct StoredProfile {
    /// Per-slot staffing, keyed by [`Slot::token`], held as raw JSON so an unreadable value reads
    /// as absent and survives a write.
    pub roles: BTreeMap<String, serde_json::Value>,
    /// Per-role criteria, keyed by [`Slot::token`], raw JSON for the same reason.
    pub criteria: BTreeMap<String, serde_json::Value>,
    /// Entries this build does not know, carried through a write untouched.
    #[serde(flatten)]
    pub other: serde_json::Map<String, serde_json::Value>,
}

impl StoredProfile {
    /// Whether a slot token is one this build retired.
    fn retired(slot: &str) -> bool {
        RETIRED_SLOTS.contains(&slot)
    }

    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.roles.keys().all(|slot| Self::retired(slot))
            && self.criteria.keys().all(|slot| Self::retired(slot))
            && self
                .other
                .keys()
                .all(|key| RETIRED_KEYS.contains(&key.as_str()))
    }

    pub(crate) fn parse(json: &str) -> Result<Self, ProfileError> {
        if json.len() > MAX_STORED_PROFILE_BYTES {
            return Err(ProfileError(format!(
                "a profile may occupy {MAX_STORED_PROFILE_BYTES} bytes, this one is {}",
                json.len()
            )));
        }
        serde_json::from_str(json).map_err(|e| ProfileError(e.to_string()))
    }

    /// The document as stored, without retired keys and slots.
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let mut document = self.clone();
        document.roles.retain(|slot, _| !Self::retired(slot));
        document.criteria.retain(|slot, _| !Self::retired(slot));
        for key in RETIRED_KEYS {
            document.other.remove(key);
        }
        serde_json::to_string(&document).expect("a stored profile is serializable")
    }

    /// The document as stored, refusing one that would not read back: the size cap is a write rule
    /// too.
    pub(crate) fn to_checked_json(&self) -> Result<String, ProfileError> {
        let json = self.to_json();
        if json.len() > MAX_STORED_PROFILE_BYTES {
            return Err(ProfileError(format!(
                "the profile would occupy {} bytes, more than the {MAX_STORED_PROFILE_BYTES} it \
                 may — shorten the criteria text",
                json.len()
            )));
        }
        Ok(json)
    }

    /// Staff one slot: the shipped role removes the entry.
    pub(crate) fn set_role(&mut self, slot: Slot, staffing: &Staffing) {
        if staffing == &Staffing::Builtin {
            self.roles.remove(slot.token());
        } else {
            self.roles.insert(
                slot.token().to_string(),
                serde_json::Value::String(staffing.token().to_string()),
            );
        }
    }

    /// Set one role's criteria; empty text restores the shipped list.
    pub(crate) fn set_criteria(&mut self, slot: Slot, criteria: Option<&str>) {
        match criteria.map(str::trim).filter(|text| !text.is_empty()) {
            Some(text) => {
                self.criteria.insert(
                    slot.token().to_string(),
                    serde_json::Value::String(text.to_string()),
                );
            }
            None => {
                self.criteria.remove(slot.token());
            }
        }
    }
}

/// One change the owner asked for, as both surfaces spell it.
pub(crate) enum Edit {
    /// `builtin`, `none` (the reviewer alone) or a custom role by name.
    Role { slot: Slot, role: String },
    /// A verification role's criteria; empty text restores the shipped list.
    Criteria { slot: Slot, text: String },
}

/// Why a write was refused; only the first is a usage error, so a store fault is never a bad
/// argument.
#[derive(Debug)]
pub(crate) enum EditError {
    Refused(String),
    Unreadable(ProfileError),
    Store(anyhow::Error),
}

impl fmt::Display for EditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(message) => f.write_str(message),
            Self::Unreadable(error) => error.fmt(f),
            Self::Store(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EditError {}

enum Resolved {
    Role(Slot, Staffing),
    Criteria(Slot, String),
}

impl Edit {
    /// Judge the edit before anything is written: role exists, only the reviewer may be dropped,
    /// criteria belong to verification, text within the bound.
    async fn checked(self) -> Result<Resolved, EditError> {
        Ok(match self {
            Self::Role { slot, role } => Resolved::Role(slot, staffing_named(slot, &role).await?),
            Self::Criteria { slot, text } => {
                criteria_for(slot, &text)?;
                Resolved::Criteria(slot, text)
            }
        })
    }
}

/// Apply the owner's edits, all or nothing.
async fn edit(stored: &mut StoredProfile, edits: Vec<Edit>) -> Result<(), EditError> {
    let mut resolved = Vec::with_capacity(edits.len());
    for edit in edits {
        resolved.push(edit.checked().await?);
    }
    for edit in resolved {
        match edit {
            Resolved::Role(slot, staffing) => stored.set_role(slot, &staffing),
            Resolved::Criteria(slot, text) => stored.set_criteria(slot, Some(&text)),
        }
    }
    Ok(())
}

/// The staffing a role word names: the shipped role, nobody, or an existing custom role; an unknown
/// name is refused.
async fn staffing_named(slot: Slot, role: &str) -> Result<Staffing, EditError> {
    match role.trim() {
        BUILTIN => Ok(Staffing::Builtin),
        NONE if slot.droppable() => Ok(Staffing::Dropped),
        NONE => Err(EditError::Refused(format!(
            "only the reviewer may be left unstaffed, '{}' always runs a role",
            slot.token()
        ))),
        name => match crate::custom_role::get(name).await {
            Ok(Some(_)) => Ok(Staffing::Custom(name.to_string())),
            Ok(None) => Err(EditError::Refused(format!(
                "no custom role named '{name}' — create it first, or staff the stage with its \
                 built-in role"
            ))),
            Err(error) => Err(EditError::Store(error)),
        },
    }
}

/// Check one criteria text: verification's roles alone judge by a list, and an over-long text is
/// refused, not truncated.
fn criteria_for(slot: Slot, criteria: &str) -> Result<(), EditError> {
    if !slot.judges_by_criteria() {
        return Err(EditError::Refused(format!(
            "'{}' judges by no criteria — only the reviewer and the tester do",
            slot.token()
        )));
    }
    let len = criteria.trim().len();
    if len > MAX_CRITERIA_BYTES {
        return Err(EditError::Refused(format!(
            "criteria may occupy {MAX_CRITERIA_BYTES} bytes, this text is {len}"
        )));
    }
    Ok(())
}

/// A workspace's stored profile document as it is now, or the default.
fn stored(ws: &Workspace) -> Result<StoredProfile, ProfileError> {
    match ws
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|json| !json.is_empty())
    {
        Some(json) => StoredProfile::parse(json),
        None => Ok(StoredProfile::default()),
    }
}

/// The one read-modify-write both surfaces use, so neither overwrites the other.
pub(crate) async fn apply(ws: &Workspace, edits: Vec<Edit>) -> Result<(), EditError> {
    let mut stored = stored(ws).map_err(EditError::Unreadable)?;
    edit(&mut stored, edits).await?;
    write(&ws.name, stored).await
}

/// Return a workspace's profile to the shipped default.
pub(crate) async fn reset(workspace: &str) -> Result<(), EditError> {
    write(workspace, StoredProfile::default()).await
}

/// Write a workspace's profile document, `None` for the default; one over the cap is refused.
async fn write(workspace: &str, stored: StoredProfile) -> Result<(), EditError> {
    let json = if stored.is_empty() {
        None
    } else {
        Some(
            stored
                .to_checked_json()
                .map_err(|error| EditError::Refused(error.to_string()))?,
        )
    };
    crate::workspace::store()
        .set_profile(workspace, json.as_deref())
        .await
        .map_err(EditError::Store)?;
    Ok(())
}

/// The effective profile a round reads: every slot resolved. Serialized through [`StoredProfile`]'s
/// shape — slots keyed by their token — so a round's record and a workspace's setting are the same
/// document, and a slot is always found by its key rather than by its position in [`Slot::ALL`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Profile {
    roles: BTreeMap<Slot, Staffing>,
    criteria: BTreeMap<Slot, String>,
}

impl Profile {
    /// Resolve a stored profile over the default; an unreadable one is the error the caller reports
    /// and runs past.
    pub(crate) fn resolve(stored: Option<&str>) -> Result<Self, ProfileError> {
        let Some(stored) = stored.map(str::trim).filter(|json| !json.is_empty()) else {
            return Ok(Self::default());
        };
        Ok(Self::over(&StoredProfile::parse(stored)?))
    }

    /// The default with the stored entries pinned — the one lenient resolution shared by a setting
    /// and a round's record.
    fn over(stored: &StoredProfile) -> Self {
        let mut profile = Self::default();
        for slot in Slot::ALL {
            if let Some(value) = stored.roles.get(slot.token()).and_then(|v| v.as_str()) {
                match Staffing::parse(value) {
                    Staffing::Builtin => {}
                    Staffing::Dropped if !slot.droppable() => {}
                    staffing => {
                        profile.roles.insert(slot, staffing);
                    }
                }
            }
            if let Some(text) = stored
                .criteria
                .get(slot.token())
                .and_then(|v| v.as_str())
                .filter(|_| slot.judges_by_criteria())
                .map(str::trim)
                .filter(|text| !text.is_empty())
            {
                profile.criteria.insert(slot, text.to_string());
            }
        }
        profile
    }

    /// The profile as a stored document; a shipped role is written as [`BUILTIN`], which reads back
    /// as absent.
    fn stored(&self) -> StoredProfile {
        let mut document = StoredProfile::default();
        for slot in Slot::ALL {
            document.roles.insert(
                slot.token().to_string(),
                serde_json::Value::String(self.staffing(slot).token().to_string()),
            );
            document.set_criteria(slot, self.criteria(slot));
        }
        document
    }

    /// Who staffs `slot`, as stored.
    #[must_use]
    pub(crate) fn staffing(&self, slot: Slot) -> Staffing {
        self.roles.get(&slot).cloned().unwrap_or(Staffing::Builtin)
    }

    /// Who actually runs `slot`, resolved against existing custom roles: a deleted role runs the
    /// shipped one — the assignment is kept, so recreating the role re-attaches the slot — and a
    /// read failure runs neither, since the shipped role would widen the owner's assignment, so the
    /// stage waits.
    pub(crate) async fn staffed(&self, slot: Slot) -> SlotRole {
        match self.staffing(slot) {
            Staffing::Dropped => SlotRole::Dropped,
            Staffing::Builtin => SlotRole::Run(Staffed::builtin(slot)),
            Staffing::Custom(name) => match crate::custom_role::get(&name).await {
                Ok(Some(role)) => {
                    forget_unreadable(slot, &name);
                    SlotRole::Run(Staffed::custom(slot, Arc::new(role)))
                }
                Ok(None) => {
                    forget_unreadable(slot, &name);
                    tracing::debug!(
                        slot = slot.token(),
                        role = %name,
                        "The staffed custom role no longer exists — running the shipped role",
                    );
                    SlotRole::Run(Staffed::deleted(slot, name))
                }
                Err(e) => {
                    report_unreadable(slot, &name, &e);
                    SlotRole::Waiting(name)
                }
            },
        }
    }

    /// One role's criteria: the owner's when set, the shipped one otherwise.
    #[must_use]
    pub(crate) fn criteria(&self, slot: Slot) -> Option<&str> {
        self.criteria.get(&slot).map(String::as_str)
    }

    /// The list a role judges by: the owner's, the shipped list for a shipped role, or `None` for a
    /// custom role's own instructions.
    #[must_use]
    pub(crate) fn judged_by(&self, slot: Slot, staffed: &Staffed) -> Option<JudgedBy> {
        match (self.criteria(slot), staffed.name()) {
            (Some(text), _) => Some(JudgedBy::Owner(text.to_string())),
            (None, None) => Some(JudgedBy::Shipped(slot.shipped_criteria())),
            (None, Some(_)) => None,
        }
    }

    /// The list a role judges by, with where it came from, for a surface to print.
    #[must_use]
    pub(crate) fn criteria_read(&self, slot: Slot, role: &SlotRole) -> CriteriaRead {
        let owner = || self.criteria(slot).unwrap_or_default().to_string();
        match role {
            SlotRole::Run(staffed) => match self.judged_by(slot, staffed) {
                Some(JudgedBy::Owner(text)) => CriteriaRead {
                    text,
                    source: CriteriaSource::Owner,
                },
                Some(JudgedBy::Shipped(text)) => CriteriaRead {
                    text,
                    source: CriteriaSource::Shipped,
                },
                None => CriteriaRead {
                    text: String::new(),
                    source: CriteriaSource::OwnInstructions,
                },
            },
            SlotRole::Waiting(name) => CriteriaRead {
                text: owner(),
                source: CriteriaSource::Waiting(name.clone()),
            },
            SlotRole::Dropped => CriteriaRead {
                text: owner(),
                source: CriteriaSource::Dropped,
            },
        }
    }

    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        self.stored().to_json()
    }

    pub(crate) fn from_json(json: &str) -> Result<Self, ProfileError> {
        Ok(Self::over(&StoredProfile::parse(json)?))
    }
}

/// Role names a slot's read currently fails for: one line per episode keeps a lasting stall
/// diagnosable, and the entry is dropped as soon as the role answers.
static UNREADABLE: std::sync::Mutex<BTreeSet<(Slot, String)>> =
    std::sync::Mutex::new(BTreeSet::new());

/// Report a slot's unreadable role; [`forget_unreadable`] closes the episode.
fn report_unreadable(slot: Slot, name: &str, error: &impl fmt::Display) {
    if UNREADABLE
        .lock()
        .unwrap_poison()
        .insert((slot, name.to_string()))
    {
        tracing::warn!(
            slot = slot.token(),
            role = %name,
            error = %error,
            "Failed to read the staffed custom role — the stage waits for a later tick",
        );
    }
}

/// Close a slot's episode: the role answers again.
fn forget_unreadable(slot: Slot, name: &str) {
    UNREADABLE
        .lock()
        .unwrap_poison()
        .remove(&(slot, name.to_string()));
}

pub(crate) enum JudgedBy {
    Owner(String),
    Shipped(String),
}

impl JudgedBy {
    #[must_use]
    pub(crate) fn text(&self) -> &str {
        match self {
            Self::Owner(text) | Self::Shipped(text) => text,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CriteriaRead {
    /// The list in force; empty when the role judges by its own instructions or nothing runs.
    pub(crate) text: String,
    pub(crate) source: CriteriaSource,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CriteriaSource {
    Owner,
    /// The shipped list, read by a slot running its shipped role.
    Shipped,
    /// A custom role brings its own instructions, and the owner set no list.
    OwnInstructions,
    /// The stage waits for a role it could not read; the owner's list is kept.
    Waiting(String),
    /// Not staffed; the owner's list is kept.
    Dropped,
}

/// Who runs a slot, resolved; a slot that runs nothing says whether it was dropped or is waiting.
#[derive(Debug, Clone)]
pub(crate) enum SlotRole {
    /// The role that runs it, including the shipped one standing in for a deleted custom role.
    Run(Staffed),
    /// The owner's named role could not be read: the stage waits rather than run a role they did
    /// not choose.
    Waiting(String),
    /// Nobody: the reviewer alone may be dropped.
    Dropped,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Runs<'a> {
    Builtin,
    Custom(&'a str),
    /// A custom role that no longer exists; the shipped role runs in its place.
    Deleted(&'a str),
    /// The owner's named role could not be read; the stage waits for it.
    Waiting(&'a str),
    Dropped,
}

impl SlotRole {
    /// What runs the slot, resolved once for both surfaces.
    #[must_use]
    pub(crate) fn runs(&self) -> Runs<'_> {
        match self {
            Self::Run(staffed) => match (staffed.name(), staffed.deleted_name()) {
                (Some(name), _) => Runs::Custom(name),
                (None, Some(deleted)) => Runs::Deleted(deleted),
                (None, None) => Runs::Builtin,
            },
            Self::Waiting(name) => Runs::Waiting(name),
            Self::Dropped => Runs::Dropped,
        }
    }

    /// The role that runs the slot, or `None` when it runs nothing.
    #[must_use]
    pub(crate) fn run(self) -> Option<Staffed> {
        match self {
            Self::Run(staffed) => Some(staffed),
            Self::Waiting(_) | Self::Dropped => None,
        }
    }

    /// Whether the slot can change the workspace's files; a waiting slot answers yes, since a hold
    /// costs a tick while a writer let in costs another agent's work.
    #[must_use]
    pub(crate) fn edits_tree(&self) -> bool {
        match self {
            Self::Run(staffed) => staffed.edits_tree(),
            Self::Waiting(_) => true,
            Self::Dropped => false,
        }
    }
}

/// The role that runs a slot: the shipped role, or a custom role in its place; a deleted role keeps
/// its name and runs the shipped role.
#[derive(Debug, Clone)]
pub(crate) struct Staffed {
    role: crate::Role,
    kind: StaffedKind,
}

#[derive(Debug, Clone)]
enum StaffedKind {
    Builtin,
    Custom(Arc<crate::custom_role::CustomRole>),
    /// The named role no longer exists, so the slot runs the shipped role; recreating it
    /// re-attaches the slot.
    Deleted(String),
}

impl Staffed {
    #[must_use]
    pub(crate) fn fixed(role: crate::Role) -> Self {
        Self {
            role,
            kind: StaffedKind::Builtin,
        }
    }

    #[must_use]
    pub(crate) fn builtin(slot: Slot) -> Self {
        Self::fixed(slot.builtin())
    }

    fn custom(slot: Slot, role: Arc<crate::custom_role::CustomRole>) -> Self {
        Self {
            role: slot.builtin(),
            kind: StaffedKind::Custom(role),
        }
    }

    pub(crate) fn deleted(slot: Slot, name: String) -> Self {
        Self {
            role: slot.builtin(),
            kind: StaffedKind::Deleted(name),
        }
    }

    /// The role the run is made as: the shipped one, or [`crate::Role::Custom`].
    #[must_use]
    pub(crate) fn role(&self) -> crate::Role {
        match self.kind {
            StaffedKind::Custom(_) => crate::Role::Custom,
            StaffedKind::Builtin | StaffedKind::Deleted(_) => self.role,
        }
    }

    /// The custom role's name, for the board and agent records; `None` for the shipped role.
    #[must_use]
    pub(crate) fn name(&self) -> Option<&str> {
        match &self.kind {
            StaffedKind::Custom(role) => Some(&role.name),
            StaffedKind::Builtin | StaffedKind::Deleted(_) => None,
        }
    }

    /// The name of the staffed role that no longer exists, for the read-back's note.
    #[must_use]
    pub(crate) fn deleted_name(&self) -> Option<&str> {
        match &self.kind {
            StaffedKind::Deleted(name) => Some(name),
            StaffedKind::Builtin | StaffedKind::Custom(_) => None,
        }
    }
    /// The run a custom role's stage needs: its own instructions and tools, and whether those edit
    /// the tree.
    #[must_use]
    pub(crate) fn run_as(&self, agent_id: &str) -> Option<crate::agent::StaffedRun> {
        let StaffedKind::Custom(role) = &self.kind else {
            return None;
        };
        Some(crate::agent::StaffedRun {
            launch: crate::Launch {
                role: crate::Role::Custom,
                name: role.name.clone(),
                identifier: None,
                prompt: role.prompt.clone(),
                tools: role.tools.clone(),
                agent_id: agent_id.to_string(),
                reply_to: None,
                chain: None,
                extract: None,
            },
            edits_tree: self.edits_tree(),
        })
    }

    /// Whether the role can change the workspace's files. A shipped role follows
    /// [`crate::work_unit::role_edits_tree`]; a custom role's own tools decide, because the stage
    /// does not fence it in.
    #[must_use]
    pub(crate) fn edits_tree(&self) -> bool {
        match &self.kind {
            StaffedKind::Custom(role) => role
                .tools
                .iter()
                .any(|entry| crate::tools::grants::edits_tree(entry)),
            StaffedKind::Builtin | StaffedKind::Deleted(_) => {
                crate::work_unit::role_edits_tree(self.role)
            }
        }
    }

    /// The agent-id role token: the shipped name, or that name suffixed with the custom role's. A
    /// role name's `_` is written as `.`, because a ticket address splits on its last `_`.
    #[must_use]
    pub(crate) fn pin_role(&self) -> String {
        match self.name() {
            Some(name) => format!("{}~{}", self.role.as_str(), name.replace('_', ".")),
            None => self.role.as_str().to_string(),
        }
    }
}

/// What a workspace's profile row says: the pipeline waits on [`Self::Unconfirmed`] and runs past
/// [`Self::Invalid`] on the default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProfileState {
    Unconfirmed,
    Invalid(ProfileError),
    Confirmed,
}

/// A workspace's profile row, read once: the profile in force and the state qualifying it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileRead {
    pub profile: Profile,
    pub state: ProfileState,
}

#[must_use]
pub(crate) fn read(ws: &Workspace) -> ProfileRead {
    if !ws.profile_confirmed {
        let profile = Profile::resolve(ws.profile.as_deref()).unwrap_or_default();
        return ProfileRead {
            state: ProfileState::Unconfirmed,
            profile,
        };
    }
    match Profile::resolve(ws.profile.as_deref()) {
        Ok(profile) => ProfileRead {
            state: ProfileState::Confirmed,
            profile,
        },
        Err(error) => ProfileRead {
            state: ProfileState::Invalid(error),
            profile: Profile::default(),
        },
    }
}

#[must_use]
pub(crate) fn state(ws: &Workspace) -> ProfileState {
    read(ws).state
}

/// Delete a custom role and tell the owner which stages it staffed; the role module owns the
/// deletion.
pub(crate) async fn delete_role(name: &str) -> anyhow::Result<()> {
    crate::custom_role::delete(name, &staffed_stage_sentences(name).await).await
}

/// One sentence per slot a deleted role staffed: the assignment is kept, so the stage runs its
/// shipped role until restaffed.
async fn staffed_stage_sentences(name: &str) -> String {
    use std::fmt::Write as _;

    let Ok(workspaces) = crate::workspace::store().list().await else {
        return String::new();
    };
    let mut sentences = String::new();
    for ws in workspaces {
        let Ok(profile) = Profile::resolve(ws.profile.as_deref()) else {
            continue;
        };
        for slot in Slot::ALL {
            if matches!(profile.staffing(slot), Staffing::Custom(staffed) if staffed == name) {
                let _ = write!(
                    sentences,
                    "\nWorkspace '{}' staffed its {} with it; that stage runs the shipped role \
                     again.",
                    ws.name,
                    slot.token()
                );
            }
        }
    }
    sentences
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws(profile: Option<&str>, confirmed: bool) -> Workspace {
        Workspace {
            profile: profile.map(str::to_string),
            profile_confirmed: confirmed,
            ..Workspace::default()
        }
    }

    fn custom(name: &str, tools: &[&str]) -> Arc<crate::custom_role::CustomRole> {
        Arc::new(crate::custom_role::CustomRole {
            name: name.to_string(),
            prompt: "your own instructions".to_string(),
            tools: tools.iter().map(ToString::to_string).collect(),
            behavior: crate::custom_role::CustomRoleBehavior::OneOff,
        })
    }

    /// The deletion notice names every slot the role staffed; the stage falls back to its shipped
    /// role.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_deleted_role_says_which_workspace_stages_it_staffed() {
        let _guard = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let name = format!("gone_{}", crate::generate_suffix());
        let folder = crate::util::test::test_root().join("deleted_role_ws");
        let ws = crate::util::test::create_test_workspace(
            folder.to_string_lossy().as_ref(),
            "deleted_role_ws",
        )
        .await;
        crate::workspace::store()
            .set_profile(
                &ws.name,
                Some(&format!(r#"{{"roles":{{"reviewer":"{name}"}}}}"#)),
            )
            .await
            .expect("staff the reviewer slot with the role");

        assert_eq!(
            staffed_stage_sentences(&name).await,
            format!(
                "\nWorkspace '{}' staffed its reviewer with it; that stage runs the shipped role \
                 again.",
                ws.name
            ),
            "one sentence per staffed slot, naming the stage"
        );
    }

    /// An unreadable assignment never runs the shipped role: the stage waits, and the folder counts
    /// as held.
    #[test]
    fn an_unreadable_assignment_waits_and_holds_the_folder() {
        let waiting = SlotRole::Waiting("mine".to_string());
        assert!(
            waiting.clone().run().is_none(),
            "the shipped role is not a stand-in the owner asked for"
        );
        assert!(waiting.edits_tree(), "an unknown tool set fails closed");
    }

    #[test]
    fn an_edited_slot_is_pinned_while_the_rest_follow_the_default() {
        let profile = Profile::resolve(Some(
            r#"{"roles":{"in_development":"myengineer","reviewer":"none"}}"#,
        ))
        .expect("a legal profile");
        assert_eq!(
            profile.staffing(Slot::InDevelopment),
            Staffing::Custom("myengineer".to_string())
        );
        assert_eq!(profile.staffing(Slot::Reviewer), Staffing::Dropped);
        assert_eq!(profile.staffing(Slot::Tester), Staffing::Builtin);
    }

    /// Reading is lenient: a removed setting, retired stage, unknown slot and undroppable drop all
    /// read as absent.
    #[test]
    fn a_document_this_build_cannot_represent_reads_as_if_those_entries_were_absent() {
        let profile = Profile::resolve(Some(
            r#"{"stages":{"planning":["manager"]},"pass_threshold":7,"require_all_checks":false,
                "roles":{"planning":"myplanner","tester":"none","analysis":"myanalyst",
                         "in_sanitation":"mysanitation","in_development":"myengineer"},
                "surprise":{"future":true}}"#,
        ))
        .expect("a lenient read");
        assert_eq!(profile.staffing(Slot::Tester), Staffing::Builtin);
        assert_eq!(
            profile.staffing(Slot::InDevelopment),
            Staffing::Custom("myengineer".to_string()),
            "the rest of the document survives"
        );
    }

    /// A round records the profile it started on and reads it back unchanged, so a mid-round
    /// default change cannot reach it.
    #[test]
    fn a_recorded_profile_reads_back_as_the_round_started_with_it() {
        let profile = Profile::resolve(Some(
            r#"{"roles":{"reviewer":"myreviewer","tester":"mytester"},
                "criteria":{"reviewer":"only the diff","tester":"the ticket"}}"#,
        ))
        .expect("a legal profile");
        let recorded = profile.to_json();
        assert_eq!(
            Profile::from_json(&recorded).expect("the round's own record reads back"),
            profile
        );
        let oversized = " ".repeat(MAX_STORED_PROFILE_BYTES + 1);
        assert!(
            Profile::from_json(&oversized).is_err(),
            "a record larger than a profile may be is refused, not parsed"
        );
    }

    /// A custom role brings its own instructions and tools, and the stage follows what it can do to
    /// the tree.
    #[test]
    fn a_staffed_custom_role_is_named_and_launched_as_itself() {
        let staffed = Staffed::custom(Slot::InDevelopment, custom("myengineer", &["read", "edit"]));
        assert_eq!(staffed.role(), crate::Role::Custom);
        assert_eq!(staffed.name(), Some("myengineer"));
        assert_eq!(staffed.pin_role(), "engineer~myengineer");
        assert!(staffed.edits_tree());
        let run = staffed
            .run_as("ticket_1_engineer~myengineer")
            .expect("a custom role runs under its own launch");
        assert_eq!(run.launch.role, crate::Role::Custom);
        assert_eq!(run.launch.prompt, "your own instructions");
        assert!(run.edits_tree);

        let reader = Staffed::custom(Slot::Reviewer, custom("reader", &["read", "search"]));
        assert!(!reader.edits_tree());
        assert_eq!(reader.pin_role(), "reviewer~reader");

        let builtin = Staffed::builtin(Slot::InDevelopment);
        assert_eq!(builtin.role(), crate::Role::Engineer);
        assert_eq!(builtin.name(), None);
        assert_eq!(builtin.pin_role(), "engineer");
        assert!(builtin.edits_tree());
        assert!(
            builtin.run_as("ticket_1_engineer").is_none(),
            "a shipped role carries neither a launch nor a stage"
        );

        let writer = Staffed::custom(Slot::Reviewer, custom("writer", &["document"]));
        assert!(writer.edits_tree());
    }

    /// The pin token is read out of a ticket address that splits on its last `_`, so a role name's
    /// own `_` must not move it.
    #[test]
    fn a_pin_token_survives_an_underscore_in_the_role_name() {
        let staffed = Staffed::custom(Slot::InDevelopment, custom("my_role", &["edit"]));
        let token = staffed.pin_role();
        assert!(
            !token.contains('_'),
            "the pin token carries no split: {token}"
        );
        let address = crate::address::AgentAddress::ticket("t1", token.clone()).id();
        assert_eq!(
            crate::address::AgentAddress::parse(&address),
            Some(crate::address::AgentAddress::Ticket {
                ticket: "t1".to_string(),
                role: token,
            }),
            "the stage is read back out of the pin's address"
        );
    }

    /// A batch of edits is judged whole before any is applied, so a refusal leaves the document as
    /// it was.
    #[tokio::test]
    async fn an_edit_batch_is_refused_whole() {
        let mut stored = StoredProfile::default();
        let refused = edit(
            &mut stored,
            vec![
                Edit::Role {
                    slot: Slot::InDevelopment,
                    role: BUILTIN.to_string(),
                },
                Edit::Criteria {
                    slot: Slot::Tester,
                    text: "t".repeat(MAX_CRITERIA_BYTES + 1),
                },
            ],
        )
        .await
        .expect_err("a text over the bound refuses the batch");
        assert!(
            refused
                .to_string()
                .contains(&MAX_CRITERIA_BYTES.to_string()),
            "the refusal names the bound: {refused}"
        );
        assert!(
            stored.is_empty(),
            "nothing was applied: {}",
            stored.to_json()
        );

        edit(
            &mut stored,
            vec![
                Edit::Role {
                    slot: Slot::Reviewer,
                    role: NONE.to_string(),
                },
                Edit::Criteria {
                    slot: Slot::Tester,
                    text: "  the ticket  ".to_string(),
                },
            ],
        )
        .await
        .expect("a legal batch applies");
        assert_eq!(
            stored.to_json(),
            r#"{"roles":{"reviewer":"none"},"criteria":{"tester":"the ticket"}}"#
        );
    }

    #[test]
    fn an_unconfirmed_workspace_waits_and_an_invalid_one_runs_on_the_default() {
        assert!(matches!(state(&ws(None, false)), ProfileState::Unconfirmed));

        let invalid = read(&ws(Some("not json"), true));
        assert!(matches!(invalid.state, ProfileState::Invalid(_)));
        assert_eq!(invalid.profile, Profile::default());

        let confirmed = state(&ws(None, true));
        assert!(matches!(confirmed, ProfileState::Confirmed));
    }
}
