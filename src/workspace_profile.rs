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
//! A stored document must be this build's shape: an unknown setting or slot, criteria on a slot
//! that does not judge by criteria and an invalid staffing value are refused; writing is strict,
//! always through [`apply`] or [`reset`].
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

/// The staffing tokens a custom role may not be named after: the profile would read such a name
/// as its shipped role or a dropped slot.
pub(crate) const PROFILE_TOKENS: [&str; 2] = [BUILTIN, NONE];

/// The most a stored profile may occupy, in serialized bytes: the poll round reads it every tick.
/// Sized so two criteria texts at [`MAX_CRITERIA_CHARS`] always fit, JSON escaping included.
const MAX_STORED_PROFILE_BYTES: usize = 2 * MAX_CRITERIA_CHARS * 6 + 4_096;

/// The most one role's criteria may occupy, in characters of the trimmed text.
pub(crate) const MAX_CRITERIA_CHARS: usize = 20_480;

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
        let words: Vec<&str> = Self::ALL.iter().copied().map(Slot::token).collect();
        let (last, rest) = words.split_last().expect("a profile has slots");
        format!("{} or {last}", rest.join(", "))
    }

    /// The stage the slot staffs: development's engineer, verification's reviewer and tester.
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
    pub(crate) fn parse(token: &str) -> Self {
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

/// What the owner customised; both maps are required in the stored shape, and an omitted slot
/// keeps following the shipped default.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct StoredProfile {
    /// Per-slot staffing, keyed by [`Slot::token`], as stored.
    pub roles: BTreeMap<String, serde_json::Value>,
    /// Per-role criteria, keyed by [`Slot::token`], as stored.
    pub criteria: BTreeMap<String, serde_json::Value>,
}

impl StoredProfile {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.roles.is_empty() && self.criteria.is_empty()
    }

    pub(crate) fn parse(json: &str) -> Result<Self, ProfileError> {
        if json.len() > MAX_STORED_PROFILE_BYTES {
            return Err(ProfileError(format!(
                "a profile may occupy {MAX_STORED_PROFILE_BYTES} bytes, this one is {}",
                json.len()
            )));
        }
        let document: Self = serde_json::from_str(json).map_err(|e| ProfileError(e.to_string()))?;
        for (key, value) in &document.roles {
            let Some(slot) = Slot::parse(key).filter(|slot| slot.token() == key) else {
                return Err(ProfileError(format!("unknown profile slot '{key}'")));
            };
            let Some(text) = value.as_str() else {
                return Err(ProfileError(format!(
                    "profile slot '{key}' has a non-text staffing value"
                )));
            };
            if Staffing::parse(text) == Staffing::Dropped && !slot.droppable() {
                return Err(ProfileError(format!(
                    "profile slot '{key}' cannot be left unstaffed"
                )));
            }
        }
        for (key, value) in &document.criteria {
            if !Slot::parse(key)
                .is_some_and(|slot| slot.token() == key && slot.judges_by_criteria())
            {
                return Err(ProfileError(format!(
                    "criteria are not defined for profile slot '{key}'"
                )));
            }
            if !value.is_string() {
                return Err(ProfileError(format!(
                    "criteria for profile slot '{key}' are not text"
                )));
            }
        }
        Ok(document)
    }

    /// The document as stored.
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a stored profile is serializable")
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
    let len = criteria.trim().chars().count();
    if len > MAX_CRITERIA_CHARS {
        return Err(EditError::Refused(format!(
            "criteria may occupy {MAX_CRITERIA_CHARS} characters, this text is {len} characters"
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

    /// The default with the stored entries pinned — the one resolution shared by a setting and a
    /// round's record.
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
}

/// One tick's resolved staffing: each staffable slot's [`SlotRole`], the same resolution used by
/// the claim, the dispatch and a fresh pass's plan. A slot whose named role could not be read
/// holds its own stage's check — an unrelated phase is unaffected — and never runs the shipped
/// role in the owner's name.
pub(crate) struct StageStaffing {
    slots: BTreeMap<Slot, SlotRole>,
}

impl StageStaffing {
    pub(crate) async fn resolve(profile: &Profile) -> Self {
        let mut slots = BTreeMap::new();
        for slot in Slot::ALL {
            slots.insert(slot, profile.staffed(slot).await);
        }
        Self { slots }
    }

    /// The roles of the slots `phase` staffs.
    pub(crate) fn roles(&self, phase: TicketPhase) -> impl Iterator<Item = &SlotRole> + '_ {
        self.slots
            .iter()
            .filter(move |(slot, _)| slot.stage() == phase)
            .map(|(_, role)| role)
    }

    /// Whether every slot of `phase` resolved: a slot waiting on an unreadable role blocks only
    /// its own stage.
    pub(crate) fn runnable(&self, phase: TicketPhase) -> bool {
        !self
            .roles(phase)
            .any(|role| matches!(role, SlotRole::Waiting(_)))
    }

    /// One slot's resolved role.
    pub(crate) fn role(&self, slot: Slot) -> Option<&SlotRole> {
        self.slots.get(&slot)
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

    #[test]
    fn slot_metadata_is_the_shipped_default() {
        assert_eq!(
            Slot::ALL.into_iter().map(Slot::token).collect::<Vec<_>>(),
            ["in_development", "reviewer", "tester"]
        );
        for slot in Slot::ALL {
            assert_eq!(Slot::parse(slot.token()), Some(slot));
        }
        assert_eq!(Slot::parse(" reviewer "), Some(Slot::Reviewer));
        assert_eq!(Slot::parse("unknown"), None);

        assert_eq!(Slot::InDevelopment.builtin(), crate::Role::Engineer);
        assert_eq!(Slot::Reviewer.builtin(), crate::Role::Reviewer);
        assert_eq!(Slot::Tester.builtin(), crate::Role::Qa);
        assert_eq!(Slot::InDevelopment.stage(), TicketPhase::InDevelopment);
        assert_eq!(Slot::Reviewer.stage(), TicketPhase::Verification);
        assert_eq!(Slot::Tester.stage(), TicketPhase::Verification);
        assert!(!Slot::InDevelopment.droppable());
        assert!(Slot::Reviewer.droppable());
        assert!(!Slot::Tester.droppable());
        assert!(!Slot::InDevelopment.judges_by_criteria());
        assert!(Slot::Reviewer.judges_by_criteria());
        assert!(Slot::Tester.judges_by_criteria());
        assert_eq!(Slot::InDevelopment.criteria_asset(), None);
        assert_eq!(Slot::Reviewer.criteria_asset(), Some("review_criteria.md"));
        assert_eq!(Slot::Tester.criteria_asset(), Some("qa_criteria.md"));
        assert!(Slot::staffable_words().contains("in_development"));
    }

    #[test]
    fn profile_resolution_validates_the_stored_document_and_pins_slots() {
        let profile = Profile::resolve(Some(
            r#"{"roles":{"in_development":"myengineer","reviewer":"none"},
                "criteria":{"reviewer":" only the diff "}}"#,
        ))
        .expect("a legal profile");
        assert_eq!(
            profile.staffing(Slot::InDevelopment),
            Staffing::Custom("myengineer".to_string())
        );
        assert_eq!(profile.staffing(Slot::Reviewer), Staffing::Dropped);
        assert_eq!(profile.staffing(Slot::Tester), Staffing::Builtin);
        assert_eq!(profile.criteria(Slot::Reviewer), Some("only the diff"));
        assert_eq!(profile.criteria(Slot::Tester), None);

        for invalid in [
            r#"{"roles":{"tester":"none"},"criteria":{}}"#,
            r#"{"roles":{"unknown":"x"},"criteria":{}}"#,
            r#"{"roles":{" reviewer ":"none"},"criteria":{}}"#,
            r#"{"roles":{"in_development":1},"criteria":{}}"#,
            r#"{"roles":{},"criteria":{"in_development":"not a judging slot"}}"#,
            r#"{"roles":{},"criteria":{"reviewer":1}}"#,
            r#"{"roles":{},"criteria":{},"surprise":true}"#,
            "not json",
        ] {
            assert!(
                Profile::resolve(Some(invalid)).is_err(),
                "must refuse: {invalid}"
            );
        }
        assert!(
            Profile::resolve(Some("   ")).is_ok(),
            "empty is the default"
        );
        let oversized = format!(
            r#"{{"roles":{{}},"criteria":{{"reviewer":"{}"}}}}"#,
            "x".repeat(MAX_STORED_PROFILE_BYTES)
        );
        assert!(
            Profile::resolve(Some(&oversized)).is_err(),
            "a profile over the stored cap is refused"
        );
    }

    #[test]
    fn staffing_tokens_round_trip_and_edits_normalise() {
        assert_eq!(Staffing::parse("builtin"), Staffing::Builtin);
        assert_eq!(Staffing::parse("none"), Staffing::Dropped);
        assert_eq!(
            Staffing::parse(" myrole "),
            Staffing::Custom("myrole".to_string())
        );

        let mut stored = StoredProfile::default();
        stored.set_role(Slot::InDevelopment, &Staffing::Custom("myrole".to_string()));
        stored.set_role(Slot::Reviewer, &Staffing::Dropped);
        stored.set_criteria(Slot::Tester, Some("  the ticket  "));
        assert_eq!(
            stored.to_json(),
            r#"{"roles":{"in_development":"myrole","reviewer":"none"},"criteria":{"tester":"the ticket"}}"#
        );
        stored.set_role(Slot::InDevelopment, &Staffing::Builtin);
        stored.set_criteria(Slot::Tester, Some("   "));
        assert_eq!(
            stored.to_json(),
            r#"{"roles":{"reviewer":"none"},"criteria":{}}"#
        );
        assert!(stored.to_checked_json().is_ok());
    }

    #[test]
    fn criteria_judge_by_owner_shipped_or_own_instructions() {
        let profile = Profile::resolve(Some(
            r#"{"roles":{},"criteria":{"reviewer":"only the diff"}}"#,
        ))
        .expect("legal profile");
        let builtin = Staffed::builtin(Slot::Reviewer);
        assert!(matches!(
            profile.judged_by(Slot::Reviewer, &builtin),
            Some(JudgedBy::Owner(text)) if text == "only the diff"
        ));
        assert!(matches!(
            profile.judged_by(Slot::Tester, &Staffed::builtin(Slot::Tester)),
            Some(JudgedBy::Shipped(_))
        ));
        let custom = Staffed::custom(Slot::Tester, custom("reader", &["read"]));
        assert!(
            profile.judged_by(Slot::Tester, &custom).is_none(),
            "a custom role brings its own instructions unless the owner set a list"
        );
        assert_eq!(
            profile.criteria_read(Slot::Reviewer, &SlotRole::Run(builtin)),
            CriteriaRead {
                text: "only the diff".to_string(),
                source: CriteriaSource::Owner,
            }
        );
        assert_eq!(
            profile.criteria_read(Slot::Tester, &SlotRole::Run(custom)),
            CriteriaRead {
                text: String::new(),
                source: CriteriaSource::OwnInstructions,
            }
        );
        assert_eq!(
            profile.criteria_read(Slot::Reviewer, &SlotRole::Dropped),
            CriteriaRead {
                text: "only the diff".to_string(),
                source: CriteriaSource::Dropped,
            }
        );
        assert_eq!(
            profile.criteria_read(Slot::Reviewer, &SlotRole::Waiting("mine".to_string())),
            CriteriaRead {
                text: "only the diff".to_string(),
                source: CriteriaSource::Waiting("mine".to_string()),
            }
        );
        assert_eq!(
            SlotRole::Waiting("mine".to_string()).runs(),
            Runs::Waiting("mine")
        );
    }

    #[test]
    fn a_staffed_custom_role_is_named_and_launched_as_itself() {
        let staffed = Staffed::custom(Slot::InDevelopment, custom("myengineer", &["read", "edit"]));
        assert_eq!(staffed.role(), crate::Role::Custom);
        assert_eq!(staffed.name(), Some("myengineer"));
        let builtin = Staffed::builtin(Slot::InDevelopment);
        assert_eq!(builtin.role(), crate::Role::Engineer);
        assert_eq!(builtin.name(), None);
        assert_eq!(builtin.deleted_name(), None);
        let deleted = Staffed::deleted(Slot::Reviewer, "gone".to_string());
        assert_eq!(deleted.role(), crate::Role::Reviewer);
        assert_eq!(deleted.name(), None);
        assert_eq!(deleted.deleted_name(), Some("gone"));
    }

    #[tokio::test]
    async fn staffed_resolves_custom_deleted_and_builtin_roles() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = format!("staffrole{}", crate::generate_id());
        crate::custom_role::create(
            &name,
            "own instructions",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create custom role");
        let stored = StoredProfile {
            roles: BTreeMap::from([(
                Slot::InDevelopment.token().to_string(),
                serde_json::Value::String(name.clone()),
            )]),
            criteria: BTreeMap::new(),
        };
        let profile = Profile::over(&stored);
        let role = profile.staffed(Slot::InDevelopment).await;
        assert!(matches!(role.runs(), Runs::Custom(n) if n == name));
        let SlotRole::Run(staffed) = &role else {
            panic!("the custom role must run");
        };
        assert_eq!(staffed.role(), crate::Role::Custom);
        assert_eq!(staffed.name(), Some(name.as_str()));

        crate::custom_role::store()
            .conn
            .execute(
                "DELETE FROM custom_roles WHERE name = ?1",
                crate::db::params![name.clone()],
            )
            .await
            .expect("delete custom role row");
        let role = profile.staffed(Slot::InDevelopment).await;
        assert_eq!(role.runs(), Runs::Deleted(name.as_str()));
        let SlotRole::Run(staffed) = &role else {
            panic!("a deleted custom role runs the shipped role");
        };
        assert_eq!(staffed.role(), crate::Role::Engineer);
        assert_eq!(staffed.name(), None);
        assert_eq!(staffed.deleted_name(), Some(name.as_str()));

        assert_eq!(
            Profile::default().staffed(Slot::Reviewer).await.runs(),
            Runs::Builtin
        );
        let dropped = Profile::resolve(Some(r#"{"roles":{"reviewer":"none"},"criteria":{}}"#))
            .expect("legal profile");
        assert!(matches!(
            dropped.staffed(Slot::Reviewer).await,
            SlotRole::Dropped
        ));
    }

    /// A slot whose named role cannot be read holds only its own stage — never an unrelated
    /// phase — and stays waiting rather than becoming a dropped reviewer.
    #[tokio::test]
    async fn stage_staffing_scopes_waiting_to_its_own_stage() {
        let _guard = crate::util::test::lock_and_init_test_stores().await;
        let name = format!("waitingrole{}", crate::generate_id());
        crate::custom_role::create(
            &name,
            "own instructions",
            &[],
            crate::custom_role::CustomRoleBehavior::OneOff,
        )
        .await
        .expect("create custom role");
        crate::custom_role::store()
            .conn
            .execute(
                "UPDATE custom_roles SET behavior = 'broken' WHERE name = ?1",
                crate::db::params![name.clone()],
            )
            .await
            .expect("corrupt custom role row");

        let stored = StoredProfile {
            roles: BTreeMap::from([(
                Slot::Reviewer.token().to_string(),
                serde_json::Value::String(name.clone()),
            )]),
            criteria: BTreeMap::new(),
        };
        let profile = Profile::over(&stored);
        let staffing = StageStaffing::resolve(&profile).await;
        assert!(
            matches!(
                staffing.role(Slot::Reviewer),
                Some(SlotRole::Waiting(waiting)) if waiting == &name
            ),
            "an unreadable reviewer role stays waiting, never dropped"
        );
        assert!(!staffing.runnable(TicketPhase::Verification));
        assert!(
            staffing.runnable(TicketPhase::InDevelopment),
            "a waiting verification role must not stall development"
        );
        assert!(staffing.runnable(TicketPhase::Analysis));
        assert!(staffing.runnable(TicketPhase::InSanitation));

        let dropped = Profile::resolve(Some(r#"{"roles":{"reviewer":"none"},"criteria":{}}"#))
            .expect("legal profile");
        let dropped = StageStaffing::resolve(&dropped).await;
        assert!(matches!(
            dropped.role(Slot::Reviewer),
            Some(SlotRole::Dropped)
        ));
        assert!(
            dropped.runnable(TicketPhase::Verification),
            "an explicitly dropped reviewer is not a wait"
        );
    }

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
                    text: "😀".repeat(MAX_CRITERIA_CHARS + 1),
                },
            ],
        )
        .await
        .expect_err("a text over the bound refuses the batch");
        assert!(
            refused.to_string().contains(&format!(
                "{MAX_CRITERIA_CHARS} characters, this text is {} characters",
                MAX_CRITERIA_CHARS + 1
            )),
            "the refusal names the bound in characters: {refused}"
        );
        assert!(
            stored.is_empty(),
            "nothing was applied: {}",
            stored.to_json()
        );

        let refused = edit(
            &mut stored,
            vec![Edit::Criteria {
                slot: Slot::InDevelopment,
                text: "not a judging slot".to_string(),
            }],
        )
        .await
        .expect_err("only verification slots judge by criteria");
        assert!(
            refused.to_string().contains("judges by no criteria"),
            "{refused}"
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
