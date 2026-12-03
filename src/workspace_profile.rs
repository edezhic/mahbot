//! The per-workspace profile: who staffs each stage of the pipeline and what each verification
//! role judges by.
//!
//! The profile is a workspace setting, stored in the workspace's own row: `workspaces.profile`
//! holds only what the owner customised and `workspaces.profile_confirmed` records that the owner
//! accepted the workspace's settings. An absent entry follows the shipped default, so a later
//! change to that default reaches every workspace that did not pin it; editing one entry pins that
//! entry alone. The check list is not stored here: it keeps its own column
//! (`workspaces.diagnostics`) and its own writers.
//!
//! A slot is one place the pipeline dispatches work: the four stages it actually runs, plus
//! verification's two roles. Planning has no slot because nothing dispatches it. A slot is staffed
//! by the shipped role ([`BUILTIN`]), by one of the owner's custom roles (the value is its name),
//! or — the reviewer alone — by nobody ([`NONE`]). A custom role arrives exactly as it is: its own
//! instructions and its own tools, which the stage neither expands nor restricts.
//!
//! Reading is lenient: an unknown slot, a removed setting, a value that is not a legal staffing, or
//! a custom role deleted since reads as if that entry were absent and the rest survives. A stored
//! document this build cannot parse at all (bad JSON, over the size cap) is the one error, and a
//! confirmed workspace that hits it runs on the default while the owner is told. Writing is strict:
//! the surface refuses a slot it does not know, a role that does not exist and an over-long
//! criteria text, and it carries an entry it cannot represent through untouched.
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

/// The most a stored profile may occupy. The poll round reads it per workspace every tick, and a
/// profile is a handful of role names plus two criteria texts — the two texts are most of the cap,
/// each bounded by [`MAX_CRITERIA_BYTES`] on its own.
const MAX_STORED_PROFILE_BYTES: usize = 8_192;

/// The most one verification role's criteria may occupy, in bytes.
pub(crate) const MAX_CRITERIA_BYTES: usize = 2_048;

/// This build's own retired profile keys: an old document still reads them, and a write drops them
/// rather than carrying a setting the product no longer has.
const RETIRED_KEYS: [&str; 3] = ["stages", "pass_threshold", "require_all_checks"];

/// One place the pipeline dispatches work the owner can staff. The four stages it runs, plus
/// verification's two roles — the tester that may not be dropped and the reviewer that may.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Slot {
    Analysis,
    InDevelopment,
    Reviewer,
    Tester,
    InSanitation,
}

impl Slot {
    pub(crate) const ALL: [Self; 5] = [
        Self::Analysis,
        Self::InDevelopment,
        Self::Reviewer,
        Self::Tester,
        Self::InSanitation,
    ];

    /// The slot's stored token, and the word every surface spells it with.
    #[must_use]
    pub(crate) const fn token(self) -> &'static str {
        match self {
            Self::Analysis => "analysis",
            Self::InDevelopment => "in_development",
            Self::Reviewer => "reviewer",
            Self::Tester => "tester",
            Self::InSanitation => "in_sanitation",
        }
    }

    /// The phase this slot does its work in.
    #[must_use]
    pub(crate) const fn stage(self) -> TicketPhase {
        match self {
            Self::Analysis => TicketPhase::Analysis,
            Self::InDevelopment => TicketPhase::InDevelopment,
            Self::Reviewer | Self::Tester => TicketPhase::Verification,
            Self::InSanitation => TicketPhase::InSanitation,
        }
    }

    /// The role the slot runs when the owner staffs it with nothing.
    #[must_use]
    pub(crate) const fn builtin(self) -> crate::Role {
        match self {
            Self::Analysis => crate::Role::Analyst,
            Self::InDevelopment => crate::Role::Engineer,
            Self::Reviewer => crate::Role::Reviewer,
            Self::Tester => crate::Role::Qa,
            Self::InSanitation => crate::Role::Sanitation,
        }
    }

    #[must_use]
    pub(crate) fn parse(token: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|slot| slot.token() == token.trim())
    }

    /// Whether the slot can be left with nobody: only the reviewer, whose work the round drops
    /// while the tester still runs.
    #[must_use]
    pub(crate) const fn droppable(self) -> bool {
        matches!(self, Self::Reviewer)
    }

    /// Whether the slot judges by a criteria list: verification's two roles, and no other.
    #[must_use]
    pub(crate) const fn judges_by_criteria(self) -> bool {
        self.criteria_asset().is_some()
    }

    /// The approval list the slot judges by when the owner sets none — the shipped role's own, read
    /// by the round and printed by the read-back. `None` for a slot that judges by no list.
    #[must_use]
    pub(crate) const fn criteria_asset(self) -> Option<&'static str> {
        match self {
            Self::Reviewer => Some("review_criteria.md"),
            Self::Tester => Some("qa_criteria.md"),
            Self::Analysis | Self::InDevelopment | Self::InSanitation => None,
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

/// Who staffs a slot, as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Staffing {
    /// The slot's shipped role.
    Builtin,
    /// Nobody: the reviewer's own state.
    Dropped,
    /// One of the owner's custom roles, by name.
    Custom(String),
}

impl Staffing {
    /// The stored token. A value that is not `builtin` or `none` names a custom role — the lenient
    /// reading, where a name this build cannot resolve runs the shipped role.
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

/// Why a stored profile cannot be used: it is not the shape this build reads. A confirmed
/// workspace keeps running on the default while the owner is told.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ProfileError(String);

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What the owner customised, as stored. Every entry is optional: an absent one follows the
/// default, which is what lets a later shipped default reach an unpinned workspace.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct StoredProfile {
    /// Per-slot staffing, keyed by [`Slot::token`]. An absent slot runs the shipped role. Held as
    /// raw JSON, not as a string, so a value this build cannot read — a newer build's shape for a
    /// known key — reads as absent and still survives a write.
    pub roles: BTreeMap<String, serde_json::Value>,
    /// Per-verification-role criteria, keyed by [`Slot::token`]. Held as raw JSON for the same
    /// reason.
    pub criteria: BTreeMap<String, serde_json::Value>,
    /// Entries this build does not know — a newer build's — carried through a write untouched, so
    /// a rollback never loses the owner's assignment.
    #[serde(flatten)]
    pub other: serde_json::Map<String, serde_json::Value>,
}

impl StoredProfile {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.roles.is_empty()
            && self.criteria.is_empty()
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

    /// The document as stored, without this build's retired keys.
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        let mut document = self.clone();
        for key in RETIRED_KEYS {
            document.other.remove(key);
        }
        serde_json::to_string(&document).expect("a stored profile is serializable")
    }

    /// The document as stored, refusing one that would not read back: the size cap is a write rule
    /// as much as a read one, so an owner edit can never store a profile the next tick reads as
    /// unreadable.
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

    /// Staff one slot: the shipped role removes the entry, so a later default reaches it again.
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

    /// Set one verification role's criteria; `None` (or empty text) restores the shipped list.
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

/// The effective profile a stage round reads: every slot resolved, defaults included. It is
/// serialized through [`StoredProfile`]'s one shape — slots keyed by their token — so a round's
/// record and a workspace's own setting are the same document, and a slot is always found by its
/// own key rather than by its position in [`Slot::ALL`] (see [`crate::jobs::set_round_profile`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Profile {
    /// One staffing per slot the profile pins; an absent slot runs its shipped role.
    roles: BTreeMap<Slot, Staffing>,
    /// One criteria text per verification slot that set one; an absent slot follows its default.
    criteria: BTreeMap<Slot, String>,
}

impl Profile {
    /// Resolve a stored profile over the default. `None` (or an empty stored value) is the default
    /// profile; an unreadable one is the error the caller reports and runs past.
    pub(crate) fn resolve(stored: Option<&str>) -> Result<Self, ProfileError> {
        let Some(stored) = stored.map(str::trim).filter(|json| !json.is_empty()) else {
            return Ok(Self::default());
        };
        Ok(Self::over(&StoredProfile::parse(stored)?))
    }

    /// The default profile with the stored document's entries pinned — one lenient resolution,
    /// shared by a workspace's setting and a round's record. An entry this build cannot represent
    /// is ignored, so it reads as absent and the rest survives.
    fn over(stored: &StoredProfile) -> Self {
        let mut profile = Self::default();
        for slot in Slot::ALL {
            if let Some(value) = stored.roles.get(slot.token()).and_then(|v| v.as_str()) {
                match Staffing::parse(value) {
                    // The default entry is the absence of one, so a later default still reaches it.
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

    /// The profile as a stored document: every slot's staffing and criteria written out, so a round
    /// records exactly what it ran on. A shipped role is written as [`BUILTIN`], which reads back as
    /// an absent entry — the same absence a workspace's own setting uses.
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

    /// Who staffs `slot`, as stored — the name resolution and the existence check happen in
    /// [`Self::staffed`].
    #[must_use]
    pub(crate) fn staffing(&self, slot: Slot) -> Staffing {
        self.roles.get(&slot).cloned().unwrap_or(Staffing::Builtin)
    }

    /// Who actually runs `slot`, resolved against the custom roles that exist. A name whose role was
    /// deleted since runs the shipped role: the assignment is kept, so recreating the role under the
    /// same name re-attaches the slot. A read that fails outright runs neither role — the shipped
    /// one would widen an assignment the owner made — so the stage waits for a later tick
    /// ([`SlotRole::Waiting`]). The poll round asks every tick and every stage body asks again, so
    /// the failure is reported once per episode rather than once per ask.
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

    /// One verification role's criteria: the owner's list when set, the shipped one otherwise.
    #[must_use]
    pub(crate) fn criteria(&self, slot: Slot) -> Option<&str> {
        self.criteria.get(&slot).map(String::as_str)
    }

    /// The list a verification slot's role judges by: the owner's when one is set, the shipped list a
    /// slot running its shipped role reads, and `None` when a custom role brings its own
    /// instructions. The one rule behind the round's prompt and the owner's read-back, so the owner
    /// is never shown a list the round does not judge by.
    #[must_use]
    pub(crate) fn judged_by(&self, slot: Slot, staffed: &Staffed) -> Option<JudgedBy> {
        match (self.criteria(slot), staffed.name()) {
            (Some(text), _) => Some(JudgedBy::Owner(text.to_string())),
            (None, None) => Some(JudgedBy::Shipped(slot.shipped_criteria())),
            (None, Some(_)) => None,
        }
    }

    /// The profile as a round records it — see [`Self::stored`].
    #[must_use]
    pub(crate) fn to_json(&self) -> String {
        self.stored().to_json()
    }

    /// A profile a round recorded, read back through the same shape a workspace setting uses.
    pub(crate) fn from_json(json: &str) -> Result<Self, ProfileError> {
        Ok(Self::over(&StoredProfile::parse(json)?))
    }
}

/// The role names a slot's read currently fails for. The poll round asks every slot of every
/// workspace every tick and each stage body asks again, so a store that stays unreadable would leave
/// a line per ask; one line per episode keeps the stall diagnosable. The episode is one slot's
/// staffing: a name that reads in another slot or another workspace is a different answer, and the
/// entry is dropped as soon as this slot's role answers again. Bounded by the names actually
/// attempted.
static UNREADABLE: std::sync::Mutex<BTreeSet<(Slot, String)>> =
    std::sync::Mutex::new(BTreeSet::new());

/// Report a slot's unreadable staffed role: the first failure of an episode is visible, and
/// [`forget_unreadable`] closes it so the next one is visible again.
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

/// Close a slot's episode: the role it staffs is answered again.
fn forget_unreadable(slot: Slot, name: &str) {
    UNREADABLE
        .lock()
        .unwrap_poison()
        .remove(&(slot, name.to_string()));
}

/// The list a verification slot's role judges by, and where it came from — see
/// [`Profile::judged_by`].
pub(crate) enum JudgedBy {
    /// The owner wrote it.
    Owner(String),
    /// The shipped list, read by a slot running its shipped role.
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

/// Who runs a slot, resolved against the custom roles that exist. The pipeline asks this once per
/// slot, so the two negatives never meet: a slot that runs nothing says whether it was dropped or is
/// waiting for a role it could not read.
#[derive(Clone)]
pub(crate) enum SlotRole {
    /// The role that runs it: the shipped one, the owner's custom role, or the shipped one standing
    /// in for a custom role deleted since.
    Run(Staffed),
    /// The owner's named role could not be read: the stage waits for a later tick rather than run a
    /// role the owner did not choose.
    Waiting(String),
    /// Nobody: the reviewer alone may be dropped, and verification then runs without a code review.
    Dropped,
}

impl SlotRole {
    /// The role that runs the slot, or `None` when it runs nothing — dropped, or waiting for a role
    /// the store could not be read for.
    #[must_use]
    pub(crate) fn run(self) -> Option<Staffed> {
        match self {
            Self::Run(staffed) => Some(staffed),
            Self::Waiting(_) | Self::Dropped => None,
        }
    }

    /// Whether the slot can change the workspace's files. A waiting slot answers that it can: its
    /// tools are unknown, and a hold taken for a stage that never runs costs a tick, while a writer
    /// let in beside another costs the other agent's work.
    #[must_use]
    pub(crate) fn edits_tree(&self) -> bool {
        match self {
            Self::Run(staffed) => staffed.edits_tree(),
            Self::Waiting(_) => true,
            Self::Dropped => false,
        }
    }
}

/// The role that staffs a slot, resolved: the shipped role, or a custom role the owner put in its
/// place with its own instructions and its own tools. A named role that no longer exists keeps its
/// name for the read-back and runs the shipped role.
#[derive(Clone)]
pub(crate) struct Staffed {
    slot: Slot,
    kind: StaffedKind,
}

#[derive(Clone)]
enum StaffedKind {
    Builtin,
    Custom(Arc<crate::custom_role::CustomRole>),
    /// The owner's named role no longer exists, so the slot runs the shipped role. The name is kept
    /// for the read-back, and the assignment stays in the profile, so recreating the role under the
    /// same name re-attaches the slot.
    Deleted(String),
}

impl Staffed {
    #[must_use]
    pub(crate) fn builtin(slot: Slot) -> Self {
        Self {
            slot,
            kind: StaffedKind::Builtin,
        }
    }

    fn custom(slot: Slot, role: Arc<crate::custom_role::CustomRole>) -> Self {
        Self {
            slot,
            kind: StaffedKind::Custom(role),
        }
    }

    pub(crate) fn deleted(slot: Slot, name: String) -> Self {
        Self {
            slot,
            kind: StaffedKind::Deleted(name),
        }
    }

    /// The role the run is made as: the shipped one, or [`crate::Role::Custom`] for a custom role.
    #[must_use]
    pub(crate) fn role(&self) -> crate::Role {
        match self.kind {
            StaffedKind::Custom(_) => crate::Role::Custom,
            StaffedKind::Builtin | StaffedKind::Deleted(_) => self.slot.builtin(),
        }
    }

    /// The custom role's name, for the board and the agent records; `None` for the shipped role.
    #[must_use]
    pub(crate) fn name(&self) -> Option<&str> {
        match &self.kind {
            StaffedKind::Custom(role) => Some(&role.name),
            StaffedKind::Builtin | StaffedKind::Deleted(_) => None,
        }
    }

    /// The name of the role this slot staffs that no longer exists, for the read-back's note. `None`
    /// for every slot that runs the role the profile names.
    #[must_use]
    pub(crate) fn deleted_name(&self) -> Option<&str> {
        match &self.kind {
            StaffedKind::Deleted(name) => Some(name),
            StaffedKind::Builtin | StaffedKind::Custom(_) => None,
        }
    }
    /// The launch and the stage a run of this role needs, addressed at `agent_id`: a shipped role
    /// runs as itself with neither, while a custom role's launch carries its own instructions and
    /// tools and its stage carries the shipped role whose workspace context the run reads.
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
            stage: crate::agent::StaffedStage {
                role: self.slot.builtin(),
                edits_tree: self.edits_tree(),
            },
        })
    }

    /// Whether the role can change the workspace's files. The stage's own line follows this, so a
    /// stage staffed by an editing role holds the folder the way development does. A shipped role —
    /// or one standing in for a deleted custom role — follows
    /// [`crate::work_unit::role_edits_tree`], the same line the run's own folder hold uses; a custom
    /// role's own tool set decides ([`crate::tools::grants::edits_tree`]), because the stage does not
    /// fence it in.
    #[must_use]
    pub(crate) fn edits_tree(&self) -> bool {
        match &self.kind {
            StaffedKind::Custom(role) => role
                .tools
                .iter()
                .any(|entry| crate::tools::grants::edits_tree(entry)),
            StaffedKind::Builtin | StaffedKind::Deleted(_) => {
                crate::work_unit::role_edits_tree(self.slot.builtin())
            }
        }
    }

    /// The agent-id role token: the shipped role's name, or that name suffixed with the custom
    /// role's (`engineer~myrole`). A changed assignment changes the token, so the stage starts a
    /// fresh session with instructions and tools that belong together. A role name's `_` is
    /// written as `.` — which a name may not contain — because a ticket address splits on its last
    /// `_`, and the pin's own release reads the stage back out of that address.
    #[must_use]
    pub(crate) fn pin_role(&self) -> String {
        match self.name() {
            Some(name) => format!(
                "{}~{}",
                self.slot.builtin().as_str(),
                name.replace('_', ".")
            ),
            None => self.slot.builtin().as_str().to_string(),
        }
    }
}

/// What a workspace's profile row says. The pipeline waits on [`Self::Unconfirmed`] and runs past
/// [`Self::Invalid`] on the default profile. The state is a verdict only: the profile in force is
/// [`ProfileRead::profile`], read once, so a state never carries a second copy of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProfileState {
    /// Not confirmed yet: the profile is what confirmation would put in force.
    Unconfirmed,
    Invalid(ProfileError),
    Confirmed,
}

/// A workspace's profile row, read once: the profile in force and the state that qualifies it.
/// Callers that need both take one read instead of parsing the stored JSON per question.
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

/// Delete a custom role and tell the owner which stages it staffed. The profile owns that
/// knowledge, so it gathers the sentences and hands them to the role module, which owns the
/// deletion itself.
pub(crate) async fn delete_role(name: &str) -> anyhow::Result<()> {
    crate::custom_role::delete(name, &staffed_stage_sentences(name).await).await
}

/// One sentence per workspace slot a deleted custom role staffed, for the owner notice: the
/// assignment itself is kept — recreating the role under the same name re-attaches the slot — so
/// the stage runs its shipped role until the owner says otherwise. A workspace whose profile this
/// build cannot read staffs nothing it can name, and says nothing.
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
    fn the_default_profile_staffs_every_slot_with_its_shipped_role() {
        let profile = Profile::default();
        for slot in Slot::ALL {
            assert_eq!(profile.staffing(slot), Staffing::Builtin);
            assert_eq!(profile.criteria(slot), None);
        }
        assert!(profile.to_json().contains(r#""analysis":"builtin""#));
    }

    /// A slot's own token is the one spelling the profile, the read-back and the command line use.
    #[test]
    fn every_slot_round_trips_through_its_token() {
        for slot in Slot::ALL {
            assert_eq!(Slot::parse(slot.token()), Some(slot));
        }
        assert_eq!(Slot::parse("planning"), None);
    }

    /// A role named after a staffing token could never be staffed, because the profile reads the
    /// name as the shipped role or a dropped slot. The role module refuses those names so it needs
    /// no dependency on this one; this is what keeps its list and this module's tokens one truth.
    #[test]
    fn the_names_a_custom_role_may_not_take_are_the_profile_tokens() {
        assert_eq!(crate::custom_role::PROFILE_TOKENS, [BUILTIN, NONE]);
    }

    /// The deletion notice names every workspace slot the role staffed: the assignment itself is
    /// kept, so the stage falls back to its shipped role until the owner restaffs it.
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
                Some(&format!(r#"{{"roles":{{"analysis":"{name}"}}}}"#)),
            )
            .await
            .expect("staff the analysis slot with the role");

        assert_eq!(
            staffed_stage_sentences(&name).await,
            format!(
                "\nWorkspace '{}' staffed its analysis with it; that stage runs the shipped role \
                 again.",
                ws.name
            ),
            "one sentence per staffed slot, naming the stage"
        );
    }

    /// An assignment the role store could not be read for never runs the shipped role: the stage
    /// waits for a later tick, and the folder counts as held meanwhile — a hold for a stage that
    /// never runs costs a tick, while a writer let in beside another costs the other agent's work.
    #[test]
    fn an_unreadable_assignment_waits_and_holds_the_folder() {
        let waiting = SlotRole::Waiting("mine".to_string());
        assert!(
            waiting.clone().run().is_none(),
            "the shipped role is not a stand-in the owner asked for"
        );
        assert!(waiting.edits_tree(), "an unknown tool set fails closed");
    }

    /// A failure is reported once per episode: the poll round asks every tick and every stage body
    /// asks again, so a store that stays unreadable must not leave a line per ask — and a recovery
    /// must re-arm the report for the next one.
    #[test]
    fn an_unreadable_role_is_reported_once_per_episode() {
        let slot = Slot::InSanitation;
        let name = format!("episode_{}", crate::generate_suffix());
        let reported = || {
            UNREADABLE
                .lock()
                .unwrap_poison()
                .contains(&(slot, name.clone()))
        };
        report_unreadable(slot, &name, &"the store is down");
        assert!(reported(), "the first failure opens the episode");
        report_unreadable(slot, &name, &"the store is still down");
        assert!(reported(), "a repeat within the episode is not a new one");
        forget_unreadable(slot, &name);
        assert!(!reported(), "a recovery closes the episode");
        report_unreadable(slot, &name, &"the store is down again");
        assert!(reported(), "the next failure is reported again");
        forget_unreadable(slot, &name);
    }

    /// A deleted role is a settled answer — the slot runs its shipped role — and a shipped or
    /// dropped slot resolves to what it says.
    #[test]
    fn a_deleted_role_still_runs_the_shipped_role() {
        let deleted = SlotRole::Run(Staffed::deleted(Slot::Analysis, "gone".to_string()));
        assert!(deleted.clone().run().is_some());
        assert!(!deleted.edits_tree(), "the shipped analyst reads");
        assert!(
            SlotRole::Run(Staffed::builtin(Slot::Reviewer))
                .run()
                .is_some(),
            "the shipped role always runs"
        );
        assert!(
            SlotRole::Dropped.run().is_none() && !SlotRole::Dropped.edits_tree(),
            "a dropped slot runs nothing and holds nothing"
        );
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
        assert_eq!(profile.staffing(Slot::Analysis), Staffing::Builtin);
    }

    /// Reading is lenient: a removed setting, a removed stage, an unknown slot and a dropped slot
    /// that cannot be dropped all read as absent, and the rest of the document survives.
    #[test]
    fn a_document_this_build_cannot_represent_reads_as_if_those_entries_were_absent() {
        let profile = Profile::resolve(Some(
            r#"{"stages":{"planning":["manager"]},"pass_threshold":7,"require_all_checks":false,
                "roles":{"planning":"myplanner","tester":"none","analysis":"myanalyst"},
                "surprise":{"future":true}}"#,
        ))
        .expect("a lenient read");
        assert_eq!(profile.staffing(Slot::Tester), Staffing::Builtin);
        assert_eq!(
            profile.staffing(Slot::Analysis),
            Staffing::Custom("myanalyst".to_string())
        );
        assert_eq!(profile.staffing(Slot::InSanitation), Staffing::Builtin);
    }

    /// A value this build cannot read as a role name — a newer build's shape for a known key —
    /// reads as absent instead of costing the whole document, and a write carries it through
    /// untouched rather than dropping it.
    #[test]
    fn an_ill_typed_entry_reads_as_absent_and_survives_a_write() {
        let stored = StoredProfile::parse(
            r#"{"roles":{"analysis":5,"in_development":"myengineer"},
                "criteria":{"reviewer":"only the diff"}}"#,
        )
        .expect("one ill-typed entry does not fail the document");
        let profile = Profile::over(&stored);
        assert_eq!(
            profile.staffing(Slot::Analysis),
            Staffing::Builtin,
            "the entry reads as absent"
        );
        assert_eq!(
            profile.staffing(Slot::InDevelopment),
            Staffing::Custom("myengineer".to_string()),
            "the rest of the document survives"
        );
        assert_eq!(profile.criteria(Slot::Reviewer), Some("only the diff"));
        assert!(
            stored.to_json().contains(r#""analysis":5"#),
            "the entry another build wrote survives this one's write"
        );
    }

    /// A round records the profile it started on and reads it back unchanged: every slot is
    /// resolved in the record, so the round cannot follow a default that moved mid-round.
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

    /// Writing keeps an entry this build cannot represent, so a rollback never loses the owner's
    /// assignment — but this build's own retired keys are dropped.
    #[test]
    fn a_write_carries_an_unknown_entry_through_and_drops_the_retired_ones() {
        let mut stored = StoredProfile::parse(
            r#"{"pass_threshold":7,"surprise":{"future":true},"roles":{"analysis":"myanalyst"}}"#,
        )
        .expect("a stored profile");
        stored.set_role(
            Slot::InDevelopment,
            &Staffing::Custom("myengineer".to_string()),
        );
        let written = stored.to_json();
        assert!(!written.contains("pass_threshold"), "got: {written}");
        assert!(written.contains("surprise"), "got: {written}");
        assert!(written.contains("myanalyst"), "got: {written}");
        assert!(written.contains("myengineer"), "got: {written}");
    }

    #[test]
    fn resetting_a_slot_removes_its_entry_so_a_later_default_reaches_it() {
        let mut stored = StoredProfile::default();
        stored.set_role(Slot::Analysis, &Staffing::Custom("myanalyst".to_string()));
        stored.set_role(Slot::Analysis, &Staffing::Builtin);
        assert!(stored.roles.is_empty());
        assert!(stored.is_empty());
    }

    #[test]
    fn criteria_belong_to_verification_and_empty_text_restores_the_shipped_list() {
        let mut stored = StoredProfile::default();
        stored.set_criteria(Slot::Reviewer, Some("  only the diff  "));
        assert_eq!(
            stored.criteria.get("reviewer").and_then(|v| v.as_str()),
            Some("only the diff")
        );
        stored.set_criteria(Slot::Reviewer, Some("   "));
        assert!(stored.criteria.is_empty());
    }

    #[test]
    fn the_reviewer_may_be_dropped_but_no_other_slot_can() {
        let profile = Profile::resolve(Some(r#"{"roles":{"reviewer":"none"}}"#)).expect("legal");
        assert_eq!(profile.staffing(Slot::Reviewer), Staffing::Dropped);
        for slot in Slot::ALL.into_iter().filter(|slot| *slot != Slot::Reviewer) {
            assert!(!slot.droppable());
        }
    }

    /// A custom role brings its own instructions and its own tools, and the stage follows what it
    /// can actually do to the tree.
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
        assert_eq!(run.stage.role, crate::Role::Engineer);
        assert!(run.stage.edits_tree);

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

        // The tools that write their output into the workspace make a role a writer too.
        let writer = Staffed::custom(Slot::Reviewer, custom("writer", &["document"]));
        assert!(writer.edits_tree());
    }

    /// A slot the profile does not pin runs its shipped role, which is what every stage body
    /// resolves through.
    #[tokio::test]
    async fn a_slot_with_nothing_pinned_runs_its_shipped_role() {
        let staffed = Profile::default()
            .staffed(Slot::Analysis)
            .await
            .run()
            .expect("the shipped role runs");
        assert_eq!(staffed.role(), crate::Role::Analyst);
        assert_eq!(staffed.name(), None);
    }

    /// The pin token is read back out of a ticket address, which splits on its last `_`: a role
    /// name's own `_` must not move that split, or the pin is never released.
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

    /// A write is refused when the serialized document would not read back: the size cap is a
    /// write rule too, so an edit can never store a profile the next tick reads as unreadable.
    #[test]
    fn a_write_over_the_size_cap_is_refused() {
        let mut stored = StoredProfile::default();
        stored.set_criteria(Slot::Reviewer, Some(&"r".repeat(MAX_CRITERIA_BYTES)));
        stored.set_criteria(Slot::Tester, Some(&"t".repeat(MAX_CRITERIA_BYTES)));
        stored.other.insert(
            "future".to_string(),
            serde_json::Value::String("x".repeat(MAX_STORED_PROFILE_BYTES)),
        );
        assert!(stored.to_checked_json().is_err());
        assert!(stored.to_json().len() > MAX_STORED_PROFILE_BYTES);
    }

    /// A name whose role was deleted since runs the shipped role, and the assignment itself is
    /// kept, so recreating the name re-attaches the slot.
    #[tokio::test]
    #[serial_test::serial]
    async fn a_deleted_roles_slot_runs_the_shipped_role() {
        let _store = crate::util::test::STORE_LOCK.lock().await;
        crate::util::test::init_test_stores().await;
        let profile =
            Profile::resolve(Some(r#"{"roles":{"analysis":"gone_for_good"}}"#)).expect("legal");
        assert_eq!(
            profile.staffing(Slot::Analysis),
            Staffing::Custom("gone_for_good".to_string()),
            "the assignment is kept"
        );
        let staffed = profile
            .staffed(Slot::Analysis)
            .await
            .run()
            .expect("the slot still has a role to run");
        assert_eq!(staffed.role(), crate::Role::Analyst);
        assert_eq!(staffed.name(), None);
    }

    #[test]
    fn a_stored_profile_too_large_to_be_one_is_refused() {
        let oversized = format!(
            r#"{{"roles":{{}}{}}}"#,
            " ".repeat(MAX_STORED_PROFILE_BYTES)
        );
        assert!(Profile::resolve(Some(&oversized)).is_err());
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

    #[test]
    fn an_unconfirmed_workspace_shows_what_confirmation_would_put_in_force() {
        let read = read(&ws(Some(r#"{"roles":{"analysis":"myanalyst"}}"#), false));
        assert!(matches!(read.state, ProfileState::Unconfirmed));
        assert_eq!(
            read.profile.staffing(Slot::Analysis),
            Staffing::Custom("myanalyst".to_string())
        );
    }
}
