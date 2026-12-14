//! Burst collector for the Telegram inbound path.
//!
//! Telegram gives bots no "still typing" signal, so a short quiet window per account and chat is
//! the only way to fuse one burst into one request; parts reach the pipeline in send order.
//!
//! A forwarded attachment arrives only once its fetch has finished, while the comment that came
//! with it opened a group whose much shorter window is running. So the collector holds a group
//! while a message of the same sender in the same chat is still being prepared ([`Preparations`]),
//! and the window starts when that mark clears. The ceiling yields to a held group for the same
//! reason, and the caps still bound the group whatever is prepared for it.
//!
//! Every release — a lone message's included — is recorded durably ([`BurstRecord`]).

use crate::channels::contract::{BurstRecord, ChannelMessage, IntakeJournal, UnwrapPoison};
use crate::channels::telegram::{ListenerFrame, is_control_message};
use std::time::{Duration, SystemTime};
use tokio::sync::mpsc;
use tokio::time::Instant;

/// Quiet window after a lone plain part — imperceptible against an assistant turn.
pub(crate) const QUIET_WINDOW: Duration = Duration::from_secs(1);
/// Quiet window once the group already holds a second part or forwarded content.
const EXTENDED_WINDOW: Duration = Duration::from_secs(3);
/// Hard ceiling from the group's first part, so a long stream still moves.
const CEILING: Duration = Duration::from_secs(5);

/// The windows one collector releases on ([`OpenGroup::due`]): the production constants above, or a
/// check's shortened set, which keeps their order and observes its collector against its own
/// windows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Windows {
    pub(crate) quiet: Duration,
    pub(crate) extended: Duration,
    pub(crate) ceiling: Duration,
}

impl Default for Windows {
    fn default() -> Self {
        Self {
            quiet: QUIET_WINDOW,
            extended: EXTENDED_WINDOW,
            ceiling: CEILING,
        }
    }
}

const MAX_PARTS: usize = 6;
/// The most raw part text a group holds before release. Enrichment comes after this check, so it
/// bounds the user's own text.
const MAX_CHARS: usize = 4000;

/// How far the listener may run ahead of the pipeline; a stalled one backpressures the poll loop.
pub(crate) const QUEUE_CAPACITY: usize = 100;

/// The one attachment this listener is preparing right now, by sender and chat. The mark is taken
/// once the message is known to be an attachment and its pair resolved, and dropped when that call
/// returns, so it covers the fetch and every refusal in between.
#[derive(Debug)]
pub(crate) struct Preparations {
    preparing: std::sync::Mutex<Option<(String, String)>>,
    /// Signalled on every mark and clear. A `watch` rather than a `Notify` because a waiter acts on
    /// the state, which one that missed a change still reads.
    changed: tokio::sync::watch::Sender<()>,
}

impl Preparations {
    pub(crate) fn new() -> Self {
        Self {
            preparing: std::sync::Mutex::new(None),
            changed: tokio::sync::watch::channel(()).0,
        }
    }

    pub(crate) fn watch(&self) -> tokio::sync::watch::Receiver<()> {
        self.changed.subscribe()
    }

    /// Mark `user`'s messages in `target` as being prepared until the guard is dropped.
    pub(crate) fn begin(&self, user: &str, target: &str) -> Preparation<'_> {
        let key = (user.to_string(), target.to_string());
        let replaced = self.preparing.lock().unwrap_poison().replace(key.clone());
        debug_assert!(
            replaced.is_none(),
            "two preparations at once: the listener prepares one message at a time"
        );
        self.bump();
        Preparation {
            preparations: self,
            key,
        }
    }

    fn busy(&self, user: &str, target: &str) -> bool {
        self.preparing
            .lock()
            .unwrap_poison()
            .as_ref()
            .is_some_and(|(u, t)| u.as_str() == user && t.as_str() == target)
    }

    fn bump(&self) {
        self.changed.send_modify(|()| {});
    }
}

pub(crate) struct Preparation<'a> {
    preparations: &'a Preparations,
    key: (String, String),
}

impl Drop for Preparation<'_> {
    fn drop(&mut self) {
        let mut preparing = self.preparations.preparing.lock().unwrap_poison();
        if preparing.as_ref() == Some(&self.key) {
            *preparing = None;
        }
        drop(preparing);
        self.preparations.bump();
    }
}

/// One collected part with the moment it was taken in, so the record names the part's own moment.
struct Part {
    message: ChannelMessage,
    taken_at: SystemTime,
}

impl Part {
    fn new(message: ChannelMessage) -> Self {
        Self {
            message,
            taken_at: SystemTime::now(),
        }
    }
}

/// One burst: the parts of one account in one chat/thread, in send order.
struct OpenGroup {
    parts: Vec<Part>,
    chars: usize,
    first_at: Instant,
    last_at: Instant,
    /// A preparation of this sender was in flight, so the group is not due however long its window
    /// runs.
    held: bool,
    /// When the last preparation for this pair ended: the quiet window runs from there.
    held_until: Option<Instant>,
}

impl OpenGroup {
    fn new(part: ChannelMessage, now: Instant) -> Self {
        let chars = part.content.chars().count();
        Self {
            parts: vec![Part::new(part)],
            chars,
            first_at: now,
            last_at: now,
            held: false,
            held_until: None,
        }
    }

    /// `(user_name, reply_target)`; every part shares this addressing, so the group keeps no copy.
    fn key(&self) -> (&str, &str) {
        let first = &self.parts[0].message;
        (first.user_name.as_str(), first.reply_target.as_str())
    }

    fn matches(&self, part: &ChannelMessage) -> bool {
        self.key() == (part.user_name.as_str(), part.reply_target.as_str())
    }

    fn add(&mut self, part: ChannelMessage, now: Instant) -> Option<Release> {
        self.chars += part.content.chars().count();
        self.last_at = now;
        self.parts.push(Part::new(part));
        if self.parts.len() >= MAX_PARTS {
            Some(Release::PartCap)
        } else if self.chars > MAX_CHARS {
            Some(Release::CharCap)
        } else {
            None
        }
    }

    /// The user is evidently still sending, so the extended window applies.
    fn extended(&self) -> bool {
        self.parts.len() > 1 || self.parts.iter().any(|part| part.message.forwarded)
    }

    /// When the group is due and which rule decides it: the window from the last part or the end of
    /// the last preparation, and — for a group never held — the ceiling from the first part.
    fn due(&self, windows: &Windows) -> (Instant, Release) {
        // The extended wait is the longer one on purpose, and the ceiling bounds both.
        debug_assert!(
            windows.quiet < windows.extended && windows.extended <= windows.ceiling,
            "the windows must stay in order: {windows:?}"
        );
        let baseline = self
            .held_until
            .map_or(self.last_at, |ended| ended.max(self.last_at));
        let extended = self.extended();
        let windowed = baseline
            + if extended {
                windows.extended
            } else {
                windows.quiet
            };
        let ceiling = self.first_at + windows.ceiling;
        if self.held_until.is_some() || windowed <= ceiling {
            (
                windowed,
                if extended {
                    Release::Extended
                } else {
                    Release::Quiet
                },
            )
        } else {
            (ceiling, Release::Ceiling)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Release {
    Quiet,
    Extended,
    Ceiling,
    PartCap,
    CharCap,
    Control,
    Urgent,
    Stop,
}

impl Release {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Quiet => "quiet_window",
            Self::Extended => "extended_window",
            Self::Ceiling => "ceiling",
            Self::PartCap => "part_cap",
            Self::CharCap => "char_cap",
            Self::Control => "control",
            Self::Urgent => "urgent",
            Self::Stop => "stop",
        }
    }
}

struct Released {
    parts: Vec<Part>,
    release: Release,
}

impl Released {
    /// The one message the burst becomes: the parts in send order, each keeping its content,
    /// markers, attachments and reply reference, plus the addressing, from the newest part.
    fn into_message(self) -> ChannelMessage {
        let parts: Vec<ChannelMessage> = self.parts.into_iter().map(|part| part.message).collect();
        match <[ChannelMessage; 1]>::try_from(parts) {
            Ok([only]) => only,
            Err(parts) => group_message(parts),
        }
    }

    fn record(&self, released_at: SystemTime) -> BurstRecord {
        let newest = self
            .parts
            .last()
            .expect("a released group holds at least one part");
        let part_times: Vec<serde_json::Value> = self
            .parts
            .iter()
            .map(|part| {
                serde_json::json!({
                    "sent_at": part
                        .message
                        .sent_at
                        .and_then(|secs| chrono::DateTime::from_timestamp(secs, 0))
                        .map(|at| at.to_rfc3339()),
                    "taken_at": chrono::DateTime::<chrono::Utc>::from(part.taken_at)
                        .to_rfc3339(),
                })
            })
            .collect();
        BurstRecord::new(
            newest.message.user_name.clone(),
            newest.message.reply_target.clone(),
            self.parts.len(),
            self.release.as_str(),
            chrono::DateTime::<chrono::Utc>::from(released_at).to_rfc3339(),
            serde_json::Value::Array(part_times).to_string(),
        )
    }
}

/// Collects one burst per account+chat. Every method takes the instant, so the timing is testable.
#[derive(Default)]
struct Collector {
    open: Vec<OpenGroup>,
    windows: Windows,
}

impl Collector {
    /// Add one part of an account's burst; the group when it must be released now.
    fn push(&mut self, part: ChannelMessage, now: Instant) -> Option<Released> {
        let Some(at) = self.open.iter().position(|group| group.matches(&part)) else {
            self.open.push(OpenGroup::new(part, now));
            return None;
        };
        let release = self.open[at].add(part, now)?;
        Some(self.take_at(at, release))
    }

    /// Note the preparations in flight onto the open groups: one whose pair is being prepared is
    /// held, one whose preparation just ended takes its window from that moment.
    fn observe(&mut self, preparations: &Preparations, now: Instant) {
        for group in &mut self.open {
            let (user, target) = group.key();
            if preparations.busy(user, target) {
                group.held = true;
            } else if group.held {
                group.held = false;
                group.held_until = Some(now);
            }
        }
    }

    fn deadline(&self) -> Option<Instant> {
        self.open
            .iter()
            .filter(|group| !group.held)
            .map(|group| group.due(&self.windows).0)
            .min()
    }

    fn release_due(&mut self, now: Instant) -> Vec<Released> {
        let windows = self.windows;
        self.take_where(|group| {
            if group.held {
                return None;
            }
            let (due_at, release) = group.due(&windows);
            (due_at <= now).then_some(release)
        })
    }

    /// Every open group of one account in one chat, released by `release` — put on the pipeline
    /// before the message that released it.
    fn release_chat(
        &mut self,
        user_name: &str,
        reply_target: &str,
        release: Release,
    ) -> Vec<Released> {
        self.take_where(|group| (group.key() == (user_name, reply_target)).then_some(release))
    }

    fn release_all(&mut self) -> Vec<Released> {
        self.take_where(|_| Some(Release::Stop))
    }

    fn take_where(&mut self, pred: impl Fn(&OpenGroup) -> Option<Release>) -> Vec<Released> {
        let mut ready = Vec::new();
        let mut at = 0;
        while at < self.open.len() {
            if let Some(release) = pred(&self.open[at]) {
                ready.push(self.take_at(at, release));
            } else {
                at += 1;
            }
        }
        ready
    }

    fn take_at(&mut self, at: usize, release: Release) -> Released {
        Released {
            parts: self.open.remove(at).parts,
            release,
        }
    }
}

/// The single message a burst becomes: the parts in send order plus the addressing, from the newest
/// part. The record entries move onto the envelope, which is what the hand-over settles; the
/// envelope is urgent when any part is.
fn group_message(mut parts: Vec<ChannelMessage>) -> ChannelMessage {
    let newest = parts
        .last()
        .expect("a released group holds at least one part");
    let user_name = newest.user_name.clone();
    let reply_target = newest.reply_target.clone();
    let channel = newest.channel.clone();
    let intake = parts
        .iter_mut()
        .flat_map(|part| std::mem::take(&mut part.intake))
        .collect();
    let urgent = parts.iter().any(|part| part.urgent);
    let rich = parts.iter().any(|part| part.rich);
    let mut message = ChannelMessage::new(user_name, channel, String::new());
    message.reply_target = reply_target;
    message.parts = parts;
    message.rich = rich;
    message.urgent = urgent;
    message.intake = intake;
    message
}

/// Spawn the collector that turns the listener's stream into one message per burst. Its input
/// sender lives in the listener, so dropping it releases an open group immediately. The collector
/// owns the listener's frame, so a dropped listener future leaves it open until the burst is handed
/// on.
pub(crate) fn spawn_collector(
    input: mpsc::Receiver<ChannelMessage>,
    output: mpsc::Sender<ChannelMessage>,
    intake: std::sync::Arc<dyn IntakeJournal>,
    preparations: std::sync::Arc<Preparations>,
    frame: ListenerFrame,
    windows: Windows,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(run_collector(
        input,
        output,
        intake,
        preparations,
        frame,
        windows,
    ))
}

async fn run_collector(
    mut input: mpsc::Receiver<ChannelMessage>,
    output: mpsc::Sender<ChannelMessage>,
    intake: std::sync::Arc<dyn IntakeJournal>,
    preparations: std::sync::Arc<Preparations>,
    _frame: ListenerFrame,
    windows: Windows,
) {
    let mut collector = Collector {
        windows,
        ..Collector::default()
    };
    let mut holds_changed = preparations.watch();
    loop {
        // Everything the listener handed over belongs to the group it was sent to: a part arriving
        // as a window closes must not be split off.
        loop {
            match input.try_recv() {
                Ok(msg) => {
                    if !absorb(&mut collector, &output, &intake, msg).await {
                        return;
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    hand_over_all(&output, &intake, collector.release_all()).await;
                    return;
                }
            }
        }
        let now = Instant::now();
        collector.observe(&preparations, now);
        if !hand_over_all(&output, &intake, collector.release_due(now)).await {
            return;
        }
        tokio::select! {
            () = wait_until(collector.deadline()) => {}
            Ok(()) = holds_changed.changed() => {}
            msg = input.recv() => {
                let Some(msg) = msg else {
                    hand_over_all(&output, &intake, collector.release_all()).await;
                    return;
                };
                if !absorb(&mut collector, &output, &intake, msg).await {
                    return;
                }
            }
        }
    }
}

/// Take one part from the listener: control input is never collected — the group open in that chat
/// goes ahead of it — an urgent message leaves at once with whatever group was open, the rest joins
/// its sender's burst.
async fn absorb(
    collector: &mut Collector,
    output: &mpsc::Sender<ChannelMessage>,
    intake: &std::sync::Arc<dyn IntakeJournal>,
    msg: ChannelMessage,
) -> bool {
    if is_control_message(&msg) {
        if !hand_over_all(
            output,
            intake,
            collector.release_chat(&msg.user_name, &msg.reply_target, Release::Control),
        )
        .await
        {
            return false;
        }
        return send_to_pipeline(output, intake, msg).await;
    }
    // An urgent message never waits: the parts collected before it go out with it.
    if msg.urgent {
        let mut released =
            collector.release_chat(&msg.user_name, &msg.reply_target, Release::Urgent);
        match released.last_mut() {
            Some(group) => group.parts.push(Part::new(msg)),
            None => released.push(Released {
                parts: vec![Part::new(msg)],
                release: Release::Urgent,
            }),
        }
        return hand_over_all(output, intake, released).await;
    }
    if let Some(released) = collector.push(msg, Instant::now())
        && !hand_over(output, intake, released).await
    {
        return false;
    }
    true
}

async fn wait_until(deadline: Option<Instant>) {
    match deadline {
        Some(at) => tokio::time::sleep_until(at).await,
        None => std::future::pending().await,
    }
}

async fn hand_over_all(
    output: &mpsc::Sender<ChannelMessage>,
    intake: &std::sync::Arc<dyn IntakeJournal>,
    groups: Vec<Released>,
) -> bool {
    for group in groups {
        if !hand_over(output, intake, group).await {
            return false;
        }
    }
    true
}

/// Hand one released group to the pipeline: its parts as one message, then the settlement of its
/// record entries and the durable record. `false` when the pipeline is gone.
async fn hand_over(
    output: &mpsc::Sender<ChannelMessage>,
    intake: &std::sync::Arc<dyn IntakeJournal>,
    released: Released,
) -> bool {
    let record = released.record(SystemTime::now());
    if released.parts.len() > 1 {
        tracing::info!(
            user_name = %record.user_name,
            parts = record.parts,
            released_by = record.released_by,
            "Telegram burst: releasing collected messages as one request"
        );
    }
    if !send_to_pipeline(output, intake, released.into_message()).await {
        return false;
    }
    intake.record_burst(&record).await;
    true
}

/// Put one message on the pipeline and settle its record entries. `false` when the pipeline is gone
/// — logged, since that is the one message the collector gives up; a group not handed over is not
/// recorded either.
async fn send_to_pipeline(
    output: &mpsc::Sender<ChannelMessage>,
    intake: &std::sync::Arc<dyn IntakeJournal>,
    mut msg: ChannelMessage,
) -> bool {
    let settled = std::mem::take(&mut msg.intake);
    if output.send(msg).await.is_ok() {
        intake.settle(&settled).await;
        return true;
    }
    tracing::warn!(
        "Telegram burst: the message pipeline is gone; the released group stays held in the intake's record"
    );
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channels::telegram::NAME;
    use crate::intake_ledger::IntakeLedgerStore;

    fn part(user: &str, target: &str, content: &str) -> ChannelMessage {
        let mut message = ChannelMessage::new(user, "telegram", content);
        message.reply_target = target.to_string();
        message
    }

    fn test_frame() -> ListenerFrame {
        ListenerFrame::enter(
            &std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &std::sync::Arc::new(tokio::sync::Notify::new()),
        )
    }

    fn no_preparations() -> std::sync::Arc<Preparations> {
        std::sync::Arc::new(Preparations::new())
    }

    /// The quiet window starts at the first part and is extended by each later one.
    #[test]
    fn the_window_starts_at_the_first_part_and_extends_with_later_ones() {
        let mut collector = Collector::default();
        let t0 = Instant::now();
        assert!(collector.push(part("alice", "chat", "hello"), t0).is_none());
        assert_eq!(collector.deadline(), Some(t0 + Duration::from_secs(1)));

        assert!(
            collector
                .release_due(t0 + Duration::from_millis(999))
                .is_empty()
        );
        let released = collector.release_due(t0 + Duration::from_secs(1));
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].parts.len(), 1);
        assert_eq!(released[0].parts[0].message.content, "hello");
        assert_eq!(released[0].release, Release::Quiet);

        let mut collector = Collector::default();
        collector.push(part("alice", "chat", "one"), t0);
        collector.push(
            part("alice", "chat", "two"),
            t0 + Duration::from_millis(500),
        );
        assert_eq!(
            collector.deadline(),
            Some(t0 + Duration::from_millis(500) + EXTENDED_WINDOW)
        );

        let mut forwarded = Collector::default();
        let mut forwarded_part = part("alice", "chat", "hi");
        forwarded_part.forwarded = true;
        forwarded.push(forwarded_part, t0);
        assert_eq!(forwarded.deadline(), Some(t0 + EXTENDED_WINDOW));
    }

    #[test]
    fn the_ceiling_bounds_the_window_but_waits_with_a_held_group() {
        let mut collector = Collector::default();
        let t0 = Instant::now();
        collector.push(part("alice", "chat", "one"), t0);
        collector.push(part("alice", "chat", "two"), t0 + Duration::from_secs(2));
        collector.push(part("alice", "chat", "three"), t0 + Duration::from_secs(4));
        assert_eq!(collector.deadline(), Some(t0 + CEILING));

        let preparations = no_preparations();
        let mut collector = Collector::default();
        collector.push(part("alice", "chat", "one"), t0);
        let guard = preparations.begin("alice", "chat");
        collector.observe(&preparations, t0);
        drop(guard);

        let ended = t0 + CEILING + Duration::from_secs(1);
        collector.observe(&preparations, ended);
        assert_eq!(collector.deadline(), Some(ended + QUIET_WINDOW));
    }

    /// Both caps release the group at once, and a group within the character cap keeps its window.
    #[test]
    fn caps_release_the_group() {
        let mut collector = Collector::default();
        let t0 = Instant::now();
        for _ in 0..MAX_PARTS - 1 {
            assert!(collector.push(part("alice", "chat", "x"), t0).is_none());
        }
        let released = collector
            .push(part("alice", "chat", "x"), t0)
            .expect("reaching the part cap must release");
        assert_eq!(released.parts.len(), MAX_PARTS);
        assert_eq!(released.release, Release::PartCap);

        let mut collector = Collector::default();
        let half = "x".repeat(MAX_CHARS / 2 + 1);
        assert!(collector.push(part("alice", "chat", &half), t0).is_none());
        let released = collector
            .push(part("alice", "chat", &half), t0)
            .expect("exceeding the character cap must release");
        assert_eq!(released.parts.len(), 2);
        assert_eq!(released.release, Release::CharCap);

        let half = "x".repeat(MAX_CHARS / 2);
        let mut at_cap = Collector::default();
        at_cap.push(part("alice", "chat", &half), t0);
        assert!(at_cap.push(part("alice", "chat", &half), t0).is_none());
        assert!(at_cap.deadline().is_some());
    }

    #[test]
    fn groups_are_keyed_by_user_and_chat() {
        let t0 = Instant::now();
        let mut collector = Collector::default();
        collector.push(part("alice", "chat-a", "a1"), t0);
        collector.push(part("bob", "chat-a", "b1"), t0);
        collector.push(part("alice", "chat-b", "a2"), t0);
        collector.push(part("alice", "chat-a", "a3"), t0);

        // A control message's chat releases that conversation's group only.
        let released = collector.release_chat("alice", "chat-a", Release::Control);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].parts.len(), 2);
        assert_eq!(released[0].parts[0].message.content, "a1");
        assert_eq!(released[0].parts[1].message.content, "a3");
        assert_eq!(released[0].release, Release::Control);

        assert_eq!(collector.release_all().len(), 2);
        assert!(collector.release_all().is_empty());
        assert_eq!(collector.deadline(), None);
    }

    /// Await the next released message; fails rather than hanging.
    async fn released(rx: &mut mpsc::Receiver<ChannelMessage>) -> ChannelMessage {
        tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("the collector released nothing")
            .expect("the collector stopped early")
    }

    /// An intake of its own, recording into a store no other test touches, plus that store and its
    /// directory — the directory must stay bound, or the store writes to an unlinked file.
    async fn test_intake() -> (
        std::sync::Arc<dyn IntakeJournal>,
        IntakeLedgerStore,
        tempfile::TempDir,
    ) {
        let (store, dir) = crate::open_test_store!(IntakeLedgerStore, "intake_ledger");
        let intake = crate::channels::product::ledger(&store).claim(NAME, "run-test".into(), "42");
        (intake, store, dir)
    }

    #[tokio::test]
    async fn collector_hands_a_command_over_after_the_open_group() {
        let (input, input_rx) = mpsc::channel(QUEUE_CAPACITY);
        let (output, mut output_rx) = mpsc::channel(8);
        let (intake, _store, _dir) = test_intake().await;
        spawn_collector(
            input_rx,
            output,
            intake,
            no_preparations(),
            test_frame(),
            Windows::default(),
        );

        input.send(part("alice", "chat", "one")).await.unwrap();
        input.send(part("alice", "chat", "two")).await.unwrap();
        input.send(part("alice", "chat", "/clear")).await.unwrap();

        let group = released(&mut output_rx).await;
        assert_eq!(group.parts.len(), 2);
        assert!(group.content.is_empty());
        let command = released(&mut output_rx).await;
        assert_eq!(command.content, "/clear");
    }

    /// An urgent message never waits for a burst, and is the last of the parts that go out with it.
    #[tokio::test]
    async fn collector_hands_an_urgent_message_over_at_once_with_the_open_group() {
        let (output, mut output_rx) = mpsc::channel(8);
        let (intake, _store, _dir) = test_intake().await;
        let mut collector = Collector::default();

        collector.push(part("alice", "chat", "one"), Instant::now());
        collector.push(part("alice", "chat", "two"), Instant::now());
        assert!(
            collector.deadline().is_some(),
            "the open group is waiting on its window"
        );

        let mut urgent = part("alice", "chat", "now");
        urgent.urgent = true;
        assert!(absorb(&mut collector, &output, &intake, urgent).await);

        let group = output_rx
            .try_recv()
            .expect("the urgent message was handed over at once");
        let contents: Vec<&str> = group
            .parts
            .iter()
            .map(|part| part.content.as_str())
            .collect();
        assert_eq!(contents, ["one", "two", "now"]);
        assert!(group.urgent, "the envelope is urgent when a part is");
        assert_eq!(collector.deadline(), None, "nothing is left waiting");

        // With no group open, the urgent message is a one-part release, moved rather than wrapped.
        let mut solo = part("alice", "chat", "solo");
        solo.urgent = true;
        assert!(absorb(&mut collector, &output, &intake, solo).await);
        let group = output_rx
            .try_recv()
            .expect("the urgent message is handed over at once");
        assert!(group.parts.is_empty(), "a one-part release is the message");
        assert_eq!(group.content, "solo");
        assert!(group.urgent);
    }

    #[tokio::test]
    async fn collector_releases_the_intact_group_when_the_listener_goes_away() {
        let (intake, store, _dir) = test_intake().await;
        let (input, input_rx) = mpsc::channel(QUEUE_CAPACITY);
        let (output, mut output_rx) = mpsc::channel(8);
        spawn_collector(
            input_rx,
            output,
            intake.clone(),
            no_preparations(),
            test_frame(),
            Windows::default(),
        );

        let mut first = part("alice", "chat", "[Forwarded from @bob] one");
        first.forwarded = true;
        first.attachment_dirs = vec!["dir-one".to_string()];
        first.intake = vec![11];
        let mut second = part("alice", "chat", "two");
        second.attachment_dirs = vec!["dir-two".to_string()];
        second.intake = vec![12];
        for id in [11, 12] {
            intake
                .hold(&[&serde_json::json!({ "update_id": id })])
                .await
                .expect("hold");
        }
        input.send(first).await.unwrap();
        input.send(second).await.unwrap();
        drop(input);

        // The burst is released whole: the parts in send order, under the addressing the pipeline
        // routes with.
        let group = released(&mut output_rx).await;
        assert_eq!(group.parts.len(), 2);
        assert_eq!(group.parts[0].content, "[Forwarded from @bob] one");
        assert!(
            group.parts[0].forwarded,
            "the forwarded fact must ride through the collector, not just its label"
        );
        assert_eq!(group.parts[0].attachment_dirs, vec!["dir-one".to_string()]);
        assert_eq!(group.parts[1].content, "two");
        assert_eq!(group.parts[1].attachment_dirs, vec!["dir-two".to_string()]);
        assert!(group.content.is_empty());
        assert_eq!(group.user_name, "alice");
        assert_eq!(group.reply_target, "chat");
        assert_eq!(group.channel, "telegram");
        // The record entries move onto the envelope, and the hand-over takes them off there to
        // settle them.
        assert!(group.parts[0].intake.is_empty());
        assert!(group.parts[1].intake.is_empty());
        assert!(group.intake.is_empty());
        assert_eq!(
            crate::channels::compose_group_content(group.parts.clone()),
            format!(
                "[Forwarded from @bob] one{}two",
                crate::channels::GROUP_PART_SEPARATOR
            )
        );
        // The collector leaves with the listener, and the released burst is resolved in the record.
        assert!(output_rx.recv().await.is_none());
        assert!(
            crate::channels::product::ledger(&store)
                .claim(NAME, "later-run".into(), "42")
                .take_over()
                .await
                .expect("take over")
                .is_empty(),
            "the hand-over must settle the events so no later run takes them up"
        );
    }

    /// A group of a sender still being prepared is held however long its window runs, and the
    /// window then starts at the end of the preparation.
    #[test]
    fn a_group_is_held_while_its_sender_is_still_being_prepared() {
        let preparations = no_preparations();
        let mut collector = Collector::default();
        let t0 = Instant::now();
        collector.push(part("alice", "chat", "one"), t0);

        let guard = preparations.begin("alice", "chat");
        collector.observe(&preparations, t0);
        assert!(
            collector.deadline().is_none(),
            "a group whose pair is being prepared must have no deadline"
        );
        assert!(
            collector
                .release_due(t0 + Duration::from_secs(30))
                .is_empty(),
            "however long its own window has run, a held group must not be released"
        );

        // The fetch ends: the part lands in the same group, whose window runs from here.
        drop(guard);
        collector.observe(&preparations, t0 + Duration::from_secs(2));
        collector.push(part("alice", "chat", "two"), t0 + Duration::from_secs(2));
        assert_eq!(
            collector.deadline(),
            Some(t0 + Duration::from_secs(2) + EXTENDED_WINDOW)
        );
        let released = collector.release_due(t0 + Duration::from_secs(2) + EXTENDED_WINDOW);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].parts.len(), 2);
        assert_eq!(released[0].release, Release::Extended);
    }

    /// A preparation is scoped to its own pair: another sender's group in the same chat keeps its
    /// window.
    #[test]
    fn a_preparation_holds_only_the_pair_it_belongs_to() {
        let preparations = no_preparations();
        let mut collector = Collector::default();
        let t0 = Instant::now();
        collector.push(part("alice", "chat-a", "a1"), t0);
        collector.push(part("bob", "chat-a", "b1"), t0);
        let _guard = preparations.begin("bob", "chat-a");
        collector.observe(&preparations, t0);

        assert_eq!(collector.deadline(), Some(t0 + QUIET_WINDOW));
        let released = collector.release_due(t0 + QUIET_WINDOW);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].parts[0].message.user_name, "alice");

        assert!(collector.deadline().is_none());
        assert!(
            collector
                .release_due(t0 + Duration::from_secs(30))
                .is_empty()
        );
    }

    /// A clear is not a release: the mark is dropped before the part it produced is handed over, so
    /// a pass landing between takes the group as waiting.
    #[test]
    fn a_cleared_preparation_does_not_release_the_group_it_held() {
        let preparations = no_preparations();
        let mut collector = Collector::default();
        let t0 = Instant::now();
        collector.push(part("alice", "chat", "one"), t0);
        let guard = preparations.begin("alice", "chat");
        collector.observe(&preparations, t0);

        drop(guard);
        let cleared = t0 + Duration::from_secs(2);
        collector.observe(&preparations, cleared);
        assert!(
            collector.release_due(cleared).is_empty(),
            "the group must not be released before the part the preparation produced arrives"
        );
        assert_eq!(collector.deadline(), Some(cleared + QUIET_WINDOW));

        collector.push(part("alice", "chat", "two"), cleared);
        let released = collector.release_due(cleared + EXTENDED_WINDOW);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].parts.len(), 2);
        assert_eq!(released[0].release, Release::Extended);
    }

    /// The durable record of a release: who and where from the newest part, how many parts, which
    /// rule, and per part its platform time and the moment it was taken in.
    #[test]
    fn the_record_names_each_part_and_what_released_it() {
        let mut collector = Collector::default();
        let t0 = Instant::now();
        let mut first = part("alice", "chat", "one");
        first.sent_at = Some(1_700_000_000);
        let mut second = part("alice", "chat", "two");
        second.sent_at = None;
        let pushed_at = SystemTime::now();
        collector.push(first, t0);
        collector.push(second, t0 + Duration::from_secs(1));

        let at = t0 + Duration::from_secs(1) + EXTENDED_WINDOW;
        let released = collector.release_due(at);
        assert_eq!(released.len(), 1);
        assert_eq!(released[0].release, Release::Extended);

        let released_at = SystemTime::now();
        let record = released[0].record(released_at);
        assert_eq!(record.parts, 2);
        assert_eq!(record.released_by, "extended_window");
        assert_eq!(record.user_name, "alice");
        assert_eq!(record.reply_target, "chat");

        let part_times: Vec<serde_json::Value> =
            serde_json::from_str(&record.part_times).expect("part_times is JSON");
        assert_eq!(part_times.len(), 2, "one entry per part");
        assert_eq!(
            part_times[0]["sent_at"].as_str(),
            Some(
                chrono::DateTime::from_timestamp(1_700_000_000, 0)
                    .expect("a valid timestamp")
                    .to_rfc3339()
                    .as_str()
            )
        );
        assert!(part_times[1]["sent_at"].is_null());
        // Each part is recorded at its own moment, no earlier than its predecessor's.
        let taken_at = |at: usize| {
            chrono::DateTime::parse_from_rfc3339(
                part_times[at]["taken_at"]
                    .as_str()
                    .expect("taken_at is set"),
            )
            .expect("taken_at is RFC 3339")
        };
        let (pushed_at, released_at) = (
            chrono::DateTime::<chrono::Utc>::from(pushed_at),
            chrono::DateTime::<chrono::Utc>::from(released_at),
        );
        for at in 0..part_times.len() {
            assert!(
                taken_at(at) >= pushed_at && taken_at(at) <= released_at,
                "part {at} was not recorded at its own moment"
            );
        }
        assert!(
            taken_at(0) <= taken_at(1),
            "the parts must be recorded in send order"
        );
    }
}
