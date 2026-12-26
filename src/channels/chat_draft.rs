//! Persisted composer draft + pending reply-to state for the chat message box. There is exactly one
//! draft, not one per workspace. Each write serializes the whole draft under the one mutex, so a
//! late write cannot clobber newer data nor the exit flush; the GUI debounces.

use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};

use serde::{Deserialize, Serialize};

use crate::util::UnwrapPoison;

const DRAFT_FILE_NAME: &str = "chat-draft.json";

/// The persisted composer draft; loads fail open, discarding anything unusable.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct ChatDraft {
    #[serde(default)]
    pub(crate) text: String,
    /// The row id being replied to; an old draft holding a reply object fails to deserialize and
    /// resets to no draft.
    pub(crate) reply: Option<i64>,
}

impl ChatDraft {
    #[must_use]
    fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && self.reply.is_none()
    }
}

/// The shared composer-draft store; `path: None` marks it disabled, so every operation no-ops.
pub(crate) struct DraftStore {
    path: Option<PathBuf>,
    draft: Mutex<ChatDraft>,
}

impl DraftStore {
    #[must_use]
    fn file_path() -> Option<PathBuf> {
        crate::config::default_config_dir()
            .ok()
            .map(|dir| dir.join(DRAFT_FILE_NAME))
    }

    /// Missing or corrupt file → no draft; a file yielding no draft is removed.
    fn load(path: Option<PathBuf>) -> Self {
        let draft: ChatDraft = path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();
        if draft.is_empty()
            && let Some(p) = &path
        {
            let _ = std::fs::remove_file(p);
        }
        Self {
            path,
            draft: Mutex::new(draft),
        }
    }

    #[must_use]
    pub(crate) fn global() -> &'static Arc<DraftStore> {
        static GLOBAL: LazyLock<Arc<DraftStore>> =
            LazyLock::new(|| Arc::new(DraftStore::load(DraftStore::file_path())));
        &GLOBAL
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn at(path: Option<PathBuf>) -> Arc<DraftStore> {
        Arc::new(DraftStore::load(path))
    }

    pub(crate) fn set(&self, text: String, reply: Option<i64>) {
        if self.path.is_none() {
            return;
        }
        *self.draft.lock().unwrap_poison() = ChatDraft { text, reply };
    }

    pub(crate) fn remove(&self) {
        self.set(String::new(), None);
    }

    #[must_use]
    pub(crate) fn get(&self) -> ChatDraft {
        if self.path.is_none() {
            return ChatDraft::default();
        }
        self.draft.lock().unwrap_poison().clone()
    }

    /// Write to disk (compact JSON, atomic tmp+rename); an empty draft removes the file.
    pub(crate) fn persist(&self) {
        let Some(path) = &self.path else {
            return;
        };
        // Held across the write: concurrent persists must not interleave on the shared tmp path.
        let draft = self.draft.lock().unwrap_poison();
        if draft.is_empty() {
            let _ = std::fs::remove_file(path);
            return;
        }
        if let Ok(json) = serde_json::to_string(&*draft) {
            let _ = crate::util::write_json_record(path, &json);
        }
    }

    /// Spawn the write on the blocking pool; no-op without a runtime.
    pub(crate) fn persist_async(self: Arc<Self>) {
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn_blocking(move || self.persist());
        }
    }
}

/// Flush the global draft synchronously (exit paths).
pub(crate) fn flush_global() {
    DraftStore::global().persist();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store() -> (tempfile::TempDir, Arc<DraftStore>) {
        let dir = tempfile::tempdir().unwrap();
        let store = DraftStore::at(Some(dir.path().join(DRAFT_FILE_NAME)));
        (dir, store)
    }

    #[test]
    fn legacy_per_workspace_file_loads_as_no_draft_and_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DRAFT_FILE_NAME);
        std::fs::write(&path, r#"{"admin":{"ws1":{"text":"old","reply":null}}}"#).unwrap();
        let store = DraftStore::at(Some(path.clone()));
        assert!(store.get().is_empty());
        assert!(
            !path.exists(),
            "the old per-workspace entry must not linger"
        );
    }

    #[test]
    fn an_empty_draft_clears_the_stored_one_and_removes_the_file() {
        let (dir, store) = temp_store();
        let path = dir.path().join(DRAFT_FILE_NAME);
        store.set("hello".to_string(), None);
        store.persist();
        assert!(path.exists());
        // Blank text is no draft: setting it clears what was stored.
        store.set("   ".to_string(), None);
        assert!(store.get().is_empty());
        store.remove();
        store.persist();
        assert!(!path.exists());
    }

    #[test]
    fn a_reply_without_text_is_a_draft() {
        let (dir, store) = temp_store();
        let path = dir.path().join(DRAFT_FILE_NAME);
        store.set(String::new(), Some(7));
        store.persist();
        assert!(path.exists());
        assert_eq!(DraftStore::at(Some(path)).get().reply, Some(7));
    }

    #[test]
    fn an_old_reply_reference_draft_resets_to_default_and_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(DRAFT_FILE_NAME);
        std::fs::write(
            &path,
            r#"{"text":"hello","reply":{"author":"Assistant","snippet":"snippet"}}"#,
        )
        .unwrap();
        let store = DraftStore::at(Some(path.clone()));
        assert!(store.get().is_empty());
        assert!(!path.exists(), "the incompatible draft must not linger");
    }
}
