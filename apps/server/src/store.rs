//! Actor-isolated SQLite persistence for Web UI conversations and non-secret studio settings.
//!
//! Because [`rusqlite::Connection`] is synchronous and `!Sync`, all SQLite I/O runs on a single
//! dedicated OS thread (`qwen4-sqlite`) accessed via bounded [`tokio::sync::mpsc`] channels —
//! never blocking Tokio async workers and never wrapping a connection in a `Mutex`.
#![allow(clippy::disallowed_methods)]

use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

/// Maximum number of conversations returned in a single list query.
const MAX_LIST_CONVERSATIONS: i64 = 200;
/// Maximum serialized byte size of a conversation's message array (4 MiB).
pub const MAX_MESSAGES_JSON_BYTES: usize = 4 * 1024 * 1024;
/// Maximum serialized byte size of studio settings JSON (64 KiB).
pub const MAX_SETTINGS_JSON_BYTES: usize = 64 * 1024;
/// Bounded actor request queue depth.
const STORE_QUEUE_CAPACITY: usize = 64;

/// Persisted conversation record matching the Web Studio's `Conversation` JSON schema.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct StoredConversation {
    /// Stable conversation identifier (`^[A-Za-z0-9_-]{1,64}$`).
    pub id: String,
    /// Human-readable sidebar title.
    pub title: String,
    /// Virtual model alias (`qwen4-instant`, `qwen4-35b-a3b`, `qwen4-reasoner`).
    pub model: String,
    /// Active protocol mode (`anthropic`, `chat`, `responses`).
    pub api_mode: String,
    /// Ordered chat messages (stored atomically as JSON array).
    pub messages: Vec<Value>,
    /// Optional pinned `/v1/state/fork` or `previous_response_id` handle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_state_id: Option<String>,
    /// Number of messages already encoded in `active_state_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_encoded_message_count: Option<usize>,
    /// Last updated timestamp in UNIX milliseconds.
    pub updated_at: i64,
}

enum StoreCmd {
    ListConversations {
        reply: oneshot::Sender<Result<Vec<StoredConversation>>>,
    },
    UpsertConversation {
        conv: StoredConversation,
        reply: oneshot::Sender<Result<()>>,
    },
    DeleteConversation {
        id: String,
        reply: oneshot::Sender<Result<bool>>,
    },
    GetSettings {
        reply: oneshot::Sender<Result<Option<Value>>>,
    },
    PutSettings {
        value: Value,
        reply: oneshot::Sender<Result<()>>,
    },
    CountConversations {
        reply: oneshot::Sender<Result<usize>>,
    },
}

/// Cloneable async handle to the dedicated SQLite persistence actor thread.
#[derive(Debug, Clone)]
pub struct ConversationStore {
    tx: mpsc::Sender<StoreCmd>,
    db_path: Option<PathBuf>,
}

/// Resolves the default on-disk SQLite database path:
/// - `$QWEN4_DATA_DIR/studio.db` when `QWEN4_DATA_DIR` is set
/// - macOS: `~/Library/Application Support/qwen4-rs/studio.db`
/// - Linux/other: `$XDG_DATA_HOME/qwen4-rs/studio.db` or `~/.local/share/qwen4-rs/studio.db`
#[must_use]
pub fn default_db_path() -> PathBuf {
    if let Ok(dir) = std::env::var("QWEN4_DATA_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir.trim()).join("studio.db");
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("qwen4-rs")
                .join("studio.db");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("qwen4-rs").join("studio.db");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("qwen4-rs")
            .join("studio.db");
    }
    PathBuf::from(".qwen4-studio.db")
}

impl ConversationStore {
    /// Opens (or creates) an on-disk SQLite database at `path` on a dedicated actor thread.
    ///
    /// # Errors
    ///
    /// Returns an error if the parent directory cannot be created, SQLite fails to open/migrate,
    /// or the background actor thread cannot be spawned.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db_path = path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create SQLite data dir {}", parent.display())
            })?;
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("failed to open SQLite database {}", db_path.display()))?;
        init_schema(&conn)?;
        Self::spawn_actor(conn, Some(db_path))
    }

    /// Opens an ephemeral in-memory SQLite store (for unit & integration tests).
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite initialization or thread spawn fails.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite")?;
        init_schema(&conn)?;
        Self::spawn_actor(conn, None)
    }

    fn spawn_actor(conn: Connection, db_path: Option<PathBuf>) -> Result<Self> {
        let (tx, mut rx) = mpsc::channel::<StoreCmd>(STORE_QUEUE_CAPACITY);
        thread::Builder::new()
            .name("qwen4-sqlite".to_owned())
            .spawn(move || {
                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        StoreCmd::ListConversations { reply } => {
                            let _ = reply.send(db_list_conversations(&conn));
                        }
                        StoreCmd::UpsertConversation { conv, reply } => {
                            let _ = reply.send(db_upsert_conversation(&conn, &conv));
                        }
                        StoreCmd::DeleteConversation { id, reply } => {
                            let _ = reply.send(db_delete_conversation(&conn, &id));
                        }
                        StoreCmd::GetSettings { reply } => {
                            let _ = reply.send(db_get_settings(&conn));
                        }
                        StoreCmd::PutSettings { value, reply } => {
                            let _ = reply.send(db_put_settings(&conn, &value));
                        }
                        StoreCmd::CountConversations { reply } => {
                            let _ = reply.send(db_count_conversations(&conn));
                        }
                    }
                }
            })
            .context("failed to spawn qwen4-sqlite actor thread")?;
        Ok(Self { tx, db_path })
    }

    /// Returns the backing database file path (`None` for in-memory test stores).
    #[must_use]
    pub fn db_path(&self) -> Option<&Path> {
        self.db_path.as_deref()
    }

    /// Lists up to 200 conversations ordered by `updated_at DESC`.
    ///
    /// # Errors
    ///
    /// Returns an error if the store actor has exited or SQLite returns an error.
    pub async fn list_conversations(&self) -> Result<Vec<StoredConversation>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::ListConversations { reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Inserts or replaces a conversation atomically.
    ///
    /// # Errors
    ///
    /// Returns an error if serialization or SQLite persistence fails.
    pub async fn upsert_conversation(&self, conv: StoredConversation) -> Result<()> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::UpsertConversation { conv, reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Deletes a conversation by `id`, returning `true` if a row was removed.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite delete fails.
    pub async fn delete_conversation(&self, id: String) -> Result<bool> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::DeleteConversation { id, reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Loads persisted non-secret Web Studio settings JSON, if present.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite query or JSON decode fails.
    pub async fn get_settings(&self) -> Result<Option<Value>> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::GetSettings { reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Persists non-secret Web Studio settings JSON (explicitly stripping any `apiKey` field).
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite write fails.
    pub async fn put_settings(&self, mut value: Value) -> Result<()> {
        // Never persist API keys to disk in plaintext.
        if let Some(obj) = value.as_object_mut() {
            obj.remove("apiKey");
            obj.remove("api_key");
        }
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::PutSettings { value, reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }

    /// Counts stored conversations.
    ///
    /// # Errors
    ///
    /// Returns an error if SQLite query fails.
    pub async fn count_conversations(&self) -> Result<usize> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(StoreCmd::CountConversations { reply: tx })
            .await
            .context("SQLite store actor unavailable")?;
        rx.await.context("SQLite store actor dropped reply")?
    }
}

/// Synchronously counts conversations in an existing SQLite file (used by `qwen4 doctor`).
#[must_use]
pub fn inspect_saved_conversation_count(path: &Path) -> Option<usize> {
    if !path.is_file() {
        return None;
    }
    let conn = Connection::open(path).ok()?;
    db_count_conversations(&conn).ok()
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;

         CREATE TABLE IF NOT EXISTS conversations (
             id TEXT PRIMARY KEY,
             title TEXT NOT NULL,
             model TEXT NOT NULL,
             api_mode TEXT NOT NULL,
             active_state_id TEXT,
             state_encoded_message_count INTEGER,
             messages_json TEXT NOT NULL,
             updated_at INTEGER NOT NULL,
             created_at INTEGER NOT NULL
         );

         CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
             ON conversations (updated_at DESC);

         CREATE TABLE IF NOT EXISTS studio_settings (
             key TEXT PRIMARY KEY,
             value_json TEXT NOT NULL,
             updated_at INTEGER NOT NULL
         );",
    )
    .context("failed to initialize SQLite schema")?;
    Ok(())
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn db_list_conversations(conn: &Connection) -> Result<Vec<StoredConversation>> {
    let mut stmt = conn.prepare(
        "SELECT id, title, model, api_mode, active_state_id, state_encoded_message_count, \
         messages_json, updated_at FROM conversations ORDER BY updated_at DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![MAX_LIST_CONVERSATIONS], |row| {
        let messages_raw: String = row.get(6)?;
        let count_i64: Option<i64> = row.get(5)?;
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, String>(2)?,
            row.get::<_, String>(3)?,
            row.get::<_, Option<String>>(4)?,
            count_i64.and_then(|n| usize::try_from(n).ok()),
            messages_raw,
            row.get::<_, i64>(7)?,
        ))
    })?;

    let mut out = Vec::new();
    for item in rows {
        let (
            id,
            title,
            model,
            api_mode,
            active_state_id,
            state_encoded_message_count,
            messages_raw,
            updated_at,
        ) = item?;
        let messages: Vec<Value> = serde_json::from_str(&messages_raw).unwrap_or_default();
        out.push(StoredConversation {
            id,
            title,
            model,
            api_mode,
            messages,
            active_state_id,
            state_encoded_message_count,
            updated_at,
        });
    }
    Ok(out)
}

fn db_upsert_conversation(conn: &Connection, conv: &StoredConversation) -> Result<()> {
    let messages_json = serde_json::to_string(&conv.messages)
        .context("failed to serialize conversation messages")?;
    let count_i64 = conv
        .state_encoded_message_count
        .and_then(|n| i64::try_from(n).ok());
    let now = now_millis();
    let updated_at = if conv.updated_at > 0 {
        conv.updated_at
    } else {
        now
    };

    conn.execute(
        "INSERT INTO conversations (
             id, title, model, api_mode, active_state_id, state_encoded_message_count,
             messages_json, updated_at, created_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
         ON CONFLICT(id) DO UPDATE SET
             title = excluded.title,
             model = excluded.model,
             api_mode = excluded.api_mode,
             active_state_id = excluded.active_state_id,
             state_encoded_message_count = excluded.state_encoded_message_count,
             messages_json = excluded.messages_json,
             updated_at = excluded.updated_at",
        params![
            conv.id,
            conv.title,
            conv.model,
            conv.api_mode,
            conv.active_state_id,
            count_i64,
            messages_json,
            updated_at,
            now
        ],
    )?;
    Ok(())
}

fn db_delete_conversation(conn: &Connection, id: &str) -> Result<bool> {
    let affected = conn.execute("DELETE FROM conversations WHERE id = ?1", params![id])?;
    Ok(affected > 0)
}

fn db_get_settings(conn: &Connection) -> Result<Option<Value>> {
    let raw: Option<String> = conn
        .query_row(
            "SELECT value_json FROM studio_settings WHERE key = 'default'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    match raw {
        Some(s) => Ok(Some(
            serde_json::from_str(&s).context("failed to parse stored studio settings JSON")?,
        )),
        None => Ok(None),
    }
}

fn db_put_settings(conn: &Connection, value: &Value) -> Result<()> {
    let json_str = serde_json::to_string(value).context("failed to serialize studio settings")?;
    let now = now_millis();
    conn.execute(
        "INSERT INTO studio_settings (key, value_json, updated_at)
         VALUES ('default', ?1, ?2)
         ON CONFLICT(key) DO UPDATE SET
             value_json = excluded.value_json,
             updated_at = excluded.updated_at",
        params![json_str, now],
    )?;
    Ok(())
}

fn db_count_conversations(conn: &Connection) -> Result<usize> {
    let count: i64 = conn.query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))?;
    Ok(usize::try_from(count).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ConversationStore, StoredConversation};

    #[tokio::test]
    async fn test_should_persist_list_update_and_delete_conversations_and_strip_api_key() {
        let store = match ConversationStore::open_in_memory() {
            Ok(s) => s,
            Err(err) => panic!("failed opening in-memory sqlite: {err}"),
        };

        let c1 = StoredConversation {
            id: "conv_1".to_owned(),
            title: "First chat".to_owned(),
            model: "qwen4-instant".to_owned(),
            api_mode: "anthropic".to_owned(),
            messages: vec![json!({ "id": "m1", "role": "user", "content": "hi" })],
            active_state_id: None,
            state_encoded_message_count: None,
            updated_at: 1000,
        };
        let c2 = StoredConversation {
            id: "conv_2".to_owned(),
            title: "Second chat".to_owned(),
            model: "qwen4-reasoner".to_owned(),
            api_mode: "chat".to_owned(),
            messages: vec![],
            active_state_id: Some("st_123".to_owned()),
            state_encoded_message_count: Some(2),
            updated_at: 2000,
        };

        assert!(store.upsert_conversation(c1).await.is_ok());
        assert!(store.upsert_conversation(c2).await.is_ok());

        let list = store.list_conversations().await;
        assert!(list.is_ok());
        if let Ok(items) = list {
            assert_eq!(items.len(), 2);
            assert_eq!(items.first().map(|c| c.id.as_str()), Some("conv_2"));
            assert_eq!(items.get(1).map(|c| c.id.as_str()), Some("conv_1"));
        }

        // Settings must strip apiKey before persisting.
        assert!(
            store
                .put_settings(json!({ "maxTokens": 8192, "apiKey": "secret-should-strip" }))
                .await
                .is_ok()
        );
        let settings = store.get_settings().await;
        assert!(settings.is_ok());
        if let Ok(Some(val)) = settings {
            assert_eq!(val.get("maxTokens").and_then(|v| v.as_u64()), Some(8192));
            assert!(val.get("apiKey").is_none());
        }

        assert!(matches!(
            store.delete_conversation("conv_1".to_owned()).await,
            Ok(true)
        ));
        assert!(matches!(store.count_conversations().await, Ok(1)));
    }
}
