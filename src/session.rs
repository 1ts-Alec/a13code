use crate::provider::ChatMessage;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{fs, path::Path};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub provider: String,
    pub model: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub kind: MessageKind,
    pub inject: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageKind {
    Chat,
    Thinking,
    Tool,
    Approval,
    Btw,
}

pub struct SessionStore {
    conn: Connection,
}

impl SessionStore {
    pub fn open(data_dir: &Path) -> Result<Self> {
        fs::create_dir_all(data_dir)
            .with_context(|| format!("failed to create {}", data_dir.display()))?;
        let conn = Connection::open(data_dir.join("a13code.sqlite3"))?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    pub fn create_session(&self, provider: &str, model: &str) -> Result<String> {
        let id = Uuid::new_v4().to_string();
        let now = Utc::now();
        self.conn.execute(
            "insert into sessions (id, title, provider, model, created_at, updated_at)
             values (?1, ?2, ?3, ?4, ?5, ?6)",
            params![id, "New session", provider, model, now, now],
        )?;
        Ok(id)
    }

    pub fn update_model(&self, session_id: &str, provider: &str, model: &str) -> Result<()> {
        self.conn.execute(
            "update sessions set provider = ?2, model = ?3, updated_at = ?4 where id = ?1",
            params![session_id, provider, model, Utc::now()],
        )?;
        Ok(())
    }

    pub fn append_message(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        kind: MessageKind,
        inject: bool,
    ) -> Result<()> {
        let now = Utc::now();
        self.conn.execute(
            "insert into messages (session_id, role, content, kind, inject, created_at)
             values (?1, ?2, ?3, ?4, ?5, ?6)",
            params![session_id, role, content, format!("{kind:?}"), inject, now],
        )?;
        if role == "user" && kind == MessageKind::Chat {
            self.maybe_title_session(session_id, content)?;
        }
        self.conn.execute(
            "update sessions set updated_at = ?2 where id = ?1",
            params![session_id, now],
        )?;
        Ok(())
    }

    pub fn replace_last_assistant(&self, session_id: &str, content: &str) -> Result<()> {
        let id: Option<i64> = self
            .conn
            .query_row(
                "select id from messages
                 where session_id = ?1 and role = 'assistant' and kind = 'Chat'
                 order by id desc limit 1",
                params![session_id],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(id) = id {
            self.conn.execute(
                "update messages set content = ?2 where id = ?1",
                params![id, content],
            )?;
        }
        Ok(())
    }

    pub fn summaries(&self) -> Result<Vec<SessionSummary>> {
        let mut stmt = self.conn.prepare(
            "select id, title, provider, model, created_at, updated_at
             from sessions order by updated_at desc",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(SessionSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                provider: row.get(2)?,
                model: row.get(3)?,
                created_at: row.get(4)?,
                updated_at: row.get(5)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    pub fn messages(&self, session_id: &str) -> Result<Vec<StoredMessage>> {
        let mut stmt = self.conn.prepare(
            "select id, role, content, kind, inject, created_at
             from messages where session_id = ?1 order by id asc",
        )?;
        let rows = stmt.query_map(params![session_id], |row| {
            let kind_text: String = row.get(3)?;
            Ok(StoredMessage {
                id: row.get(0)?,
                role: row.get(1)?,
                content: row.get(2)?,
                kind: parse_kind(&kind_text),
                inject: row.get::<_, i64>(4)? != 0,
                created_at: row.get(5)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(Into::into)
    }

    pub fn context_messages(&self, session_id: &str) -> Result<Vec<ChatMessage>> {
        Ok(self
            .messages(session_id)?
            .into_iter()
            .filter(|m| m.inject)
            .map(|m| ChatMessage {
                role: normalize_role(&m.role),
                content: m.content,
            })
            .collect())
    }

    fn migrate(&self) -> Result<()> {
        self.conn.execute_batch(
            "create table if not exists sessions (
                id text primary key,
                title text not null,
                provider text not null,
                model text not null,
                created_at text not null,
                updated_at text not null
            );
            create table if not exists messages (
                id integer primary key autoincrement,
                session_id text not null references sessions(id) on delete cascade,
                role text not null,
                content text not null,
                kind text not null,
                inject integer not null,
                created_at text not null
            );
            create index if not exists idx_messages_session_id on messages(session_id, id);",
        )?;
        Ok(())
    }

    fn maybe_title_session(&self, session_id: &str, message: &str) -> Result<()> {
        let title: String = self.conn.query_row(
            "select title from sessions where id = ?1",
            params![session_id],
            |row| row.get(0),
        )?;
        if title != "New session" {
            return Ok(());
        }
        let truncated = truncate_title(message);
        self.conn.execute(
            "update sessions set title = ?2 where id = ?1",
            params![session_id, truncated],
        )?;
        Ok(())
    }
}

fn parse_kind(kind: &str) -> MessageKind {
    match kind {
        "Thinking" => MessageKind::Thinking,
        "Tool" => MessageKind::Tool,
        "Approval" => MessageKind::Approval,
        "Btw" => MessageKind::Btw,
        _ => MessageKind::Chat,
    }
}

fn normalize_role(role: &str) -> String {
    match role {
        "tool" | "read" => "user".to_string(),
        other => other.to_string(),
    }
}

fn truncate_title(message: &str) -> String {
    let collapsed = message.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let title: String = chars.by_ref().take(64).collect();
    if chars.next().is_some() {
        format!("{title}...")
    } else if title.is_empty() {
        "Untitled session".to_string()
    } else {
        title
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_truncates() {
        let title = truncate_title("hello ".repeat(30).as_str());
        assert!(title.len() <= 67);
    }
}
