use crate::provider::ToolCall;
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

pub const READ_MEMORY_TTL: Duration = Duration::from_secs(5 * 60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadRequest {
    pub path: String,
    pub start_line: Option<usize>,
    pub end_line: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ReadOutput {
    pub requested_path: String,
    pub resolved_path: PathBuf,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct ReadMemory {
    ttl: Duration,
    paths: HashMap<PathBuf, Instant>,
}

impl Default for ReadMemory {
    fn default() -> Self {
        Self::new(READ_MEMORY_TTL)
    }
}

impl ReadMemory {
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            paths: HashMap::new(),
        }
    }

    pub fn mark(&mut self, path: PathBuf) {
        self.prune();
        self.paths.insert(path, Instant::now());
    }

    pub fn allows_write_to(&mut self, cwd: &Path, path: &str) -> bool {
        self.prune();
        let resolved = resolve_path(cwd, path);
        if !resolved.exists() {
            return true;
        }
        let Ok(canonical) = fs::canonicalize(&resolved) else {
            return false;
        };
        self.paths.contains_key(&canonical)
    }

    fn prune(&mut self) {
        let ttl = self.ttl;
        self.paths.retain(|_, read_at| read_at.elapsed() <= ttl);
    }
}

pub fn read_request_from_tool_call(call: &ToolCall) -> Option<ReadRequest> {
    if call.name != "read" {
        return None;
    }
    let value = serde_json::from_str::<Value>(call.arguments.trim()).ok()?;
    let path = value
        .get("path")
        .or_else(|| value.get("file_path"))
        .and_then(Value::as_str)?
        .trim()
        .to_string();
    if path.is_empty() {
        return None;
    }
    Some(ReadRequest {
        path,
        start_line: optional_usize(&value, &["start_line", "start", "line_start"]),
        end_line: optional_usize(&value, &["end_line", "end", "line_end"]),
    })
}

pub fn run_read(cwd: &Path, request: &ReadRequest) -> Result<ReadOutput> {
    let path = resolve_path(cwd, &request.path);
    let resolved_path = fs::canonicalize(&path)
        .with_context(|| format!("failed to resolve read path `{}`", request.path))?;
    if !resolved_path.is_file() {
        bail!("read path `{}` is not a file", request.path);
    }
    let raw = fs::read_to_string(&resolved_path)
        .with_context(|| format!("failed to read `{}` as UTF-8 text", request.path))?;
    let lines = raw.lines().collect::<Vec<_>>();
    let total_lines = lines.len();
    let start_line = request.start_line.unwrap_or(1);
    let end_line = request.end_line.unwrap_or(total_lines.max(1));
    if start_line == 0 || end_line == 0 || end_line < start_line {
        bail!("invalid read line range {start_line}-{end_line}");
    }

    let selected = if total_lines == 0 || start_line > total_lines {
        String::new()
    } else {
        let start_idx = start_line - 1;
        let end_idx = end_line.min(total_lines);
        lines[start_idx..end_idx].join("\n")
    };

    Ok(ReadOutput {
        requested_path: request.path.clone(),
        resolved_path,
        start_line,
        end_line: end_line.min(total_lines.max(1)),
        total_lines,
        content: selected,
    })
}

pub fn resolve_path(cwd: &Path, path: &str) -> PathBuf {
    let path = PathBuf::from(path);
    if path.is_absolute() {
        path
    } else {
        cwd.join(path)
    }
}

pub fn read_context_text(output: &ReadOutput) -> String {
    format!(
        "Read `{}` lines {}-{} of {}.\n{}",
        output.requested_path,
        output.start_line,
        output.end_line,
        output.total_lines,
        output.content
    )
}

pub fn read_display_text(output: &ReadOutput) -> String {
    format!(
        "Read {}[{}-{}]",
        output.requested_path, output.start_line, output.end_line
    )
}

fn optional_usize(value: &Value, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|key| value.get(*key))
        .and_then(Value::as_u64)
        .map(|value| value as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        time::{Duration, Instant},
    };

    #[test]
    fn parses_read_tool_arguments() {
        let call = ToolCall {
            id: "read-1".to_string(),
            name: "read".to_string(),
            arguments: r#"{"path":"src/tui.rs","start_line":2,"end_line":4}"#.to_string(),
        };
        let request = read_request_from_tool_call(&call).unwrap();
        assert_eq!(request.path, "src/tui.rs");
        assert_eq!(request.start_line, Some(2));
        assert_eq!(request.end_line, Some(4));
    }

    #[test]
    fn read_memory_expires() {
        let dir = std::env::temp_dir().join(format!("a13code-read-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("file.txt");
        fs::write(&file, "hello").unwrap();
        let canonical = fs::canonicalize(&file).unwrap();
        let mut memory = ReadMemory::new(Duration::from_millis(10));
        memory
            .paths
            .insert(canonical, Instant::now() - Duration::from_secs(1));
        assert!(!memory.allows_write_to(&dir, "file.txt"));
        let _ = fs::remove_file(file);
        let _ = fs::remove_dir(dir);
    }
}
