use crate::config::ShellConfig;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Decision {
    Allow,
    NeedsApproval { reason: String },
    Deny { reason: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalScope {
    Once,
    Session,
    Permanent,
}

#[derive(Debug, Default, Clone)]
pub struct SessionApprovals {
    commands: BTreeSet<String>,
}

impl SessionApprovals {
    pub fn allow(&mut self, command: &str) {
        self.commands.insert(command.to_string());
    }

    pub fn contains(&self, command: &str) -> bool {
        self.commands.contains(command)
    }
}

#[derive(Debug, Clone)]
pub struct CommandPolicy {
    allow: BTreeSet<String>,
    approval: BTreeSet<String>,
    deny: BTreeSet<String>,
    require_read_before_write: bool,
}

impl CommandPolicy {
    pub fn from_config(config: &ShellConfig) -> Self {
        Self {
            allow: config.allow_commands.iter().cloned().collect(),
            approval: config.approval_commands.iter().cloned().collect(),
            deny: config.deny_commands.iter().cloned().collect(),
            require_read_before_write: config.require_read_before_write,
        }
    }

    pub fn classify(&self, command: &str, session: &SessionApprovals) -> Decision {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return Decision::Deny {
                reason: "empty command".to_string(),
            };
        }
        if session.contains(trimmed) {
            return Decision::Allow;
        }

        if has_shell_expansion(trimmed) {
            return Decision::NeedsApproval {
                reason: "shell expansion requires review".to_string(),
            };
        }

        let segments = match split_logical_segments(trimmed) {
            Ok(segments) => segments,
            Err(reason) => return Decision::NeedsApproval { reason },
        };
        if segments.len() > 1 {
            for segment in segments {
                match self.classify_simple(&segment) {
                    Decision::Allow => {}
                    Decision::Deny { reason } => return Decision::Deny { reason },
                    Decision::NeedsApproval { reason } => {
                        return Decision::NeedsApproval {
                            reason: format!("compound command segment `{segment}`: {reason}"),
                        };
                    }
                }
            }
            return Decision::Allow;
        }

        self.classify_simple(trimmed)
    }

    fn classify_simple(&self, command: &str) -> Decision {
        let tokens = match safe_tokens(command) {
            Ok(tokens) if !tokens.is_empty() => tokens,
            Ok(_) => {
                return Decision::Deny {
                    reason: "empty command".to_string(),
                };
            }
            Err(reason) => return Decision::NeedsApproval { reason },
        };
        let exe = base_command(&tokens[0]);

        if self.deny.contains(exe) {
            return Decision::Deny {
                reason: format!("`{exe}` is denied by config"),
            };
        }

        if command_edits_files(&tokens) {
            let reason = if self.require_read_before_write {
                "command may edit files and read-before-write is enabled"
            } else {
                "command may edit files"
            };
            return Decision::NeedsApproval {
                reason: reason.to_string(),
            };
        }

        if exe == "git" && git_subcommand_needs_approval(&tokens) {
            return Decision::NeedsApproval {
                reason: "mutating git command requires approval".to_string(),
            };
        }

        if self.approval.contains(exe) {
            if is_known_read_only(exe, &tokens) {
                return Decision::Allow;
            }
            return Decision::NeedsApproval {
                reason: format!("`{exe}` is configured to require approval"),
            };
        }

        if self.allow.contains(exe) || is_known_read_only(exe, &tokens) {
            return Decision::Allow;
        }

        Decision::NeedsApproval {
            reason: format!("`{exe}` is not in the command allowlist"),
        }
    }
}

fn safe_tokens(command: &str) -> Result<Vec<String>, String> {
    let tokens = match shell_words::split(command) {
        Ok(tokens) if !tokens.is_empty() => tokens,
        _ => {
            return Err("could not parse command safely".to_string());
        }
    };

    let mut safe = Vec::new();
    let mut iter = tokens.into_iter().peekable();
    while let Some(token) = iter.next() {
        if is_safe_inline_redirect(&token) {
            continue;
        }
        if is_redirect_operator(&token) {
            let Some(target) = iter.next() else {
                return Err("redirection without a target requires review".to_string());
            };
            if is_dev_null(&target) {
                continue;
            }
            return Err("output redirection to files requires approval".to_string());
        }
        if token.contains('>') || token.contains('<') {
            return Err("redirection requires review".to_string());
        }
        safe.push(token);
    }
    Ok(safe)
}

fn is_safe_inline_redirect(token: &str) -> bool {
    matches!(
        token,
        ">/dev/null" | "1>/dev/null" | "2>/dev/null" | "&>/dev/null"
    )
}

fn is_redirect_operator(token: &str) -> bool {
    matches!(token, ">" | "1>" | "2>" | "&>" | ">>" | "1>>" | "2>>" | "<")
}

fn is_dev_null(token: &str) -> bool {
    token == "/dev/null" || token == "NUL"
}

fn split_logical_segments(command: &str) -> Result<Vec<String>, String> {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    let chars = command.chars().collect::<Vec<_>>();
    let mut segments = Vec::new();
    let mut start = 0;
    let mut idx = 0;
    while idx < chars.len() {
        let c = chars[idx];
        if escaped {
            escaped = false;
            idx += 1;
            continue;
        }
        if c == '\\' {
            escaped = true;
            idx += 1;
            continue;
        }
        if c == '\'' && !double {
            single = !single;
            idx += 1;
            continue;
        }
        if c == '"' && !single {
            double = !double;
            idx += 1;
            continue;
        }
        if !single && !double {
            let next = chars.get(idx + 1).copied();
            if c == '|' && next != Some('|') {
                return Err("pipes require review".to_string());
            }
            if c == '&' && next == Some('&') {
                push_segment(&chars, start, idx, &mut segments)?;
                idx += 2;
                start = idx;
                continue;
            }
            if c == '|' && next == Some('|') {
                push_segment(&chars, start, idx, &mut segments)?;
                idx += 2;
                start = idx;
                continue;
            }
            if c == ';' {
                push_segment(&chars, start, idx, &mut segments)?;
                idx += 1;
                start = idx;
                continue;
            }
        }
        idx += 1;
    }
    push_segment(&chars, start, chars.len(), &mut segments)?;
    Ok(segments)
}

fn push_segment(
    chars: &[char],
    start: usize,
    end: usize,
    segments: &mut Vec<String>,
) -> Result<(), String> {
    let segment = chars[start..end].iter().collect::<String>();
    let segment = segment.trim();
    if segment.is_empty() {
        return Err("empty compound command segment".to_string());
    }
    segments.push(segment.to_string());
    Ok(())
}

fn has_shell_expansion(command: &str) -> bool {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    let chars = command.chars().collect::<Vec<_>>();
    let mut idx = 0;
    while idx < chars.len() {
        let c = chars[idx];
        if escaped {
            escaped = false;
            idx += 1;
            continue;
        }
        if c == '\\' {
            escaped = true;
            idx += 1;
            continue;
        }
        if c == '\'' && !double {
            single = !single;
            idx += 1;
            continue;
        }
        if c == '"' && !single {
            double = !double;
            idx += 1;
            continue;
        }
        if !single && !double {
            let next = chars.get(idx + 1).copied();
            if c == '`' || (c == '$' && next == Some('(')) {
                return true;
            }
        }
        idx += 1;
    }
    false
}

fn base_command(command: &str) -> &str {
    command.rsplit(['/', '\\']).next().unwrap_or(command)
}

fn command_edits_files(tokens: &[String]) -> bool {
    let exe = base_command(&tokens[0]);
    match exe {
        "rm" | "rmdir" | "mv" | "cp" | "chmod" | "chown" | "dd" | "tee" => true,
        "sed" => tokens
            .iter()
            .any(|token| token == "-i" || token.starts_with("-i")),
        "perl" => tokens
            .iter()
            .any(|token| token == "-pi" || token.contains('i')),
        "python" | "python3" => python_inline_edits(tokens),
        _ => false,
    }
}

fn python_inline_edits(tokens: &[String]) -> bool {
    let Some(pos) = tokens.iter().position(|token| token == "-c") else {
        return true;
    };
    let Some(code) = tokens.get(pos + 1) else {
        return true;
    };
    let code = code.to_ascii_lowercase();
    [
        ".write(",
        "write_text(",
        "write_bytes(",
        "unlink(",
        "remove(",
        "rename(",
        "replace(",
        "rmtree(",
        "shutil.",
        "os.mkdir",
        "mkdir(",
        "open(",
        "pathlib",
    ]
    .iter()
    .any(|needle| code.contains(needle))
}

fn git_subcommand_needs_approval(tokens: &[String]) -> bool {
    let Some(sub) = tokens.get(1).map(|s| s.as_str()) else {
        return false;
    };
    matches!(
        sub,
        "add"
            | "am"
            | "apply"
            | "bisect"
            | "branch"
            | "checkout"
            | "clean"
            | "commit"
            | "merge"
            | "mv"
            | "pull"
            | "push"
            | "rebase"
            | "reset"
            | "restore"
            | "revert"
            | "rm"
            | "stash"
            | "switch"
            | "tag"
    )
}

fn is_known_read_only(exe: &str, tokens: &[String]) -> bool {
    match exe {
        "echo" => true,
        "git" => tokens.get(1).is_some_and(|sub| {
            matches!(
                sub.as_str(),
                "status" | "diff" | "log" | "show" | "branch" | "rev-parse" | "ls-files"
            )
        }),
        "sed" => !tokens
            .iter()
            .any(|token| token == "-i" || token.starts_with("-i")),
        "python" | "python3" => !python_inline_edits(tokens),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ShellConfig;

    fn policy() -> CommandPolicy {
        CommandPolicy::from_config(&ShellConfig::default())
    }

    #[test]
    fn allows_simple_read_commands() {
        assert_eq!(
            policy().classify("rg hello src", &SessionApprovals::default()),
            Decision::Allow
        );
    }

    #[test]
    fn approval_for_rm() {
        assert!(matches!(
            policy().classify("rm src/main.rs", &SessionApprovals::default()),
            Decision::NeedsApproval { .. }
        ));
    }

    #[test]
    fn approval_for_redirects() {
        assert!(matches!(
            policy().classify("echo hi > file.txt", &SessionApprovals::default()),
            Decision::NeedsApproval { .. }
        ));
    }

    #[test]
    fn allows_read_only_compound_command() {
        assert_eq!(
            policy().classify(
                "cat Cargo.toml && echo \"---\" && ls -R src && echo \"---\" && git log --oneline -5 2>/dev/null || echo \"No git history available\"",
                &SessionApprovals::default()
            ),
            Decision::Allow
        );
    }

    #[test]
    fn compound_write_still_needs_approval() {
        assert!(matches!(
            policy().classify(
                "cat Cargo.toml && echo hi > generated.txt",
                &SessionApprovals::default()
            ),
            Decision::NeedsApproval { .. }
        ));
    }

    #[test]
    fn pipes_still_need_approval() {
        assert!(matches!(
            policy().classify("cat Cargo.toml | sh", &SessionApprovals::default()),
            Decision::NeedsApproval { .. }
        ));
    }

    #[test]
    fn python_validation_can_pass() {
        assert_eq!(
            policy().classify(
                "python3 -c 'import json; json.loads(\"{}\")'",
                &SessionApprovals::default()
            ),
            Decision::Allow
        );
    }

    #[test]
    fn python_write_needs_approval() {
        assert!(matches!(
            policy().classify(
                "python3 -c 'open(\"x\", \"w\").write(\"hi\")'",
                &SessionApprovals::default()
            ),
            Decision::NeedsApproval { .. }
        ));
    }
}
