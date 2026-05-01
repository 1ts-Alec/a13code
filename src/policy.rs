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
        self.classify_with_read_checker(command, session, |_| true)
    }

    pub fn classify_with_read_checker<F>(
        &self,
        command: &str,
        session: &SessionApprovals,
        mut has_fresh_read: F,
    ) -> Decision
    where
        F: FnMut(&str) -> bool,
    {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return Decision::Deny {
                reason: "empty command".to_string(),
            };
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
                match self.classify_simple(&segment, session, &mut has_fresh_read) {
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

        self.classify_simple(trimmed, session, &mut has_fresh_read)
    }

    fn classify_simple<F>(
        &self,
        command: &str,
        session: &SessionApprovals,
        has_fresh_read: &mut F,
    ) -> Decision
    where
        F: FnMut(&str) -> bool,
    {
        let pipeline_segments = match split_pipeline_segments(command) {
            Ok(segments) => segments,
            Err(reason) => return Decision::NeedsApproval { reason },
        };
        if pipeline_segments.len() > 1 {
            for segment in pipeline_segments {
                match self.classify_simple(&segment, session, has_fresh_read) {
                    Decision::Allow => {}
                    Decision::Deny { reason } => return Decision::Deny { reason },
                    Decision::NeedsApproval { reason } => {
                        return Decision::NeedsApproval {
                            reason: format!("pipeline command segment `{segment}`: {reason}"),
                        };
                    }
                }
            }
            return Decision::Allow;
        }

        let parsed = match safe_tokens(command) {
            Ok(parsed) if !parsed.tokens.is_empty() => parsed,
            Ok(_) => {
                return Decision::Deny {
                    reason: "empty command".to_string(),
                };
            }
            Err(reason) => return Decision::NeedsApproval { reason },
        };
        let tokens = parsed.tokens;
        let exe = base_command(&tokens[0]);

        if self.deny.contains(exe) {
            return Decision::Deny {
                reason: format!("`{exe}` is denied by config"),
            };
        }

        let edit = edit_analysis(&tokens, &parsed.redirection_targets);
        if edit.edits_files {
            if self.require_read_before_write {
                if edit.targets.is_empty() {
                    return Decision::Deny {
                        reason: "command may edit files, but A13Code could not determine which files to verify with the read tool".to_string(),
                    };
                }
                let missing = edit
                    .targets
                    .iter()
                    .filter(|target| !has_fresh_read(target))
                    .cloned()
                    .collect::<Vec<_>>();
                if !missing.is_empty() {
                    return Decision::Deny {
                        reason: format!(
                            "read tool must read these existing file(s) before editing: {}",
                            missing.join(", ")
                        ),
                    };
                }
            }
            let reason = if self.require_read_before_write {
                "command may edit files and fresh read-before-write checks passed"
            } else {
                "command may edit files"
            };
            if session.contains(command) {
                return Decision::Allow;
            }
            return Decision::NeedsApproval {
                reason: reason.to_string(),
            };
        }

        if session.contains(command) {
            return Decision::Allow;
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

struct ParsedTokens {
    tokens: Vec<String>,
    redirection_targets: Vec<String>,
}

fn safe_tokens(command: &str) -> Result<ParsedTokens, String> {
    let tokens = match shell_words::split(command) {
        Ok(tokens) if !tokens.is_empty() => tokens,
        _ => {
            return Err("could not parse command safely".to_string());
        }
    };

    let mut safe = Vec::new();
    let mut redirection_targets = Vec::new();
    let mut iter = tokens.into_iter().peekable();
    while let Some(token) = iter.next() {
        if is_safe_inline_redirect(&token) {
            continue;
        }
        if is_input_redirect_operator(&token) {
            return Err("input redirection requires review".to_string());
        }
        if is_output_redirect_operator(&token) {
            let Some(target) = iter.next() else {
                return Err("redirection without a target requires review".to_string());
            };
            if is_dev_null(&target) {
                continue;
            }
            redirection_targets.push(target);
            continue;
        }
        if let Some(target) = inline_output_redirect_target(&token) {
            if !is_dev_null(target) {
                redirection_targets.push(target.to_string());
            }
            continue;
        }
        if token.contains('>') || token.contains('<') {
            return Err("redirection requires review".to_string());
        }
        safe.push(token);
    }
    Ok(ParsedTokens {
        tokens: safe,
        redirection_targets,
    })
}

fn is_safe_inline_redirect(token: &str) -> bool {
    matches!(
        token,
        ">/dev/null" | "1>/dev/null" | "2>/dev/null" | "&>/dev/null"
    )
}

fn is_output_redirect_operator(token: &str) -> bool {
    matches!(token, ">" | "1>" | "2>" | "&>" | ">>" | "1>>" | "2>>")
}

fn is_input_redirect_operator(token: &str) -> bool {
    matches!(token, "<")
}

fn inline_output_redirect_target(token: &str) -> Option<&str> {
    for prefix in [">>", "1>>", "2>>", "&>", ">", "1>", "2>"] {
        if let Some(target) = token.strip_prefix(prefix) {
            if !target.is_empty() {
                return Some(target);
            }
        }
    }
    None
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

fn split_pipeline_segments(command: &str) -> Result<Vec<String>, String> {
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
                push_segment(&chars, start, idx, &mut segments)?;
                idx += 1;
                if next == Some('&') {
                    idx += 1;
                }
                start = idx;
                continue;
            }
        }
        idx += 1;
    }
    push_segment(&chars, start, chars.len(), &mut segments)?;
    Ok(segments)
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

#[derive(Debug, Default)]
struct EditAnalysis {
    edits_files: bool,
    targets: Vec<String>,
}

fn edit_analysis(tokens: &[String], redirection_targets: &[String]) -> EditAnalysis {
    let mut analysis = EditAnalysis {
        edits_files: !redirection_targets.is_empty(),
        targets: redirection_targets.to_vec(),
    };
    let exe = base_command(&tokens[0]);
    match exe {
        "rm" | "rmdir" | "chmod" | "chown" => {
            analysis.edits_files = true;
            analysis
                .targets
                .extend(path_args_after_options(&tokens[1..]));
        }
        "mv" => {
            analysis.edits_files = true;
            analysis
                .targets
                .extend(path_args_after_options(&tokens[1..]));
        }
        "cp" => {
            analysis.edits_files = true;
            if let Some(target) = path_args_after_options(&tokens[1..]).last() {
                analysis.targets.push(target.clone());
            }
        }
        "dd" => {
            analysis.edits_files = true;
            analysis.targets.extend(tokens.iter().filter_map(|token| {
                token
                    .strip_prefix("of=")
                    .filter(|target| !target.is_empty())
                    .map(str::to_string)
            }));
        }
        "tee" => {
            analysis.edits_files = true;
            analysis.targets.extend(
                path_args_after_options(&tokens[1..])
                    .into_iter()
                    .filter(|target| !is_dev_null(target)),
            );
        }
        "sed" => {
            if sed_in_place(tokens) {
                analysis.edits_files = true;
                analysis.targets.extend(sed_targets(tokens));
            }
        }
        "perl" => {
            if tokens
                .iter()
                .any(|token| token == "-pi" || token.contains('i'))
            {
                analysis.edits_files = true;
                analysis
                    .targets
                    .extend(path_args_after_options(&tokens[1..]));
            }
        }
        "python" | "python3" => {
            if python_inline_edits(tokens) {
                analysis.edits_files = true;
                analysis.targets.extend(python_inline_targets(tokens));
            }
        }
        _ => {}
    }
    analysis.targets.sort();
    analysis.targets.dedup();
    analysis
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

fn path_args_after_options(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .filter(|token| !token.starts_with('-'))
        .cloned()
        .collect()
}

fn sed_in_place(tokens: &[String]) -> bool {
    tokens
        .iter()
        .any(|token| token == "-i" || token.starts_with("-i"))
}

fn sed_targets(tokens: &[String]) -> Vec<String> {
    if !sed_in_place(tokens) {
        return Vec::new();
    }
    let mut skip_next = false;
    let mut positional = Vec::new();
    for token in tokens.iter().skip(1) {
        if skip_next {
            skip_next = false;
            continue;
        }
        if token == "-i" {
            continue;
        }
        if token == "-e" {
            skip_next = true;
            continue;
        }
        if token.starts_with("-i") || token.starts_with('-') {
            continue;
        }
        if token.is_empty() {
            continue;
        }
        positional.push(token.clone());
    }
    if positional.len() < 2 {
        return Vec::new();
    }
    let skip = if positional.len() >= 3 && positional[0].starts_with('.') {
        2
    } else {
        1
    };
    positional.into_iter().skip(skip).collect()
}

fn python_inline_targets(tokens: &[String]) -> Vec<String> {
    let Some(pos) = tokens.iter().position(|token| token == "-c") else {
        return Vec::new();
    };
    let Some(code) = tokens.get(pos + 1) else {
        return Vec::new();
    };
    let mut targets = Vec::new();
    for marker in ["open(", "Path("] {
        let mut rest = code.as_str();
        while let Some(start) = rest.find(marker) {
            rest = &rest[start + marker.len()..];
            let trimmed = rest.trim_start();
            let Some(quote) = trimmed.chars().next().filter(|c| *c == '"' || *c == '\'') else {
                continue;
            };
            let after_quote = &trimmed[quote.len_utf8()..];
            let Some(end) = after_quote.find(quote) else {
                continue;
            };
            targets.push(after_quote[..end].to_string());
            rest = &after_quote[end + quote.len_utf8()..];
        }
    }
    targets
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
        assert_eq!(
            policy().classify("sort Cargo.toml", &SessionApprovals::default()),
            Decision::Allow
        );
        assert_eq!(
            policy().classify("cd src", &SessionApprovals::default()),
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
    fn allows_safe_read_only_pipeline() {
        assert_eq!(
            policy().classify(
                r#"find . -type f -name "*.ts" -o -name "*.tsx" -o -name "*.js" -o -name "*.jsx" | head -60"#,
                &SessionApprovals::default()
            ),
            Decision::Allow
        );
        assert_eq!(
            policy().classify(
                "rg Color src | grep -i purple | head -20",
                &SessionApprovals::default()
            ),
            Decision::Allow
        );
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

    #[test]
    fn write_requires_fresh_read_for_target() {
        assert!(matches!(
            policy().classify_with_read_checker(
                "sed -i '' 's/a/b/' src/tui.rs",
                &SessionApprovals::default(),
                |_| false
            ),
            Decision::Deny { .. }
        ));
        assert!(matches!(
            policy().classify_with_read_checker(
                "sed -i '' 's/a/b/' src/tui.rs",
                &SessionApprovals::default(),
                |target| target == "src/tui.rs"
            ),
            Decision::NeedsApproval { .. }
        ));
    }

    #[test]
    fn redirection_requires_fresh_read_for_existing_target() {
        assert!(matches!(
            policy().classify_with_read_checker(
                "echo hi > src/tui.rs",
                &SessionApprovals::default(),
                |_| false
            ),
            Decision::Deny { .. }
        ));
    }
}
