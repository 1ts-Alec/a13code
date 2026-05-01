#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommand {
    Resume,
    Btw(String),
    Exit,
    Quit,
    Model(Option<String>),
    Models,
    Provider(Option<String>),
    Cancel(Option<String>),
    Help,
    New,
    Unknown(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandInfo {
    pub name: &'static str,
    pub description: &'static str,
    pub takes_argument: bool,
}

pub const COMMANDS: &[CommandInfo] = &[
    CommandInfo {
        name: "/btw",
        description: "Ask a side question outside main context",
        takes_argument: true,
    },
    CommandInfo {
        name: "/cancel",
        description: "Cancel model stream or a running shell job",
        takes_argument: true,
    },
    CommandInfo {
        name: "/exit",
        description: "Close A13Code",
        takes_argument: false,
    },
    CommandInfo {
        name: "/help",
        description: "Show available commands",
        takes_argument: false,
    },
    CommandInfo {
        name: "/model",
        description: "Switch model, or open model selector",
        takes_argument: true,
    },
    CommandInfo {
        name: "/models",
        description: "Open all models grouped by provider",
        takes_argument: false,
    },
    CommandInfo {
        name: "/new",
        description: "Return to home and start fresh",
        takes_argument: false,
    },
    CommandInfo {
        name: "/provider",
        description: "Deprecated alias; use /models",
        takes_argument: true,
    },
    CommandInfo {
        name: "/quit",
        description: "Close A13Code",
        takes_argument: false,
    },
    CommandInfo {
        name: "/resume",
        description: "Open previous sessions",
        takes_argument: false,
    },
];

pub fn parse_slash(input: &str) -> Option<SlashCommand> {
    let trimmed = input.trim();
    if !trimmed.starts_with('/') {
        return None;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let command = parts.next().unwrap_or_default();
    let rest = parts.next().map(str::trim).filter(|s| !s.is_empty());
    Some(match command {
        "/resume" => SlashCommand::Resume,
        "/btw" => SlashCommand::Btw(rest.unwrap_or_default().to_string()),
        "/exit" => SlashCommand::Exit,
        "/quit" => SlashCommand::Quit,
        "/model" => SlashCommand::Model(rest.map(str::to_string)),
        "/models" => SlashCommand::Models,
        "/provider" => SlashCommand::Provider(rest.map(str::to_string)),
        "/cancel" => SlashCommand::Cancel(rest.map(str::to_string)),
        "/help" => SlashCommand::Help,
        "/new" => SlashCommand::New,
        other => SlashCommand::Unknown(other.to_string()),
    })
}

pub fn command_suggestions(prefix: &str) -> Vec<CommandInfo> {
    COMMANDS
        .iter()
        .copied()
        .filter(|command| command.name.starts_with(prefix))
        .collect()
}

pub fn command_info(name: &str) -> Option<CommandInfo> {
    COMMANDS
        .iter()
        .copied()
        .find(|command| command.name == name)
}

pub fn help_text() -> &'static str {
    "/resume opens previous sessions\n/models switches across all configured models\n/model [name] switches model\n/provider is deprecated; use /models\n/btw <question> asks a side question outside context\n/cancel [job] cancels work\n/new starts a fresh session\n/exit or /quit closes A13Code"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_command_only_at_start() {
        assert_eq!(
            parse_slash("/model gpt").unwrap(),
            SlashCommand::Model(Some("gpt".into()))
        );
        assert!(parse_slash("hello /model gpt").is_none());
    }

    #[test]
    fn parses_new_command() {
        assert_eq!(parse_slash("/new").unwrap(), SlashCommand::New);
    }

    #[test]
    fn suggests_by_prefix() {
        let suggestions = command_suggestions("/mo");
        assert_eq!(
            suggestions.iter().map(|item| item.name).collect::<Vec<_>>(),
            vec!["/model", "/models"]
        );
    }
}
