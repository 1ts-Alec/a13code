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
    Unknown(String),
}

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
        other => SlashCommand::Unknown(other.to_string()),
    })
}

pub fn help_text() -> &'static str {
    "/resume opens previous sessions\n/models switches across all configured models\n/model [name] switches model\n/provider is deprecated; use /models\n/btw <question> asks a side question outside context\n/cancel [job] cancels work\n/exit or /quit closes A13Code"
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
}
