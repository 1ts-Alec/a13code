use crate::config::{Config, ProviderConfig, ProviderType};
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
struct ToolDefinition {
    name: &'static str,
    description: &'static str,
    parameters: Value,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Content(String),
    Thinking(String),
    ToolCall(ToolCall),
    Done,
    Error(String),
}

#[derive(Clone)]
pub struct ProviderClient {
    client: reqwest::Client,
}

impl ProviderClient {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }

    pub async fn stream(
        &self,
        config: &Config,
        provider_id: &str,
        model_key: &str,
        messages: &[ChatMessage],
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Result<()> {
        let provider = config
            .providers
            .get(provider_id)
            .with_context(|| format!("provider `{provider_id}` is not configured"))?;
        let model = provider.models.get(model_key).with_context(|| {
            format!("model `{model_key}` is not configured for `{provider_id}`")
        })?;
        let endpoint = endpoint_for(provider);
        let request = self
            .client
            .post(&endpoint)
            .headers(headers_for(provider)?)
            .json(&payload_for(
                provider.provider_type,
                &model.id,
                messages,
                &tool_definitions(),
            ));

        let response = request.send().await?;
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            bail!("provider returned {status}: {body}");
        }

        match provider.provider_type {
            ProviderType::OllamaCompatible => {
                read_json_lines(response, provider.provider_type, tx).await
            }
            _ => read_sse(response, provider.provider_type, tx).await,
        }
    }
}

impl Default for ProviderClient {
    fn default() -> Self {
        Self::new()
    }
}

fn endpoint_for(provider: &ProviderConfig) -> String {
    let base = provider.base_url.trim_end_matches('/');
    let suffix = match provider.provider_type {
        ProviderType::OpenaiCompatible => "/chat/completions",
        ProviderType::OpenaiResponses => "/responses",
        ProviderType::AnthropicCompatible => "/messages",
        ProviderType::OllamaCompatible => "/api/chat",
    };
    format!("{base}{suffix}")
}

fn headers_for(provider: &ProviderConfig) -> Result<reqwest::header::HeaderMap> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    if let Some(api_key) = Config::api_key_for(provider) {
        match provider.provider_type {
            ProviderType::AnthropicCompatible => {
                headers.insert("x-api-key", api_key.parse()?);
                headers.insert("anthropic-version", "2023-06-01".parse()?);
            }
            _ => {
                headers.insert(
                    reqwest::header::AUTHORIZATION,
                    format!("Bearer {api_key}").parse()?,
                );
            }
        }
    }
    for (key, value) in &provider.headers {
        headers.insert(
            reqwest::header::HeaderName::from_bytes(key.as_bytes())?,
            value.parse()?,
        );
    }
    Ok(headers)
}

fn payload_for(
    provider_type: ProviderType,
    model: &str,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
) -> Value {
    match provider_type {
        ProviderType::OpenaiCompatible => json!({
            "model": model,
            "stream": true,
            "messages": messages,
            "tools": openai_tool_payload(tools),
            "tool_choice": "auto",
        }),
        ProviderType::OpenaiResponses => json!({
            "model": model,
            "stream": true,
            "input": messages,
            "tools": responses_tool_payload(tools),
            "tool_choice": "auto",
        }),
        ProviderType::AnthropicCompatible => {
            let system = messages
                .iter()
                .filter(|m| m.role == "system")
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>()
                .join("\n\n");
            let anthropic_messages = messages
                .iter()
                .filter(|m| m.role != "system")
                .map(|m| {
                    json!({
                        "role": if m.role == "assistant" { "assistant" } else { "user" },
                        "content": m.content,
                    })
                })
                .collect::<Vec<_>>();
            let mut payload = json!({
                "model": model,
                "max_tokens": 4096,
                "stream": true,
                "messages": anthropic_messages,
                "tools": anthropic_tool_payload(tools),
                "tool_choice": { "type": "auto" },
            });
            if !system.is_empty() {
                payload["system"] = Value::String(system);
            }
            payload
        }
        ProviderType::OllamaCompatible => json!({
            "model": model,
            "stream": true,
            "messages": messages,
            "tools": openai_tool_payload(tools),
        }),
    }
}

fn tool_definitions() -> Vec<ToolDefinition> {
    vec![
        ToolDefinition {
            name: "bash",
            description: "Run one shell command in the user's current workspace when command output is needed. The command will be reviewed by A13Code's shell policy before execution.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to run."
                    },
                    "reason": {
                        "type": "string",
                        "description": "A short reason why this command is needed."
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        },
        ToolDefinition {
            name: "read",
            description: "Read a text file from the user's current workspace. Use this before attempting to edit an existing file. Omitting line numbers returns the whole file.",
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to read, relative to the workspace or absolute."
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-based first line to return."
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-based last line to return, inclusive."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        },
    ]
}

fn openai_tool_payload(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect(),
    )
}

fn responses_tool_payload(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect(),
    )
}

fn anthropic_tool_payload(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect(),
    )
}

async fn read_sse(
    response: reqwest::Response,
    provider_type: ProviderType,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> Result<()> {
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut tool_state = ToolCallState::default();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].trim().to_string();
            buffer = buffer[pos + 1..].to_string();
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    tool_state.flush_all(&tx);
                    let _ = tx.send(StreamEvent::Done);
                    return Ok(());
                }
                if !data.is_empty() {
                    emit_from_json(provider_type, data, &tx, &mut tool_state);
                }
            }
        }
    }
    tool_state.flush_all(&tx);
    let _ = tx.send(StreamEvent::Done);
    Ok(())
}

async fn read_json_lines(
    response: reqwest::Response,
    provider_type: ProviderType,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> Result<()> {
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    let mut tool_state = ToolCallState::default();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].trim().to_string();
            buffer = buffer[pos + 1..].to_string();
            if !line.is_empty() {
                emit_from_json(provider_type, &line, &tx, &mut tool_state);
            }
        }
    }
    if !buffer.trim().is_empty() {
        emit_from_json(provider_type, buffer.trim(), &tx, &mut tool_state);
    }
    tool_state.flush_all(&tx);
    let _ = tx.send(StreamEvent::Done);
    Ok(())
}

fn emit_from_json(
    provider_type: ProviderType,
    raw: &str,
    tx: &mpsc::UnboundedSender<StreamEvent>,
    tool_state: &mut ToolCallState,
) {
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    match provider_type {
        ProviderType::OpenaiCompatible => {
            if let Some(delta) = value.pointer("/choices/0/delta") {
                send_text(delta.get("reasoning_content"), true, tx);
                send_text(delta.get("reasoning"), true, tx);
                send_text(delta.get("content"), false, tx);
                tool_state.apply_openai_delta(delta);
            }
            if value
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                == Some("tool_calls")
            {
                tool_state.flush_all(tx);
            }
        }
        ProviderType::OpenaiResponses => {
            match value
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
            {
                "response.output_text.delta" => send_text(value.get("delta"), false, tx),
                "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
                    send_text(value.get("delta"), true, tx)
                }
                "response.output_item.added" => tool_state.apply_responses_item(value.get("item")),
                "response.function_call_arguments.delta" => {
                    tool_state.apply_responses_arguments_delta(&value)
                }
                "response.output_item.done" => {
                    tool_state.flush_responses_item(value.get("item"), tx)
                }
                "response.completed" => {
                    tool_state.flush_all(tx);
                    let _ = tx.send(StreamEvent::Done);
                }
                "error" => {
                    let msg = value
                        .get("message")
                        .or_else(|| value.pointer("/error/message"))
                        .and_then(Value::as_str)
                        .unwrap_or("provider error");
                    let _ = tx.send(StreamEvent::Error(msg.to_string()));
                }
                _ => {}
            }
        }
        ProviderType::AnthropicCompatible => {
            if value.get("type").and_then(Value::as_str) == Some("content_block_start") {
                tool_state.apply_anthropic_start(&value);
            }
            if value.get("type").and_then(Value::as_str) == Some("content_block_delta") {
                if let Some(delta) = value.get("delta") {
                    match delta
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                    {
                        "thinking_delta" => send_text(delta.get("thinking"), true, tx),
                        "input_json_delta" => tool_state.apply_anthropic_delta(&value),
                        _ => send_text(delta.get("text"), false, tx),
                    }
                }
            }
            if value.get("type").and_then(Value::as_str) == Some("content_block_stop") {
                tool_state.flush_anthropic_index(value.get("index").and_then(Value::as_u64), tx);
            }
            if value.get("type").and_then(Value::as_str) == Some("message_stop") {
                tool_state.flush_all(tx);
                let _ = tx.send(StreamEvent::Done);
            }
        }
        ProviderType::OllamaCompatible => {
            send_text(value.pointer("/message/thinking"), true, tx);
            send_text(value.pointer("/message/content"), false, tx);
            tool_state.emit_ollama_tool_calls(&value, tx);
            if value.get("done").and_then(Value::as_bool) == Some(true) {
                let _ = tx.send(StreamEvent::Done);
            }
        }
    }
}

#[derive(Default)]
struct ToolCallState {
    calls: Vec<PartialToolCall>,
}

#[derive(Default, Clone)]
struct PartialToolCall {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl ToolCallState {
    fn apply_openai_delta(&mut self, delta: &Value) {
        let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) else {
            return;
        };
        for call in calls {
            let index = call
                .get("index")
                .and_then(Value::as_u64)
                .map(|idx| idx as usize)
                .unwrap_or(self.calls.len());
            let partial = self.ensure(index);
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                partial.id = Some(id.to_string());
            }
            if let Some(name) = call.pointer("/function/name").and_then(Value::as_str) {
                partial.name = Some(name.to_string());
            }
            if let Some(arguments) = call.pointer("/function/arguments").and_then(Value::as_str) {
                partial.arguments.push_str(arguments);
            }
        }
    }

    fn apply_responses_item(&mut self, item: Option<&Value>) {
        let Some(item) = item else {
            return;
        };
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            return;
        }
        let index = item_index(item).unwrap_or(self.calls.len());
        let partial = self.ensure(index);
        set_partial_from_responses_item(partial, item);
    }

    fn apply_responses_arguments_delta(&mut self, value: &Value) {
        let index = value
            .get("output_index")
            .or_else(|| value.get("item_index"))
            .and_then(Value::as_u64)
            .map(|idx| idx as usize)
            .unwrap_or(0);
        let partial = self.ensure(index);
        if let Some(delta) = value.get("delta").and_then(Value::as_str) {
            partial.arguments.push_str(delta);
        }
    }

    fn flush_responses_item(
        &mut self,
        item: Option<&Value>,
        tx: &mpsc::UnboundedSender<StreamEvent>,
    ) {
        let Some(item) = item else {
            return;
        };
        if item.get("type").and_then(Value::as_str) != Some("function_call") {
            return;
        }
        let index = item_index(item).unwrap_or(0);
        let partial = self.ensure(index);
        set_partial_from_responses_item(partial, item);
        self.flush_index(index, tx);
    }

    fn apply_anthropic_start(&mut self, value: &Value) {
        let index = value
            .get("index")
            .and_then(Value::as_u64)
            .map(|idx| idx as usize)
            .unwrap_or(self.calls.len());
        let Some(block) = value.get("content_block") else {
            return;
        };
        if block.get("type").and_then(Value::as_str) != Some("tool_use") {
            return;
        }
        let partial = self.ensure(index);
        if let Some(id) = block.get("id").and_then(Value::as_str) {
            partial.id = Some(id.to_string());
        }
        if let Some(name) = block.get("name").and_then(Value::as_str) {
            partial.name = Some(name.to_string());
        }
        if let Some(input) = block.get("input") {
            let input_text = json_arguments(input);
            if !input_text.is_empty() && input_text != "{}" {
                partial.arguments.push_str(&input_text);
            }
        }
    }

    fn apply_anthropic_delta(&mut self, value: &Value) {
        let index = value
            .get("index")
            .and_then(Value::as_u64)
            .map(|idx| idx as usize)
            .unwrap_or(0);
        let partial = self.ensure(index);
        if let Some(delta) = value.pointer("/delta/partial_json").and_then(Value::as_str) {
            partial.arguments.push_str(delta);
        }
    }

    fn flush_anthropic_index(
        &mut self,
        index: Option<u64>,
        tx: &mpsc::UnboundedSender<StreamEvent>,
    ) {
        if let Some(index) = index {
            self.flush_index(index as usize, tx);
        }
    }

    fn emit_ollama_tool_calls(&mut self, value: &Value, tx: &mpsc::UnboundedSender<StreamEvent>) {
        let Some(calls) = value
            .pointer("/message/tool_calls")
            .and_then(Value::as_array)
        else {
            return;
        };
        for (idx, call) in calls.iter().enumerate() {
            let name = call
                .pointer("/function/name")
                .or_else(|| call.get("name"))
                .and_then(Value::as_str)
                .unwrap_or_default();
            if name.is_empty() {
                continue;
            }
            let arguments = call
                .pointer("/function/arguments")
                .or_else(|| call.get("arguments"))
                .map(json_arguments)
                .unwrap_or_default();
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("ollama-tool-{idx}"));
            let _ = tx.send(StreamEvent::ToolCall(ToolCall {
                id,
                name: name.to_string(),
                arguments,
            }));
        }
    }

    fn ensure(&mut self, index: usize) -> &mut PartialToolCall {
        if self.calls.len() <= index {
            self.calls.resize_with(index + 1, PartialToolCall::default);
        }
        &mut self.calls[index]
    }

    fn flush_index(&mut self, index: usize, tx: &mpsc::UnboundedSender<StreamEvent>) {
        if index >= self.calls.len() {
            return;
        }
        let partial = std::mem::take(&mut self.calls[index]);
        if let Some(call) = partial.into_tool_call(index) {
            let _ = tx.send(StreamEvent::ToolCall(call));
        }
    }

    fn flush_all(&mut self, tx: &mpsc::UnboundedSender<StreamEvent>) {
        for index in 0..self.calls.len() {
            self.flush_index(index, tx);
        }
    }
}

impl PartialToolCall {
    fn into_tool_call(self, index: usize) -> Option<ToolCall> {
        let name = self.name?;
        if name.is_empty() {
            return None;
        }
        Some(ToolCall {
            id: self.id.unwrap_or_else(|| format!("tool-{index}")),
            name,
            arguments: self.arguments,
        })
    }
}

fn set_partial_from_responses_item(partial: &mut PartialToolCall, item: &Value) {
    if let Some(id) = item
        .get("call_id")
        .or_else(|| item.get("id"))
        .and_then(Value::as_str)
    {
        partial.id = Some(id.to_string());
    }
    if let Some(name) = item.get("name").and_then(Value::as_str) {
        partial.name = Some(name.to_string());
    }
    if let Some(arguments) = item.get("arguments") {
        let arguments = json_arguments(arguments);
        if !arguments.is_empty() {
            partial.arguments = arguments;
        }
    }
}

fn item_index(item: &Value) -> Option<usize> {
    item.get("output_index")
        .or_else(|| item.get("index"))
        .and_then(Value::as_u64)
        .map(|idx| idx as usize)
}

fn json_arguments(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

pub fn bash_command_from_tool_call(call: &ToolCall) -> Option<String> {
    if call.name != "bash" {
        return None;
    }
    let trimmed = call.arguments.trim();
    if trimmed.is_empty() {
        return None;
    }
    let command = serde_json::from_str::<Value>(trimmed)
        .ok()
        .and_then(|value| {
            value
                .get("command")
                .or_else(|| value.get("cmd"))
                .and_then(Value::as_str)
                .map(str::trim)
                .map(str::to_string)
        })
        .unwrap_or_else(|| trimmed.to_string());
    if command.is_empty() {
        None
    } else {
        Some(command)
    }
}

fn send_text(value: Option<&Value>, thinking: bool, tx: &mpsc::UnboundedSender<StreamEvent>) {
    let Some(text) = value.and_then(Value::as_str) else {
        return;
    };
    if text.is_empty() {
        return;
    }
    let event = if thinking {
        StreamEvent::Thinking(text.to_string())
    } else {
        StreamEvent::Content(text.to_string())
    };
    let _ = tx.send(event);
}

pub fn default_system_prompt() -> &'static str {
    "You are A13Code, a coding agent. Use the provided read tool to inspect files before editing them, and use the provided bash tool when shell command output is needed. Only the read tool establishes read-before-write permission; shell commands that print file contents do not. Do not write XML tags or fenced shell blocks as tool calls unless the provider gives you no tool-call mechanism. Explain changes concisely, and do not invent command output."
}

pub fn build_context(system_prompt: Option<&str>, messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let system = format!(
        "{}\n\n{}",
        system_prompt.unwrap_or(default_system_prompt()),
        runtime_shell_guidance()
    );
    let mut context = vec![ChatMessage {
        role: "system".to_string(),
        content: system,
    }];
    context.extend_from_slice(messages);
    context
}

fn runtime_shell_guidance() -> String {
    let os = std::env::consts::OS;
    let family = std::env::consts::FAMILY;
    let macos_note = if cfg!(target_os = "macos") {
        " This is macOS, so common tools are BSD-flavored; for example `sed -i` requires an extension argument such as `sed -i '' ...`."
    } else {
        ""
    };
    format!(
        "Runtime shell environment: OS `{os}`, family `{family}`. Use commands compatible with this environment and prefer portable forms when editing or inspecting files.{macos_note}"
    )
}

pub fn extract_bash_requests(text: &str) -> Vec<String> {
    let mut commands = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<bash>") {
        let after = &rest[start + "<bash>".len()..];
        let Some(end) = after.find("</bash>") else {
            break;
        };
        commands.push(after[..end].trim().to_string());
        rest = &after[end + "</bash>".len()..];
    }

    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed == "```bash" || trimmed == "```sh" || trimmed == "```shell" {
            let mut block = String::new();
            for inner in lines.by_ref() {
                if inner.trim() == "```" {
                    break;
                }
                block.push_str(inner);
                block.push('\n');
            }
            let block = block.trim();
            if !block.is_empty() {
                commands.push(block.to_string());
            }
        }
    }
    commands
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderType;
    use tokio::sync::mpsc;

    #[test]
    fn extracts_xml_bash() {
        assert_eq!(
            extract_bash_requests("go\n<bash>rg foo</bash>"),
            vec!["rg foo"]
        );
    }

    #[test]
    fn extracts_fenced_bash() {
        assert_eq!(
            extract_bash_requests("```bash\ncargo test\n```"),
            vec!["cargo test"]
        );
    }

    #[test]
    fn serializes_bash_tool_for_provider_payloads() {
        let tools = tool_definitions();
        let messages = [ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        let chat = payload_for(ProviderType::OpenaiCompatible, "model", &messages, &tools);
        assert_eq!(
            chat.pointer("/tools/0/function/name")
                .and_then(Value::as_str),
            Some("bash")
        );
        assert_eq!(
            chat.pointer("/tools/1/function/name")
                .and_then(Value::as_str),
            Some("read")
        );

        let responses = payload_for(ProviderType::OpenaiResponses, "model", &messages, &tools);
        assert_eq!(
            responses.pointer("/tools/0/name").and_then(Value::as_str),
            Some("bash")
        );
        assert_eq!(
            responses.pointer("/tools/1/name").and_then(Value::as_str),
            Some("read")
        );

        let anthropic = payload_for(
            ProviderType::AnthropicCompatible,
            "model",
            &messages,
            &tools,
        );
        assert_eq!(
            anthropic.pointer("/tools/0/name").and_then(Value::as_str),
            Some("bash")
        );
        assert_eq!(
            anthropic.pointer("/tools/1/name").and_then(Value::as_str),
            Some("read")
        );

        let ollama = payload_for(ProviderType::OllamaCompatible, "model", &messages, &tools);
        assert_eq!(
            ollama
                .pointer("/tools/0/function/name")
                .and_then(Value::as_str),
            Some("bash")
        );
        assert_eq!(
            ollama
                .pointer("/tools/1/function/name")
                .and_then(Value::as_str),
            Some("read")
        );
    }

    #[test]
    fn emits_streamed_openai_tool_call() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut state = ToolCallState::default();
        let first = json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_1",
                        "function": {
                            "name": "bash",
                            "arguments": "{\"command\":\"rg "
                        }
                    }]
                }
            }]
        });
        let second = json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {
                            "arguments": "foo\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        });

        emit_from_json(
            ProviderType::OpenaiCompatible,
            &first.to_string(),
            &tx,
            &mut state,
        );
        emit_from_json(
            ProviderType::OpenaiCompatible,
            &second.to_string(),
            &tx,
            &mut state,
        );

        let StreamEvent::ToolCall(call) = rx.try_recv().expect("tool call") else {
            panic!("expected tool call");
        };
        assert_eq!(call.id, "call_1");
        assert_eq!(call.name, "bash");
        assert_eq!(
            bash_command_from_tool_call(&call),
            Some("rg foo".to_string())
        );
    }

    #[test]
    fn extracts_bash_command_from_plain_tool_arguments() {
        let call = ToolCall {
            id: "tool-0".to_string(),
            name: "bash".to_string(),
            arguments: "ls -la".to_string(),
        };
        assert_eq!(
            bash_command_from_tool_call(&call),
            Some("ls -la".to_string())
        );
    }

    #[test]
    fn build_context_includes_runtime_shell_guidance() {
        let context = build_context(None, &[]);
        assert!(context[0].content.contains("Runtime shell environment"));
        assert!(context[0].content.contains(std::env::consts::OS));
        if cfg!(target_os = "macos") {
            assert!(context[0].content.contains("sed -i ''"));
        }
    }
}
