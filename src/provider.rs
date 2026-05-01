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

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Content(String),
    Thinking(String),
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
            .json(&payload_for(provider.provider_type, &model.id, messages));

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

fn payload_for(provider_type: ProviderType, model: &str, messages: &[ChatMessage]) -> Value {
    match provider_type {
        ProviderType::OpenaiCompatible => json!({
            "model": model,
            "stream": true,
            "messages": messages,
        }),
        ProviderType::OpenaiResponses => json!({
            "model": model,
            "stream": true,
            "input": messages,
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
        }),
    }
}

async fn read_sse(
    response: reqwest::Response,
    provider_type: ProviderType,
    tx: mpsc::UnboundedSender<StreamEvent>,
) -> Result<()> {
    let mut stream = response.bytes_stream();
    let mut buffer = String::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].trim().to_string();
            buffer = buffer[pos + 1..].to_string();
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    let _ = tx.send(StreamEvent::Done);
                    return Ok(());
                }
                if !data.is_empty() {
                    emit_from_json(provider_type, data, &tx);
                }
            }
        }
    }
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
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        buffer.push_str(&String::from_utf8_lossy(&chunk));
        while let Some(pos) = buffer.find('\n') {
            let line = buffer[..pos].trim().to_string();
            buffer = buffer[pos + 1..].to_string();
            if !line.is_empty() {
                emit_from_json(provider_type, &line, &tx);
            }
        }
    }
    if !buffer.trim().is_empty() {
        emit_from_json(provider_type, buffer.trim(), &tx);
    }
    let _ = tx.send(StreamEvent::Done);
    Ok(())
}

fn emit_from_json(provider_type: ProviderType, raw: &str, tx: &mpsc::UnboundedSender<StreamEvent>) {
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return;
    };
    match provider_type {
        ProviderType::OpenaiCompatible => {
            if let Some(delta) = value.pointer("/choices/0/delta") {
                send_text(delta.get("reasoning_content"), true, tx);
                send_text(delta.get("reasoning"), true, tx);
                send_text(delta.get("content"), false, tx);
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
                "response.completed" => {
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
            if value.get("type").and_then(Value::as_str) == Some("content_block_delta") {
                if let Some(delta) = value.get("delta") {
                    match delta
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                    {
                        "thinking_delta" => send_text(delta.get("thinking"), true, tx),
                        _ => send_text(delta.get("text"), false, tx),
                    }
                }
            }
            if value.get("type").and_then(Value::as_str) == Some("message_stop") {
                let _ = tx.send(StreamEvent::Done);
            }
        }
        ProviderType::OllamaCompatible => {
            send_text(value.pointer("/message/thinking"), true, tx);
            send_text(value.pointer("/message/content"), false, tx);
            if value.get("done").and_then(Value::as_bool) == Some(true) {
                let _ = tx.send(StreamEvent::Done);
            }
        }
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
    "You are A13Code, a coding agent. You may request shell work by writing a single bash command inside <bash>...</bash>. Use that only when command output is needed. Explain changes concisely, and do not invent command output."
}

pub fn build_context(system_prompt: Option<&str>, messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut context = vec![ChatMessage {
        role: "system".to_string(),
        content: system_prompt.unwrap_or(default_system_prompt()).to_string(),
    }];
    context.extend_from_slice(messages);
    context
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
}
