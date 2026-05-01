use crate::{
    config::Config,
    policy::{CommandPolicy, Decision, SessionApprovals},
    provider::{
        ChatMessage, ProviderClient, StreamEvent, ToolCall, bash_command_from_tool_call,
        build_context, extract_bash_requests,
    },
    read_tool::{
        ReadMemory, ReadRequest, read_context_text, read_request_from_tool_call, run_read,
    },
    session::{MessageKind, SessionStore},
    shell::ShellRunner,
};
use anyhow::Result;
use std::io::{self, Write};
use tokio::sync::mpsc;

pub struct OneShotOptions {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub prompt: String,
    pub auto_approve: bool,
}

enum PendingCliTool {
    Bash(String),
    Read(ReadRequest),
}

pub async fn run_one_shot(config: Config, options: OneShotOptions) -> Result<()> {
    let (provider, model) = config.provider_and_model(options.provider, options.model)?;
    let store = SessionStore::open(&config.data_dir()?)?;
    let session_id = store.create_session(&provider, &model)?;
    store.append_message(
        &session_id,
        "user",
        &options.prompt,
        MessageKind::Chat,
        true,
    )?;

    let policy = CommandPolicy::from_config(&config.shell);
    let mut approvals = SessionApprovals::default();
    let shell = ShellRunner::new(config.working_directory()?, config.shell.max_output_bytes);
    let cwd = config.working_directory()?;
    let mut read_memory = ReadMemory::default();

    for _ in 0..8 {
        let context = build_context(
            config.system_prompt.as_deref(),
            &store.context_messages(&session_id)?,
        );
        let (assistant, thinking, tool_calls) =
            stream_once(config.clone(), provider.clone(), model.clone(), context).await;
        println!();
        if !thinking.is_empty() {
            store.append_message(
                &session_id,
                "assistant",
                &thinking,
                MessageKind::Thinking,
                false,
            )?;
        }
        store.append_message(
            &session_id,
            "assistant",
            &assistant,
            MessageKind::Chat,
            true,
        )?;

        let mut tools = tool_calls
            .iter()
            .filter_map(|call| {
                read_request_from_tool_call(call)
                    .map(PendingCliTool::Read)
                    .or_else(|| bash_command_from_tool_call(call).map(PendingCliTool::Bash))
            })
            .collect::<Vec<_>>();
        if tools.is_empty() {
            tools = extract_bash_requests(&assistant)
                .into_iter()
                .map(PendingCliTool::Bash)
                .collect();
        }
        if tools.is_empty() {
            break;
        }
        let mut ran_tool = false;
        for tool in tools {
            match tool {
                PendingCliTool::Read(request) => {
                    match run_read(&cwd, &request) {
                        Ok(output) => {
                            read_memory.mark(output.resolved_path.clone());
                            let text = read_context_text(&output);
                            println!("{text}");
                            store.append_message(
                                &session_id,
                                "read",
                                &text,
                                MessageKind::Tool,
                                true,
                            )?;
                        }
                        Err(error) => {
                            let text = format!("Read `{}` failed: {error}", request.path);
                            eprintln!("{text}");
                            store.append_message(
                                &session_id,
                                "read",
                                &text,
                                MessageKind::Tool,
                                true,
                            )?;
                        }
                    }
                    ran_tool = true;
                }
                PendingCliTool::Bash(command) => {
                    match policy.classify_with_read_checker(&command, &approvals, |target| {
                        read_memory.allows_write_to(&cwd, target)
                    }) {
                        Decision::Allow => {
                            run_and_store(&store, &session_id, &shell, command).await?;
                            ran_tool = true;
                        }
                        Decision::NeedsApproval { reason } if options.auto_approve => {
                            approvals.allow(&command);
                            store.append_message(
                                &session_id,
                                "user",
                                &format!(
                                    "Approved command `{command}` for this CLI run. Reason: {reason}"
                                ),
                                MessageKind::Approval,
                                true,
                            )?;
                            run_and_store(&store, &session_id, &shell, command).await?;
                            ran_tool = true;
                        }
                        Decision::NeedsApproval { reason } => {
                            eprintln!("command needs approval: `{command}` ({reason})");
                        }
                        Decision::Deny { reason } => {
                            store.append_message(
                                &session_id,
                                "user",
                                &format!("Denied command `{command}`. Reason: {reason}"),
                                MessageKind::Approval,
                                true,
                            )?;
                            eprintln!("command denied: `{command}` ({reason})");
                            ran_tool = true;
                        }
                    }
                }
            }
        }
        if !ran_tool {
            break;
        }
    }
    Ok(())
}

async fn stream_once(
    config: Config,
    provider: String,
    model: String,
    context: Vec<ChatMessage>,
) -> (String, String, Vec<ToolCall>) {
    let (tx, mut rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let client = ProviderClient::new();
        if let Err(err) = client
            .stream(&config, &provider, &model, &context, tx.clone())
            .await
        {
            let _ = tx.send(StreamEvent::Error(err.to_string()));
        }
    });

    let mut assistant = String::new();
    let mut thinking = String::new();
    let mut tool_calls = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            StreamEvent::Content(text) => {
                print!("{text}");
                io::stdout().flush().ok();
                assistant.push_str(&text);
            }
            StreamEvent::Thinking(text) => {
                eprint!("{text}");
                io::stderr().flush().ok();
                thinking.push_str(&text);
            }
            StreamEvent::ToolCall(call) => {
                tool_calls.push(call);
            }
            StreamEvent::Error(error) => {
                eprintln!("\nprovider error: {error}");
                break;
            }
            StreamEvent::Done => break,
        }
    }
    (assistant, thinking, tool_calls)
}

async fn run_and_store(
    store: &SessionStore,
    session_id: &str,
    shell: &ShellRunner,
    command: String,
) -> Result<()> {
    eprintln!("\nrunning bash job: {command}");
    let output = shell.run(command).await?;
    println!("{}", output.to_context_text());
    store.append_message(
        session_id,
        "tool",
        &output.to_context_text(),
        MessageKind::Tool,
        true,
    )?;
    Ok(())
}

pub fn chat_message(role: &str, content: impl Into<String>) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
        content: content.into(),
    }
}
