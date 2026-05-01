use crate::{
    commands::{SlashCommand, help_text, parse_slash},
    config::Config,
    policy::{ApprovalScope, CommandPolicy, Decision, SessionApprovals},
    provider::{ProviderClient, StreamEvent, build_context, extract_bash_requests},
    session::{MessageKind, SessionStore, StoredMessage},
    shell::{CommandOutput, ShellRunner},
};
use anyhow::{Context, Result};
use crossterm::{
    event::{Event, EventStream, KeyCode, KeyEvent, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use futures_util::StreamExt;
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, List, ListItem, Padding, Paragraph, Wrap},
};
use std::{
    collections::HashMap,
    io,
    path::PathBuf,
    time::{Duration, Instant},
};
use tokio::{sync::mpsc, task::JoinHandle};
use uuid::Uuid;

pub const ASCII_BANNER: &str = r#"
                                                                   
   _|_|      _|  _|_|_|      _|_|_|                  _|            
 _|    _|  _|_|        _|  _|          _|_|      _|_|_|    _|_|    
 _|_|_|_|    _|    _|_|    _|        _|    _|  _|    _|  _|_|_|_|  
 _|    _|    _|        _|  _|        _|    _|  _|    _|  _|        
 _|    _|    _|  _|_|_|      _|_|_|    _|_|      _|_|_|    _|_|_|  
                                                                   
                                                                   
"#;

#[derive(Debug)]
enum AppEvent {
    Model(StreamEvent),
    Btw(StreamEvent),
    ShellDone(String, anyhow::Result<CommandOutput>),
}

#[derive(Debug, Clone)]
struct UiMessage {
    role: String,
    content: String,
    kind: MessageKind,
    collapsed: bool,
}

#[derive(Debug, Clone)]
struct ModelChoice {
    provider: String,
    model: String,
    label: String,
}

#[derive(Debug, Clone)]
enum Mode {
    Normal,
    ResumePicker {
        selected: usize,
    },
    ModelPicker {
        selected: usize,
    },
    Approval {
        command: String,
        reason: String,
        selected: usize,
    },
    ConfirmExit,
}

pub async fn run_tui(config: Config, config_path: Option<PathBuf>) -> Result<()> {
    let mut terminal = setup_terminal()?;
    let result = App::new(config, config_path)?.run(&mut terminal).await;
    restore_terminal(&mut terminal)?;
    result
}

struct App {
    config: Config,
    config_path: Option<PathBuf>,
    store: SessionStore,
    session_id: String,
    provider: String,
    model: String,
    policy: CommandPolicy,
    approvals: SessionApprovals,
    shell: ShellRunner,
    cwd: PathBuf,
    messages: Vec<UiMessage>,
    input: String,
    status: String,
    mode: Mode,
    scroll: u16,
    assistant_buffer: String,
    thinking_buffer: String,
    assistant_message_index: Option<usize>,
    thinking_message_index: Option<usize>,
    btw_buffer: String,
    pending_commands: Vec<String>,
    model_task: Option<JoinHandle<()>>,
    btw_task: Option<JoinHandle<()>>,
    shell_tasks: HashMap<String, JoinHandle<()>>,
    tx: mpsc::UnboundedSender<AppEvent>,
    rx: mpsc::UnboundedReceiver<AppEvent>,
    last_ctrl_c: Option<Instant>,
    last_esc: Option<Instant>,
}

impl App {
    fn new(config: Config, config_path: Option<PathBuf>) -> Result<Self> {
        let (provider, model) = config.provider_and_model(None, None)?;
        let store = SessionStore::open(&config.data_dir()?)?;
        let session_id = store.create_session(&provider, &model)?;
        let cwd = config.working_directory()?;
        let shell = ShellRunner::new(cwd.clone(), config.shell.max_output_bytes);
        let (tx, rx) = mpsc::unbounded_channel();
        Ok(Self {
            policy: CommandPolicy::from_config(&config.shell),
            messages: opening_messages(&config),
            config,
            config_path,
            store,
            session_id,
            provider,
            model,
            approvals: SessionApprovals::default(),
            shell,
            cwd,
            input: String::new(),
            status: "Ready".to_string(),
            mode: Mode::Normal,
            scroll: 0,
            assistant_buffer: String::new(),
            thinking_buffer: String::new(),
            assistant_message_index: None,
            thinking_message_index: None,
            btw_buffer: String::new(),
            pending_commands: Vec::new(),
            model_task: None,
            btw_task: None,
            shell_tasks: HashMap::new(),
            tx,
            rx,
            last_ctrl_c: None,
            last_esc: None,
        })
    }

    async fn run(&mut self, terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) -> Result<()> {
        let mut events = EventStream::new();
        loop {
            terminal.draw(|frame| self.render(frame))?;
            tokio::select! {
                maybe_event = events.next() => {
                    if let Some(Ok(event)) = maybe_event {
                        if self.handle_terminal_event(event).await? {
                            break;
                        }
                    }
                }
                Some(event) = self.rx.recv() => self.handle_app_event(event)?,
                _ = tokio::time::sleep(Duration::from_millis(40)) => {}
            }
        }
        self.abort_running_work();
        Ok(())
    }

    async fn handle_terminal_event(&mut self, event: Event) -> Result<bool> {
        let Event::Key(key) = event else {
            return Ok(false);
        };
        match self.mode.clone() {
            Mode::Normal => self.handle_normal_key(key).await,
            Mode::ResumePicker { selected } => self.handle_resume_key(key, selected),
            Mode::ModelPicker { selected } => self.handle_model_key(key, selected),
            Mode::Approval {
                command,
                reason,
                selected,
            } => {
                self.handle_approval_key(key, command, reason, selected)
                    .await
            }
            Mode::ConfirmExit => self.handle_confirm_exit_key(key),
        }
    }

    async fn handle_normal_key(&mut self, key: KeyEvent) -> Result<bool> {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            if self.has_running_work() {
                self.status =
                    "Work is running. Press Ctrl-C again to exit, or Esc twice to interrupt model."
                        .to_string();
                if App::double_press(&mut self.last_ctrl_c) {
                    return Ok(true);
                }
                return Ok(false);
            }
            return Ok(true);
        }

        if key.code == KeyCode::Esc {
            if App::double_press(&mut self.last_esc) {
                self.abort_model();
                self.status = "Model interrupted".to_string();
            } else {
                self.status = "Press Esc again to interrupt the model".to_string();
            }
            return Ok(false);
        }

        match key.code {
            KeyCode::Enter => {
                let input = self.input.trim().to_string();
                self.input.clear();
                if input.is_empty() {
                    return Ok(false);
                }
                if let Some(command) = parse_slash(&input) {
                    return self.handle_slash(command).await;
                }
                self.submit_user_message(input).await?;
            }
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Char(c) => self.input.push(c),
            KeyCode::Up => self.scroll = self.scroll.saturating_add(1),
            KeyCode::Down => self.scroll = self.scroll.saturating_sub(1),
            _ => {}
        }
        Ok(false)
    }

    async fn handle_slash(&mut self, command: SlashCommand) -> Result<bool> {
        match command {
            SlashCommand::Resume => self.mode = Mode::ResumePicker { selected: 0 },
            SlashCommand::Btw(question) => self.submit_btw(question).await?,
            SlashCommand::Exit | SlashCommand::Quit => {
                if self.has_running_work() {
                    self.mode = Mode::ConfirmExit;
                } else {
                    return Ok(true);
                }
            }
            SlashCommand::Model(Some(model)) => self.switch_model(model)?,
            SlashCommand::Model(None) => self.mode = Mode::ModelPicker { selected: 0 },
            SlashCommand::Models => self.mode = Mode::ModelPicker { selected: 0 },
            SlashCommand::Provider(Some(provider)) => self.switch_provider(provider)?,
            SlashCommand::Provider(None) => {
                self.status = "/provider is deprecated; use /models".to_string();
                self.mode = Mode::ModelPicker { selected: 0 };
            }
            SlashCommand::Cancel(job_id) => self.cancel(job_id),
            SlashCommand::Help => self.push_system(help_text()),
            SlashCommand::Unknown(name) => self.status = format!("Unknown command: {name}"),
        }
        Ok(false)
    }

    async fn submit_user_message(&mut self, input: String) -> Result<()> {
        if self.model_task.is_some() {
            self.status = "Model is already working; use /btw for side questions.".to_string();
            return Ok(());
        }
        self.store
            .append_message(&self.session_id, "user", &input, MessageKind::Chat, true)?;
        self.messages.push(UiMessage {
            role: "user".to_string(),
            content: input,
            kind: MessageKind::Chat,
            collapsed: false,
        });
        self.assistant_buffer.clear();
        self.thinking_buffer.clear();
        let context = build_context(
            self.config.system_prompt.as_deref(),
            &self.store.context_messages(&self.session_id)?,
        );
        self.start_model_stream(context);
        self.status = format!("Streaming from {}/{}", self.provider, self.model);
        Ok(())
    }

    fn start_model_stream(&mut self, context: Vec<crate::provider::ChatMessage>) {
        self.assistant_buffer.clear();
        self.thinking_buffer.clear();
        self.assistant_message_index = None;
        self.thinking_message_index = None;
        let config = self.config.clone();
        let provider = self.provider.clone();
        let model = self.model.clone();
        let tx = self.tx.clone();
        self.model_task = Some(tokio::spawn(async move {
            let (stream_tx, mut stream_rx) = mpsc::unbounded_channel();
            let stream_tx_for_task = stream_tx.clone();
            tokio::spawn(async move {
                let client = ProviderClient::new();
                if let Err(err) = client
                    .stream(
                        &config,
                        &provider,
                        &model,
                        &context,
                        stream_tx_for_task.clone(),
                    )
                    .await
                {
                    let _ = stream_tx_for_task.send(StreamEvent::Error(err.to_string()));
                }
            });
            while let Some(event) = stream_rx.recv().await {
                let done = matches!(event, StreamEvent::Done | StreamEvent::Error(_));
                let _ = tx.send(AppEvent::Model(event));
                if done {
                    break;
                }
            }
        }));
    }

    async fn submit_btw(&mut self, question: String) -> Result<()> {
        if question.is_empty() {
            self.status = "Usage: /btw <question>".to_string();
            return Ok(());
        }
        if self.btw_task.is_some() {
            self.status = "A /btw question is already running".to_string();
            return Ok(());
        }
        self.btw_buffer.clear();
        self.messages.push(UiMessage {
            role: "btw".to_string(),
            content: format!("Q: {question}\nA: "),
            kind: MessageKind::Btw,
            collapsed: false,
        });
        let mut context = build_context(
            self.config.system_prompt.as_deref(),
            &self.store.context_messages(&self.session_id)?,
        );
        context.push(crate::agent::chat_message("user", question));
        let config = self.config.clone();
        let provider = self.provider.clone();
        let model = self.model.clone();
        let tx = self.tx.clone();
        self.btw_task = Some(tokio::spawn(async move {
            let (stream_tx, mut stream_rx) = mpsc::unbounded_channel();
            let stream_tx_for_task = stream_tx.clone();
            tokio::spawn(async move {
                let client = ProviderClient::new();
                if let Err(err) = client
                    .stream(
                        &config,
                        &provider,
                        &model,
                        &context,
                        stream_tx_for_task.clone(),
                    )
                    .await
                {
                    let _ = stream_tx_for_task.send(StreamEvent::Error(err.to_string()));
                }
            });
            while let Some(event) = stream_rx.recv().await {
                let done = matches!(event, StreamEvent::Done | StreamEvent::Error(_));
                let _ = tx.send(AppEvent::Btw(event));
                if done {
                    break;
                }
            }
        }));
        Ok(())
    }

    fn handle_app_event(&mut self, event: AppEvent) -> Result<()> {
        match event {
            AppEvent::Model(StreamEvent::Content(text)) => {
                self.assistant_buffer.push_str(&text);
                self.upsert_current_stream_message(
                    "assistant",
                    MessageKind::Chat,
                    self.assistant_buffer.clone(),
                );
            }
            AppEvent::Model(StreamEvent::Thinking(text)) => {
                if self.config.ui.show_thinking {
                    self.thinking_buffer.push_str(&text);
                    self.upsert_current_stream_message(
                        "thinking",
                        MessageKind::Thinking,
                        self.thinking_buffer.clone(),
                    );
                }
            }
            AppEvent::Model(StreamEvent::Error(error)) => {
                self.model_task.take();
                self.status = format!("Provider error: {error}");
            }
            AppEvent::Model(StreamEvent::Done) => {
                self.model_task.take();
                if !self.thinking_buffer.is_empty() {
                    self.store.append_message(
                        &self.session_id,
                        "assistant",
                        &self.thinking_buffer,
                        MessageKind::Thinking,
                        false,
                    )?;
                }
                self.store.append_message(
                    &self.session_id,
                    "assistant",
                    &self.assistant_buffer,
                    MessageKind::Chat,
                    true,
                )?;
                self.pending_commands = extract_bash_requests(&self.assistant_buffer);
                self.status = "Done".to_string();
                self.process_next_command()?;
            }
            AppEvent::Btw(StreamEvent::Content(text))
            | AppEvent::Btw(StreamEvent::Thinking(text)) => {
                self.btw_buffer.push_str(&text);
                if let Some(message) = self
                    .messages
                    .iter_mut()
                    .rev()
                    .find(|m| m.kind == MessageKind::Btw)
                {
                    message.content.push_str(&text);
                }
            }
            AppEvent::Btw(StreamEvent::Error(error)) => {
                self.btw_task.take();
                self.status = format!("/btw error: {error}");
            }
            AppEvent::Btw(StreamEvent::Done) => {
                self.btw_task.take();
                self.status = "/btw answered outside main context".to_string();
            }
            AppEvent::ShellDone(job_id, result) => {
                self.shell_tasks.remove(&job_id);
                match result {
                    Ok(output) => {
                        let text = output.to_context_text();
                        self.store.append_message(
                            &self.session_id,
                            "tool",
                            &text,
                            MessageKind::Tool,
                            true,
                        )?;
                        self.messages.push(UiMessage {
                            role: format!("bash {}", output.job.id),
                            content: text,
                            kind: MessageKind::Tool,
                            collapsed: self.config.ui.collapsed_command_output,
                        });
                    }
                    Err(error) => self.status = format!("Shell job {job_id} failed: {error}"),
                }
                self.process_next_command()?;
                if self.pending_commands.is_empty()
                    && self.shell_tasks.is_empty()
                    && self.model_task.is_none()
                    && matches!(self.mode, Mode::Normal)
                {
                    let context = build_context(
                        self.config.system_prompt.as_deref(),
                        &self.store.context_messages(&self.session_id)?,
                    );
                    self.start_model_stream(context);
                    self.status = "Tool output delivered; continuing model turn".to_string();
                }
            }
        }
        Ok(())
    }

    fn process_next_command(&mut self) -> Result<()> {
        if self.pending_commands.is_empty() {
            return Ok(());
        }
        let command = self.pending_commands.remove(0);
        match self.policy.classify(&command, &self.approvals) {
            Decision::Allow => self.start_shell(command),
            Decision::NeedsApproval { reason } => {
                self.mode = Mode::Approval {
                    command,
                    reason,
                    selected: 0,
                };
            }
            Decision::Deny { reason } => {
                self.store.append_message(
                    &self.session_id,
                    "user",
                    &format!("Denied command `{command}`. Reason: {reason}"),
                    MessageKind::Approval,
                    true,
                )?;
                self.status = format!("Denied command: {reason}");
                self.process_next_command()?;
            }
        }
        Ok(())
    }

    fn start_shell(&mut self, command: String) {
        let job_id = Uuid::new_v4().to_string()[..8].to_string();
        self.status = format!("Running bash job {job_id}: {command}");
        self.messages.push(UiMessage {
            role: format!("bash {job_id}"),
            content: format!("Running: {command}"),
            kind: MessageKind::Tool,
            collapsed: false,
        });
        let shell = self.shell.clone();
        let tx = self.tx.clone();
        let id_for_task = job_id.clone();
        let handle = tokio::spawn(async move {
            let result = shell.run_with_id(id_for_task.clone(), command).await;
            let _ = tx.send(AppEvent::ShellDone(id_for_task, result));
        });
        self.shell_tasks.insert(job_id, handle);
    }

    async fn handle_approval_key(
        &mut self,
        key: KeyEvent,
        command: String,
        reason: String,
        selected: usize,
    ) -> Result<bool> {
        let labels = ["Allow once", "Allow session", "Allow permanently", "Deny"];
        match key.code {
            KeyCode::Esc => self.mode = Mode::Normal,
            KeyCode::Up => {
                self.mode = Mode::Approval {
                    command,
                    reason,
                    selected: selected.saturating_sub(1),
                }
            }
            KeyCode::Down => {
                self.mode = Mode::Approval {
                    command,
                    reason,
                    selected: (selected + 1).min(labels.len() - 1),
                }
            }
            KeyCode::Enter => {
                match selected {
                    0 => self.record_approval(&command, ApprovalScope::Once, "approved once")?,
                    1 => {
                        self.approvals.allow(&command);
                        self.record_approval(
                            &command,
                            ApprovalScope::Session,
                            "approved for session",
                        )?;
                    }
                    2 => {
                        self.persist_allow_command(&command)?;
                        self.record_approval(
                            &command,
                            ApprovalScope::Permanent,
                            "approved permanently",
                        )?;
                    }
                    _ => {
                        self.store.append_message(
                            &self.session_id,
                            "user",
                            &format!(
                                "Denied command `{command}`. User did not provide a redirect."
                            ),
                            MessageKind::Approval,
                            true,
                        )?;
                        self.mode = Mode::Normal;
                        self.process_next_command()?;
                        return Ok(false);
                    }
                }
                self.mode = Mode::Normal;
                self.start_shell(command);
            }
            _ => {}
        }
        Ok(false)
    }

    fn record_approval(&self, command: &str, scope: ApprovalScope, note: &str) -> Result<()> {
        self.store.append_message(
            &self.session_id,
            "user",
            &format!("{note}: `{command}` ({scope:?})"),
            MessageKind::Approval,
            true,
        )
    }

    fn persist_allow_command(&mut self, command: &str) -> Result<()> {
        let tokens = shell_words::split(command).unwrap_or_default();
        let Some(exe) = tokens
            .first()
            .map(|s| s.rsplit(['/', '\\']).next().unwrap_or(s))
        else {
            return Ok(());
        };
        if !self
            .config
            .shell
            .allow_commands
            .iter()
            .any(|item| item == exe)
        {
            self.config.shell.allow_commands.push(exe.to_string());
        }
        self.approvals.allow(command);
        self.policy = CommandPolicy::from_config(&self.config.shell);
        let Some(path) = self.config_path.clone() else {
            self.status =
                "Permanent approval kept in memory; no config path was supplied.".to_string();
            return Ok(());
        };
        let text = serde_yaml::to_string(&self.config)?;
        std::fs::write(path, text)?;
        Ok(())
    }

    fn handle_resume_key(&mut self, key: KeyEvent, selected: usize) -> Result<bool> {
        let sessions = self.store.summaries()?;
        match key.code {
            KeyCode::Esc => self.mode = Mode::Normal,
            KeyCode::Up => {
                self.mode = Mode::ResumePicker {
                    selected: selected.saturating_sub(1),
                }
            }
            KeyCode::Down => {
                self.mode = Mode::ResumePicker {
                    selected: (selected + 1).min(sessions.len().saturating_sub(1)),
                }
            }
            KeyCode::Enter => {
                if let Some(session) = sessions.get(selected) {
                    self.session_id = session.id.clone();
                    self.provider = session.provider.clone();
                    self.model = session.model.clone();
                    self.messages = self
                        .store
                        .messages(&self.session_id)?
                        .into_iter()
                        .map(ui_from_stored)
                        .collect();
                    self.status = format!("Resumed {}", session.title);
                    self.mode = Mode::Normal;
                }
            }
            _ => {}
        }
        Ok(false)
    }

    fn handle_model_key(&mut self, key: KeyEvent, selected: usize) -> Result<bool> {
        let models = self.model_choices();
        match key.code {
            KeyCode::Esc => self.mode = Mode::Normal,
            KeyCode::Up => {
                self.mode = Mode::ModelPicker {
                    selected: selected.saturating_sub(1),
                }
            }
            KeyCode::Down => {
                self.mode = Mode::ModelPicker {
                    selected: (selected + 1).min(models.len().saturating_sub(1)),
                }
            }
            KeyCode::Enter => {
                if let Some(choice) = models.get(selected) {
                    self.switch_provider_model(choice.provider.clone(), choice.model.clone())?;
                    self.mode = Mode::Normal;
                }
            }
            _ => {}
        }
        Ok(false)
    }

    fn handle_confirm_exit_key(&mut self, key: KeyEvent) -> Result<bool> {
        match key.code {
            KeyCode::Char('y') | KeyCode::Enter => Ok(true),
            KeyCode::Char('n') | KeyCode::Esc => {
                self.mode = Mode::Normal;
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    fn switch_model(&mut self, model: String) -> Result<()> {
        let provider = self
            .config
            .providers
            .get(&self.provider)
            .context("current provider missing")?;
        if !provider.models.contains_key(&model) {
            self.status = format!("Model `{model}` is not configured for `{}`", self.provider);
            return Ok(());
        }
        self.model = model;
        self.store
            .update_model(&self.session_id, &self.provider, &self.model)?;
        self.status = format!("Model switched to {}", self.model);
        Ok(())
    }

    fn switch_provider(&mut self, provider: String) -> Result<()> {
        let Some(provider_config) = self.config.providers.get(&provider) else {
            self.status = format!("Provider `{provider}` is not configured");
            return Ok(());
        };
        self.provider = provider;
        self.model = provider_config
            .models
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| self.model.clone());
        self.store
            .update_model(&self.session_id, &self.provider, &self.model)?;
        self.status = format!("Provider switched to {}", self.provider);
        Ok(())
    }

    fn switch_provider_model(&mut self, provider: String, model: String) -> Result<()> {
        let Some(provider_config) = self.config.providers.get(&provider) else {
            self.status = format!("Provider `{provider}` is not configured");
            return Ok(());
        };
        if !provider_config.models.contains_key(&model) {
            self.status = format!("Model `{model}` is not configured for `{provider}`");
            return Ok(());
        }
        self.provider = provider;
        self.model = model;
        self.store
            .update_model(&self.session_id, &self.provider, &self.model)?;
        self.status = format!("Model switched to {}/{}", self.provider, self.model);
        Ok(())
    }

    fn cancel(&mut self, job_id: Option<String>) {
        if let Some(id) = job_id {
            if let Some(handle) = self.shell_tasks.remove(&id) {
                handle.abort();
                self.status = format!("Cancelled shell job {id}");
            } else {
                self.status = format!("No running shell job `{id}`");
            }
        } else {
            self.abort_model();
            self.status = "Cancelled model stream".to_string();
        }
    }

    fn abort_model(&mut self) {
        if let Some(handle) = self.model_task.take() {
            handle.abort();
        }
    }

    fn abort_running_work(&mut self) {
        self.abort_model();
        if let Some(handle) = self.btw_task.take() {
            handle.abort();
        }
        for (_, handle) in self.shell_tasks.drain() {
            handle.abort();
        }
    }

    fn has_running_work(&self) -> bool {
        self.model_task.is_some() || self.btw_task.is_some() || !self.shell_tasks.is_empty()
    }

    fn double_press(last: &mut Option<Instant>) -> bool {
        let now = Instant::now();
        let double = last.is_some_and(|prev| now.duration_since(prev) < Duration::from_secs(2));
        *last = Some(now);
        double
    }

    fn upsert_current_stream_message(&mut self, role: &str, kind: MessageKind, content: String) {
        let slot = match kind {
            MessageKind::Thinking => &mut self.thinking_message_index,
            MessageKind::Chat if role == "assistant" => &mut self.assistant_message_index,
            _ => {
                self.messages.push(UiMessage {
                    role: role.to_string(),
                    content,
                    kind,
                    collapsed: false,
                });
                return;
            }
        };

        if let Some(index) = *slot {
            if let Some(message) = self.messages.get_mut(index) {
                message.content = content;
                return;
            }
        }

        self.messages.push(UiMessage {
            role: role.to_string(),
            content,
            kind,
            collapsed: false,
        });
        *slot = Some(self.messages.len() - 1);
    }

    fn push_system(&mut self, content: &str) {
        self.messages.push(UiMessage {
            role: "system".to_string(),
            content: content.to_string(),
            kind: MessageKind::Chat,
            collapsed: false,
        });
    }

    fn model_items(&self) -> Vec<String> {
        self.model_choices()
            .into_iter()
            .map(|choice| choice.label)
            .collect()
    }

    fn model_choices(&self) -> Vec<ModelChoice> {
        let mut providers = self
            .config
            .providers
            .iter()
            .map(|(id, provider)| {
                let name = if provider.name.is_empty() {
                    id.as_str()
                } else {
                    provider.name.as_str()
                };
                (id, provider, name)
            })
            .collect::<Vec<_>>();
        providers.sort_by_key(|(_, _, name)| name.to_ascii_lowercase());

        let mut choices = Vec::new();
        for (provider_id, provider, provider_name) in providers {
            let mut models = provider.models.iter().collect::<Vec<_>>();
            models.sort_by_key(|(_, model)| {
                let name = if model.name.is_empty() {
                    model.id.as_str()
                } else {
                    model.name.as_str()
                };
                name.to_ascii_lowercase()
            });
            for (model_key, model) in models {
                let model_name = if model.name.is_empty() {
                    model.id.as_str()
                } else {
                    model.name.as_str()
                };
                let selected = if provider_id == &self.provider && model_key == &self.model {
                    "* "
                } else {
                    "  "
                };
                choices.push(ModelChoice {
                    provider: provider_id.clone(),
                    model: model_key.clone(),
                    label: format!("{selected}{provider_name:<22} {model_name}"),
                });
            }
        }
        choices
    }

    fn render(&self, frame: &mut Frame) {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Min(8),
                Constraint::Length(3),
                Constraint::Length(2),
            ])
            .split(frame.area());
        if self.messages.is_empty() {
            self.render_home(frame, chunks[0]);
        } else {
            self.render_messages(frame, chunks[0]);
        }
        self.render_input(frame, chunks[1]);
        self.render_status(frame, chunks[2]);
        match &self.mode {
            Mode::ResumePicker { selected } => self.render_picker(
                frame,
                "Resume Session",
                &session_items(&self.store),
                *selected,
            ),
            Mode::ModelPicker { selected } => {
                self.render_picker(frame, "Models", &self.model_items(), *selected)
            }
            Mode::Approval {
                command,
                reason,
                selected,
            } => self.render_approval(frame, command, reason, *selected),
            Mode::ConfirmExit => self.render_confirm(frame),
            Mode::Normal => {}
        }
    }

    fn render_home(&self, frame: &mut Frame, area: Rect) {
        let outer = Block::default()
            .borders(Borders::BOTTOM)
            .border_style(Style::default().fg(line_color()));
        frame.render_widget(outer, area);

        let show_banner = self.config.ui.ascii_banner && area.width >= 84 && area.height >= 22;
        let banner_height = if show_banner { 8 } else { 3 };
        let shell = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(banner_height),
                Constraint::Length(1),
                Constraint::Length(11),
                Constraint::Min(3),
            ])
            .split(area);

        if show_banner {
            self.render_banner(frame, shell[0]);
        } else {
            self.render_wordmark(frame, shell[0]);
        }

        let split_home = shell[2].width > 132;
        let body = if split_home {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Length(48),
                    Constraint::Length(2),
                    Constraint::Min(60),
                ])
                .split(shell[2])
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(100)])
                .split(shell[2])
        };

        self.render_identity_panel(frame, body[0]);
        if split_home {
            self.render_info_panel(frame, body[2]);
        }

        let hint_area = Rect {
            x: shell[3].x,
            y: shell[3].y.saturating_add(1),
            width: shell[3].width,
            height: shell[3].height.saturating_sub(1),
        };
        let lines = vec![
            Line::from(vec![
                Span::styled("Ready for a task. ", subtle_style()),
                Span::styled("/resume", accent_style()),
                Span::styled(" resume work  ", subtle_style()),
                Span::styled("/models", accent_alt_style()),
                Span::styled(" switch model/provider", subtle_style()),
            ]),
            Line::from(vec![
                Span::styled("Esc Esc", warning_style()),
                Span::styled(" interrupt model  ", subtle_style()),
                Span::styled("Ctrl-C Ctrl-C", warning_style()),
                Span::styled(" exit while work is active", subtle_style()),
            ]),
        ];
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), hint_area);
    }

    fn render_banner(&self, frame: &mut Frame, area: Rect) {
        let lines = ASCII_BANNER
            .trim_matches('\n')
            .lines()
            .map(|line| Line::from(Span::styled(line.to_string(), brand_dim_style())))
            .collect::<Vec<_>>();
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), area);
    }

    fn render_wordmark(&self, frame: &mut Frame, area: Rect) {
        let lines = vec![
            Line::from(""),
            Line::from(Span::styled("A13Code", brand_huge_style())),
        ];
        frame.render_widget(Paragraph::new(lines).alignment(Alignment::Center), area);
    }

    fn render_identity_panel(&self, frame: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(line_color()))
            .padding(Padding::horizontal(2))
            .title(Span::styled(" workspace ", muted_style()));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let lines = vec![
            Line::from(""),
            kv_line("model", self.model.clone(), strong_style()),
            kv_line("provider", self.provider.clone(), accent_alt_style()),
            kv_line("directory", display_path(&self.cwd), subtle_style()),
            Line::from(""),
            kv_line(
                "thinking",
                if self.config.ui.show_thinking {
                    "visible".to_string()
                } else {
                    "hidden".to_string()
                },
                subtle_style(),
            ),
            kv_line("tools", "bash gated by policy".to_string(), subtle_style()),
        ];
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
    }

    fn render_info_panel(&self, frame: &mut Frame, area: Rect) {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(accent_alt_color()))
            .padding(Padding::horizontal(2))
            .title(Span::styled(" session ", section_style()));
        let inner = block.inner(area);
        frame.render_widget(block, area);

        let sessions = self.store.summaries().unwrap_or_default();
        let mut lines = vec![
            Line::from(Span::styled("Commands", section_style())),
            command_line("/models", "switch model/provider"),
            command_line("/resume", "open previous sessions"),
            command_line("/btw", "ask outside the main context"),
            command_line("/cancel", "stop a running shell job"),
            command_line("/help", "show available commands"),
            Line::from(""),
            Line::from(Span::styled("Recent sessions (/resume)", section_style())),
            Line::from(""),
        ];
        if sessions.is_empty() {
            lines.push(Line::from(Span::styled(
                "No previous sessions yet",
                muted_style(),
            )));
        } else {
            for session in sessions.iter().take(3) {
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("{} local  ", session.updated_at.format("%Y-%m-%d %H:%M")),
                        muted_style(),
                    ),
                    Span::styled(session.title.clone(), subtle_style()),
                ]));
            }
        }
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), inner);
    }

    fn render_messages(&self, frame: &mut Frame, area: Rect) {
        let lines = self.message_lines();
        let paragraph = Paragraph::new(lines)
            .block(
                Block::default()
                    .borders(Borders::BOTTOM)
                    .border_style(Style::default().fg(line_color()))
                    .padding(Padding::horizontal(1)),
            )
            .wrap(Wrap { trim: false })
            .scroll((self.scroll, 0));
        frame.render_widget(paragraph, area);
    }

    fn message_lines(&self) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        for message in &self.messages {
            let style = match message.kind {
                MessageKind::Thinking => Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::ITALIC),
                MessageKind::Tool => Style::default().fg(Color::Cyan),
                MessageKind::Btw => Style::default().fg(Color::Yellow),
                _ if message.role == "assistant" => Style::default().fg(Color::White),
                _ if message.role == "user" => Style::default().fg(user_message_color()),
                _ => Style::default().fg(Color::Gray),
            };
            let content = if message.collapsed {
                first_line(&message.content)
            } else {
                trim_outer_blank_lines(&message.content)
            };

            for line in content.lines() {
                lines.push(Line::from(Span::styled(line.to_string(), style)));
            }
            lines.push(Line::from(""));
        }
        lines
    }

    fn render_input(&self, frame: &mut Frame, area: Rect) {
        let prompt = Line::from(vec![
            Span::styled("> ", prompt_style()),
            Span::styled(self.input.as_str(), input_style()),
        ]);
        let paragraph = Paragraph::new(prompt).block(
            Block::default()
                .borders(Borders::TOP | Borders::BOTTOM)
                .border_style(Style::default().fg(line_color()))
                .padding(Padding::horizontal(1)),
        );
        frame.render_widget(paragraph, area);
    }

    fn render_status(&self, frame: &mut Frame, area: Rect) {
        let jobs = if self.shell_tasks.is_empty() {
            "no jobs".to_string()
        } else {
            format!("{} job(s)", self.shell_tasks.len())
        };
        let line = Line::from(vec![
            Span::styled(" ", muted_style()),
            Span::styled(display_path(&self.cwd), muted_style()),
            Span::styled("  ", muted_style()),
            Span::styled(self.provider.clone(), accent_style()),
            Span::styled("/", muted_style()),
            Span::styled(self.model.clone(), accent_alt_style()),
            Span::styled("  ", muted_style()),
            Span::styled(jobs, subtle_style()),
            Span::styled("  ", muted_style()),
            Span::styled(self.status.clone(), muted_style()),
        ]);
        frame.render_widget(
            Paragraph::new(line).block(
                Block::default()
                    .borders(Borders::TOP)
                    .border_style(Style::default().fg(line_color())),
            ),
            area,
        );
    }

    fn render_picker(&self, frame: &mut Frame, title: &str, items: &[String], selected: usize) {
        let area = centered_rect(70, 60, frame.area());
        frame.render_widget(Clear, area);
        let list_items = items
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let style = if idx == selected {
                    Style::default()
                        .fg(Color::Rgb(20, 24, 31))
                        .bg(accent_color())
                        .add_modifier(Modifier::BOLD)
                } else {
                    subtle_style()
                };
                ListItem::new(format!("  {item}")).style(style)
            })
            .collect::<Vec<_>>();
        frame.render_widget(
            List::new(list_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(accent_alt_color()))
                    .padding(Padding::horizontal(1))
                    .title(Span::styled(format!(" {title} "), section_style())),
            ),
            area,
        );
    }

    fn render_approval(&self, frame: &mut Frame, command: &str, reason: &str, selected: usize) {
        let area = centered_rect(76, 42, frame.area());
        frame.render_widget(Clear, area);
        let labels = ["Allow once", "Allow session", "Allow permanently", "Deny"];
        let mut lines = vec![
            Line::from(Span::styled("Command needs approval", warning_style())),
            Line::from(vec![
                Span::styled("Reason: ", muted_style()),
                Span::styled(reason.to_string(), subtle_style()),
            ]),
            Line::from(vec![
                Span::styled("Command: ", muted_style()),
                Span::styled(command.to_string(), strong_style()),
            ]),
            Line::from(""),
        ];
        for (idx, label) in labels.iter().enumerate() {
            let prefix = if idx == selected { "> " } else { "  " };
            let style = if idx == selected {
                Style::default()
                    .fg(Color::Rgb(20, 24, 31))
                    .bg(warning_color())
                    .add_modifier(Modifier::BOLD)
            } else {
                subtle_style()
            };
            lines.push(Line::from(Span::styled(format!("{prefix}{label}"), style)));
        }
        frame.render_widget(
            Paragraph::new(lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(warning_color()))
                        .padding(Padding::horizontal(1))
                        .title(Span::styled(" Approval ", warning_style())),
                )
                .wrap(Wrap { trim: false }),
            area,
        );
    }

    fn render_confirm(&self, frame: &mut Frame) {
        let area = centered_rect(48, 20, frame.area());
        frame.render_widget(Clear, area);
        frame.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled("Work is still running.", warning_style())),
                Line::from(""),
                Line::from(vec![
                    Span::styled("Enter", accent_style()),
                    Span::styled(" exits  ", subtle_style()),
                    Span::styled("Esc", accent_alt_style()),
                    Span::styled(" cancels", subtle_style()),
                ]),
            ])
            .alignment(Alignment::Center)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(warning_color()))
                    .padding(Padding::horizontal(1))
                    .title(Span::styled(" Exit ", warning_style())),
            ),
            area,
        );
    }
}

fn opening_messages(config: &Config) -> Vec<UiMessage> {
    let _ = config;
    Vec::new()
}

fn ui_from_stored(message: StoredMessage) -> UiMessage {
    let role = if message.kind == MessageKind::Thinking {
        "thinking".to_string()
    } else {
        message.role
    };
    UiMessage {
        role,
        content: message.content,
        kind: message.kind,
        collapsed: false,
    }
}

fn session_items(store: &SessionStore) -> Vec<String> {
    store
        .summaries()
        .unwrap_or_default()
        .into_iter()
        .map(|s| {
            format!(
                "{}  {}  {}/{}",
                s.updated_at.format("%Y-%m-%d %H:%M"),
                s.title,
                s.provider,
                s.model
            )
        })
        .collect()
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or_default().to_string() + "  [collapsed]"
}

fn trim_outer_blank_lines(text: &str) -> String {
    let lines = text.lines().collect::<Vec<_>>();
    let start = lines
        .iter()
        .position(|line| !line.trim().is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|line| !line.trim().is_empty())
        .map(|idx| idx + 1)
        .unwrap_or(start);
    lines[start..end].join("\n")
}

fn kv_line(label: &'static str, value: String, value_style: Style) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{label:<10}"), muted_style()),
        Span::styled(value, value_style),
    ])
}

fn command_line(command: &'static str, description: &'static str) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{command:<10}"), accent_style()),
        Span::styled(description, subtle_style()),
    ])
}

fn display_path(path: &std::path::Path) -> String {
    if let Some(home) = dirs::home_dir() {
        if let Ok(rest) = path.strip_prefix(&home) {
            let rest = rest.display().to_string();
            return if rest.is_empty() {
                "~".to_string()
            } else {
                format!("~/{}", rest)
            };
        }
    }
    path.display().to_string()
}

fn line_color() -> Color {
    Color::Rgb(76, 88, 106)
}

fn accent_color() -> Color {
    Color::Rgb(224, 126, 82)
}

fn accent_alt_color() -> Color {
    Color::Rgb(92, 156, 214)
}

fn warning_color() -> Color {
    Color::Rgb(226, 190, 106)
}

fn user_message_color() -> Color {
    Color::Rgb(198, 170, 255)
}

fn brand_dim_style() -> Style {
    Style::default().fg(Color::Rgb(213, 220, 230))
}

fn brand_huge_style() -> Style {
    Style::default()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

fn section_style() -> Style {
    Style::default()
        .fg(accent_alt_color())
        .add_modifier(Modifier::BOLD)
}

fn strong_style() -> Style {
    Style::default()
        .fg(Color::Rgb(236, 239, 244))
        .add_modifier(Modifier::BOLD)
}

fn subtle_style() -> Style {
    Style::default().fg(Color::Rgb(185, 193, 204))
}

fn muted_style() -> Style {
    Style::default().fg(Color::Rgb(119, 130, 145))
}

fn accent_style() -> Style {
    Style::default()
        .fg(accent_color())
        .add_modifier(Modifier::BOLD)
}

fn accent_alt_style() -> Style {
    Style::default()
        .fg(accent_alt_color())
        .add_modifier(Modifier::BOLD)
}

fn warning_style() -> Style {
    Style::default()
        .fg(warning_color())
        .add_modifier(Modifier::BOLD)
}

fn prompt_style() -> Style {
    Style::default()
        .fg(user_message_color())
        .add_modifier(Modifier::BOLD)
}

fn input_style() -> Style {
    Style::default().fg(Color::Rgb(238, 240, 244))
}

fn setup_terminal() -> Result<Terminal<CrosstermBackend<io::Stdout>>> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    Terminal::new(CrosstermBackend::new(stdout)).map_err(Into::into)
}

fn restore_terminal(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) -> Result<()> {
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    Ok(())
}

fn centered_rect(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vertical[1])[1]
}
