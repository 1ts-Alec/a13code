use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tokio::process::Command;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShellJob {
    pub id: String,
    pub command: String,
    pub cwd: PathBuf,
    pub started_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommandOutput {
    pub job: ShellJob,
    pub status: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
}

#[derive(Debug, Clone)]
pub struct ShellRunner {
    cwd: PathBuf,
    max_output_bytes: usize,
}

impl ShellRunner {
    pub fn new(cwd: PathBuf, max_output_bytes: usize) -> Self {
        Self {
            cwd,
            max_output_bytes,
        }
    }

    pub async fn run(&self, command: String) -> Result<CommandOutput> {
        let job = ShellJob {
            id: short_job_id(),
            command: command.clone(),
            cwd: self.cwd.clone(),
            started_at: Utc::now(),
        };
        self.run_job(job).await
    }

    pub async fn run_with_id(&self, id: String, command: String) -> Result<CommandOutput> {
        let job = ShellJob {
            id,
            command,
            cwd: self.cwd.clone(),
            started_at: Utc::now(),
        };
        self.run_job(job).await
    }

    async fn run_job(&self, job: ShellJob) -> Result<CommandOutput> {
        let mut process = shell_command(&job.command);
        process.current_dir(&self.cwd);
        let output = process
            .output()
            .await
            .with_context(|| format!("failed to run `{}`", job.command))?;
        let mut stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let mut stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let mut truncated = false;
        truncate(&mut stdout, self.max_output_bytes, &mut truncated);
        truncate(&mut stderr, self.max_output_bytes, &mut truncated);
        Ok(CommandOutput {
            job,
            status: output.status.code(),
            stdout,
            stderr,
            truncated,
        })
    }
}

fn shell_command(command: &str) -> Command {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("cmd");
        cmd.arg("/C").arg(command);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

fn short_job_id() -> String {
    Uuid::new_v4().to_string()[..8].to_string()
}

fn truncate(text: &mut String, max: usize, truncated: &mut bool) {
    if text.len() <= max {
        return;
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    text.push_str("\n[output truncated]");
    *truncated = true;
}

impl CommandOutput {
    pub fn to_context_text(&self) -> String {
        format!(
            "Command `{}` finished with status {:?}.\nstdout:\n{}\nstderr:\n{}",
            self.job.command, self.status, self.stdout, self.stderr
        )
    }
}
