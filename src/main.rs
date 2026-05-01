use a13code::{
    agent::{OneShotOptions, run_one_shot},
    config::{Config, default_config_example, default_config_path},
    tui::run_tui,
};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::{fs, path::PathBuf};

#[derive(Debug, Parser)]
#[command(
    name = "a13code",
    version,
    about = "A cross-platform coding agent with bash as its only tool"
)]
struct Cli {
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    model: Option<String>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run one prompt and exit.
    Run {
        prompt: Vec<String>,
        #[arg(long)]
        yes: bool,
    },
    /// Write an example config to the default path or --path.
    InitConfig {
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        force: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Some(Command::InitConfig { path, force }) => {
            let path = path
                .or_else(|| default_config_path().ok().flatten())
                .context("could not determine config path")?;
            if path.exists() && !force {
                anyhow::bail!(
                    "{} already exists; pass --force to overwrite",
                    path.display()
                );
            }
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&path, default_config_example())?;
            println!("wrote {}", path.display());
        }
        Some(Command::Run { prompt, yes }) => {
            let config = Config::load(cli.config)?;
            run_one_shot(
                config,
                OneShotOptions {
                    provider: cli.provider,
                    model: cli.model,
                    prompt: prompt.join(" "),
                    auto_approve: yes,
                },
            )
            .await?;
        }
        None => {
            let provided_config = cli.config;
            let writable_config_path = provided_config.clone().or_else(|| {
                default_config_path()
                    .ok()
                    .flatten()
                    .filter(|path| path.exists())
            });
            let config = Config::load(provided_config)?;
            run_tui(config, writable_config_path).await?;
        }
    }
    Ok(())
}
