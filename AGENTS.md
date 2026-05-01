# AGENTS.md

## Overview

a13code is a Rust CLI/TUI coding agent that uses LLM providers (OpenAI, Anthropic, Ollama) to interact with a workspace via `bash` and `read` tools. Single-crate project, no workspace members.

## Build & Test

```bash
cargo build
cargo test
cargo clippy
```

No Makefile, CI, or pre-commit hooks. No formatter config — use `rustfmt` defaults.

## Architecture

- **main.rs** — CLI entrypoint via `clap`. Three modes: TUI (default), `run` (one-shot), `init-config`.
- **tui.rs** — Full terminal UI using `ratatui` + `crossterm`. Largest file (~2k lines). Handles input, streaming display, session picker, model selector.
- **agent.rs** — One-shot agent loop: streams provider response, executes tool calls, repeats up to 8 rounds.
- **provider.rs** — HTTP streaming client for 4 provider types: `openai-compatible`, `openai-responses`, `anthropic-compatible`, `ollama-compatible`. SSE for most, JSON lines for Ollama.
- **config.rs** — YAML config loaded from `~/.config/a13code/config.yaml`. Env vars in API keys resolved via `$VAR` syntax.
- **session.rs** — SQLite-backed session/message store at `~/.local/share/a13code/a13code.sqlite3`. Auto-migrates on open.
- **policy.rs** — Shell command safety classifier. Splits compound/pipeline commands, checks allow/approval/deny lists, enforces read-before-write.
- **read_tool.rs** — File read tool with 5-minute TTL memory for read-before-write enforcement.
- **shell.rs** — Async shell command runner via `sh -c` (Unix) or `cmd /C` (Windows). Truncates output at `max_output_bytes`.
- **commands.rs** — TUI slash commands (`/model`, `/resume`, `/btw`, `/new`, etc.).

## Key Config

Config is YAML with both `camelCase` and `snake_case` field aliases supported. See `config.example.yaml` for full schema. Default config path: `~/.config/a13code/config.yaml`.

## Key Dependencies

- `rusqlite` with `bundled` feature (no system SQLite needed)
- `reqwest` for HTTP, `tokio` for async runtime
- `ratatui`/`crossterm` for TUI
- `clap` derive for CLI args
