use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, env, fs, path::PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub ui: UiConfig,
    pub storage: StorageConfig,
    pub shell: ShellConfig,
    pub defaults: DefaultsConfig,
    pub system_prompt: Option<String>,
    pub providers: BTreeMap<String, ProviderConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiConfig {
    pub ascii_banner: bool,
    pub show_thinking: bool,
    pub collapsed_command_output: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct StorageConfig {
    #[serde(alias = "dataDir")]
    pub data_dir: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellConfig {
    #[serde(alias = "workingDirectory")]
    pub working_directory: Option<PathBuf>,
    #[serde(alias = "requireReadBeforeWrite")]
    pub require_read_before_write: bool,
    #[serde(alias = "allowCommands")]
    pub allow_commands: Vec<String>,
    #[serde(alias = "approvalCommands")]
    pub approval_commands: Vec<String>,
    #[serde(alias = "denyCommands")]
    pub deny_commands: Vec<String>,
    #[serde(alias = "maxOutputBytes")]
    pub max_output_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DefaultsConfig {
    pub provider: Option<String>,
    pub model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ProviderConfig {
    pub name: String,
    #[serde(alias = "baseURL", alias = "base_url")]
    pub base_url: String,
    #[serde(rename = "type", alias = "providerType")]
    pub provider_type: ProviderType,
    #[serde(alias = "apiKey", alias = "api_key")]
    pub api_key: Option<String>,
    pub models: BTreeMap<String, ModelConfig>,
    pub headers: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderType {
    OpenaiCompatible,
    OpenaiResponses,
    AnthropicCompatible,
    OllamaCompatible,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    pub id: String,
    pub name: String,
    #[serde(alias = "contextWindow", alias = "context_window")]
    pub context_window: Option<u64>,
    pub modalities: Vec<String>,
    #[serde(alias = "supportsThinking", alias = "supports_thinking")]
    pub supports_thinking: bool,
}

impl Default for Config {
    fn default() -> Self {
        let mut providers = BTreeMap::new();
        providers.insert(
            "ollama-local".to_string(),
            ProviderConfig {
                name: "Local Ollama".to_string(),
                base_url: "http://localhost:11434".to_string(),
                provider_type: ProviderType::OllamaCompatible,
                api_key: None,
                models: BTreeMap::from([(
                    "llama3.1".to_string(),
                    ModelConfig {
                        id: "llama3.1".to_string(),
                        name: "Llama 3.1".to_string(),
                        context_window: None,
                        modalities: vec!["text".to_string()],
                        supports_thinking: false,
                    },
                )]),
                headers: BTreeMap::new(),
            },
        );

        Self {
            ui: UiConfig::default(),
            storage: StorageConfig::default(),
            shell: ShellConfig::default(),
            defaults: DefaultsConfig {
                provider: Some("ollama-local".to_string()),
                model: Some("llama3.1".to_string()),
            },
            system_prompt: None,
            providers,
        }
    }
}

impl Default for UiConfig {
    fn default() -> Self {
        Self {
            ascii_banner: true,
            show_thinking: true,
            collapsed_command_output: true,
        }
    }
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self { data_dir: None }
    }
}

impl Default for ShellConfig {
    fn default() -> Self {
        Self {
            working_directory: None,
            require_read_before_write: true,
            allow_commands: [
                "pwd", "cd", "ls", "rg", "grep", "find", "cat", "head", "tail", "sort", "wc",
                "date", "git", "cargo", "echo",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            approval_commands: [
                "rm", "rmdir", "mv", "cp", "chmod", "chown", "dd", "sudo", "curl", "wget",
                "python", "python3", "perl", "sed", "tee", "git",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            deny_commands: Vec::new(),
            max_output_bytes: 120_000,
        }
    }
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_url: String::new(),
            provider_type: ProviderType::OpenaiCompatible,
            api_key: None,
            models: BTreeMap::new(),
            headers: BTreeMap::new(),
        }
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            context_window: None,
            modalities: vec!["text".to_string()],
            supports_thinking: false,
        }
    }
}

impl Config {
    pub fn load(path: Option<PathBuf>) -> Result<Self> {
        let path = match path {
            Some(path) => path,
            None => match default_config_path()? {
                Some(path) if path.exists() => path,
                _ => return Ok(Self::default()),
            },
        };
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read config {}", path.display()))?;
        let mut config: Config = serde_yaml::from_str(&raw)
            .with_context(|| format!("failed to parse YAML config {}", path.display()))?;
        config.resolve_env_vars();
        Ok(config)
    }

    pub fn provider_and_model(
        &self,
        provider_override: Option<String>,
        model_override: Option<String>,
    ) -> Result<(String, String)> {
        let provider = provider_override
            .or_else(|| self.defaults.provider.clone())
            .or_else(|| self.providers.keys().next().cloned())
            .context("no provider configured")?;
        let provider_config = self
            .providers
            .get(&provider)
            .with_context(|| format!("provider `{provider}` is not configured"))?;
        let model = model_override
            .or_else(|| self.defaults.model.clone())
            .or_else(|| provider_config.models.keys().next().cloned())
            .context("no model configured")?;
        Ok((provider, model))
    }

    pub fn data_dir(&self) -> Result<PathBuf> {
        if let Some(path) = &self.storage.data_dir {
            return Ok(expand_home(path));
        }
        if let Some(home) = dirs::home_dir() {
            return Ok(home.join(".local").join("share").join("a13code"));
        }
        let base = dirs::data_local_dir().context("could not find a local data directory")?;
        Ok(base.join("a13code"))
    }

    pub fn working_directory(&self) -> Result<PathBuf> {
        if let Some(path) = &self.shell.working_directory {
            return Ok(expand_home(path));
        }
        env::current_dir().context("could not read current directory")
    }

    pub fn api_key_for(provider: &ProviderConfig) -> Option<String> {
        provider.api_key.as_ref().and_then(|value| {
            if let Some(name) = value.strip_prefix('$') {
                env::var(name).ok()
            } else {
                Some(value.clone())
            }
        })
    }

    fn resolve_env_vars(&mut self) {
        for provider in self.providers.values_mut() {
            if provider.name.is_empty() {
                provider.name = provider.base_url.clone();
            }
            for (id, model) in &mut provider.models {
                if model.id.is_empty() {
                    model.id = id.clone();
                }
                if model.name.is_empty() {
                    model.name = model.id.clone();
                }
            }
        }
    }
}

pub fn default_config_path() -> Result<Option<PathBuf>> {
    Ok(dirs::home_dir().map(|dir| dir.join(".config").join("a13code").join("config.yaml")))
}

pub fn default_config_example() -> &'static str {
    r#"ui:
  ascii_banner: true
  show_thinking: true
  collapsed_command_output: true

storage:
  data_dir: ~/.local/share/a13code

defaults:
  provider: ollama-local
  model: llama3.1

shell:
  working_directory: null
  require_read_before_write: true
  allow_commands: [pwd, cd, ls, rg, grep, find, cat, head, tail, sort, wc, date, git, cargo, echo]
  approval_commands: [rm, rmdir, mv, cp, chmod, chown, dd, sudo, curl, wget, python, python3, perl, sed, tee, git]
  deny_commands: []
  max_output_bytes: 120000

providers:
  ollama-local:
    name: Local Ollama
    baseURL: http://localhost:11434
    type: ollama-compatible
    models:
      llama3.1:
        id: llama3.1
        name: Llama 3.1
        contextWindow: 131072
        modalities: [text]

  openai:
    name: OpenAI Responses
    baseURL: https://api.openai.com/v1
    type: openai-responses
    apiKey: $OPENAI_API_KEY
    models:
      gpt-4.1:
        id: gpt-4.1
        name: GPT-4.1
        contextWindow: 1047576
        modalities: [text, image]
"#
}

fn expand_home(path: &PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if text == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.clone());
    }
    if let Some(rest) = text.strip_prefix("~/") {
        return dirs::home_dir()
            .map(|home| home.join(rest))
            .unwrap_or_else(|| path.clone());
    }
    path.clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_example_config() {
        let config: Config = serde_yaml::from_str(default_config_example()).unwrap();
        assert!(config.ui.ascii_banner);
        assert_eq!(
            config.providers["openai"].provider_type,
            ProviderType::OpenaiResponses
        );
    }
}
