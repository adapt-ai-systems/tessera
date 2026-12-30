//! Fast model metadata loader without tracing or weight reads.

use crate::{ChatConfig, Failure, Overrides, generation_stops};
use std::path::Path;
use tessera_tokenize::hf::Hf;

/// Tokenizer, chat config, stop ids, and optional config JSON.
pub struct ModelMeta {
    pub tokenizer: Hf,
    pub chat: ChatConfig,
    pub stop: Vec<u32>,
    pub config: Option<String>,
}

/// Reads tokenizer, chat config, stops, and optional `config.json`.
pub fn load_meta(dir: &Path, overrides: &Overrides) -> Result<ModelMeta, Failure> {
    let tokenizer = Hf::open_dir(dir)?;
    let tok_path = dir.join("tokenizer_config.json");
    let tekken = dir.join("tekken.json").is_file();
    let tok_cfg = if tok_path.is_file() || overrides.has_file("tokenizer_config.json") {
        overrides.merged("tokenizer_config.json", &tok_path)?
    } else if tekken {
        "{}".into()
    } else {
        overrides.merged("tokenizer_config.json", &tok_path)?
    };
    let chat = ChatConfig {
        dir: dir.to_owned(),
        text: tok_cfg,
    };
    let mut stop = generation_stops(dir, overrides)?;
    if stop.is_empty()
        && let Some(id) = tessera_chat::ChatSettings::read(dir, &chat.text)?
            .templated_eos()
            .and_then(|t| tokenizer.id(t))
    {
        stop.push(id);
    }
    if stop.is_empty()
        && tekken
        && let Some(id) = tokenizer.id("</s>")
    {
        stop.push(id);
    }
    let cfg_path = dir.join("config.json");
    let config = if cfg_path.is_file() || overrides.has_file("config.json") {
        Some(overrides.merged("config.json", &cfg_path)?)
    } else {
        None
    };
    Ok(ModelMeta {
        tokenizer,
        chat,
        stop,
        config,
    })
}
