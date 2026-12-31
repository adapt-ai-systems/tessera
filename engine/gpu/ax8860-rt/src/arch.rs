//! AX8860P model architecture detection and per-architecture defaults.

use std::fs;
use std::path::{Path, PathBuf};

const GIB: u64 = 1u64 << 30;

/// Supported AX8860P resident serving architectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AxArch {
    Qwen4,
    DeepSeekV41,
    Glm53,
}

/// Static cluster defaults for one AX8860P serving architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxModelSpec {
    pub arch: AxArch,
    pub name: &'static str,
    pub default_worker: &'static str,
    pub world_size: usize,
    pub cluster_mem_bytes: u64,
    pub default_max_batch: usize,
    pub default_eos_token_id: u32,
}

impl AxModelSpec {
    /// Discovers the worker binary in standard locations.
    pub fn worker_path(&self) -> String {
        discover_worker(self.default_worker)
    }
}

/// Discovers a worker executable in standard locations.
pub(crate) fn discover_worker(name: &str) -> String {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(name);
        if sibling.is_file() {
            return sibling.to_string_lossy().into_owned();
        }
    }
    for dir in ["/usr/local/bin", "/usr/bin"] {
        let candidate = PathBuf::from(dir).join(name);
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    name.to_string()
}

impl AxArch {
    /// Returns static hardware and serving defaults for `self`.
    pub const fn spec(self) -> AxModelSpec {
        match self {
            Self::Qwen4 => AxModelSpec {
                arch: Self::Qwen4,
                name: "qwen4",
                default_worker: "ax8860_qwen4_worker",
                world_size: 1,
                cluster_mem_bytes: 120 * GIB,
                default_max_batch: 1,
                default_eos_token_id: 248_044,
            },
            Self::DeepSeekV41 => AxModelSpec {
                arch: Self::DeepSeekV41,
                name: "deepseek_v41",
                default_worker: "ax8860_ds41_worker",
                world_size: 4,
                cluster_mem_bytes: 480 * GIB,
                default_max_batch: 8,
                default_eos_token_id: 1,
            },
            Self::Glm53 => AxModelSpec {
                arch: Self::Glm53,
                name: "glm53",
                default_worker: "ax8860_glm53",
                world_size: 4,
                cluster_mem_bytes: 480 * GIB,
                default_max_batch: 1,
                default_eos_token_id: 154_820,
            },
        }
    }

    /// Detects the AX8860P architecture from a checkpoint path.
    pub fn detect(model_path: &Path) -> Result<Self, String> {
        if model_path.is_file() {
            if is_gguf(model_path) {
                return Ok(Self::Qwen4);
            }
            if let Some(parent) = model_path.parent() {
                let cfg = parent.join("config.json");
                if cfg.is_file() {
                    let text = fs::read_to_string(&cfg)
                        .map_err(|e| format!("read {}: {e}", cfg.display()))?;
                    return Self::parse_config_json(&text);
                }
            }
            return Err(format!(
                "unsupported AX8860 model file: {}",
                model_path.display()
            ));
        }
        let cfg = model_path.join("config.json");
        if cfg.is_file() {
            let text =
                fs::read_to_string(&cfg).map_err(|e| format!("read {}: {e}", cfg.display()))?;
            return Self::parse_config_json(&text);
        }
        if has_gguf_entry(model_path) {
            return Ok(Self::Qwen4);
        }
        Err(format!(
            "cannot detect AX8860 architecture in {} (missing config.json)",
            model_path.display()
        ))
    }

    /// Detects the AX8860P architecture from raw `config.json` text.
    pub fn parse_config_json(json: &str) -> Result<Self, String> {
        let model_type = extract_json_str(json, "model_type").unwrap_or_default();
        let mt = model_type.to_ascii_lowercase();
        let archs = extract_arch_list(json);
        let has_arch = |needle: &str| {
            archs
                .iter()
                .any(|a| a.to_ascii_lowercase().contains(needle))
        };
        if matches!(
            mt.as_str(),
            "qwen3_5" | "qwen3_5_moe" | "qwen4" | "qwen4_moe"
        ) || has_arch("qwen3_5")
            || has_arch("qwen4")
        {
            return Ok(Self::Qwen4);
        }
        if matches!(mt.as_str(), "glm_moe_dsa" | "glm4_moe" | "glm5" | "glm53")
            || has_arch("glmmoedsa")
            || has_arch("glm5")
            || has_arch("glm4moe")
        {
            return Ok(Self::Glm53);
        }
        if matches!(
            mt.as_str(),
            "deepseek_v4" | "deepseek_v41" | "ds41" | "deepseek_v3" | "deepseek_v32"
        ) || has_arch("deepseekv4")
            || has_arch("deepseekv3")
        {
            return Ok(Self::DeepSeekV41);
        }
        Err(format!(
            "unsupported AX8860 model_type={model_type:?} architectures={archs:?}"
        ))
    }
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn has_gguf_entry(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    rd.flatten().any(|e| is_gguf(&e.path()))
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = json.find(&pat)?;
    let rest = json[pos + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn extract_arch_list(json: &str) -> Vec<String> {
    let Some(pos) = json.find("\"architectures\"") else {
        return Vec::new();
    };
    let rest = json[pos + "\"architectures\"".len()..].trim_start();
    let Some(rest) = rest.strip_prefix(':') else {
        return Vec::new();
    };
    let Some(open) = rest.find('[') else {
        return Vec::new();
    };
    let Some(close) = rest[open..].find(']') else {
        return Vec::new();
    };
    let inner = &rest[open + 1..open + close];
    let mut out = Vec::new();
    let mut cur = inner;
    while let Some(q0) = cur.find('"') {
        let after = &cur[q0 + 1..];
        let Some(q1) = after.find('"') else { break };
        out.push(after[..q1].to_string());
        cur = &after[q1 + 1..];
    }
    out
}
