//! Resident bundle compiler and OCM residency verifier.

use crate::primitives::{Primitive, read_kernel};
use crate::spec::{ParamValue, ResidentSpec};
use ax_tinyc::asm::{LINE_BYTES, Module, write_axmodel};
use ax_tinyc::axmodel::find_dot_neu_span;
use ax_tinyc::compile::{Command, Commands, Source};

/// Linked `open-ax8860-tinyc` compiler version for cache keys.
pub const TINYC_VERSION: &str = "0.7.0";

/// OCM code residency report across all compiled cores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyReport {
    pub core_count: usize,
    pub code_blocks: Vec<usize>,
    pub ocm_slots: Vec<usize>,
    pub peak_code_bytes: u32,
    pub reloads: usize,
}

/// Compiled OCM-resident multi-command kernel bundle.
#[derive(Clone, Debug)]
pub struct CompiledBundle {
    pub source: String,
    pub commands: Commands,
    pub module: Module,
    pub residency: ResidencyReport,
    pub program_bytes: Option<u32>,
}

impl CompiledBundle {
    /// Finds a command descriptor by its alias name.
    pub fn command(&self, alias: &str) -> Option<&Command> {
        self.commands.commands.iter().find(|c| c.name == alias)
    }

    /// Serializes the compiled module to `.axmodel` container bytes.
    pub fn to_axmodel(&self) -> Result<Vec<u8>, String> {
        write_axmodel(&self.module)
    }

    /// Extracts raw `.neu` payload bytes from the `.axmodel`.
    pub fn to_neu(&self) -> Result<Vec<u8>, String> {
        let axmodel = self.to_axmodel()?;
        let span = find_dot_neu_span(&axmodel)?;
        Ok(axmodel[span.offset..span.offset + span.len].to_vec())
    }
}

/// Computes the maximum microcode byte size across all cores.
pub fn peak_code_bytes(module: &Module) -> u32 {
    let mut peak = 0u32;
    for core in &module.cores {
        let mut lines = 0usize;
        for block in &core.code {
            for stream in &block.streams {
                lines += stream.lines();
            }
        }
        peak = peak.max((lines * LINE_BYTES) as u32);
    }
    peak
}

/// Verifies every core's `.code` blocks occupy unique OCM addresses.
pub fn verify_residency(module: &Module) -> Result<ResidencyReport, String> {
    let mut code_blocks = Vec::with_capacity(module.cores.len());
    let mut ocm_slots = Vec::with_capacity(module.cores.len());
    for (core_idx, core) in module.cores.iter().enumerate() {
        let mut addrs: Vec<u32> = Vec::new();
        for block in &core.code {
            addrs.extend_from_slice(&block.ocm);
        }
        let total = addrs.len();
        addrs.sort_unstable();
        addrs.dedup();
        if addrs.len() != total {
            let overlaps = total - addrs.len();
            return Err(format!(
                "core {core_idx} has {overlaps} overlapping OCM code addresses"
            ));
        }
        code_blocks.push(core.code.len());
        ocm_slots.push(total);
    }
    Ok(ResidencyReport {
        core_count: module.cores.len(),
        code_blocks,
        ocm_slots,
        peak_code_bytes: peak_code_bytes(module),
        reloads: 0,
    })
}

fn compile_once(spec: &ResidentSpec) -> Result<(String, Commands, Module), String> {
    let source = spec.render();
    let parsed = Source::with_files(&source, &read_kernel)?;
    let cg_def = spec
        .knobs
        .command_group
        .map(|g| format!("command_group={g}"));
    let defs: Vec<&str> = match cg_def {
        Some(ref s) => vec![s.as_str()],
        None => Vec::new(),
    };
    let commands = parsed.commands(&defs)?;
    let module = parsed.module(&defs)?;
    Ok((source, commands, module))
}

/// Compiles a `ResidentSpec` and verifies zero OCM reloads.
pub fn compile_resident(spec: &ResidentSpec) -> Result<CompiledBundle, String> {
    spec.validate()?;
    let (mut source, mut commands, mut module) = compile_once(spec)?;
    let mut eff_bytes = spec.knobs.program_bytes;
    if eff_bytes.is_some() {
        let residency = verify_residency(&module)?;
        return Ok(CompiledBundle {
            source,
            commands,
            module,
            residency,
            program_bytes: eff_bytes,
        });
    }
    let mut fitted = spec.clone();
    for attempt in 0..3u32 {
        if let Ok(residency) = verify_residency(&module) {
            return Ok(CompiledBundle {
                source,
                commands,
                module,
                residency,
                program_bytes: eff_bytes,
            });
        }
        let ptrs = (module.inputs.len() + module.outputs.len() + module.shared.len() + 4) as u32;
        let code_start = 0x800u32.max((ptrs * 8).next_multiple_of(32));
        let target_end = (code_start + peak_code_bytes(&module)).next_multiple_of(1024);
        let needed = target_end.saturating_sub(0xbc00).max(1024) + attempt * 16_384;
        fitted.knobs.program_bytes = Some(needed);
        eff_bytes = Some(needed);
        (source, commands, module) = compile_once(&fitted)?;
    }
    let residency = verify_residency(&module)?;
    Ok(CompiledBundle {
        source,
        commands,
        module,
        residency,
        program_bytes: eff_bytes,
    })
}

/// Compiles one standalone primitive kernel with parameter overrides.
pub fn compile_primitive(
    primitive: Primitive,
    params: &[(&str, ParamValue)],
) -> Result<Module, String> {
    let parsed = Source::with_files(primitive.source(), &read_kernel)?;
    let owned: Vec<String> = params.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let defs: Vec<&str> = owned.iter().map(String::as_str).collect();
    parsed.module(&defs)
}
