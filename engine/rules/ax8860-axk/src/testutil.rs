//! Runs plans on the simulated chip against the reference.

use ax_sim::exec::{ADDRESS_UNIT, Chip, Kernel, Memory};
use ax_tinyc::asm::{parse, write_axmodel};
use std::collections::HashMap;
use tessera_gpukit::{backend::Backend, platform::Asked, platform::Platform};
use tessera_graph::{DimName, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Device, Extent, Limits, Pins, Plan, Slot, Source, lower};
use tessera_testkit::{Noise, fill_port, weights};

/// The planner's view of one chip.
pub fn device(pins: Pins) -> Device {
    let mut limits = Limits::assumed();
    (limits.lanes, limits.group_threads) = (16, 1);
    let chip = Platform::new(Asked {
        backend: Backend::Ax8860.name(),
        arch: "neutron-v7".into(),
        name: "AX8860P".into(),
        driver: String::new(),
        limits,
        units: 4,
        bandwidth: 215e9,
        integrated: true,
        memory: 88 << 30,
    });
    Device::default().on(chip).pinned(pins)
}

/// The bytes of a tensor in `form`.
fn stored(t: &Tensor, form: &'static dyn Stored) -> Vec<u8> {
    match t.floats() {
        Ok(values) => form.pack_shape(&t.shape, values),
        Err(_) => t.bytes().to_vec(),
    }
}

/// The values that `form` keeps of `t`.
fn rounded(t: &Tensor, form: &'static dyn Stored) -> Tensor {
    // The planar form has the same values as its blocks.
    let form = match form.name() {
        "mxfp4p" => tessera_lower::form::named("mxfp4").unwrap(),
        _ => form,
    };
    match t.floats() {
        Ok(values) => Tensor::f32(t.shape.clone(), form.unpack_all(&form.pack(values))),
        Err(_) => t.clone(),
    }
}

/// Chip memory, with kept rows that stay between plans.
pub struct Board {
    memory: Memory,
    kept: HashMap<u32, (u64, usize)>,
}

impl Default for Board {
    fn default() -> Self {
        Self {
            memory: Memory::new(),
            kept: HashMap::new(),
        }
    }
}

impl Board {
    fn alloc(&self, bytes: usize) -> u64 {
        let bytes = bytes.max(ADDRESS_UNIT as usize) as u64;
        self.memory.alloc(bytes, 4096, false).unwrap().0
    }

    /// Runs `plan` and returns the bytes of its outputs.
    pub fn run(&mut self, plan: &Plan, weights: &[Tensor], inputs: &[Tensor]) -> Vec<Vec<u8>> {
        let mut at: Vec<u64> = plan.buffers.iter().map(|&b| self.alloc(b)).collect();
        for &(index, slot) in &plan.kept {
            let bytes = plan.buffers[slot.buffer as usize];
            let fresh = at[slot.buffer as usize];
            let held = *self.kept.entry(index).or_insert((fresh, bytes));
            assert_eq!(held.1, bytes, "the kept rows changed their size");
            at[slot.buffer as usize] = held.0;
        }
        let address = |slot: &Slot| at[slot.buffer as usize] + slot.start() as u64;
        for loaded in &plan.weights {
            let bytes = stored(&weights[loaded.weight as usize], loaded.slot.form);
            self.memory.write(address(&loaded.slot), &bytes).unwrap();
        }
        for (slot, t) in plan.inputs.iter().zip(inputs) {
            let bytes = stored(t, slot.form);
            self.memory.write(address(slot), &bytes).unwrap();
        }
        for step in &plan.steps {
            let Source::Fixed { text, .. } = step.kernel.source() else {
                panic!("{} has no text", step.rule)
            };
            let model = write_axmodel(&parse(text[Backend::Ax8860]).unwrap()).unwrap();
            let kernel = Kernel::from_axmodel(&model).unwrap();
            for launch in step.launches() {
                let mut tensors = launch.args.iter().map(|arg| match arg {
                    Arg::Buffer(slot, Extent::Fixed(skip)) => {
                        at[slot.buffer as usize] + slot.at(*skip) as u64
                    }
                    other => panic!("{} has the argument {other:?}", step.rule),
                });
                let mut args = Vec::new();
                for region in kernel.inputs().iter().chain(kernel.outputs()) {
                    // The runtime gives a byte offset of 0.
                    args.push(match region.name.ends_with("_offset") {
                        true => self.alloc(region.bytes as usize),
                        false => tensors.next().expect("an argument for each tensor"),
                    });
                }
                assert_eq!(tensors.next(), None, "{} has more arguments", step.rule);
                let ran = Chip::default().run(&kernel, &args, &mut self.memory);
                ran.unwrap_or_else(|e| panic!("{}: {e}", step.rule));
            }
        }
        let mut outputs = Vec::new();
        for output in &plan.outputs {
            let mut bytes = vec![0; output.slot.bytes()];
            self.memory.read(address(&output.slot), &mut bytes).unwrap();
            outputs.push(bytes);
        }
        outputs
    }
}

/// Runs a graph on the chip and the reference.
pub struct Parity<'a> {
    graph: &'a Graph,
    /// The graph for the chip. It can have bf16 ports.
    pub planned: &'a Graph,
    weights: Vec<Tensor>,
    pub device: Device,
    board: Board,
    store: Store,
    noise: Noise,
}

impl<'a> Parity<'a> {
    pub fn new(graph: &'a Graph, pins: Pins) -> Self {
        let mut noise = Noise(1);
        Self {
            graph,
            planned: graph,
            weights: weights(graph, &mut noise),
            device: device(pins),
            board: Board::default(),
            store: Store::default(),
            noise,
        }
    }

    /// Noise for each input of the entry.
    pub fn inputs(&mut self, sizes: &[(DimName, u64)]) -> Vec<Tensor> {
        let mut inputs = Vec::new();
        for port in &self.graph.entries[0].inputs {
            let t = fill_port(self.graph, port, sizes, None, &mut self.noise);
            inputs.push(t.expect("an input with known sizes"));
        }
        inputs
    }

    /// Launches steps from `rules`. Returns chip and reference outputs.
    pub fn outputs(
        &mut self,
        sizes: &[(DimName, u64)],
        inputs: &[Tensor],
        rules: &[&str],
    ) -> Vec<[Tensor; 2]> {
        let plan = lower(self.planned, 0, sizes, &self.device).unwrap();
        let used: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
        assert_eq!(used, rules);
        let mut weights = self.weights.clone();
        for loaded in &plan.weights {
            let w = &mut weights[loaded.weight as usize];
            *w = rounded(w, loaded.slot.form);
        }
        let mut given = Vec::new();
        for (slot, t) in plan.inputs.iter().zip(inputs) {
            given.push(rounded(t, slot.form));
        }
        let got = self.board.run(&plan, &weights, &given);
        let want = run_kept(self.graph, &weights, &mut self.store, 0, &given).unwrap();
        let mut pairs = Vec::new();
        for ((bytes, out), want) in got.iter().zip(&plan.outputs).zip(want) {
            let got = match want.floats() {
                Ok(_) => Tensor::f32(want.shape.to_vec(), out.slot.form.unpack_all(bytes)),
                Err(_) => {
                    let mut got = Tensor::zeros(want.shape.to_vec(), want.dtype());
                    got.bytes_mut().copy_from_slice(bytes);
                    got
                }
            };
            pairs.push([got, want]);
        }
        pairs
    }

    /// Launches steps from `rules`. Returns the relative RMS error.
    pub fn step(&mut self, sizes: &[(DimName, u64)], inputs: &[Tensor], rules: &[&str]) -> f64 {
        let mut most = 0.0f64;
        for [got, want] in self.outputs(sizes, inputs, rules) {
            match (got.floats(), want.floats()) {
                (Ok(got), Ok(want)) => most = most.max(rms_error(got, want)),
                _ => assert_eq!(got.bytes(), want.bytes()),
            }
        }
        most
    }
}

/// Prefills 9 rows, then decodes. Returns the largest logit error.
pub fn decode(g: &Graph, pins: Pins) -> f64 {
    use DimName::{Context, Rows, Seqs};
    let mut parity = Parity::new(g, pins);
    let mut most = 0.0f64;
    // Rows go to 3 slots in turn.
    for (first, rows) in [(0u32, 9u32), (9, 1), (10, 2)] {
        let sizes = [(Seqs, 4), (Rows, rows.into()), (Context, 16)];
        let plan = lower(g, 0, &sizes, &parity.device).unwrap();
        let rules: Vec<&str> = plan.steps.iter().map(|s| s.rule).collect();
        let foreign = rules.iter().find(|r| !r.starts_with("ax8860_"));
        assert_eq!(foreign, None, "{rules:?}");
        let mut x = parity.inputs(&sizes);
        for (t, port) in x.iter_mut().zip(&g.entries[0].inputs) {
            let place: fn(u32) -> u32 = match port.role {
                Role::Positions => |r| r / 3,
                Role::Slots => |r| r % 3,
                _ => continue,
            };
            *t = Tensor::u32(t.shape.clone(), (first..first + rows).map(place).collect());
        }
        let outputs = parity.outputs(&sizes, &x, &rules);
        let [[tokens, _], [logits, want]] = outputs.try_into().unwrap();
        let logits = logits.floats().unwrap();
        most = most.max(rms_error(logits, want.floats().unwrap()));
        // Near ties can pick other tokens than the reference.
        let width = logits.len() / rows as usize;
        for (row, token) in tokens.indices().unwrap().into_iter().enumerate() {
            let row = &logits[row * width..][..width];
            let mut best = 0;
            for (at, &value) in row.iter().enumerate() {
                if value > row[best] {
                    best = at;
                }
            }
            assert_eq!(token, best, "the first largest logit");
        }
    }
    most
}

/// The RMS error of `got`, relative to `want`.
fn rms_error(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "the outputs have other sizes");
    let (mut error, mut signal) = (0.0f64, 0.0f64);
    for (g, w) in got.iter().zip(want) {
        error += f64::from(g - w).powi(2);
        signal += f64::from(*w).powi(2);
    }
    assert!(
        error.is_finite() && signal > 0.0,
        "the output is not usable"
    );
    (error / signal).sqrt()
}

/// Pins for bf16 weights and bf16 rows between steps.
pub fn bf16_pins() -> Pins {
    let bf16 = tessera_lower::form::named("bf16").unwrap();
    Pins {
        activations: bf16,
        ..Pins::all(bf16)
    }
}
