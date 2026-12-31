//! Shared AX8860P kernel descriptor for recurrent kept-state ops.

use tessera_ax8860_axk::{LACKS, is_bf16};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, GUESS, Keeping, Kernel, KernelRef, Lanes, Launch, Load, Needs, Shape, Source, Step,
};

fn ax_needs() -> Needs {
    Needs {
        lanes: Lanes::Exactly(16),
        group_threads: 1,
        compiler: true,
        lacks: LACKS,
        ..Needs::NONE
    }
}

/// AX8860P kernel carrying an optional recurrent kept state.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = self.sizes.clone(),
    work = self.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = ax_needs(),
    accepts = accepts,
    emits = emits_at(self, 0, form),
    emits_at = emits_at,
    source = Source::only(Backend::Ax8860, self.text, self.name),
    launches = launches,
    commit = commit,
    load = load_of,
)]
pub(crate) struct StateKernel {
    pub name: &'static str,
    pub text: &'static str,
    pub sizes: Vec<usize>,
    pub work: usize,
    pub reads: Vec<&'static dyn Stored>,
    pub writes: Vec<&'static dyn Stored>,
    pub keeping: Option<Keeping>,
    pub commit_text: Option<&'static str>,
    pub load: Load,
}

fn accepts(k: &StateKernel, input: usize, form: &dyn Stored) -> bool {
    k.reads.get(input).is_some_and(|f| f.name() == form.name())
}

fn emits_at(k: &StateKernel, output: usize, form: &dyn Stored) -> bool {
    k.writes
        .get(output)
        .is_some_and(|f| f.name() == form.name())
}

fn commit(k: &StateKernel) -> Option<KernelRef> {
    let text = k.commit_text?;
    k.keeping?.twin(|next| StateKernel {
        text,
        keeping: Some(next),
        commit_text: None,
        ..k.clone()
    })
}

fn launches(k: &StateKernel, step: &Step) -> Vec<Launch> {
    let mut args: Vec<_> = (0..k.reads.len()).map(|i| step.read(i)).collect();
    args.push(step.out_at(0));
    if let Some(keeping) = k.keeping {
        args.push(keeping.keep(step));
    }
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), 1),
    }]
}

fn load_of(k: &StateKernel, _: usize) -> Option<Load> {
    Some(k.load.clone())
}

/// Returns `1` for f32, `0` for bf16, `None` otherwise.
pub(crate) fn fp32_flag(form: &dyn Stored) -> Option<usize> {
    is_bf16(form).map(|short| usize::from(!short))
}

/// Picks 1 or 4 cores from work and knobs.
pub(crate) fn pick_cores(work: usize, threshold: usize, max_cores: usize) -> usize {
    if max_cores >= 4 && work >= threshold.max(4) {
        4
    } else {
        1
    }
}
