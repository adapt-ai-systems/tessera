//! Shared AX8860P kernel wrappers for sparse and MLA ops.

use tessera_ax8860_axk::{Axk, Const, LACKS, is_bf16};
use tessera_graph::Op;
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::{
    Backend, GUESS, Keeping, Kernel, KernelRef, Lanes, Launch, Load, Needs, Read, Shape, Source,
    Step, T, Term, Tree,
};

const IDS_AXK: &str = include_str!("ids.axk");

/// Builds an `Axk` bundle including shared `ids.axk`.
pub(crate) const fn axk_with_ids(text: &'static str) -> Axk {
    Axk::including(text, &[("ids.axk", IDS_AXK)])
}

/// Resolves a compressed KV cache input (`Append` or `CacheComp`).
pub(crate) fn resolve_comp(
    tree: &Tree,
    id: T,
) -> Option<(usize, Read, Option<Read>, &'static dyn Stored)> {
    let node = tree.node(id);
    let (ki, read, dep, form) = if let Term::Op(Op::Append(k)) = node.term {
        (k, Read::Node(id), None, kv_read(node.form))
    } else if let Term::Op(Op::CacheComp(c)) = node.term {
        let form = kv_read(tree.kept_row_form(c.kept));
        (c.kept, Read::Kept(c.kept), Some(Read::Node(id)), form)
    } else {
        return None;
    };
    let (_, layout, ctx) = tree.kept_layout(ki)?;
    if layout.name() != "dense" || ctx == 0 {
        return None;
    }
    Some((ctx, read, dep, form))
}

fn sparse_needs() -> Needs {
    Needs {
        lanes: Lanes::Exactly(16),
        group_threads: 1,
        compiler: true,
        lacks: LACKS,
        ..Needs::NONE
    }
}

/// How an AX8860P kernel maps kept reads to `.axk` outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeptOut {
    None,
    Single(Keeping),
    Pair(Keeping),
}

/// AX8860P kernel supporting kept-state outputs and omitted dep reads.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.name,
    sizes = self.sizes.clone(),
    work = self.work,
    guess = GUESS * 0.2,
    shape = Shape::grid((1, 1), 1),
    needs = sparse_needs(),
    accepts = accepts,
    emits = emits_at(self, 0, form),
    emits_at = emits_at,
    source = Source::only(Backend::Ax8860, self.text, self.name),
    launches = launches,
    commit = commit,
    load = load_of,
)]
pub(crate) struct SparseKernel {
    pub name: &'static str,
    pub text: &'static str,
    pub sizes: Vec<usize>,
    pub work: usize,
    pub reads: Vec<&'static dyn Stored>,
    pub skip_tail: usize,
    pub writes: Vec<&'static dyn Stored>,
    pub kept_out: KeptOut,
    pub commit_text: Option<&'static str>,
    pub load: Load,
}

fn accepts(k: &SparseKernel, input: usize, form: &dyn Stored) -> bool {
    k.reads.get(input).is_some_and(|f| f.name() == form.name())
}

fn emits_at(k: &SparseKernel, output: usize, form: &dyn Stored) -> bool {
    k.writes
        .get(output)
        .is_some_and(|f| f.name() == form.name())
}

fn commit(k: &SparseKernel) -> Option<KernelRef> {
    let text = k.commit_text?;
    match k.kept_out {
        KeptOut::None => None,
        KeptOut::Single(kp) => kp.twin(|next| SparseKernel {
            text,
            kept_out: KeptOut::Single(next),
            commit_text: None,
            ..k.clone()
        }),
        KeptOut::Pair(kp) => kp.twin(|next| SparseKernel {
            text,
            kept_out: KeptOut::Pair(next),
            commit_text: None,
            ..k.clone()
        }),
    }
}

fn launches(k: &SparseKernel, step: &Step) -> Vec<Launch> {
    let used = k.reads.len().saturating_sub(k.skip_tail);
    let mut args: Vec<_> = (0..used).map(|i| step.read(i)).collect();
    args.push(step.out_at(0));
    match k.kept_out {
        KeptOut::None => {
            for i in 1..k.writes.len() {
                args.push(step.out_at(i));
            }
        }
        KeptOut::Single(kp) => args.push(kp.keep(step)),
        KeptOut::Pair(kp) => {
            args.push(step.read(k.reads.len() - 2));
            args.push(kp.keep(step));
        }
    }
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), 1),
    }]
}

fn load_of(k: &SparseKernel, _: usize) -> Option<Load> {
    Some(k.load.clone())
}

/// Picks 1 or 4 cores from work and knobs.
pub(crate) fn pick_cores(work: usize, threshold: usize, max_cores: usize) -> usize {
    if max_cores >= 4 && work >= threshold.max(4) {
        4
    } else {
        1
    }
}

/// Compiles `kernel` by halving three outer knobs and `last`.
pub(crate) fn compile_tiered(
    kernel: &Axk,
    tree: &Tree,
    base: &[(&'static str, usize)],
    consts: &[(&'static str, Const)],
    knobs: [(&'static str, usize); 3],
    last: (&'static str, usize),
) -> Option<(&'static str, usize, [usize; 3])> {
    let mut a = knobs[0].1.max(1);
    loop {
        let mut b = knobs[1].1.max(1);
        loop {
            let mut c = knobs[2].1.max(1);
            loop {
                let mut p = base.to_vec();
                p.extend([(knobs[0].0, a), (knobs[1].0, b), (knobs[2].0, c)]);
                if let Some((text, d)) =
                    kernel.largest_with(tree, &p, consts, last.0, last.1.max(1))
                {
                    return Some((text, d, [a, b, c]));
                }
                if c == 1 {
                    break;
                }
                c /= 2;
            }
            if b == 1 {
                break;
            }
            b /= 2;
        }
        if a == 1 {
            break;
        }
        a /= 2;
    }
    None
}

/// Returns `1` for f32, `0` for bf16, `None` otherwise.
pub(crate) fn fp32_flag(form: &dyn Stored) -> Option<usize> {
    is_bf16(form).map(|short| usize::from(!short))
}

/// Tail mask with `1.0` for `0..rem` and `0.0` beyond.
pub(crate) fn tail_mask(width: usize, tile: usize) -> Vec<i32> {
    let rem = width % tile;
    let len = if rem == 0 {
        16
    } else {
        rem.next_multiple_of(16)
    };
    let mut words = vec![0i32; len];
    let one = 1.0f32.to_bits().cast_signed();
    for w in words.iter_mut().take(if rem == 0 { len } else { rem }) {
        *w = one;
    }
    words
}

/// Base-256 RoPE turn constants duplicated for adjacent pairs `(2p, 2p+1)`.
pub(crate) fn turn_words(rope: usize, turned: usize, theta: f32) -> Vec<i32> {
    if rope == 0 {
        return vec![0; 8];
    }
    let half = rope / 2;
    let mut words = vec![0i32; 6 * rope];
    for p in 0..half.min(turned) {
        let freq = f64::from(1.0f32 / theta.powf((2 * p) as f32 / rope as f32));
        let half_turn = freq / std::f64::consts::TAU;
        for d in 0..3 {
            let scaled = half_turn * f64::from(1u32 << (8 * d));
            let hi = (scaled.fract() as f32) as f64;
            let lo = (scaled.fract() - hi) as f32;
            let (b_hi, b_lo) = ((hi as f32).to_bits() as i32, lo.to_bits() as i32);
            words[d * rope + 2 * p] = b_hi;
            words[d * rope + 2 * p + 1] = b_hi;
            words[(3 + d) * rope + 2 * p] = b_lo;
            words[(3 + d) * rope + 2 * p + 1] = b_lo;
        }
    }
    words
}

/// Packs adjacent-pair bf16 swap matrix into s32 words.
pub(crate) fn swap_words(rope: usize) -> Vec<i32> {
    if rope == 0 {
        return vec![0; 8];
    }
    let mut bf16s = vec![0u16; 128 * rope];
    let pos_one = (1.0f32.to_bits() >> 16) as u16;
    let neg_one = ((-1.0f32).to_bits() >> 16) as u16;
    for p in 0..rope / 2 {
        bf16s[2 * p * rope + 2 * p + 1] = neg_one;
        bf16s[(2 * p + 1) * rope + 2 * p] = pos_one;
    }
    pack_bf16_words(&bf16s)
}

/// Base-256 RoPE turn constants duplicated for halves `(p, p + half)`.
pub(crate) fn turn_words_halves(rotary: usize, r_pad: usize, theta: f32) -> Vec<i32> {
    if rotary == 0 {
        return vec![0; 8];
    }
    let half = rotary / 2;
    let mut words = vec![0i32; 6 * r_pad];
    for p in 0..half {
        let freq = f64::from(1.0f32 / theta.powf((2 * p) as f32 / rotary as f32));
        let half_turn = freq / std::f64::consts::TAU;
        for d in 0..3 {
            let scaled = half_turn * f64::from(1u32 << (8 * d));
            let hi = (scaled.fract() as f32) as f64;
            let lo = (scaled.fract() - hi) as f32;
            let (b_hi, b_lo) = ((hi as f32).to_bits() as i32, lo.to_bits() as i32);
            words[d * r_pad + p] = b_hi;
            words[d * r_pad + p + half] = b_hi;
            words[(3 + d) * r_pad + p] = b_lo;
            words[(3 + d) * r_pad + p + half] = b_lo;
        }
    }
    words
}

/// Packs halves-pair bf16 swap matrix into s32 words.
pub(crate) fn hswap_words(rotary: usize, r_pad: usize) -> Vec<i32> {
    if rotary == 0 {
        return vec![0; 8];
    }
    let half = rotary / 2;
    let mut bf16s = vec![0u16; 128 * r_pad];
    let pos_one = (1.0f32.to_bits() >> 16) as u16;
    let neg_one = ((-1.0f32).to_bits() >> 16) as u16;
    for p in 0..half {
        bf16s[p * r_pad + p + half] = neg_one;
        bf16s[(p + half) * r_pad + p] = pos_one;
    }
    pack_bf16_words(&bf16s)
}

fn pack_bf16_words(bf16s: &[u16]) -> Vec<i32> {
    let mut words = Vec::with_capacity(bf16s.len() / 2);
    for &[a, b] in bf16s.as_chunks::<2>().0 {
        words.push((u32::from(a) | (u32::from(b) << 16)) as i32);
    }
    words
}
