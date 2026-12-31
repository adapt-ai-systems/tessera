//! Data-driven model architecture descriptors and preset configurations.

use crate::primitives::Primitive;
use crate::spec::{CommandSpec, HashBuf, KernelKnobs, ResidentSpec};

/// Full causal self-attention block dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullAttnSpec {
    pub heads: u32,
    pub shared: u32,
    pub channels: u32,
    pub context: u32,
    pub turned: u32,
    pub in_outputs: u32,
    pub out_inputs: u32,
}

/// Selected-context MXFP8 multi-head latent attention block dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedMlaSpec {
    pub heads: u32,
    pub kv_dim: u32,
    pub q_rank_raw: u32,
    pub q_rank_pad: u32,
    pub rotary: u32,
    pub window: u32,
    pub selected: u32,
    pub total: u32,
    pub o_groups: u32,
    pub o_rank: u32,
    pub idx_out: Option<u32>,
    pub engram_dims: Option<(u32, u32)>,
    pub gate_proj_out: Option<u32>,
    pub wkv_out: Option<u32>,
    pub mtp_main: bool,
    pub markov_vocab: Option<u32>,
}

/// NVFP4 projection-only MLA dimensions for host-attended models.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlaProjSpec {
    pub q_a_kv_a_out: u32,
    pub q_latent: u32,
    pub q_tp_out: u32,
    pub o_tp_in: u32,
}

/// Linear recurrent attention block dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentSpec {
    pub heads: u32,
    pub shared: u32,
    pub channels: u32,
    pub taps: u32,
    pub in_outputs: u32,
    pub out_inputs: u32,
}

/// Residual stream mixing and normalization topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NormSpec {
    None,
    HyperMix {
        streams: u32,
        rank: u32,
        routes: u32,
    },
    ShiftedHyper {
        streams: u32,
    },
}

/// Dense gated MLP block dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseFfnSpec {
    pub inner: u32,
    pub joined: Option<u32>,
    pub buffers: Option<u32>,
}

/// Mixture-of-experts execution layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoeSpec {
    None,
    Slots {
        inner: u32,
        experts: u32,
        gate_up_buffers: Option<u32>,
        down_buffers: Option<u32>,
    },
    Split {
        slices_lo: u32,
        slices_hi: u32,
        joined: u32,
        up_buffers: Option<u32>,
        down_buffers: Option<u32>,
    },
}

/// Speculative drafter projection dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterSpec {
    pub in_dim: u32,
    pub qkv_out: u32,
    pub out_in: u32,
    pub small_out: u32,
    pub gated_inner: u32,
    pub buffers: Option<u32>,
}

/// Model-agnostic architectural specification for dynamic resident compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelArchConfig {
    pub name: String,
    pub hidden: u32,
    pub vocab_chunk: u32,
    pub tp_ranks: u32,
    pub standalone_all_reduce: bool,
    pub norm: NormSpec,
    pub recurrent: Option<RecurrentSpec>,
    pub full_attn: Option<FullAttnSpec>,
    pub selected_mla: Option<SelectedMlaSpec>,
    pub mla_proj: Option<MlaProjSpec>,
    pub dense_ffn: Option<DenseFfnSpec>,
    pub moe: MoeSpec,
    pub drafter: Option<DrafterSpec>,
    pub batch_buckets: Vec<u32>,
}

fn product_cmd(
    alias: &str,
    primitive: Primitive,
    knobs: &KernelKnobs,
    batch: u32,
    inputs: u32,
    outputs: u32,
) -> CommandSpec {
    let cmd = CommandSpec::new(alias, primitive)
        .param("n_cores", knobs.n_cores)
        .param("batch", batch)
        .param("inputs", inputs)
        .param("outputs", outputs)
        .param("joined", knobs.joined)
        .param("buffers", knobs.buffers);
    if primitive == Primitive::ProductMxfp8 {
        cmd.param("sum_buffers", knobs.mxfp8_sum_buffers)
    } else {
        cmd
    }
}

struct SplitParams {
    slices: u32,
    joined: u32,
    up_buffers: u32,
    down_buffers: u32,
    rounds: u32,
    rank: u32,
}

fn split_cmd(
    alias: &str,
    knobs: &KernelKnobs,
    batch: u32,
    hidden: u32,
    p: &SplitParams,
) -> CommandSpec {
    let mut cmd = CommandSpec::new(alias, Primitive::SplitExpertsNvfp4)
        .param("n_cores", knobs.n_cores)
        .param("batch", batch)
        .param("slices", p.slices)
        .param("hidden", hidden)
        .param("up_buffers", p.up_buffers)
        .param("down_buffers", p.down_buffers)
        .param("joined", p.joined)
        .param("most", knobs.split_experts_most)
        .param("apart", u32::from(knobs.split_experts_apart))
        .param("param_buffers", knobs.param_buffers)
        .param("rounds", p.rounds);
    if p.rounds > 0 {
        cmd = cmd
            .param("rank", p.rank)
            .param("channels", knobs.c2c_channels);
    }
    cmd
}

impl ModelArchConfig {
    /// Computes a deterministic 64-bit architectural fingerprint.
    pub fn arch_hash(&self) -> u64 {
        let mut h = HashBuf::new();
        h.write_str(&self.name);
        h.write_u32(self.hidden);
        h.write_u32(self.vocab_chunk);
        h.write_u32(self.tp_ranks);
        h.write_bool(self.standalone_all_reduce);
        match self.norm {
            NormSpec::None => h.write_u32(0),
            NormSpec::HyperMix {
                streams,
                rank,
                routes,
            } => {
                h.write_u32(1);
                h.write_u32(streams);
                h.write_u32(rank);
                h.write_u32(routes);
            }
            NormSpec::ShiftedHyper { streams } => {
                h.write_u32(2);
                h.write_u32(streams);
            }
        }
        if let Some(ref r) = self.recurrent {
            h.write_bool(true);
            for v in [
                r.heads,
                r.shared,
                r.channels,
                r.taps,
                r.in_outputs,
                r.out_inputs,
            ] {
                h.write_u32(v);
            }
        } else {
            h.write_bool(false);
        }
        if let Some(ref a) = self.full_attn {
            h.write_bool(true);
            for v in [
                a.heads,
                a.shared,
                a.channels,
                a.context,
                a.turned,
                a.in_outputs,
                a.out_inputs,
            ] {
                h.write_u32(v);
            }
        } else {
            h.write_bool(false);
        }
        if let Some(ref m) = self.selected_mla {
            h.write_bool(true);
            for v in [
                m.heads,
                m.kv_dim,
                m.q_rank_raw,
                m.q_rank_pad,
                m.rotary,
                m.window,
                m.selected,
                m.total,
                m.o_groups,
                m.o_rank,
            ] {
                h.write_u32(v);
            }
            h.write_opt(m.idx_out);
            h.write_opt(m.engram_dims.map(|d| d.0));
            h.write_opt(m.engram_dims.map(|d| d.1));
            h.write_opt(m.gate_proj_out);
            h.write_opt(m.wkv_out);
            h.write_bool(m.mtp_main);
            h.write_opt(m.markov_vocab);
        } else {
            h.write_bool(false);
        }
        if let Some(ref p) = self.mla_proj {
            h.write_bool(true);
            for v in [p.q_a_kv_a_out, p.q_latent, p.q_tp_out, p.o_tp_in] {
                h.write_u32(v);
            }
        } else {
            h.write_bool(false);
        }
        if let Some(ref d) = self.dense_ffn {
            h.write_bool(true);
            h.write_u32(d.inner);
            h.write_opt(d.joined);
            h.write_opt(d.buffers);
        } else {
            h.write_bool(false);
        }
        match self.moe {
            MoeSpec::None => h.write_u32(0),
            MoeSpec::Slots {
                inner,
                experts,
                gate_up_buffers,
                down_buffers,
            } => {
                h.write_u32(1);
                h.write_u32(inner);
                h.write_u32(experts);
                h.write_opt(gate_up_buffers);
                h.write_opt(down_buffers);
            }
            MoeSpec::Split {
                slices_lo,
                slices_hi,
                joined,
                up_buffers,
                down_buffers,
            } => {
                h.write_u32(2);
                h.write_u32(slices_lo);
                h.write_u32(slices_hi);
                h.write_u32(joined);
                h.write_opt(up_buffers);
                h.write_opt(down_buffers);
            }
        }
        if let Some(ref dr) = self.drafter {
            h.write_bool(true);
            for v in [
                dr.in_dim,
                dr.qkv_out,
                dr.out_in,
                dr.small_out,
                dr.gated_inner,
            ] {
                h.write_u32(v);
            }
            h.write_opt(dr.buffers);
        } else {
            h.write_bool(false);
        }
        h.finish()
    }

    /// Builds a structured `ResidentSpec` for a batch and rank.
    pub fn build_spec(
        &self,
        batch: u32,
        rank: u32,
        knobs: &KernelKnobs,
    ) -> Result<ResidentSpec, String> {
        if batch == 0 {
            return Err("batch must be positive".into());
        }
        if self.tp_ranks == 0 || !self.tp_ranks.is_power_of_two() {
            return Err(format!(
                "tp_ranks must be a power of two, got {}",
                self.tp_ranks
            ));
        }
        if rank >= self.tp_ranks {
            return Err(format!("rank {rank} out of range for tp={}", self.tp_ranks));
        }
        knobs.validate()?;
        let rounds = self.tp_ranks.trailing_zeros();
        let mut spec = ResidentSpec::new(format!("{}_resident", self.name), knobs.clone());

        let slots_before_attn = matches!(self.norm, NormSpec::HyperMix { .. });
        if slots_before_attn {
            self.push_slot_moe(&mut spec, "experts", batch, knobs);
        }
        if let NormSpec::HyperMix {
            streams, rank: hr, ..
        } = self.norm
        {
            spec.push(
                CommandSpec::new("mix", Primitive::HyperMixNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("streams", streams)
                    .param("hidden", self.hidden)
                    .param("rank", hr),
            );
            spec.push(
                CommandSpec::new("step", Primitive::HyperStepNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("streams", streams)
                    .param("hidden", self.hidden)
                    .param("rank", hr),
            );
        }

        self.push_recurrent_and_full(&mut spec, batch, knobs);
        self.push_selected_mla(&mut spec, batch, rounds, rank, knobs);
        self.push_mla_proj(&mut spec, batch, knobs);

        if let Some(ref dense) = self.dense_ffn {
            let joined = dense.joined.unwrap_or(knobs.joined).min(4);
            let buffers = dense.buffers.unwrap_or(knobs.buffers);
            spec.push(
                CommandSpec::new("dense_mlp", Primitive::GatedBlockNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("inputs", self.hidden)
                    .param("inner", dense.inner)
                    .param("joined", joined)
                    .param("buffers", buffers),
            );
        }

        if !slots_before_attn {
            self.push_slot_moe(&mut spec, "moe_experts", batch, knobs);
        }

        if let NormSpec::HyperMix {
            streams,
            rank: hr,
            routes,
        } = self.norm
        {
            spec.push(
                CommandSpec::new("mix_router", Primitive::HyperMixNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("streams", streams)
                    .param("hidden", self.hidden)
                    .param("rank", hr)
                    .param("routes", routes),
            );
            spec.push(
                CommandSpec::new("step_router", Primitive::HyperStepNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("streams", streams)
                    .param("hidden", self.hidden)
                    .param("rank", hr)
                    .param("routes", routes),
            );
        }

        spec.push(product_cmd(
            "head",
            Primitive::ProductNvfp4,
            knobs,
            batch,
            self.hidden,
            self.vocab_chunk,
        ));

        if let Some(ref dr) = self.drafter {
            spec.push(product_cmd(
                "draft_in",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                dr.in_dim,
                self.hidden,
            ));
            spec.push(product_cmd(
                "draft_qkv",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                self.hidden,
                dr.qkv_out,
            ));
            spec.push(product_cmd(
                "draft_out",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                dr.out_in,
                self.hidden,
            ));
            spec.push(product_cmd(
                "draft_small",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                self.hidden,
                dr.small_out,
            ));
            spec.push(
                CommandSpec::new("draft_block", Primitive::GatedBlockNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("inputs", self.hidden)
                    .param("inner", dr.gated_inner)
                    .param("joined", knobs.joined.min(4))
                    .param("buffers", dr.buffers.unwrap_or(knobs.buffers)),
            );
        }

        if rounds > 0 && self.standalone_all_reduce {
            let parts = knobs.c2c_channels << rounds;
            let total = batch * self.hidden;
            if !total.is_multiple_of(parts) {
                return Err(format!(
                    "batch*hidden ({total}) not divisible by c2c parts ({parts})"
                ));
            }
            spec.push(
                CommandSpec::new("all_reduce_hid", Primitive::C2cAllReduceHalving)
                    .param("n_cores", knobs.n_cores)
                    .param("rounds", rounds)
                    .param("rank", rank)
                    .param("channels", knobs.c2c_channels)
                    .param("lines", 1u32)
                    .param("width", total / parts),
            );
        }

        spec.validate()?;
        Ok(spec)
    }

    fn push_slot_moe(&self, spec: &mut ResidentSpec, alias: &str, batch: u32, knobs: &KernelKnobs) {
        if let MoeSpec::Slots {
            inner,
            experts,
            gate_up_buffers,
            down_buffers,
        } = self.moe
        {
            spec.push(
                CommandSpec::new(alias, Primitive::ExpertSlotsNvfp4)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("hidden", self.hidden)
                    .param("inner", inner)
                    .param("experts", experts)
                    .param("gate_up_buffers", gate_up_buffers.unwrap_or(knobs.buffers))
                    .param("down_buffers", down_buffers.unwrap_or(knobs.buffers)),
            );
        }
    }

    fn push_recurrent_and_full(&self, spec: &mut ResidentSpec, batch: u32, knobs: &KernelKnobs) {
        if let Some(ref rec) = self.recurrent {
            spec.push(product_cmd(
                "gdn_in",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                self.hidden,
                rec.in_outputs,
            ));
        }
        if let Some(ref fa) = self.full_attn {
            spec.push(product_cmd(
                "qsa_in",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                self.hidden,
                fa.in_outputs,
            ));
        }
        if let Some(ref rec) = self.recurrent {
            spec.push(
                CommandSpec::new("gdn_conv", Primitive::CausalConvHeadsBf16)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("heads", rec.heads)
                    .param("shared", rec.shared)
                    .param("channels", rec.channels)
                    .param("taps", rec.taps)
                    .param("stride", rec.in_outputs),
            );
            let state_heads = rec.heads * rec.shared;
            spec.push(
                CommandSpec::new("gdn_state", Primitive::RecurrentStateBf16)
                    .param("n_cores", knobs.n_cores)
                    .param("heads", state_heads)
                    .param("shared", rec.shared)
                    .param("rows", 2 * batch),
            );
            spec.push(
                CommandSpec::new("gdn_state_update", Primitive::RecurrentStateBf16)
                    .param("n_cores", knobs.n_cores)
                    .param("heads", state_heads)
                    .param("shared", rec.shared)
                    .param("rows", 2 * batch)
                    .param("update", 1u32),
            );
        }
        if batch.is_multiple_of(2) && batch <= 128 {
            if let Some(ref rec) = self.recurrent {
                spec.push(
                    CommandSpec::new("gdn_solve", Primitive::RecurrentSolveBf16)
                        .param("n_cores", knobs.n_cores)
                        .param("batch", batch)
                        .param("heads", rec.heads)
                        .param("shared", rec.shared)
                        .param("channels", rec.channels)
                        .param("stride", rec.in_outputs),
                );
            }
            if let Some(ref fa) = self.full_attn {
                spec.push(
                    CommandSpec::new("qsa_attend", Primitive::FullAttentionBf16)
                        .param("n_cores", knobs.n_cores)
                        .param("batch", batch)
                        .param("heads", fa.heads)
                        .param("shared", fa.shared)
                        .param("channels", fa.channels)
                        .param("context", fa.context)
                        .param("stride", fa.in_outputs)
                        .param("turned", fa.turned),
                );
            }
        }
        let block_out_in = self
            .recurrent
            .as_ref()
            .map(|r| r.out_inputs)
            .or_else(|| self.full_attn.as_ref().map(|a| a.out_inputs));
        if let Some(in_w) = block_out_in {
            spec.push(product_cmd(
                "block_out",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                in_w,
                self.hidden,
            ));
        }
    }

    fn push_selected_mla(
        &self,
        spec: &mut ResidentSpec,
        batch: u32,
        rounds: u32,
        rank: u32,
        knobs: &KernelKnobs,
    ) {
        let Some(ref mla) = self.selected_mla else {
            return;
        };
        for (alias, b) in [("attn", 1u32), ("attn_rows", batch)] {
            spec.push(
                CommandSpec::new(alias, Primitive::SelectedAttentionBf16)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", b)
                    .param("heads", mla.heads)
                    .param("width", mla.kv_dim)
                    .param("window", mla.window)
                    .param("selected", mla.selected)
                    .param("total", mla.total)
                    .param("split_cores", u32::from(knobs.attn_split_cores)),
            );
        }
        if knobs.short_window + knobs.short_selected > 0 {
            spec.push(
                CommandSpec::new("attn_short", Primitive::SelectedAttentionBf16)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("heads", mla.heads)
                    .param("width", mla.kv_dim)
                    .param("window", knobs.short_window)
                    .param("selected", knobs.short_selected)
                    .param("total", mla.total)
                    .param("split_cores", u32::from(knobs.attn_split_cores)),
            );
        }
        if matches!(batch, 4 | 8 | 16) && batch.is_multiple_of(knobs.n_cores) {
            spec.push(
                CommandSpec::new("attn_multi_slot", Primitive::MultiSlotAttentionBf16)
                    .param("n_cores", knobs.n_cores)
                    .param("slots", batch)
                    .param("heads", mla.heads)
                    .param("width", mla.kv_dim)
                    .param("window", mla.window)
                    .param("selected", mla.selected)
                    .param("total", mla.total)
                    .param("kv_tile", knobs.attn_kv_tile)
                    .param("q_tile", knobs.attn_q_tile)
                    .param("slot_buffers", knobs.attn_slot_buffers),
            );
        }
        let mut attn_out = CommandSpec::new("attn_out", Primitive::AttentionOutMxfp8)
            .param("n_cores", knobs.n_cores)
            .param("batch", batch)
            .param("heads", mla.heads)
            .param("width", mla.kv_dim)
            .param("rotary", mla.rotary)
            .param("groups", mla.o_groups)
            .param("rank_of_group", mla.o_rank)
            .param("outputs", self.hidden)
            .param("a_buffers", knobs.attn_out_buffers)
            .param("b_buffers", knobs.attn_out_b_buffers)
            .param("mxfp8_pass", knobs.mxfp8_pass)
            .param("early", knobs.attn_out_early)
            .param("rounds", rounds);
        if rounds > 0 {
            attn_out = attn_out
                .param("rank", rank)
                .param("channels", knobs.c2c_channels);
        }
        spec.push(attn_out);

        if let MoeSpec::Split {
            slices_lo,
            slices_hi,
            joined,
            up_buffers,
            down_buffers,
        } = self.moe
        {
            let up_b = up_buffers.unwrap_or(knobs.up_buffers);
            let dn_b = down_buffers.unwrap_or(knobs.down_buffers);
            let (lo, hi, eff_joined) = knobs.split_tier(batch, slices_lo, slices_hi, joined);
            for (alias, slices) in [("experts_lo", lo), ("experts_hi", hi)] {
                let p = SplitParams {
                    slices,
                    joined: eff_joined,
                    up_buffers: up_b,
                    down_buffers: dn_b,
                    rounds,
                    rank,
                };
                spec.push(split_cmd(alias, knobs, batch, self.hidden, &p));
            }
        }

        if let NormSpec::ShiftedHyper { streams } = self.norm {
            spec.push(
                CommandSpec::new("hyper_step", Primitive::ShiftedHyperStep)
                    .param("n_cores", knobs.n_cores)
                    .param("batch", batch)
                    .param("streams", streams)
                    .param("hidden", self.hidden),
            );
        }

        if let Some(gate_out) = mla.gate_proj_out {
            spec.push(product_cmd(
                "gate_proj",
                Primitive::ProductNvfp4,
                knobs,
                batch,
                self.hidden,
                gate_out,
            ));
        }
        spec.push(
            CommandSpec::new("attn_in", Primitive::AttentionInMxfp8)
                .param("n_cores", knobs.n_cores)
                .param("batch", batch)
                .param("inputs", self.hidden)
                .param("rank_of_query", mla.q_rank_raw)
                .param("q_rank_pad", mla.q_rank_pad)
                .param("heads", mla.heads)
                .param("width", mla.kv_dim)
                .param("rotary", mla.rotary)
                .param("early", knobs.attn_in_early),
        );
        if let Some(idx_out) = mla.idx_out {
            spec.push(product_cmd(
                "idx_q",
                Primitive::ProductMxfp8,
                knobs,
                batch,
                mla.q_rank_pad,
                idx_out,
            ));
        }
        if let Some(wkv_out) = mla.wkv_out {
            spec.push(product_cmd(
                "wkv",
                Primitive::ProductMxfp8,
                knobs,
                batch,
                self.hidden,
                wkv_out,
            ));
        }
        if let Some((e_in, e_out)) = mla.engram_dims {
            spec.push(product_cmd(
                "engram_wkv",
                Primitive::ProductMxfp8,
                knobs,
                batch,
                e_in,
                e_out,
            ));
        }
        if mla.mtp_main {
            spec.push(product_cmd(
                "mtp_main",
                Primitive::ProductMxfp8,
                knobs,
                batch,
                self.hidden,
                self.hidden,
            ));
        }
        if let Some(mv) = mla.markov_vocab {
            spec.push(product_cmd(
                "markov_head",
                Primitive::ProductMxfp8,
                knobs,
                1,
                mla.kv_dim,
                mv,
            ));
        }
    }

    fn push_mla_proj(&self, spec: &mut ResidentSpec, batch: u32, knobs: &KernelKnobs) {
        let Some(ref p) = self.mla_proj else {
            return;
        };
        spec.push(product_cmd(
            "q_a_kv_a",
            Primitive::ProductNvfp4,
            knobs,
            batch,
            self.hidden,
            p.q_a_kv_a_out,
        ));
        spec.push(product_cmd(
            "q_b",
            Primitive::ProductNvfp4,
            knobs,
            batch,
            p.q_latent,
            p.q_tp_out,
        ));
        spec.push(product_cmd(
            "o_proj",
            Primitive::ProductNvfp4,
            knobs,
            batch,
            p.o_tp_in,
            self.hidden,
        ));
    }

    /// Returns default runtime knobs seeded with this architecture's buckets.
    pub fn default_knobs(&self) -> KernelKnobs {
        KernelKnobs {
            batch_buckets: self.batch_buckets.clone(),
            ..KernelKnobs::default()
        }
    }

    /// Hybrid GDN + FullAttention + HyperMix + Slot-MoE + Drafter preset.
    pub fn qwen4() -> Self {
        Self {
            name: "qwen4".into(),
            hidden: 2048,
            vocab_chunk: 27_648,
            tp_ranks: 1,
            standalone_all_reduce: false,
            norm: NormSpec::HyperMix {
                streams: 4,
                rank: 256,
                routes: 384,
            },
            recurrent: Some(RecurrentSpec {
                heads: 16,
                shared: 2,
                channels: 128,
                taps: 4,
                in_outputs: 12_800,
                out_inputs: 4096,
            }),
            full_attn: Some(FullAttnSpec {
                heads: 16,
                shared: 8,
                channels: 256,
                context: 2048,
                turned: 64,
                in_outputs: 10_240,
                out_inputs: 4096,
            }),
            selected_mla: None,
            mla_proj: None,
            dense_ffn: None,
            moe: MoeSpec::Slots {
                inner: 512,
                experts: 64,
                gate_up_buffers: None,
                down_buffers: None,
            },
            drafter: Some(DrafterSpec {
                in_dim: 10_240,
                qkv_out: 2560,
                out_in: 2048,
                small_out: 512,
                gated_inner: 6144,
                buffers: Some(2),
            }),
            batch_buckets: vec![1, 4, 8, 16],
        }
    }

    /// Selected-MLA + ShiftedHyper + TP4 SplitExperts + DSpark preset.
    pub fn deepseek_v41(tp_ranks: u32) -> Self {
        Self {
            name: "deepseek_v41".into(),
            hidden: 5120,
            vocab_chunk: 8192,
            tp_ranks,
            standalone_all_reduce: false,
            norm: NormSpec::ShiftedHyper { streams: 4 },
            recurrent: None,
            full_attn: None,
            selected_mla: Some(SelectedMlaSpec {
                heads: 16,
                kv_dim: 512,
                q_rank_raw: 1280,
                q_rank_pad: 1536,
                rotary: 64,
                window: 512,
                selected: 512,
                total: 65_536,
                o_groups: 2,
                o_rank: 1024,
                idx_out: Some(4096),
                engram_dims: Some((6144, 5120)),
                gate_proj_out: Some(512),
                wkv_out: Some(512),
                mtp_main: true,
                markov_vocab: Some(8192),
            }),
            mla_proj: None,
            dense_ffn: None,
            moe: MoeSpec::Split {
                slices_lo: 32,
                slices_hi: 36,
                joined: 10,
                up_buffers: Some(2),
                down_buffers: Some(2),
            },
            drafter: None,
            batch_buckets: vec![1, 2, 4, 8, 16],
        }
    }

    /// MLA-NVFP4 + Dense/Slot-MoE + TP4 C2C AllReduce preset.
    pub fn glm53(tp_ranks: u32) -> Self {
        Self {
            name: "glm53".into(),
            hidden: 6144,
            vocab_chunk: 9728,
            tp_ranks,
            standalone_all_reduce: tp_ranks > 1,
            norm: NormSpec::None,
            recurrent: None,
            full_attn: None,
            selected_mla: None,
            mla_proj: Some(MlaProjSpec {
                q_a_kv_a_out: 3072,
                q_latent: 2048,
                q_tp_out: 4096,
                o_tp_in: 4096,
            }),
            dense_ffn: Some(DenseFfnSpec {
                inner: 4096,
                joined: Some(1),
                buffers: Some(1),
            }),
            moe: MoeSpec::Slots {
                inner: 512,
                experts: 16,
                gate_up_buffers: Some(2),
                down_buffers: Some(2),
            },
            drafter: None,
            batch_buckets: vec![1, 4, 8, 16],
        }
    }
}
