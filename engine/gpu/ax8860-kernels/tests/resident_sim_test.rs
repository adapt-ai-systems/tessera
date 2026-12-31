//! Compilation, residency, cache, and simulator tests for resident specs.

use ax_sim::exec::{ADDRESS_UNIT, Chip, Kernel as SimKernel, Memory};
use ax_sim::link::{Chips, Fabric};
use ax_sim::timing::{Costs, simulate};
use ax_tinyc::asm::{ChipAddress, write_axmodel};
use ax_tinyc::f32_to_bf16;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_ax8860_kernels::{
    CacheKey, DiskCache, HwProfile, KernelKnobs, ModelArchConfig, MoeSpec, ParamValue, Primitive,
    TINYC_VERSION, compile_primitive, compile_resident, pad_ddr_stride, peak_code_bytes,
    read_kernel, verify_residency,
};

static TMP_ID: AtomicU64 = AtomicU64::new(1);

fn encode_addr(phy: u64) -> [u32; 2] {
    let q = phy >> 5;
    [q as u32, (q >> 32) as u32]
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g - w);
        num += d * d;
        den += f64::from(w) * f64::from(w);
    }
    (num / den.max(1e-12)).sqrt() as f32
}

fn run_prim_sim(
    prim: Primitive,
    params: &[(&str, ParamValue)],
    inputs: &[&[u8]],
    out_len: usize,
) -> Vec<u8> {
    let m = compile_primitive(prim, params).expect("compile prim");
    let axm = write_axmodel(&m).expect("axmodel");
    let kernel = SimKernel::from_axmodel(&axm).expect("load axmodel");
    let mut mem = Memory::starting_at(0x1000);
    let alloc = |mem: &mut Memory, bytes: &[u8]| -> u64 {
        let sz = bytes.len().max(64);
        let (a, _) = mem.alloc(sz as u64, ADDRESS_UNIT, false).expect("alloc");
        mem.write(a, &vec![0u8; sz]).expect("zero");
        mem.write(a, bytes).expect("write");
        a
    };
    let zero = alloc(&mut mem, &[0u8; 64]);
    let in_addrs: Vec<u64> = inputs.iter().map(|b| alloc(&mut mem, b)).collect();
    let out_a = alloc(&mut mem, &vec![0u8; out_len]);
    let mut args = Vec::new();
    let mut next_in = 0usize;
    for reg in kernel.inputs() {
        if reg.name.ends_with("_offset") || next_in >= in_addrs.len() {
            args.push(zero);
        } else {
            args.push(in_addrs[next_in]);
            next_in += 1;
        }
    }
    for _ in kernel.outputs() {
        args.push(out_a);
    }
    Chip::default().run(&kernel, &args, &mut mem).expect("run");
    let mut out = vec![0u8; out_len];
    mem.read(out_a, &mut out).expect("read out");
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
        .collect()
}

fn run_single_nvfp4(
    arch: &ModelArchConfig,
    knobs: &KernelKnobs,
    batch: u32,
    alias: &str,
    inputs: usize,
    outputs: usize,
) {
    let spec = arch.build_spec(batch, 0, knobs).expect("build spec");
    let bundle = compile_resident(&spec).expect("compile resident");
    assert_eq!(bundle.residency.reloads, 0);
    let cmd = bundle.command(alias).expect("find command");
    let neu = bundle.to_neu().expect("extract neu");
    let kernel = SimKernel::new(&neu).expect("load sim kernel");

    let mut mem = Memory::starting_at(0x1000);
    let alloc = |m: &mut Memory, n: usize| -> u64 {
        let sz = n.max(64);
        let (a, _) = m.alloc(sz as u64, ADDRESS_UNIT, false).expect("alloc");
        m.write(a, &vec![0u8; sz]).expect("zero");
        a
    };
    let words = bundle.commands.words as usize;
    let cores = knobs.n_cores as usize;
    let (unused, zero) = (alloc(&mut mem, 32), alloc(&mut mem, 64));
    let cmd_a = alloc(&mut mem, words * 4);
    let sh_a = alloc(&mut mem, words * 4);
    let done_a = alloc(&mut mem, cores * words * 4);

    let x_a = alloc(&mut mem, batch as usize * inputs * 2);
    let w_a = alloc(&mut mem, outputs * (inputs / 2));
    let s_a = alloc(&mut mem, outputs * (inputs / 16));
    let f_a = alloc(&mut mem, outputs * 2);
    let y_a = alloc(&mut mem, batch as usize * outputs * 2);
    let tbl_a = alloc(&mut mem, cmd.rows as usize * 8);

    let mut x = vec![0.0f32; batch as usize * inputs];
    for r in 0..batch as usize {
        for c in 0..8 {
            x[r * inputs + c] = (r + 1) as f32;
        }
    }
    mem.write(x_a, &bf16_bytes(&x)).unwrap();
    mem.write(w_a, &vec![0x22u8; outputs * (inputs / 2)])
        .unwrap();
    mem.write(s_a, &vec![0x38u8; outputs * (inputs / 16)])
        .unwrap();
    mem.write(f_a, &bf16_bytes(&vec![0.5f32; outputs])).unwrap();

    let mut tbl = vec![0u32; cmd.rows as usize * 2];
    for (i, &phy) in [x_a, w_a, s_a, f_a, y_a].iter().enumerate() {
        let [lo, hi] = encode_addr(phy);
        tbl[2 * i] = lo;
        tbl[2 * i + 1] = hi;
    }
    mem.write(
        tbl_a,
        &tbl.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();

    let mut cw = vec![0u32; words];
    (cw[0], cw[1], cw[2]) = (1, 0, 7);
    for &sw in &cmd.select {
        cw[sw as usize] = 1;
    }
    let [tlo, thi] = encode_addr(tbl_a);
    (cw[cmd.table as usize], cw[cmd.table as usize + 1]) = (tlo, thi);
    mem.write(
        cmd_a,
        &cw.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();

    let mut args = Vec::new();
    for reg in kernel.inputs().iter().chain(kernel.outputs()) {
        args.push(match reg.name.as_str() {
            "unused" => unused,
            "command" => cmd_a,
            "shared" => sh_a,
            "done" => done_a,
            _ => zero,
        });
    }
    Chip::default().run(&kernel, &args, &mut mem).expect("sim");

    let mut done_b = vec![0u8; cores * words * 4];
    mem.read(done_a, &mut done_b).unwrap();
    for c in 0..cores {
        let off = (c * words + 2) * 4;
        assert_eq!(
            u32::from_le_bytes(done_b[off..off + 4].try_into().unwrap()),
            7
        );
    }
    let mut y_b = vec![0u8; batch as usize * outputs * 2];
    mem.read(y_a, &mut y_b).unwrap();
    for r in 0..batch as usize {
        let want = f32_to_bf16(4.0 * (r + 1) as f32).to_le_bytes();
        let row = &y_b[r * outputs * 2..(r + 1) * outputs * 2];
        assert!(row.as_chunks::<2>().0.iter().all(|&px| px == want));
    }
}

#[test]
fn primitives_model_agnostic() {
    let banned = ["qwen", "ds41", "deepseek", "glm"];
    for &prim in Primitive::ALL {
        assert_eq!(Primitive::from_name(prim.file_name()), Some(prim));
        assert_eq!(Primitive::from_name(prim.path()), Some(prim));
        let src = read_kernel(prim.path()).expect("read by path");
        assert_eq!(read_kernel(prim.file_name()).expect("read by file"), src);
        let lower = src.to_ascii_lowercase();
        for term in banned {
            assert!(!lower.contains(term), "{} mentions {term}", prim.path());
        }
    }
    let mxfp8 = compile_primitive(
        Primitive::ProductMxfp8,
        &[
            ("n_cores", ParamValue::from(4u32)),
            ("batch", ParamValue::from(1u32)),
            ("inputs", ParamValue::from(512u32)),
            ("outputs", ParamValue::from(512u32)),
        ],
    )
    .expect("compile product_mxfp8");
    assert!(peak_code_bytes(&mxfp8) > 0);
}

#[test]
fn hw_ddr_stride() {
    let hw = HwProfile::AX8860P;
    assert_eq!(hw.ddr_stripe(), 4096);
    for (stride, want_ch) in [
        (256, 8),
        (512, 8),
        (1024, 4),
        (2048, 2),
        (2560, 8),
        (4096, 1),
        (4352, 8),
        (8192, 1),
    ] {
        assert_eq!(hw.active_channels(stride), want_ch, "stride={stride}");
    }
    assert_eq!(pad_ddr_stride(0), 0);
    assert_eq!(pad_ddr_stride(256), 256);
    assert_eq!(pad_ddr_stride(1024), 1280);
    assert_eq!(pad_ddr_stride(2048), 2304);
    assert_eq!(pad_ddr_stride(2560), 2560);
    assert_eq!(pad_ddr_stride(4096), 4352);
    assert_eq!(pad_ddr_stride(8192), 8448);
    for raw in (64..=16_384).step_by(64) {
        let padded = pad_ddr_stride(raw);
        assert!(padded >= raw && padded.is_multiple_of(hw.ddr_align_bytes));
        assert_eq!(hw.active_channels(padded), hw.ddr_channels);
    }
    assert!((hw.spill_us(100.0) - 26.5).abs() < 1e-6);
    assert!((hw.c2c_us(0, 4) - 11.0).abs() < 1e-6);
    assert!(hw.c2c_us(10_240, 4) >= 13.0);
}

#[test]
fn compile_presets_resident() {
    let q4 = ModelArchConfig::qwen4();
    let q4_knobs = q4.default_knobs();
    assert_eq!(q4_knobs.batch_buckets, vec![1, 4, 8, 16]);
    for &b in &q4_knobs.batch_buckets {
        let bundle = compile_resident(&q4.build_spec(b, 0, &q4_knobs).unwrap()).expect("qwen4");
        assert_eq!(verify_residency(&bundle.module).unwrap().reloads, 0);
        for alias in [
            "experts",
            "mix",
            "step",
            "gdn_in",
            "qsa_in",
            "block_out",
            "head",
        ] {
            assert!(
                bundle.command(alias).is_some(),
                "qwen4 B={b} missing {alias}"
            );
        }
    }

    let glm = ModelArchConfig::glm53(4);
    let glm_knobs = glm.default_knobs();
    assert_eq!(glm_knobs.batch_buckets, vec![1, 4, 8, 16]);
    for &b in &glm_knobs.batch_buckets {
        let bundle = compile_resident(&glm.build_spec(b, 0, &glm_knobs).unwrap()).expect("glm53");
        assert_eq!(bundle.residency.reloads, 0);
        assert_eq!(bundle.commands.chip, Some(0));
        assert_eq!(bundle.commands.channels, 2);
        for alias in [
            "q_a_kv_a",
            "q_b",
            "o_proj",
            "dense_mlp",
            "moe_experts",
            "head",
            "all_reduce_hid",
        ] {
            assert!(
                bundle.command(alias).is_some(),
                "glm53 B={b} missing {alias}"
            );
        }
    }
}

#[test]
fn compile_ds41_buckets() {
    let ds = ModelArchConfig::deepseek_v41(4);
    let ds_knobs = ds.default_knobs();
    assert_eq!(ds_knobs.batch_buckets, vec![1, 2, 4, 8, 16]);
    for &b in &ds_knobs.batch_buckets {
        let bundle = compile_resident(&ds.build_spec(b, 0, &ds_knobs).unwrap()).expect("ds41");
        assert_eq!(bundle.residency.reloads, 0);
        assert_eq!(bundle.commands.chip, Some(0));
        assert_eq!(bundle.commands.channels, 2);
        for alias in [
            "attn",
            "attn_rows",
            "attn_out",
            "experts_lo",
            "experts_hi",
            "hyper_step",
            "attn_in",
            "idx_q",
            "head",
        ] {
            assert!(
                bundle.command(alias).is_some(),
                "ds41 B={b} missing {alias}"
            );
        }
    }
    let mut apart_knobs = ds_knobs.clone();
    apart_knobs.split_experts_apart = true;
    apart_knobs.tier_exp_overrides.insert(4, (40, 48, 8));
    assert_ne!(apart_knobs.knobs_hash(), ds_knobs.knobs_hash());
    let apart_spec = ds.build_spec(4, 0, &apart_knobs).expect("apart spec");
    assert!(apart_spec.render().contains("apart = 1"));
    assert!(apart_spec.render().contains("slices = 48"));
    let apart_bundle = compile_resident(&apart_spec).expect("compile apart");
    assert_eq!(apart_bundle.residency.reloads, 0);
    let parsed = KernelKnobs::from_lookup(|k| match k {
        "split_experts_apart" => Some(1),
        "tier_exp_lo" => Some(48),
        "prefill_chunk_rows" => Some(4096),
        "resident_refresh_secs" => Some(30),
        "engram_ram_cache" => Some(1),
        "engram_cache_mib" => Some(2048),
        _ => None,
    })
    .expect("from_lookup");
    assert!(parsed.split_experts_apart && parsed.engram_ram_cache);
    assert_eq!(parsed.split_tier(1, 32, 36, 10), (48, 36, 10));
    assert_eq!(
        (
            parsed.prefill_chunk_rows,
            parsed.resident_refresh_secs,
            parsed.engram_cache_mib
        ),
        (4096, 30, Some(2048))
    );
}

#[test]
fn sim_qwen4_ds41() {
    let mut q4 = ModelArchConfig::qwen4();
    q4.vocab_chunk = 512;
    q4.drafter = None;
    if let Some(ref mut fa) = q4.full_attn {
        fa.context = 1024;
        fa.turned = 32;
    }
    if let MoeSpec::Slots {
        ref mut experts, ..
    } = q4.moe
    {
        *experts = 1;
    }
    let knobs = KernelKnobs::default();
    run_single_nvfp4(&q4, &knobs, 2, "head", 2048, 512);

    let mut ds = ModelArchConfig::deepseek_v41(1);
    ds.hidden = 1024;
    ds.vocab_chunk = 1024;
    if let Some(ref mut mla) = ds.selected_mla {
        mla.heads = 4;
        mla.q_rank_raw = 512;
        mla.q_rank_pad = 512;
        mla.o_rank = 256;
        mla.idx_out = Some(512);
        mla.engram_dims = None;
        mla.markov_vocab = Some(512);
    }
    if let MoeSpec::Split {
        ref mut slices_lo,
        ref mut slices_hi,
        ref mut joined,
        ..
    } = ds.moe
    {
        *slices_lo = 4;
        *slices_hi = 4;
        *joined = 2;
    }
    let ds_knobs = KernelKnobs {
        n_cores: 4,
        ..KernelKnobs::default()
    };
    run_single_nvfp4(&ds, &ds_knobs, 16, "head", 1024, 1024);
}

#[test]
fn sim_glm53_c2c() {
    const CHIPS: usize = 4;
    const DIM: usize = 512;
    let mut glm = ModelArchConfig::glm53(4);
    glm.hidden = DIM as u32;
    glm.vocab_chunk = DIM as u32;
    if let Some(ref mut p) = glm.mla_proj {
        (p.q_a_kv_a_out, p.q_latent, p.q_tp_out, p.o_tp_in) =
            (DIM as u32, DIM as u32, DIM as u32, DIM as u32);
    }
    if let Some(ref mut d) = glm.dense_ffn {
        d.inner = 2048;
    }
    if let MoeSpec::Slots {
        ref mut experts,
        ref mut gate_up_buffers,
        ref mut down_buffers,
        ..
    } = glm.moe
    {
        *experts = 4;
        *gate_up_buffers = Some(2);
        *down_buffers = Some(2);
    }
    let knobs = KernelKnobs {
        n_cores: 4,
        buffers: 2,
        c2c_channels: 2,
        program_bytes: Some(1_351_680),
        ..KernelKnobs::default()
    };
    let mut bundles = Vec::with_capacity(CHIPS);
    for r in 0..CHIPS as u32 {
        let spec = glm.build_spec(1, r, &knobs).expect("glm spec");
        bundles.push(compile_resident(&spec).expect("compile glm"));
    }
    let modules: Vec<_> = bundles.iter().map(|b| b.module.clone()).collect();
    let mut fabric = Fabric::new(&modules).expect("fabric");
    let o_rows = bundles[0].command("o_proj").unwrap().rows as usize;
    let ar_rows = bundles[0].command("all_reduce_hid").unwrap().rows as usize;
    for (nm, sz) in [
        ("x", DIM * 2),
        ("w", DIM * (DIM / 2)),
        ("s", DIM * (DIM / 16)),
        ("f", DIM * 2),
        ("out", DIM * 2),
        ("tbl_o", 8 * o_rows),
        ("tbl_ar", 8 * ar_rows),
    ] {
        fabric.chips().add_buffer(nm, sz);
    }
    for r in 0..CHIPS {
        let mut x = [0.0f32; DIM];
        x[..8].fill((r + 1) as f32);
        *fabric.chips().buffer(r, "x").unwrap() = bf16_bytes(&x);
        *fabric.chips().buffer(r, "w").unwrap() = vec![0x22u8; DIM * (DIM / 2)];
        *fabric.chips().buffer(r, "s").unwrap() = vec![0x38u8; DIM * (DIM / 16)];
        *fabric.chips().buffer(r, "f").unwrap() = bf16_bytes(&[0.5f32; DIM]);
    }
    let want = bf16_bytes(&[40.0f32; DIM]);
    let mut states = [(0usize, false); CHIPS];
    let mut rng = 1u64;
    let mut pick = |lim: usize| -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 33) as usize) % lim
    };
    let mut host = |chips: &mut Chips| -> Result<(), String> {
        for r in 0..CHIPS {
            let (step, waits) = &mut states[r];
            if *step == 2 {
                continue;
            }
            let cmds = &bundles[r].commands;
            if *waits {
                let done = chips.buffer(r, "done").unwrap();
                let seq = (*step + 1) as u32;
                if done
                    .chunks_exact(4 * cmds.words as usize)
                    .any(|row| u32::from_le_bytes(row[8..12].try_into().unwrap()) != seq)
                {
                    continue;
                }
                if *step == 0 {
                    assert_eq!(chips.buffer(r, "out").unwrap(), &want);
                }
                (*waits, *step) = (false, *step + 1);
                continue;
            }
            let addr = |c: &Chips, nm: &str, ch: u8| {
                c.address(
                    r,
                    &ChipAddress {
                        name: nm.into(),
                        chip: ch,
                    },
                )
                .unwrap()
            };
            let o_tbl: Vec<u8> = ["x", "w", "s", "f", "out"]
                .iter()
                .flat_map(|nm| addr(chips, nm, r as u8).to_le_bytes())
                .collect();
            chips.buffer(r, "tbl_o").unwrap()[..o_tbl.len()].copy_from_slice(&o_tbl);
            let ar_cmd = bundles[r].command("all_reduce_hid").unwrap();
            let mut ar_tbl = addr(chips, "out", r as u8).to_le_bytes().to_vec();
            for rem in &ar_cmd.remote {
                ar_tbl.extend_from_slice(&addr(chips, "out", rem.chip).to_le_bytes());
            }
            chips.buffer(r, "tbl_ar").unwrap()[..ar_tbl.len()].copy_from_slice(&ar_tbl);
            let mut ws = vec![0u32; cmds.words as usize];
            (ws[1], ws[2]) = (u32::from(*step < 1), (*step + 1) as u32);
            if *step == 0 {
                let o_cmd = bundles[r].command("o_proj").unwrap();
                for (c, nm) in [(o_cmd, "tbl_o"), (ar_cmd, "tbl_ar")] {
                    for &sw in &c.select {
                        ws[sw as usize] = 1;
                    }
                    let a = addr(chips, nm, r as u8);
                    (ws[c.table as usize], ws[c.table as usize + 1]) = (a as u32, (a >> 32) as u32);
                }
            }
            ws[0] = 1;
            *chips.buffer(r, "command").unwrap() =
                ws.into_iter().flat_map(u32::to_le_bytes).collect();
            *waits = true;
        }
        Ok(())
    };
    fabric.run_with_host(1, &mut pick, &mut host).expect("c2c");
    host(fabric.chips()).unwrap();
    assert!(states.iter().all(|(s, _)| *s == 2));
}

#[test]
fn disk_cache_hits() {
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "tessera_ax8860_cache_{}_{}",
        std::process::id(),
        TMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let cache = DiskCache::new(&dir);
    let mut arch = ModelArchConfig::glm53(1);
    arch.hidden = 512;
    arch.vocab_chunk = 512;
    if let Some(ref mut p) = arch.mla_proj {
        (p.q_a_kv_a_out, p.q_latent, p.q_tp_out, p.o_tp_in) = (512, 512, 512, 512);
    }
    if let Some(ref mut d) = arch.dense_ffn {
        d.inner = 2048;
    }
    if let MoeSpec::Slots {
        ref mut experts, ..
    } = arch.moe
    {
        *experts = 4;
    }
    let knobs = KernelKnobs {
        n_cores: 4,
        batch_buckets: vec![1, 2],
        ..KernelKnobs::default()
    };
    let (neu1, hit1) = cache.load_or_compile(&arch, 0, 1, &knobs).expect("miss");
    let (neu2, hit2) = cache.load_or_compile(&arch, 0, 1, &knobs).expect("hit");
    assert!(!hit1 && hit2 && neu1 == neu2 && neu1.len() > 4096);

    let k1 = CacheKey::new(&arch, 0, 1, &knobs);
    assert_eq!(k1.tinyc_version, TINYC_VERSION);
    let mut knobs_c = knobs.clone();
    knobs_c.compressed = true;
    let k2 = CacheKey::new(&arch, 0, 1, &knobs_c);
    assert_ne!(k1.file_stem(), k2.file_stem());

    let buckets = cache.compile_buckets(&arch, 0, &knobs).expect("buckets");
    assert_eq!(buckets.len(), 2);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sim_knob_sweep() {
    let time_prim = |prim: Primitive, params: &[(&str, ParamValue)]| -> f64 {
        let m = compile_primitive(prim, params).expect("compile prim");
        let axm = write_axmodel(&m).expect("axmodel");
        simulate(&axm, &Costs::AX8860P).expect("simulate").total
    };

    let mut exp_times = Vec::new();
    for (most, joined, up_bufs) in [(1u32, 10u32, 2u32), (8, 10, 2), (8, 40, 2), (8, 10, 3)] {
        let ns = time_prim(
            Primitive::SplitExpertsNvfp4,
            &[
                ("n_cores", 4u32.into()),
                ("batch", 1u32.into()),
                ("slices", 32u32.into()),
                ("hidden", 5120u32.into()),
                ("most", most.into()),
                ("joined", joined.into()),
                ("up_buffers", up_bufs.into()),
                ("down_buffers", 2u32.into()),
                ("rounds", 0u32.into()),
            ],
        );
        assert!(ns > 0.0);
        exp_times.push(ns);
    }
    assert_ne!(exp_times[0], exp_times[1]);
    assert_ne!(exp_times[1], exp_times[2]);

    let attn_heads = time_prim(
        Primitive::SelectedAttentionBf16,
        &[
            ("n_cores", 4u32.into()),
            ("batch", 1u32.into()),
            ("heads", 16u32.into()),
            ("width", 512u32.into()),
            ("window", 256u32.into()),
            ("selected", 256u32.into()),
            ("total", 65_536u32.into()),
            ("split_cores", 0u32.into()),
        ],
    );
    let attn_ctx = time_prim(
        Primitive::SelectedAttentionBf16,
        &[
            ("n_cores", 4u32.into()),
            ("batch", 1u32.into()),
            ("heads", 16u32.into()),
            ("width", 512u32.into()),
            ("window", 256u32.into()),
            ("selected", 256u32.into()),
            ("total", 65_536u32.into()),
            ("split_cores", 1u32.into()),
        ],
    );
    assert!(attn_heads > 0.0 && attn_ctx > 0.0 && attn_heads != attn_ctx);

    let ds = ModelArchConfig::deepseek_v41(4);
    for (most, joined, up_bufs, split) in [(1u32, 40u32, 3u32, false), (8, 10, 2, true)] {
        let mut knobs = ds.default_knobs();
        knobs.split_experts_most = most;
        knobs.tier_exp_joined = Some(joined as usize);
        knobs.up_buffers = up_bufs;
        knobs.attn_split_cores = split;
        knobs.attn_out_b_buffers = 4;
        knobs.mxfp8_pass = 768;
        let bundle = compile_resident(&ds.build_spec(16, 0, &knobs).unwrap()).expect("sweep B16");
        assert_eq!(bundle.residency.reloads, 0);
        assert!(bundle.command("attn_short").is_some());
        assert!(bundle.command("attn_multi_slot").is_some());
    }
}

fn attn_head_ref(
    q: &[f32],
    kv: &[f32],
    mask: &[f32],
    sink: Option<f32>,
    w: usize,
    sc: f32,
) -> Vec<f32> {
    let ctx = mask.len();
    let mut scores = vec![0.0f32; ctx];
    let mut top = sink.unwrap_or(f32::NEG_INFINITY);
    for t in 0..ctx {
        let mut dot = 0.0f32;
        for d in 0..w {
            dot += bf16_to_f32(f32_to_bf16(q[d])) * bf16_to_f32(f32_to_bf16(kv[t * w + d]));
        }
        scores[t] = dot * sc + mask[t];
        top = top.max(scores[t]);
    }
    let mut denom = sink.map_or(0.0f32, |s| (s - top).exp());
    let mut acc = vec![0.0f32; w];
    for t in 0..ctx {
        let p = (scores[t] - top).exp();
        denom += p;
        for d in 0..w {
            acc[d] += p * bf16_to_f32(f32_to_bf16(kv[t * w + d]));
        }
    }
    for v in &mut acc {
        *v /= denom;
    }
    acc
}

fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

#[test]
fn sim_hillclimb_prims() {
    let (slots, heads, w, win, sel, tot) = (4usize, 4usize, 128usize, 128usize, 128usize, 256usize);
    let ctx = win + sel;
    let scale = 1.0 / (w as f32).sqrt();
    let val = |i: usize| ((i as f32) * 0.13).sin() * 0.35;
    let q_f: Vec<f32> = (0..slots * heads * w).map(|i| val(i + 1)).collect();
    let sink_f: Vec<f32> = (0..heads).map(|h| -0.5 + 0.3 * h as f32).collect();
    let (mut rec_b, mut old_b, mut ord_b, mut msk_b) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut want = vec![0.0f32; slots * heads * w];
    for sl in 0..slots {
        let rec_f: Vec<f32> = (0..win * w).map(|i| val(sl * 997 + i + 3)).collect();
        let old_f: Vec<f32> = (0..tot * w).map(|i| val(sl * 503 + i + 7)).collect();
        let ord_i: Vec<i32> = (0..sel).map(|i| ((sl * 29 + i * 3) % tot) as i32).collect();
        let msk_f: Vec<f32> = (0..ctx)
            .map(|t| {
                if t < win - sl * 16 || t >= win + sl * 16 {
                    0.0
                } else {
                    -1e9
                }
            })
            .collect();
        let mut kv = vec![0.0f32; ctx * w];
        kv[..win * w].copy_from_slice(&rec_f);
        for (i, &idx) in ord_i.iter().enumerate() {
            kv[(win + i) * w..(win + i + 1) * w]
                .copy_from_slice(&old_f[idx as usize * w..(idx as usize + 1) * w]);
        }
        for (h, &sk) in sink_f.iter().enumerate() {
            let at = (sl * heads + h) * w;
            let r = attn_head_ref(&q_f[at..at + w], &kv, &msk_f, Some(sk), w, scale);
            want[at..at + w].copy_from_slice(&r);
        }
        rec_b.push(bf16_bytes(&rec_f));
        old_b.push(bf16_bytes(&old_f));
        ord_b.push(
            ord_i
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        msk_b.push(
            msk_f
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
    }
    let q_b = bf16_bytes(&q_f);
    let sink_b: Vec<u8> = sink_f.iter().flat_map(|x| x.to_le_bytes()).collect();
    let sc_b = scale.to_le_bytes().to_vec();
    let mut in_refs: Vec<&[u8]> = vec![&q_b];
    for sl in 0..slots {
        in_refs.extend([
            rec_b[sl].as_slice(),
            old_b[sl].as_slice(),
            ord_b[sl].as_slice(),
            msk_b[sl].as_slice(),
        ]);
    }
    in_refs.extend([sink_b.as_slice(), sc_b.as_slice()]);
    let out_b = run_prim_sim(
        Primitive::MultiSlotAttentionBf16,
        &[
            ("n_cores", 4u32.into()),
            ("slots", (slots as u32).into()),
            ("heads", (heads as u32).into()),
            ("width", (w as u32).into()),
            ("window", (win as u32).into()),
            ("selected", (sel as u32).into()),
            ("total", (tot as u32).into()),
            ("kv_tile", 128u32.into()),
            ("q_tile", 128u32.into()),
            ("slot_buffers", 1u32.into()),
        ],
        &in_refs,
        slots * heads * w * 2,
    );
    let err = rel_rms(&decode_bf16(&out_b), &want);
    assert!(err < 0.003, "multi_slot rel_rms={err}");

    let w4a8_out = run_prim_sim(
        Primitive::ProductW4a8,
        &[
            ("n_cores", 4u32.into()),
            ("batch", 16u32.into()),
            ("inputs", 512u32.into()),
            ("outputs", 512u32.into()),
            ("pass_in", 512u32.into()),
            ("w_buffers", 2u32.into()),
        ],
        &[
            &vec![2u8; 16 * 512],
            &vec![0x11u8; 512 * 256],
            &vec![0x38u8; 16 * 128],
        ],
        16 * 512 * 2,
    );
    assert!(w4a8_out.iter().any(|&b| b != 0));
    let w4a8_m = compile_primitive(
        Primitive::ProductW4a8,
        &[
            ("n_cores", 4u32.into()),
            ("batch", 128u32.into()),
            ("inputs", 5120u32.into()),
            ("outputs", 5120u32.into()),
        ],
    )
    .expect("w4a8 B128");
    assert!(
        simulate(&write_axmodel(&w4a8_m).unwrap(), &Costs::AX8860P)
            .unwrap()
            .total
            > 0.0
    );

    let (pb, pctx) = (8usize, 512usize);
    let pq: Vec<f32> = (0..pb * heads * w).map(|i| val(i + 5)).collect();
    let pc: Vec<f32> = (0..pctx * w).map(|i| val(i + 11)).collect();
    let pm: Vec<f32> = (0..pb * pctx)
        .map(|i| {
            if (i % pctx) <= (i / pctx) + 64 {
                0.0
            } else {
                -1e9
            }
        })
        .collect();
    let (pq_b, pc_b) = (bf16_bytes(&pq), bf16_bytes(&pc));
    let pm_b: Vec<u8> = pm.iter().flat_map(|x| x.to_le_bytes()).collect();
    let pout_b = run_prim_sim(
        Primitive::PrefillMlaBf16,
        &[
            ("n_cores", 4u32.into()),
            ("batch", (pb as u32).into()),
            ("heads", (heads as u32).into()),
            ("width", (w as u32).into()),
            ("context", (pctx as u32).into()),
            ("q_tile", 256u32.into()),
        ],
        &[&pq_b, &pc_b, &pm_b, &sink_b, &sc_b],
        pb * heads * w * 2,
    );
    let mut pwant = vec![0.0f32; pb * heads * w];
    for r in 0..pb {
        for h in 0..heads {
            let at = (r * heads + h) * w;
            let res = attn_head_ref(
                &pq[at..at + w],
                &pc,
                &pm[r * pctx..(r + 1) * pctx],
                None,
                w,
                scale,
            );
            pwant[at..at + w].copy_from_slice(&res);
        }
    }
    let perr = rel_rms(&decode_bf16(&pout_b), &pwant);
    assert!(perr < 0.003, "prefill_mla rel_rms={perr}");
}
