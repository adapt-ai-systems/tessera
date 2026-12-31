//! Simulator tests for MXFP8 and 4-chip C2C kernels.

use super::ops::rms_norm_f32;
use crate::nvfp4_st::{StDir, ue8m0_f32};
use ax_sim::exec::{Chip, Kernel as SimKernel, Memory};
use ax_sim::link::{Chips, Fabric};
use ax_tinyc::asm::{ChipAddress, write_axmodel};
use ax_tinyc::compile::Commands;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use tessera_ax8860::qwen4::doorbell::parse_resident;
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16, fp8_to_f32, pack_f32_mxfp8};
use tessera_ax8860::qwen4::math::dot_f32;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn hc_pre(x: &[f32], pre_mix: &[f32], hc_mult: usize, dim: usize, out: &mut [f32]) {
    out[..dim].fill(0.0);
    for (s, &w) in pre_mix[..hc_mult].iter().enumerate() {
        let src = &x[s * dim..(s + 1) * dim];
        for i in 0..dim {
            out[i] += w * src[i];
        }
    }
}

fn hc_post(
    sub: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
    hc_mult: usize,
    dim: usize,
    out: &mut [f32],
) {
    for k in 0..hc_mult {
        let pk = post[k];
        let dst = &mut out[k * dim..(k + 1) * dim];
        for d in 0..dim {
            let mut acc = pk * sub[d];
            for j in 0..hc_mult {
                acc += comb[j * hc_mult + k] * residual[j * dim + d];
            }
            dst[d] = acc;
        }
    }
}

pub(crate) fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn u16_to_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub(crate) fn bytes_to_bf16_f32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
        .collect()
}

pub(crate) fn sim_run_single(
    src: &str,
    defs: &[&str],
    inputs: &[&[u8]],
    out_sizes: &[usize],
    inout_idx: Option<(usize, &[u8])>,
) -> Vec<Vec<u8>> {
    let parsed = parse_resident(src).expect("parse kernel");
    let module = parsed.module(defs).expect("compile kernel");
    let axm = write_axmodel(&module).expect("write axmodel");
    let kern = SimKernel::from_axmodel(&axm).expect("load sim");
    let mut mem = Memory::new();
    let alloc_wr = |mem: &mut Memory, bytes: &[u8]| -> u64 {
        let (a, _) = mem.alloc(bytes.len().max(64) as u64, 64, false).unwrap();
        mem.write(a, bytes).unwrap();
        a
    };
    let zero_off = alloc_wr(&mut mem, &[0u8; 64]);
    let in_addrs: Vec<u64> = inputs.iter().map(|b| alloc_wr(&mut mem, b)).collect();
    let mut out_addrs = Vec::with_capacity(out_sizes.len());
    for (idx, &sz) in out_sizes.iter().enumerate() {
        let (a, _) = mem.alloc(sz.max(64) as u64, 64, false).unwrap();
        if let Some((ii, init)) = inout_idx
            && ii == idx
        {
            mem.write(a, init).unwrap();
        }
        out_addrs.push(a);
    }
    let mut args = Vec::new();
    let mut cur = 0usize;
    for reg in kern.inputs() {
        if reg.name.ends_with("_offset") {
            args.push(zero_off);
        } else {
            args.push(in_addrs[cur]);
            cur += 1;
        }
    }
    args.extend_from_slice(&out_addrs);
    Chip::default()
        .run(&kern, &args, &mut mem)
        .expect("sim run");
    out_addrs
        .into_iter()
        .zip(out_sizes)
        .map(|(a, &sz)| {
            let mut buf = vec![0u8; sz];
            mem.read(a, &mut buf).unwrap();
            buf
        })
        .collect()
}

pub(crate) fn mxfp8_cpu_ref(
    x: &[u16],
    w: &[u8],
    s: &[u8],
    batch: usize,
    inputs: usize,
    outputs: usize,
) -> Vec<f32> {
    let k_groups = inputs / 16;
    let mut out = vec![0.0f32; batch * outputs];
    for b in 0..batch {
        for r in 0..outputs {
            let tile = r / 128;
            let o = r % 128;
            let mut acc = 0.0f32;
            for kb in 0..k_groups {
                let sc = ue8m0_f32(s[(tile * k_groups + kb) * 128 + o]);
                let base = kb * 16;
                for i in 0..16 {
                    let xv = bf16_to_f32(x[b * inputs + base + i]);
                    let wv = fp8_to_f32(w[r * inputs + base + i]) * sc;
                    acc += xv * wv;
                }
            }
            out[b * outputs + r] = acc;
        }
    }
    out
}

#[test]
fn sim_product_mxfp8() {
    let parsed =
        parse_resident(&tessera_ax8860_kernels::read_kernel("product_mxfp8.kernel").unwrap())
            .expect("parse mxfp8");
    for &(batch, inputs, outputs) in &[
        (1usize, 512usize, 512usize),
        (2, 1024, 1536),
        (1, 1024, 1024),
    ] {
        let defs = [
            "n_cores=4".to_string(),
            format!("batch={batch}"),
            format!("inputs={inputs}"),
            format!("outputs={outputs}"),
        ];
        let refs: Vec<&str> = defs.iter().map(String::as_str).collect();
        let module = parsed.module(&refs).expect("compile product_mxfp8");
        let axm = write_axmodel(&module).expect("write axmodel");
        let kern = SimKernel::from_axmodel(&axm).expect("load sim");

        let mut x_bf16 = vec![0u16; batch * inputs];
        for (i, slot) in x_bf16.iter_mut().enumerate() {
            *slot = f32_to_bf16(((i as f32) * 0.037).sin() * 0.5);
        }
        let mut mat = vec![0.0f32; outputs * inputs];
        for (i, slot) in mat.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.019).cos() * 1.25;
        }
        let mut w = vec![0u8; outputs * inputs];
        let mut s = vec![0u8; outputs * (inputs / 16)];
        pack_f32_mxfp8(&mat, outputs, inputs, outputs, inputs, &mut w, &mut s);

        let mut mem = Memory::new();
        let alloc = |mem: &mut Memory, bytes: &[u8]| -> u64 {
            let (a, _) = mem.alloc(bytes.len().max(32) as u64, 64, false).unwrap();
            mem.write(a, bytes).unwrap();
            a
        };
        let x_bytes: Vec<u8> = x_bf16.iter().flat_map(|u| u.to_le_bytes()).collect();
        let a_x = alloc(&mut mem, &x_bytes);
        let a_w = alloc(&mut mem, &w);
        let a_s = alloc(&mut mem, &s);
        let (a_y, _) = mem.alloc((batch * outputs * 2) as u64, 64, false).unwrap();
        let zero_off = alloc(&mut mem, &[0u8; 32]);
        let mut args = Vec::new();
        let declared = [a_x, a_w, a_s];
        let mut cur = 0usize;
        for reg in kern.inputs() {
            if reg.name.ends_with("_offset") {
                args.push(zero_off);
            } else {
                args.push(declared[cur]);
                cur += 1;
            }
        }
        args.push(a_y);

        Chip::default()
            .run(&kern, &args, &mut mem)
            .expect("sim mxfp8");
        let mut y_raw = vec![0u8; batch * outputs * 2];
        mem.read(a_y, &mut y_raw).unwrap();
        let want = mxfp8_cpu_ref(&x_bf16, &w, &s, batch, inputs, outputs);
        let mut max_err = 0.0f32;
        let mut max_ref = 0.0f32;
        for (i, &wv) in want.iter().enumerate() {
            let got = bf16_to_f32(u16::from_le_bytes([y_raw[2 * i], y_raw[2 * i + 1]]));
            max_ref = max_ref.max(wv.abs());
            max_err = max_err.max((got - wv).abs());
        }
        assert!(
            max_err <= 0.02 * max_ref.max(1.0),
            "mxfp8 ({batch},{inputs},{outputs}) err={max_err} ref={max_ref}"
        );
    }

    // Verify zero-repack StDir::load_mxfp8 on 32x32 F8_E4M3 + F8_E8M0 safetensors.
    let ts = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::path::PathBuf::from(format!("/tmp/ds41_mxfp8_{ts}"));
    fs::create_dir_all(&dir).unwrap();
    let (nr, nc) = (128usize, 512usize);
    let w_src: Vec<u8> = (0..nr * nc)
        .map(|i| if i % 2 == 0 { 0x38 } else { 0xb8 })
        .collect();
    let s_src: Vec<u8> = (0..(nr / 32) * (nc / 32))
        .map(|i| 125 + (i % 5) as u8)
        .collect();
    let hdr = format!(
        r#"{{"p.weight":{{"dtype":"F8_E4M3","shape":[{nr},{nc}],"data_offsets":[0,{}]}},"p.scale":{{"dtype":"F8_E8M0","shape":[{},{}],"data_offsets":[{},{}]}}}}"#,
        w_src.len(),
        nr / 32,
        nc / 32,
        w_src.len(),
        w_src.len() + s_src.len()
    );
    let mut file_bytes = Vec::new();
    file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hdr.as_bytes());
    file_bytes.extend_from_slice(&w_src);
    file_bytes.extend_from_slice(&s_src);
    fs::write(dir.join("model.safetensors"), &file_bytes).unwrap();

    let st = StDir::open(&dir).unwrap();
    let mut w_out = vec![0u8; nr * nc];
    let mut s_out = vec![0u8; nr * (nc / 16)];
    st.load_mxfp8("p", 0, nr, 0, nc, nr, nc, &mut w_out, &mut s_out)
        .unwrap();
    assert_eq!(w_out, w_src);
    for r in 0..nr {
        for kb in 0..(nc / 16) {
            let want_s = s_src[(r / 32) * (nc / 32) + (kb / 2)];
            assert_eq!(s_out[kb * 128 + r], want_s);
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sim_turbo_c2c() {
    // Verify full DS4.1 compile for plain and C2C.
    let parsed_plain = parse_resident(tessera_ax8860_kernels::DS41_TURBO).expect("parse turbo");
    let parsed_c2c =
        parse_resident(tessera_ax8860_kernels::DS41_TURBO_C2C).expect("parse turbo_c2c");
    for &b in &[1usize, 4, 6, 8] {
        let pb = format!("batch={b}");
        let (lo, hi) = super::turbo_doorbell::tier_exp_slices(b);
        let plo = format!("exp_lo={lo}");
        let phi = format!("exp_hi={hi}");
        let defs = [
            "n_cores=4",
            pb.as_str(),
            plo.as_str(),
            phi.as_str(),
            "compressed=0",
        ];
        let cmds = parsed_plain.commands(&defs).expect("plain commands");
        assert!(cmds.commands.iter().any(|c| c.name == "hyper_step"));
        assert!(cmds.commands.iter().any(|c| c.name == "attn_in"));
        assert!(cmds.commands.iter().any(|c| c.name == "attn"));
        assert!(cmds.commands.iter().any(|c| c.name == "attn_out"));
        assert!(cmds.commands.iter().any(|c| c.name == "experts_lo"));
        assert!(cmds.commands.iter().any(|c| c.name == "experts_hi"));
        if b == 1 {
            let m = parsed_plain.module(&defs).expect("compile plain B=1");
            assert!(write_axmodel(&m).is_ok());
        }
        let ppkb = format!("prog_kb={}", crate::mtp::tier_prog_kb(b));
        let pej = format!("exp_joined={}", crate::mtp::tier_exp_joined(b));
        let defs_c2c = [
            "n_cores=4",
            pb.as_str(),
            plo.as_str(),
            phi.as_str(),
            ppkb.as_str(),
            pej.as_str(),
            "rounds=2",
            "rank=0",
            "channels=2",
            "compressed=0",
        ];
        let cmds_c2c = parsed_c2c.commands(&defs_c2c).expect("c2c commands");
        let ao = cmds_c2c
            .commands
            .iter()
            .find(|c| c.name == "attn_out")
            .unwrap();
        assert!(!ao.remote.is_empty(), "attn_out must have remote C2C rows");
        let ex_lo = cmds_c2c
            .commands
            .iter()
            .find(|c| c.name == "experts_lo")
            .unwrap();
        assert!(
            !ex_lo.remote.is_empty(),
            "experts_lo must have remote C2C rows"
        );
        let mut m = parsed_c2c.module(&defs_c2c).expect("compile c2c");
        assert!(m.link.is_some());
        if b == 1 || b == 6 || b == 8 {
            // Verify OCM-resident microcode: inspect `.code` lines of core 0.
            let asm_txt = ax_tinyc::asm::print(&m).expect("print asm");
            let mut seen = std::collections::HashSet::new();
            let mut code_lines = 0usize;
            let mut repeats = 0usize;
            let mut core_idx = 0usize;
            for line in asm_txt.lines() {
                let t = line.trim();
                if t.starts_with(".core") || t.starts_with("core ") {
                    core_idx += 1;
                }
                if core_idx <= 1 && t.contains(".code") {
                    code_lines += 1;
                    if let Some(addr) = t.split_whitespace().find(|w| w.starts_with("0x"))
                        && !seen.insert(addr.to_string())
                    {
                        repeats += 1;
                    }
                }
            }
            eprintln!(
                "ds41_turbo_c2c B={b} ({lo}/{hi}): core0 .code blocks={code_lines} repeats={repeats}"
            );
            assert_eq!(repeats, 0, "expected 100% OCM-resident microcode for B={b}");
        }
        if b == 1 {
            // Verify resident link binding handles `shared@rank` AND all signals cleanly!
            let link = m.link.as_mut().unwrap();
            let saw_shared = std::sync::atomic::AtomicBool::new(false);
            link.bind(|of| {
                if of.name == "shared" && of.chip == 0 {
                    saw_shared.store(true, std::sync::atomic::Ordering::Relaxed);
                    Some(0x1000_0000 >> 5)
                } else {
                    Some(if of.chip == 0 {
                        128
                    } else {
                        0x1_0000_0000 + u64::from(of.chip) * 64
                    })
                }
            });
            assert!(
                saw_shared.load(std::sync::atomic::Ordering::Relaxed),
                "ds41_turbo_c2c must reference shared@0"
            );
            assert!(
                write_axmodel(&m).is_ok(),
                "bound ds41_turbo_c2c must assemble cleanly"
            );
        }
    }
    // Verify `C2cMap::parse` handles bracketed local chip prefixes.
    let m1 = crate::c2c::C2cMap::parse("[03] local 2 crc 0x1234", "", "");
    assert_eq!(m1.local_chip_id, Some(2));
    let m2 = crate::c2c::C2cMap::parse("[03] local chip 5", "", "");
    assert_eq!(m2.local_chip_id, Some(5));

    // 2. Simulate 4-chip resident C2C execution of `experts_lo` inside `ds41_turbo_c2c`.
    let small_defs = [
        "n_cores=4",
        "batch=1",
        "hidden=1024",
        "exp_lo=4",
        "exp_hi=8",
        "exp_joined=2",
        "q_rank_raw=512",
        "q_rank=512",
        "kv_dim=512",
        "attn_heads=4",
        "attn_window=512",
        "attn_selected=512",
        "attn_total=512",
        "o_groups=2",
        "o_rank=256",
        "rotary=64",
        "idx_out=512",
        "engram_in=512",
        "engram_out=512",
        "vocab_tp4=512",
        "rounds=2",
        "channels=2",
        "compressed=0",
    ];
    let mut modules = Vec::new();
    let mut cmds_list: Vec<Commands> = Vec::new();
    for rank in 0..4usize {
        let rk = format!("rank={rank}");
        let mut all = small_defs.to_vec();
        all.push(rk.as_str());
        modules.push(parsed_c2c.module(&all).expect("compile small c2c"));
        cmds_list.push(parsed_c2c.commands(&all).expect("cmds small c2c"));
    }

    let mut fabric = Fabric::new(&modules).expect("fabric");
    let chips = fabric.chips();
    let hidden = 1024usize;
    let slices = 4usize;
    chips.add_buffer("x", hidden * 2);
    chips.add_buffer("scales", slices * 16 * 4);
    chips.add_buffer("factors", slices * 8 * 4);
    chips.add_buffer("gu_w", 256 * (hidden / 2));
    chips.add_buffer("gu_s", 256 * (hidden / 16));
    chips.add_buffer("dn_w", hidden * 64);
    chips.add_buffer("dn_s", hidden * 8);
    chips.add_buffer("out", hidden * 2);
    chips.add_buffer("core_sums", 4 * hidden * 2);
    for cmd in &cmds_list[0].commands {
        chips.add_buffer(&format!("tbl_{}", cmd.name), 8 * cmd.rows as usize);
    }

    // Four chips sum factors `1..=4` to `10x`.
    let x_vec: Vec<u16> = vec![f32_to_bf16(0.5); hidden];
    let x_bytes = u16_to_bytes(&x_vec);
    // Unit NVFP4 nibbles and unit FP8 scales.
    let gu_w = vec![0x22u8; 256 * (hidden / 2)];
    let gu_s = vec![0x38u8; 256 * (hidden / 16)];
    let dn_w = vec![0x22u8; hidden * 64];
    let dn_s = vec![0x38u8; hidden * 8];
    let scales_bytes = f32_to_bytes(&[0.01f32; 64]);
    for c in 0..4usize {
        *chips.buffer(c, "x").unwrap() = x_bytes.clone();
        *chips.buffer(c, "scales").unwrap() = scales_bytes.clone();
        *chips.buffer(c, "factors").unwrap() = f32_to_bytes(&[(c + 1) as f32 * 0.01; 32]);
        *chips.buffer(c, "gu_w").unwrap() = gu_w.clone();
        *chips.buffer(c, "gu_s").unwrap() = gu_s.clone();
        *chips.buffer(c, "dn_w").unwrap() = dn_w.clone();
        *chips.buffer(c, "dn_s").unwrap() = dn_s.clone();
    }
    // Expected summed element value is about `1334.2`.
    let ga = 1024.0f32 * 0.5 * 0.01;
    let silu_ga = ga / (1.0 + (-ga).exp());
    let want_out = 4.0 * 0.1 * 128.0 * silu_ga * ga;

    struct HostState {
        step: usize,
        waits: bool,
    }
    let mut states = [
        HostState {
            step: 0,
            waits: false,
        },
        HostState {
            step: 0,
            waits: false,
        },
        HostState {
            step: 0,
            waits: false,
        },
        HostState {
            step: 0,
            waits: false,
        },
    ];
    let mut step_fn = |chips: &mut Chips| -> Result<(), String> {
        for c in 0..4usize {
            let st = &mut states[c];
            if st.step == 1 {
                continue;
            }
            let cmds = &cmds_list[c];
            if st.waits {
                let done = chips.buffer(c, "done").ok_or("no done")?;
                if done
                    .chunks_exact(4 * cmds.words as usize)
                    .any(|row| row[8] != 1)
                {
                    continue;
                }
                let got = chips.buffer(c, "out").ok_or("no out")?;
                for i in 0..hidden {
                    let v = bf16_to_f32(u16::from_le_bytes([got[2 * i], got[2 * i + 1]]));
                    if (v - want_out).abs() > 0.03 * want_out {
                        return Err(format!("chip {c} out[{i}]={v} != {want_out}"));
                    }
                }
                st.waits = false;
                st.step += 1;
                continue;
            }
            let cmd_name = "experts_lo";
            let cmd = cmds.commands.iter().find(|x| x.name == cmd_name).unwrap();
            let addr = |name: &str, chip: u8| {
                chips
                    .address(
                        c,
                        &ChipAddress {
                            name: name.into(),
                            chip,
                        },
                    )
                    .ok_or("no addr")
            };
            let mut rows = Vec::new();
            rows.extend(addr("x", c as u8)?.to_le_bytes());
            rows.extend(addr("scales", c as u8)?.to_le_bytes());
            rows.extend(addr("factors", c as u8)?.to_le_bytes());
            for _ in 0..slices {
                rows.extend(addr("gu_w", c as u8)?.to_le_bytes());
                rows.extend(addr("gu_s", c as u8)?.to_le_bytes());
                rows.extend(addr("dn_w", c as u8)?.to_le_bytes());
                rows.extend(addr("dn_s", c as u8)?.to_le_bytes());
            }
            rows.extend(addr("out", c as u8)?.to_le_bytes());
            rows.extend(addr("core_sums", c as u8)?.to_le_bytes());
            for rem in &cmd.remote {
                rows.extend(addr("out", rem.chip)?.to_le_bytes());
            }
            let tname = format!("tbl_{cmd_name}");
            let taddr = addr(&tname, c as u8)?;
            chips.buffer(c, &tname).unwrap()[..rows.len()].copy_from_slice(&rows);
            let mut words = vec![0u32; cmds.words as usize];
            words[1] = 0;
            words[2] = 1;
            for &w in &cmd.select {
                words[w as usize] = 1;
            }
            words[cmd.table as usize] = taddr as u32;
            words[cmd.table as usize + 1] = (taddr >> 32) as u32;
            words[0] = 1;
            *chips.buffer(c, "command").unwrap() =
                words.into_iter().flat_map(u32::to_le_bytes).collect();
            st.waits = true;
        }
        Ok(())
    };
    let mut seed = 1u64;
    let mut rng = |choices: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % choices as u64) as usize
    };
    let mut waits = 0usize;
    fabric
        .run_with_host(1, &mut rng, &mut |chips| {
            waits += 1;
            if waits > 500_000 {
                return Err("ds41_turbo_c2c sim timeout".into());
            }
            step_fn(chips)
        })
        .expect("run 4-chip resident c2c");
    step_fn(fabric.chips()).expect("final check");
    assert!(states.iter().all(|s| s.step == 1));
}

#[test]
fn sim_hyper_step() {
    let (batch, streams, hidden) = (2usize, 4usize, 512usize);
    let mix_count = (2 + streams) * streams;
    let eps = 1e-12f32;
    let last_bf16: Vec<u16> = (0..batch * hidden)
        .map(|i| f32_to_bf16(((i as f32) * 0.031).sin() * 0.6))
        .collect();
    let hyper_in: Vec<f32> = (0..batch * streams * hidden)
        .map(|i| ((i as f32) * 0.017).cos() * 1.4)
        .collect();
    let post: Vec<f32> = vec![0.4, 0.8, 1.2, 0.6, 0.9, 0.3, 1.1, 0.7];
    let comb_orig: Vec<f32> = vec![
        0.5, 0.2, 0.2, 0.1, 0.1, 0.6, 0.2, 0.1, 0.2, 0.1, 0.5, 0.2, 0.2, 0.1, 0.1, 0.6, 0.4, 0.3,
        0.2, 0.1, 0.2, 0.5, 0.1, 0.2, 0.1, 0.1, 0.6, 0.2, 0.3, 0.1, 0.1, 0.5,
    ];
    let mut comb_t = vec![0.0f32; batch * 16];
    for b in 0..batch {
        for s in 0..4 {
            for j in 0..4 {
                comb_t[b * 16 + s * 4 + j] = comb_orig[b * 16 + j * 4 + s];
            }
        }
    }
    let pre: Vec<f32> = vec![0.6, 0.2, 0.15, 0.05, 0.25, 0.35, 0.25, 0.15];
    let proj_bf16: Vec<u16> = (0..mix_count * streams * hidden)
        .map(|i| f32_to_bf16(((i as f32) * 0.013).sin() * 0.05))
        .collect();
    let norm: Vec<f32> = (0..hidden)
        .map(|i| 0.5 + 0.5 * ((i as f32) * 0.023).cos().abs())
        .collect();

    let defs = ["n_cores=4", "batch=2", "streams=4", "hidden=512"];
    let outs = sim_run_single(
        &tessera_ax8860_kernels::read_kernel("shifted_hyper_step.kernel").unwrap(),
        &defs,
        &[
            &u16_to_bytes(&last_bf16),
            &f32_to_bytes(&post),
            &f32_to_bytes(&comb_t),
            &f32_to_bytes(&pre),
            &u16_to_bytes(&proj_bf16),
            &f32_to_bytes(&norm),
        ],
        &[
            batch * hidden * 2,
            batch * mix_count * 4,
            batch * streams * hidden * 4,
            4 * batch * 32 * 4,
            4 * batch * 4,
            4 * batch * 4,
        ],
        Some((2, &f32_to_bytes(&hyper_in))),
    );
    let got_y = bytes_to_bf16_f32(&outs[0]);
    let got_mix = bytes_to_f32(&outs[1]);
    let got_h = bytes_to_f32(&outs[2]);

    for b in 0..batch {
        let sub_f: Vec<f32> = last_bf16[b * hidden..(b + 1) * hidden]
            .iter()
            .map(|&u| bf16_to_f32(u))
            .collect();
        let mut want_h = vec![0.0f32; streams * hidden];
        hc_post(
            &sub_f,
            &hyper_in[b * streams * hidden..(b + 1) * streams * hidden],
            &post[b * 4..(b + 1) * 4],
            &comb_orig[b * 16..(b + 1) * 16],
            streams,
            hidden,
            &mut want_h,
        );
        for i in 0..streams * hidden {
            let e = (got_h[b * streams * hidden + i] - want_h[i]).abs();
            assert!(e < 1e-4, "hyper[{b},{i}] err={e}");
        }
        let h_bf16_f: Vec<f32> = want_h
            .iter()
            .map(|&v| bf16_to_f32(f32_to_bf16(v)))
            .collect();
        let rsqrt = (dot_f32(&want_h, &want_h) / (streams * hidden) as f32 + eps)
            .sqrt()
            .recip();
        for m in 0..mix_count {
            let row_f: Vec<f32> = proj_bf16[m * streams * hidden..(m + 1) * streams * hidden]
                .iter()
                .map(|&u| bf16_to_f32(u))
                .collect();
            let want_m = dot_f32(&h_bf16_f, &row_f) * rsqrt;
            let got_m = got_mix[b * mix_count + m];
            assert!(
                (got_m - want_m).abs() < 0.02 * want_m.abs().max(1.0),
                "mix[{b},{m}] got={got_m} want={want_m}"
            );
        }
        let mut x_pre = vec![0.0f32; hidden];
        let mut want_y = vec![0.0f32; hidden];
        hc_pre(
            &want_h,
            &pre[b * 4..(b + 1) * 4],
            streams,
            hidden,
            &mut x_pre,
        );
        rms_norm_f32(&x_pre, &norm, eps, &mut want_y);
        for i in 0..hidden {
            let e = (got_y[b * hidden + i] - want_y[i]).abs();
            assert!(
                e < 0.02 * want_y[i].abs().max(1.0),
                "y[{b},{i}] got={} want={}",
                got_y[b * hidden + i],
                want_y[i]
            );
        }
    }
}

#[test]
fn compile_c2c_tiers() {
    let parsed = parse_resident(tessera_ax8860_kernels::DS41_TURBO_C2C).unwrap();
    for b in [1usize, 2, 4, 6, 8, 16] {
        let (elo, ehi) = crate::turbo_doorbell::tier_exp_slices(b);
        let pkb = crate::mtp::tier_prog_kb(b);
        let ej = crate::mtp::tier_exp_joined(b);
        let pb = format!("batch={b}");
        let slo = format!("exp_lo={elo}");
        let shi = format!("exp_hi={ehi}");
        let spkb = format!("prog_kb={pkb}");
        let sej = format!("exp_joined={ej}");
        let defs = [
            "n_cores=4",
            pb.as_str(),
            slo.as_str(),
            shi.as_str(),
            spkb.as_str(),
            sej.as_str(),
            "rounds=2",
            "rank=0",
            "channels=2",
            "compressed=0",
        ];
        let m = parsed
            .module(&defs)
            .unwrap_or_else(|e| panic!("B={b}: {e}"));
        let c0 = &m.cores[0];
        let mut addrs: Vec<u32> = c0
            .code
            .iter()
            .filter_map(|c| c.ocm.first().copied())
            .collect();
        let total_codes = addrs.len();
        addrs.sort_unstable();
        addrs.dedup();
        assert_eq!(
            addrs.len(),
            total_codes,
            "B={b} spilled OCM microcode: {}/{total_codes} unique",
            addrs.len()
        );
    }
}
