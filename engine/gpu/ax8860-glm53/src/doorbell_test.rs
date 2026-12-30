use crate::doorbell::{
    GLM53_B1_GROUPS, GLM53_B1_SLOTS, Glm53CmdSet, compile_glm53_c2c_module, compile_glm53_neu,
};
use ax_sim::link::{Chips, Fabric};
use ax_tinyc::asm::ChipAddress;
use tessera_ax8860::qwen4::gguf::f32_to_bf16;

#[test]
fn compile_glm53_c2c() {
    let base = ["n_cores=4", "batch=1", "experts=16", "compressed=0"];
    Glm53CmdSet::from_defs(&base)
        .unwrap()
        .verify_layout(GLM53_B1_SLOTS, GLM53_B1_GROUPS)
        .unwrap();
    assert!(compile_glm53_neu(&base).unwrap().len() > 4096);
    for rank in 0..4u8 {
        let rdef = format!("rank={rank}");
        let defs = [
            "n_cores=4",
            "batch=1",
            "experts=16",
            "rounds=2",
            rdef.as_str(),
            "channels=2",
            "compressed=0",
        ];
        Glm53CmdSet::from_c2c_defs(&defs)
            .unwrap()
            .verify_layout(GLM53_B1_SLOTS, GLM53_B1_GROUPS)
            .unwrap();
        let module = compile_glm53_c2c_module(&defs).unwrap();
        let link = module.link.as_ref().unwrap();
        assert_eq!(link.channels.len(), 2);
        for core in &module.cores {
            let mut ocm: Vec<u32> = core
                .code
                .iter()
                .flat_map(|c| c.ocm.iter().copied())
                .collect();
            let n = ocm.len();
            ocm.sort_unstable();
            ocm.dedup();
            assert_eq!(ocm.len(), n);
        }
        let bufs: Vec<_> = module
            .inputs
            .iter()
            .chain(&module.outputs)
            .map(|a| a.name.as_str())
            .collect();
        let sigs: Vec<_> = link
            .channels
            .iter()
            .flat_map(|c| &c.insts)
            .filter_map(|st| st.address.as_ref().map(|h| h.of.name.clone()))
            .filter(|n| !bufs.contains(&n.as_str()))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut bound = module.clone();
        let lk = bound.link.as_mut().unwrap();
        lk.bind(|of| {
            if of.chip == rank && bufs.contains(&of.name.as_str()) {
                return Some(0x1000);
            }
            sigs.iter().position(|n| n == &of.name).map(|i| {
                if of.chip == rank {
                    0x80 + i as u64
                } else {
                    0x1_2414_0200 + (i as u64) * 4
                }
            })
        });
        assert!(
            lk.channels
                .iter()
                .flat_map(|c| &c.insts)
                .all(|s| s.address.is_none())
        );
        assert!(ax_tinyc::asm::write_axmodel(&bound).unwrap().len() > 4096);
    }
}

#[test]
fn sim_glm53_c2c() {
    const CHIPS: usize = 4;
    const DIM: usize = 512;
    let base: Vec<&str> = "n_cores=4 batch=1 hidden=512 q_a_kv_a_out=512 q_latent=512 q_tp4=512         o_tp4_in=512 dense_inner=2048 dense_joined=1 dense_buffers=1 moe_inner=512         moe_gate_up_buffers=2 moe_down_buffers=2 experts=4 vocab_chunk=512 rounds=2 channels=2         compressed=0"
        .split_whitespace()
        .collect();
    let (mut modules, mut cmd_sets) = (Vec::with_capacity(CHIPS), Vec::with_capacity(CHIPS));
    for r in 0..CHIPS {
        let rdef = format!("rank={r}");
        let mut defs = base.clone();
        defs.push(&rdef);
        cmd_sets.push(Glm53CmdSet::from_c2c_defs(&defs).unwrap());
        modules.push(compile_glm53_c2c_module(&defs).unwrap());
    }
    let want: Vec<u8> = [f32_to_bf16(40.0); DIM]
        .iter()
        .flat_map(|u| u.to_le_bytes())
        .collect();
    let mut fabric = Fabric::new(&modules).unwrap();
    let chips = fabric.chips();
    for (nm, sz) in [
        ("x", DIM * 2),
        ("w", DIM * (DIM / 2)),
        ("s", DIM * (DIM / 16)),
        ("f", DIM * 2),
        ("out", DIM * 2),
        ("tbl_o", 8 * cmd_sets[0].o_proj_tp4.rows),
        (
            "tbl_ar",
            8 * cmd_sets[0].all_reduce_hid.as_ref().unwrap().rows,
        ),
    ] {
        chips.add_buffer(nm, sz);
    }
    for r in 0..CHIPS {
        let mut x = [0u16; DIM];
        x[..8].fill(f32_to_bf16((r + 1) as f32));
        *chips.buffer(r, "x").unwrap() = x.iter().flat_map(|u| u.to_le_bytes()).collect();
        *chips.buffer(r, "w").unwrap() = vec![0x22u8; DIM * (DIM / 2)];
        *chips.buffer(r, "s").unwrap() = vec![0x38u8; DIM * (DIM / 16)];
        *chips.buffer(r, "f").unwrap() = [f32_to_bf16(0.5); DIM]
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect();
    }
    let mut states = [(0usize, false); CHIPS];
    let mut rng = 1u64;
    let mut next_rand = |lim: usize| -> usize {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((rng >> 33) as usize) % lim
    };
    let mut host = |chips: &mut Chips| -> Result<(), String> {
        for r in 0..CHIPS {
            let (step, waits) = &mut states[r];
            if *step == 3 {
                continue;
            }
            let cmds = &cmd_sets[r];
            if *waits {
                let done = chips.buffer(r, "done").unwrap();
                let seq = (*step + 1) as u32;
                if done
                    .chunks_exact(4 * cmds.words)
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
            let o_rows: Vec<u8> = ["x", "w", "s", "f", "out"]
                .iter()
                .flat_map(|nm| addr(chips, nm, r as u8).to_le_bytes())
                .collect();
            chips.buffer(r, "tbl_o").unwrap()[..o_rows.len()].copy_from_slice(&o_rows);
            let mut ar_rows = addr(chips, "out", r as u8).to_le_bytes().to_vec();
            for rem in &cmds.all_reduce_remote {
                ar_rows.extend_from_slice(&addr(chips, "out", rem.chip).to_le_bytes());
            }
            chips.buffer(r, "tbl_ar").unwrap()[..ar_rows.len()].copy_from_slice(&ar_rows);
            let mut words = vec![0u32; cmds.words];
            (words[1], words[2]) = (u32::from(*step < 2), (*step + 1) as u32);
            let (o_a, ar_a) = (
                addr(chips, "tbl_o", r as u8),
                addr(chips, "tbl_ar", r as u8),
            );
            let set = |ws: &mut [u32], c: &tessera_ax8860::qwen4::doorbell::CmdLayout, a: u64| {
                for &w in &c.select {
                    ws[w] = 1;
                }
                (ws[c.table], ws[c.table + 1]) = (a as u32, (a >> 32) as u32);
            };
            if *step == 0 {
                set(&mut words, &cmds.o_proj_tp4, o_a);
                set(&mut words, cmds.all_reduce_hid.as_ref().unwrap(), ar_a);
            } else if *step == 1 {
                set(&mut words, &cmds.q_a_kv_a, o_a);
            }
            words[0] = 1;
            *chips.buffer(r, "command").unwrap() =
                words.into_iter().flat_map(u32::to_le_bytes).collect();
            *waits = true;
        }
        Ok(())
    };
    fabric.run_with_host(1, &mut next_rand, &mut host).unwrap();
    host(fabric.chips()).unwrap();
    assert!(states.iter().all(|(s, _)| *s == 3));
}
