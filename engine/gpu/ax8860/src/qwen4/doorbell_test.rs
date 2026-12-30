//! Doorbell, CmdSet, and simulator tests for Qwen4 resident engine.

use super::dflash::DflashState;
use super::doorbell::{
    B8_EXPERTS, B8_GROUPS, B8_SLOTS, B32_EXPERTS, B32_GROUPS, B32_SLOTS, CmdSet, QSA_FLAGS,
    compile_neu, encode_addr, qsa_flags, resident_source, select_slots,
};
use super::gguf::{bf16_to_f32, f32_to_bf16, fp8_to_f32, max_abs_bf16, pack_bf16_nvfp4};
use ax_sim::exec::{ADDRESS_UNIT, Chip, Kernel, Memory};

#[test]
fn slots_and_flags() {
    for n in 1..=257usize {
        let max_blk = if n <= 65 {
            B8_EXPERTS / 32
        } else {
            B32_EXPERTS / 32
        };
        let (mask, sl, ns) = select_slots(n, max_blk);
        assert_eq!(ns, n);
        assert!((mask & 0x7F).count_ones() <= 1);
        assert!(((mask >> 7) & 0x7).count_ones() <= 1);
        for k in 1..ns {
            assert!(sl[k] > sl[k - 1]);
        }
        assert!(sl[ns - 1] < 31 + 32 * max_blk);
    }
    let cases: &[(usize, &[usize], usize)] = &[
        (1, &[0], 256),
        (256, &[0], 256),
        (257, &[1], 512),
        (512, &[1], 512),
        (513, &[2], 1024),
        (1024, &[2], 1024),
        (1025, &[2, 3], 1280),
        (1280, &[2, 3], 1280),
        (1281, &[2, 4], 1536),
        (1536, &[2, 4], 1536),
        (1537, &[2, 5], 2048),
        (2048, &[2, 5], 2048),
    ];
    for &(n_pos, exp_off, exp_cols) in cases {
        let (fl, nf, cols) = qsa_flags(n_pos, 100);
        assert_eq!((nf, cols), (exp_off.len(), exp_cols));
        for (k, &eo) in exp_off.iter().enumerate() {
            assert_eq!(fl[k], (100 + eo, 1));
        }
    }
}

#[test]
fn cmdset_layout() {
    let c8 = CmdSet::from_source(
        resident_source(),
        &[
            "n_cores=4",
            "batch=8",
            "experts=64",
            "routes=384",
            "drafter=1",
            "compressed=0",
        ],
    )
    .expect("parse B=8");
    c8.verify_layout(B8_SLOTS, B8_GROUPS).expect("verify B=8");
    assert_eq!(c8.qsa_attend.flag_count, QSA_FLAGS);

    let c32 = CmdSet::from_source(
        resident_source(),
        &[
            "n_cores=4",
            "batch=32",
            "experts=256",
            "routes=384",
            "drafter=0",
            "compressed=0",
        ],
    )
    .expect("parse B=32");
    c32.verify_layout(B32_SLOTS, B32_GROUPS)
        .expect("verify B=32");

    let mut dfs = DflashState::new();
    dfs.note_token(184_849);
    assert!(dfs.active_chunks[0] && dfs.active_chunks[6]);
}

#[test]
fn simulate_head() {
    let defs = [
        "n_cores=1",
        "batch=2",
        "hidden=512",
        "routes=128",
        "vocabulary=512",
        "experts=1",
        "context=1024",
        "turned=32",
        "drafter=0",
        "compressed=0",
    ];
    let cmds = CmdSet::from_source(resident_source(), &defs).expect("cmds");
    let neu = compile_neu(resident_source(), &defs).expect("compile");
    let kernel = Kernel::new(&neu).expect("load kernel");

    let mut mem = Memory::starting_at(0x1000);
    let alloc = |mem: &mut Memory, bytes: usize| -> u64 {
        let (addr, _) = mem
            .alloc(bytes.max(64) as u64, ADDRESS_UNIT, false)
            .expect("alloc");
        mem.write(addr, &vec![0u8; bytes.max(64)]).expect("zero");
        addr
    };
    let (zero_off, unused) = (alloc(&mut mem, 64), alloc(&mut mem, 32));
    let (cmd_addr, sh_addr, done_addr) = (
        alloc(&mut mem, cmds.words * 4),
        alloc(&mut mem, cmds.words * 4),
        alloc(&mut mem, cmds.words * 4),
    );

    let (b, k, n) = (2usize, 512usize, 512usize);
    let x_bf16: Vec<u16> = (0..b * k)
        .map(|i| f32_to_bf16(((i as f32) * 0.07).sin() * 0.5))
        .collect();
    let w_bf16: Vec<u16> = (0..n * k)
        .map(|i| f32_to_bf16(((i as f32) * 0.03).cos() * 0.25))
        .collect();
    let gs = (max_abs_bf16(&w_bf16, 1) / (6.0 * 448.0)).max(1e-12);
    let (mut w_p, mut s_p) = (vec![0u8; n * (k / 2)], vec![0u8; n * (k / 16)]);
    pack_bf16_nvfp4(&w_bf16, n, k, n, k, gs, &mut w_p, &mut s_p, 1);
    let factors: Vec<u16> = vec![f32_to_bf16(gs); n];

    let (x_a, w_a, s_a, f_a, y_a, tbl_a) = (
        alloc(&mut mem, b * k * 2),
        alloc(&mut mem, w_p.len()),
        alloc(&mut mem, s_p.len()),
        alloc(&mut mem, n * 2),
        alloc(&mut mem, b * n * 2),
        alloc(&mut mem, 64),
    );
    mem.write(
        x_a,
        &x_bf16
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    mem.write(w_a, &w_p).unwrap();
    mem.write(s_a, &s_p).unwrap();
    mem.write(
        f_a,
        &factors
            .iter()
            .flat_map(|u| u.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut tbl = [0i32; 16];
    for (idx, &phy) in [x_a, w_a, s_a, f_a, y_a].iter().enumerate() {
        (tbl[2 * idx], tbl[2 * idx + 1]) = encode_addr(phy).into();
    }
    mem.write(
        tbl_a,
        &tbl.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>(),
    )
    .unwrap();

    let mut cmd_w = vec![0i32; cmds.words];
    (cmd_w[0], cmd_w[1], cmd_w[2]) = (1, 0, 7);
    for &sw in &cmds.head.select {
        cmd_w[sw] = 1;
    }
    (cmd_w[cmds.head.table], cmd_w[cmds.head.table + 1]) = encode_addr(tbl_a).into();
    mem.write(
        cmd_addr,
        &cmd_w
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let mut args = Vec::new();
    for reg in kernel.inputs().iter().chain(kernel.outputs()) {
        args.push(match reg.name.as_str() {
            "unused" => unused,
            "command" => cmd_addr,
            "shared" => sh_addr,
            "done" => done_addr,
            _ => zero_off,
        });
    }
    Chip::default()
        .run(&kernel, &args, &mut mem)
        .expect("sim run");
    let mut done_b = [0u8; 12];
    mem.read(done_addr, &mut done_b).expect("read done");
    assert_eq!(i32::from_le_bytes(done_b[8..12].try_into().unwrap()), 7);
    const FP4: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut y_b = vec![0u8; b * n * 2];
    mem.read(y_a, &mut y_b).expect("read y");
    let (mut max_err_q, mut max_err_f32) = (0.0f32, 0.0f32);
    for row in 0..b {
        for r in 0..n {
            let idx = row * n + r;
            let got = bf16_to_f32(u16::from_le_bytes([y_b[2 * idx], y_b[2 * idx + 1]]));
            let mut exp_q = 0.0f32;
            for g in 0..(k / 16) {
                let sc = fp8_to_f32(s_p[r * (k / 16) + g]);
                let mut sub = 0.0f32;
                for j in 0..8 {
                    let byte = w_p[r * (k / 2) + g * 8 + j];
                    sub +=
                        bf16_to_f32(x_bf16[row * k + g * 16 + 2 * j]) * FP4[(byte & 0xf) as usize];
                    sub += bf16_to_f32(x_bf16[row * k + g * 16 + 2 * j + 1])
                        * FP4[(byte >> 4) as usize];
                }
                exp_q += sub * sc;
            }
            exp_q *= gs;
            let exp: f32 = (0..k)
                .map(|c| bf16_to_f32(x_bf16[row * k + c]) * bf16_to_f32(w_bf16[r * k + c]))
                .sum();
            max_err_q = max_err_q.max((got - exp_q).abs());
            max_err_f32 = max_err_f32.max((got - exp).abs());
        }
    }
    assert!(max_err_q < 0.05, "sim NVFP4 quant max_err={max_err_q}");
    assert!(max_err_f32 < 0.5, "sim NVFP4 bf16 max_err={max_err_f32}");
}
