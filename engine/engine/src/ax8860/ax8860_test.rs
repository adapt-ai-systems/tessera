use crate::ax8860::{
    DEFAULT_AX_WORKER, apply_allowed, ax_tune, discover_worker, group_rows, order_picks,
    resolve_ax_worker,
};
use crate::{Allowed, Knobs, Row};

#[test]
fn resolve_worker() {
    assert_eq!(resolve_ax_worker(), discover_worker(DEFAULT_AX_WORKER));
    assert_eq!(
        discover_worker("nonexistent_worker_bin"),
        "nonexistent_worker_bin"
    );
}

#[test]
fn knobs_compile_c2c() {
    let def = ax_tune(&Knobs::default());
    assert_eq!(def.c2c_channels, 2);
    assert_eq!(def.up_buffers, 3);
    assert_eq!(def.down_buffers, 3);
    assert_eq!(def.pipe_buffers, 4);
    assert_eq!(def.attn_short_window, 256);
    assert_eq!(def.attn_split_cores, 1);
    assert_eq!(def.resident_refresh_secs, 20);
    assert_eq!(def.tier(8).exp_hi, 192);
    assert_eq!(def.tier(16).exp_hi, 288);

    let mut knobs = Knobs::default();
    for spec in [
        "ax8860_ds41:c2c_channels=1",
        "ax8860_ds41:up_buffers=2",
        "ax8860_ds41:down_buffers=2",
        "ax8860_ds41:pipe_buffers=2",
        "ax8860_ds41:attn_out_early=2",
        "ax8860_ds41:attn_out_abufs=2",
        "ax8860_ds41:attn_short_window=512",
        "ax8860_ds41:attn_split_cores=0",
        "ax8860_ds41:exp_joined=20",
        "ax8860_ds41:exp_lo=32,rows=1..1",
        "ax8860_ds41:exp_hi=40,rows=1..1",
        "ax8860_ds41:exp_hi=224,rows=8..8",
        "ax8860_ds41:prog_kb=2432,rows=8..8",
        "ax8860_ds41:prefill_chunk_rows=512",
        "ax8860_ds41:resident_refresh_secs=15",
        "ax8860_ds41:engram_ram_margin_gib=24",
    ] {
        knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("parse {spec}: {e}"));
    }
    let tuned = ax_tune(&knobs);
    assert_eq!(tuned.c2c_channels, 1);
    assert_eq!(tuned.up_buffers, 2);
    assert_eq!(tuned.down_buffers, 2);
    assert_eq!(tuned.pipe_buffers, 2);
    assert_eq!(tuned.attn_out_early, 2);
    assert_eq!(tuned.attn_short_window, 512);
    assert_eq!(tuned.attn_split_cores, 0);
    assert_eq!(tuned.prefill_chunk_rows, 512);
    assert_eq!(tuned.resident_refresh_secs, 15);
    assert_eq!(tuned.engram_ram_margin_gib, 24);
    assert_eq!(tuned.tier(1).exp_hi, 40);
    assert_eq!(tuned.tier(1).exp_joined, 20);
    assert_eq!(tuned.tier(8).exp_hi, 224);
    assert_eq!(tuned.tier(8).prog_kb, 2432);
    assert_eq!(tuned.tier(16).exp_hi, 288);

    let defs = tuned.kernel_defs(1);
    assert!(defs.contains(&"exp_hi=40".to_string()));
    assert!(defs.contains(&"exp_joined=20".to_string()));
    assert!(defs.contains(&"up_buffers=2".to_string()));
    assert!(defs.contains(&"attn_short_window=512".to_string()));
    assert!(defs.contains(&"attn_short_selected=0".to_string()));
    let (uniq, total) = tuned.compile_c2c_check(1).expect("compile tuned B=1");
    assert_eq!(uniq, total, "tuned B=1 must stay OCM-resident");
}

#[test]
fn enforce_allowed() {
    let mut ids = [42, 7, 99, 5];
    let masks = [
        Allowed::Any,
        Allowed::One(128),
        Allowed::Few(vec![10, 20]),
        Allowed::Bits(vec![0, 1 << 3]),
    ];
    apply_allowed(&mut ids, &masks);
    assert_eq!(ids, [42, 128, 10, 35]);
}

#[test]
fn group_order_rows() {
    let rows = [
        Row {
            slot: 2,
            token: 10,
            position: 0,
        },
        Row {
            slot: 0,
            token: 20,
            position: 5,
        },
        Row {
            slot: 2,
            token: 11,
            position: 1,
        },
    ];
    let groups = group_rows(&rows);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].0, 2);
    assert_eq!(groups[0].1.len(), 2);
    assert_eq!(groups[1].0, 0);
    assert_eq!(groups[1].1.len(), 1);
    let picks = order_picks(&rows, &[(2, 77), (0, 88)]).unwrap();
    assert_eq!(picks, vec![88, 77]);
}
