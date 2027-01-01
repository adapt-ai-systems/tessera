use crate::device::Runner;
use crate::tiny_test::{TinyDevice, kept_info, lock_ctx};
use std::sync::Arc;
use tessera_lower::{Plan, Slot};
use tessera_run::Run;

fn plan(a: usize, b: usize, kept: bool) -> Arc<Plan> {
    let mut p = Plan::default();
    (p.id, p.zones, p.buffers) = (Plan::fresh(), vec![0, 0], vec![a, b]);
    let s0 = Slot::floats(0, a / 4);
    if kept {
        (p.kept, p.kept_info) = (vec![(0, s0)], vec![kept_info(1, (a / 16) as u32, 4, 16)]);
    } else {
        p.inputs = vec![s0];
    }
    Arc::new(p)
}

fn open(p: &Arc<Plan>) -> Runner<TinyDevice> {
    Runner::<TinyDevice>::new((**p).clone(), &Default::default()).unwrap()
}

#[test]
#[should_panic(expected = "dev snap past snap")]
fn snap_at_overflow_panics() {
    crate::kv::snap_at(u64::MAX - 8, 8, 16);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_overflow_panics() {
    // Wrapping `off + len` passes a plain check in release.
    crate::paged::bound("kv upload", usize::MAX, 1, usize::MAX);
}

#[test]
fn metal_no_zero() {
    use tessera_gpukit::backend::Backend::{Cuda, Intel, Metal, Rocm};
    use tessera_run::held::Holds::{Control, Kept, Other, Weights};
    for h in [Weights, Kept, Control, Other] {
        assert!(!crate::kv::should_zero_alloc(Metal, h));
        assert!(
            [Cuda, Rocm, Intel]
                .into_iter()
                .all(|b| crate::kv::should_zero_alloc(b, h))
        );
    }
}
#[test]
fn kept_resize_drops() {
    let (_g, ctx) = lock_ctx();
    (ctx.state().unified, ctx.state().mapped) = (true, true);
    let mk = |k, s| plan(k, s, true);
    let (decode, warm, grown) = (mk(4096, 1024), mk(4096, 2 << 20), mk(8192, 1024));
    let mut r = open(&decode);
    let data = vec![0x5au8; 4096];
    r.held_mut().upload(decode.kept[0].1, &data).unwrap();
    r.replan_shared(Arc::clone(&warm)).unwrap();
    r.replan_shared(Arc::clone(&decode)).unwrap();
    assert_eq!(r.held().scratch_bytes(), 2 << 20);
    let c0 = ctx.state().compiles;
    r.trim_scratch().unwrap();
    assert_eq!((r.held().scratch_bytes(), ctx.state().compiles), (1024, c0));
    assert_eq!(r.held().bytes(decode.kept[0].1).unwrap(), data);
    r.replan_shared(warm).unwrap();
    assert_eq!(r.held().scratch_bytes(), 2 << 20);
    r.replan_shared(Arc::clone(&grown)).unwrap();
    assert_eq!(r.held().scratch_bytes(), 1024);
    assert_eq!(&r.held().bytes(grown.kept[0].1).unwrap()[..4096], &data[..]);
}

#[test]
fn integrated_scratch_and_kept() {
    let (_g, ctx) = lock_ctx();
    let mut s = ctx.state();
    (s.integrated, s.unified, s.mapped, s.memory) = (true, false, false, 64 << 30);
    drop(s);
    let mk = plan;
    let mut r = open(&mk(2048, 4096, false));
    r.replan_shared(mk(16 << 10, 4096, false)).unwrap();
    assert_eq!(r.held().total(), (4 << 20) + 4096);
    drop(r);
    let (base, big) = (mk(8192, 2048, true), mk(8192, 4 << 20, true));
    let grown = mk(16384, 2048, true);
    let mut r = open(&base);
    let payload = vec![0x3cu8; 8192];
    r.held_mut().upload(base.kept[0].1, &payload).unwrap();
    r.replan_shared(big).unwrap();
    r.replan_shared(Arc::clone(&grown)).unwrap();
    assert!(r.held().scratch_bytes() >= (4 << 20));
    assert_eq!(
        &r.held().bytes(grown.kept[0].1).unwrap()[..8192],
        &payload[..]
    );
}
