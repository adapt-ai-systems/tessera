//! Low-latency spin-assisted worker pool for host CPU ops.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

type JobFn = unsafe fn(*const (), usize, usize);

#[repr(align(64))]
struct AlignedAtomic(AtomicUsize);

struct Shared {
    n_threads: usize,
    active: AtomicUsize,
    epoch: AlignedAtomic,
    done: AlignedAtomic,
    panicked: AtomicBool,
    stop: AtomicBool,
    job_fn: AtomicPtr<()>,
    job_ctx: AtomicPtr<()>,
}

struct DoneGuard<'a> {
    sh: &'a Shared,
    workers: usize,
    ok: bool,
}

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        if !self.ok {
            self.sh.panicked.store(true, Ordering::Release);
        }
        if self.sh.done.0.fetch_add(1, Ordering::Release) + 1 == self.workers {
            cpu_sev();
        }
    }
}

#[inline(always)]
fn cpu_wfe() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("wfe", options(nomem, nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::spin_loop();
}

#[inline(always)]
fn cpu_sev() {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dsb ishst", "sev", options(nostack, preserves_flags));
    }
}

#[cfg(target_os = "linux")]
fn pin_thread(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_thread(_cpu: usize) {}

pub(crate) struct ThreadPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl ThreadPool {
    pub(crate) fn new(n_threads: usize) -> Self {
        let n = n_threads.max(1);
        if n > 1 {
            pin_thread(0);
        }
        let shared = Arc::new(Shared {
            n_threads: n,
            active: AtomicUsize::new(n),
            epoch: AlignedAtomic(AtomicUsize::new(0)),
            done: AlignedAtomic(AtomicUsize::new(0)),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            job_fn: AtomicPtr::new(std::ptr::null_mut()),
            job_ctx: AtomicPtr::new(std::ptr::null_mut()),
        });
        let workers = n - 1;
        let mut handles = Vec::with_capacity(workers);
        for tid in 1..n {
            let sh = Arc::clone(&shared);
            handles.push(thread::spawn(move || {
                pin_thread(tid);
                let mut seen = 0usize;
                loop {
                    let cur = loop {
                        let e = sh.epoch.0.load(Ordering::Acquire);
                        if e != seen {
                            break e;
                        }
                        if sh.stop.load(Ordering::Relaxed) {
                            return;
                        }
                        cpu_wfe();
                    };
                    seen = cur;
                    if sh.stop.load(Ordering::Acquire) {
                        return;
                    }
                    let mut guard = DoneGuard {
                        sh: &sh,
                        workers,
                        ok: false,
                    };
                    let active = sh.active.load(Ordering::Relaxed);
                    if tid < active {
                        let fptr = sh.job_fn.load(Ordering::Relaxed);
                        let ctx = sh.job_ctx.load(Ordering::Relaxed);
                        unsafe {
                            let f: JobFn = std::mem::transmute(fptr);
                            f(ctx.cast::<()>(), tid, active);
                        }
                    }
                    guard.ok = true;
                }
            }));
        }
        Self { shared, handles }
    }

    #[inline]
    pub(crate) fn parallel_n<F: Fn(usize, usize) + Sync>(&self, active: usize, f: F) {
        let act = active.min(self.shared.n_threads).max(1);
        if act <= 1 || self.shared.n_threads <= 1 {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, n: usize) {
            let func = unsafe { &*ctx.cast::<F>() };
            func(tid, n);
        }
        let ctx_ptr = (&f as *const F).cast::<()>() as *mut ();
        let fn_ptr = trampoline::<F> as *const () as *mut ();
        let workers = self.shared.n_threads - 1;
        self.shared.done.0.store(0, Ordering::Relaxed);
        self.shared.active.store(act, Ordering::Relaxed);
        self.shared.job_ctx.store(ctx_ptr, Ordering::Relaxed);
        self.shared.job_fn.store(fn_ptr, Ordering::Relaxed);
        self.shared.epoch.0.fetch_add(1, Ordering::Release);
        cpu_sev();
        f(0, act);
        while self.shared.done.0.load(Ordering::Acquire) < workers {
            cpu_wfe();
        }
        if self.shared.panicked.load(Ordering::Acquire) {
            panic!("ThreadPool worker panicked");
        }
    }

    #[inline]
    pub(crate) fn parallel<F: Fn(usize, usize) + Sync>(&self, f: F) {
        self.parallel_n(self.shared.n_threads, f);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.epoch.0.fetch_add(1, Ordering::Release);
        cpu_sev();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
