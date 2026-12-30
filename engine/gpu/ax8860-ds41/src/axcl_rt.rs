//! Dynamic FFI bindings for host-side `libaxcl_rt.so` (44-50 GB/s PCIe HDMA).

use std::ffi::{CString, c_char, c_void};
use std::ptr;
use std::sync::Arc;

pub(crate) const AXCL_SUCC: i32 = 0;
pub(crate) const AXCL_NO_TIMEOUT: i32 = -1;
pub(crate) const AXCL_DDR_CMM: i32 = 0;
pub(crate) const AXCL_MEM_MALLOC_HUGE_FIRST: i32 = 0;
pub(crate) const AXCL_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub(crate) const AXCL_DEVICE_ATTR_C2C_CHIP_ID: i32 = 16;
const USRWORK_CHUNK_MAX: usize = 256 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AxclDevMemDesc {
    pub device_id: i32,
    pub flags: u32,
    pub device_pa: u64,
    pub device_va: u64,
    pub size: u64,
}

type FnInit = unsafe extern "C" fn(*const c_char) -> i32;
type FnFinalize = unsafe extern "C" fn() -> i32;
type FnGetDevCount = unsafe extern "C" fn(*mut u32) -> i32;
type FnGetDevInfo = unsafe extern "C" fn(i32, i32, *mut u64) -> i32;
type FnCreateCtx = unsafe extern "C" fn(*mut *mut c_void, i32) -> i32;
type FnDestroyCtx = unsafe extern "C" fn(*mut c_void) -> i32;
type FnSetCurrCtx = unsafe extern "C" fn(*mut c_void) -> i32;
type FnGetMemInfo = unsafe extern "C" fn(i32, *mut usize, *mut usize) -> i32;
type FnMalloc = unsafe extern "C" fn(*mut *mut c_void, usize, i32) -> i32;
type FnFree = unsafe extern "C" fn(*mut c_void) -> i32;
type FnGetDevAddr = unsafe extern "C" fn(*const c_void, u64, *mut AxclDevMemDesc) -> i32;
type FnMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> i32;
type FnMemset = unsafe extern "C" fn(*mut c_void, u8, usize) -> i32;
type FnExecWorker =
    unsafe extern "C" fn(*const c_char, *const i32, *const *const c_char, *mut u32) -> i32;
type FnKillWorker = unsafe extern "C" fn(u32) -> i32;
type FnWorkerSend = unsafe extern "C" fn(u32, *const c_void, u32, i32) -> i32;
type FnWorkerRecv = unsafe extern "C" fn(u32, *mut c_void, u32, *mut u32, i32) -> i32;

struct RawApi {
    _lib: *mut c_void,
    init: FnInit,
    finalize: FnFinalize,
    get_dev_count: FnGetDevCount,
    get_dev_info: FnGetDevInfo,
    create_ctx: FnCreateCtx,
    destroy_ctx: FnDestroyCtx,
    set_curr_ctx: FnSetCurrCtx,
    get_mem_info: FnGetMemInfo,
    malloc: FnMalloc,
    free: FnFree,
    get_dev_addr: Option<FnGetDevAddr>,
    memcpy: FnMemcpy,
    memset: FnMemset,
    exec_worker: Option<FnExecWorker>,
    kill_worker: Option<FnKillWorker>,
    worker_send: Option<FnWorkerSend>,
    worker_recv: Option<FnWorkerRecv>,
}

unsafe impl Send for RawApi {}
unsafe impl Sync for RawApi {}

#[cfg(unix)]
unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|e| e.to_string())?;
    let sym = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if sym.is_null() {
        return Err(format!("missing symbol `{name}` in libaxcl_rt.so"));
    }
    Ok(unsafe { std::mem::transmute_copy(&sym) })
}

#[cfg(unix)]
unsafe fn opt_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let sym = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&sym) })
    }
}

/// Process-wide initialized `libaxcl_rt.so` runtime handle.
pub(crate) struct AxclRuntime {
    api: Arc<RawApi>,
}

impl AxclRuntime {
    /// Loads `libaxcl_rt.so` and calls `axclInit`.
    pub fn open(lib_path: Option<&str>) -> Result<Self, String> {
        #[cfg(not(unix))]
        {
            let _ = lib_path;
            return Err("libaxcl_rt.so requires unix".into());
        }
        #[cfg(unix)]
        unsafe {
            let candidates: Vec<String> = if let Some(p) = lib_path {
                vec![p.to_string()]
            } else {
                vec![
                    "/usr/local/axhelix/lib/libaxcl_rt.so".into(),
                    "libaxcl_rt.so".into(),
                ]
            };
            let mut handle = ptr::null_mut();
            for c in &candidates {
                let cs = CString::new(c.as_str()).map_err(|e| e.to_string())?;
                handle = libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !handle.is_null() {
                    break;
                }
            }
            if handle.is_null() {
                let err = libc::dlerror();
                let msg = if err.is_null() {
                    "unknown dlopen error".into()
                } else {
                    std::ffi::CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                return Err(format!("dlopen libaxcl_rt.so failed: {msg}"));
            }
            let api = RawApi {
                _lib: handle,
                init: load_sym(handle, "axclInit")?,
                finalize: load_sym(handle, "axclFinalize")?,
                get_dev_count: load_sym(handle, "axclrtGetDeviceCount")?,
                get_dev_info: load_sym(handle, "axclrtGetDeviceInfo")?,
                create_ctx: load_sym(handle, "axclrtCreateContext")?,
                destroy_ctx: load_sym(handle, "axclrtDestroyContext")?,
                set_curr_ctx: load_sym(handle, "axclrtSetCurrentContext")?,
                get_mem_info: load_sym(handle, "axclrtGetMemInfo")?,
                malloc: load_sym(handle, "axclrtMalloc")?,
                free: load_sym(handle, "axclrtFree")?,
                get_dev_addr: opt_sym(handle, "axclrtMemGetDevAddr"),
                memcpy: load_sym(handle, "axclrtMemcpy")?,
                memset: load_sym(handle, "axclrtMemset")?,
                exec_worker: opt_sym(handle, "axclrtExecWorker"),
                kill_worker: opt_sym(handle, "axclrtKillWorker"),
                worker_send: opt_sym(handle, "axclrtWorkerSend"),
                worker_recv: opt_sym(handle, "axclrtWorkerRecv"),
            };
            let empty = CString::new("").unwrap();
            let rc = (api.init)(empty.as_ptr());
            if rc != AXCL_SUCC {
                return Err(format!("axclInit failed: rc={rc:#x}"));
            }
            Ok(Self { api: Arc::new(api) })
        }
    }

    pub fn device_count(&self) -> Result<u32, String> {
        let mut n = 0u32;
        let rc = unsafe { (self.api.get_dev_count)(&mut n) };
        check_rc("axclrtGetDeviceCount", rc)?;
        Ok(n)
    }

    /// Discovers virtual device IDs sorted by C2C chip ID.
    pub fn discover_ranks(&self, want: usize) -> Result<Vec<i32>, String> {
        let n = self.device_count()? as usize;
        if n < want {
            return Err(format!("found {n} AXCL devices, need {want}"));
        }
        let mut pairs = Vec::with_capacity(n);
        for d in 0..n {
            let mut chip = u64::MAX;
            let rc = unsafe {
                (self.api.get_dev_info)(d as i32, AXCL_DEVICE_ATTR_C2C_CHIP_ID, &mut chip)
            };
            let key = if rc == AXCL_SUCC && chip < 0xffff {
                chip
            } else {
                d as u64
            };
            pairs.push((key, d as i32));
        }
        pairs.sort_unstable_by_key(|&(k, _)| k);
        let mut devs: Vec<i32> = pairs.into_iter().take(want).map(|(_, d)| d).collect();
        // MaixBlade 4-chip NeuLink ring is Dev [0, 1, 3, 2].
        if devs.len() == 4 {
            devs.swap(2, 3);
        }
        Ok(devs)
    }

    pub fn create_context(&self, device_id: i32) -> Result<AxclDeviceCtx, String> {
        let mut ctx = ptr::null_mut();
        let rc = unsafe { (self.api.create_ctx)(&mut ctx, device_id) };
        check_rc("axclrtCreateContext", rc)?;
        Ok(AxclDeviceCtx {
            api: Arc::clone(&self.api),
            ctx,
        })
    }
}

impl Drop for AxclRuntime {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.finalize)();
        }
    }
}

/// Per-device AXCL context bound to one host worker thread.
pub(crate) struct AxclDeviceCtx {
    api: Arc<RawApi>,
    ctx: *mut c_void,
}

unsafe impl Send for AxclDeviceCtx {}

impl AxclDeviceCtx {
    pub fn make_current(&self) -> Result<(), String> {
        let rc = unsafe { (self.api.set_curr_ctx)(self.ctx) };
        check_rc("axclrtSetCurrentContext", rc)
    }

    pub fn cmm_info(&self) -> Result<(usize, usize), String> {
        let (mut free, mut total) = (0usize, 0usize);
        let rc = unsafe { (self.api.get_mem_info)(AXCL_DDR_CMM, &mut free, &mut total) };
        check_rc("axclrtGetMemInfo", rc)?;
        Ok((free, total))
    }

    pub fn alloc(&self, size: usize) -> Result<AxclDevBuf, String> {
        let alloc_sz = size.max(64).next_multiple_of(64);
        let mut ptr = ptr::null_mut();
        let rc = unsafe { (self.api.malloc)(&mut ptr, alloc_sz, AXCL_MEM_MALLOC_HUGE_FIRST) };
        check_rc("axclrtMalloc", rc)?;
        let mut dev_pa = 0u64;
        if let Some(f) = self.api.get_dev_addr {
            let mut desc = AxclDevMemDesc::default();
            if unsafe { f(ptr, alloc_sz as u64, &mut desc) } == AXCL_SUCC {
                dev_pa = desc.device_pa;
            }
        }
        Ok(AxclDevBuf {
            api: Arc::clone(&self.api),
            ptr,
            dev_pa,
            size: alloc_sz,
        })
    }

    /// Allocates device CMM and requires a valid physical address (`device_pa`).
    pub fn alloc_with_pa(&self, size: usize, zero: bool) -> Result<AxclDevBuf, String> {
        let buf = if zero {
            self.alloc_zero(size)?
        } else {
            self.alloc(size)?
        };
        if buf.dev_pa == 0 {
            return Err("axclrtMemGetDevAddr returned 0 physical address".into());
        }
        Ok(buf)
    }

    pub fn alloc_zero(&self, size: usize) -> Result<AxclDevBuf, String> {
        let buf = self.alloc(size)?;
        let rc = unsafe { (self.api.memset)(buf.ptr, 0, buf.size) };
        check_rc("axclrtMemset", rc)?;
        Ok(buf)
    }

    pub fn h2d(&self, dst: &AxclDevBuf, src: &[u8]) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > dst.size {
            return Err(format!("h2d len {} > dev size {}", src.len(), dst.size));
        }
        let rc = unsafe {
            (self.api.memcpy)(
                dst.ptr,
                src.as_ptr().cast(),
                src.len(),
                AXCL_MEMCPY_HOST_TO_DEVICE,
            )
        };
        check_rc("axclrtMemcpy(H2D)", rc)
    }

    /// Starts an optional on-chip userworker executable via `axclrtExecWorker`.
    pub fn exec_worker(&self, path: &str, args: &[&str]) -> Result<u32, String> {
        let f = self
            .api
            .exec_worker
            .ok_or("axclrtExecWorker not exported by libaxcl_rt.so")?;
        let cpath = CString::new(path).map_err(|e| e.to_string())?;
        let cargs: Vec<CString> = args
            .iter()
            .map(|s| CString::new(*s).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let ptrs: Vec<*const c_char> = cargs.iter().map(|s| s.as_ptr()).collect();
        let argc = ptrs.len() as i32;
        let mut pid = 0u32;
        let rc = unsafe {
            f(
                cpath.as_ptr(),
                &argc,
                if ptrs.is_empty() {
                    ptr::null()
                } else {
                    ptrs.as_ptr()
                },
                &mut pid,
            )
        };
        check_rc("axclrtExecWorker", rc)?;
        Ok(pid)
    }

    /// Sends a length-prefixed framed message to a worker.
    pub fn worker_send_framed(&self, pid: u32, payload: &[u8]) -> Result<(), String> {
        let len_hdr = (payload.len() as u32).to_le_bytes();
        self.worker_send(pid, &len_hdr, AXCL_NO_TIMEOUT)?;
        let mut off = 0usize;
        while off < payload.len() {
            let end = (off + USRWORK_CHUNK_MAX).min(payload.len());
            self.worker_send(pid, &payload[off..end], AXCL_NO_TIMEOUT)?;
            off = end;
        }
        Ok(())
    }

    /// Receives a framed message of arbitrary size from a worker.
    pub fn worker_recv_framed(&self, pid: u32) -> Result<Vec<u8>, String> {
        let mut len_hdr = [0u8; 4];
        let got = self.worker_recv(pid, &mut len_hdr, AXCL_NO_TIMEOUT)?;
        if got != 4 {
            return Err(format!("worker frame header len {got} != 4"));
        }
        let total = u32::from_le_bytes(len_hdr) as usize;
        let mut out = vec![0u8; total];
        let mut off = 0usize;
        while off < total {
            let want = (total - off).min(USRWORK_CHUNK_MAX);
            let n = self.worker_recv(pid, &mut out[off..off + want], AXCL_NO_TIMEOUT)?;
            if n == 0 {
                return Err(format!("worker frame short read at {off}/{total}"));
            }
            off += n;
        }
        Ok(out)
    }

    pub fn kill_worker(&self, pid: u32) -> Result<(), String> {
        let f = self
            .api
            .kill_worker
            .ok_or("axclrtKillWorker not exported")?;
        check_rc("axclrtKillWorker", unsafe { f(pid) })
    }

    pub fn worker_send(&self, pid: u32, data: &[u8], timeout_ms: i32) -> Result<(), String> {
        let f = self
            .api
            .worker_send
            .ok_or("axclrtWorkerSend not exported")?;
        check_rc("axclrtWorkerSend", unsafe {
            f(pid, data.as_ptr().cast(), data.len() as u32, timeout_ms)
        })
    }

    pub fn worker_recv(&self, pid: u32, buf: &mut [u8], timeout_ms: i32) -> Result<usize, String> {
        let f = self
            .api
            .worker_recv
            .ok_or("axclrtWorkerRecv not exported")?;
        let mut got = 0u32;
        check_rc("axclrtWorkerRecv", unsafe {
            f(
                pid,
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut got,
                timeout_ms,
            )
        })?;
        Ok(got as usize)
    }
}

impl Drop for AxclDeviceCtx {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = (self.api.destroy_ctx)(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

/// Device CMM buffer owned by an AXCL context.
pub(crate) struct AxclDevBuf {
    api: Arc<RawApi>,
    pub ptr: *mut c_void,
    pub dev_pa: u64,
    pub size: usize,
}

unsafe impl Send for AxclDevBuf {}

impl Drop for AxclDevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.free)(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

fn check_rc(op: &str, rc: i32) -> Result<(), String> {
    if rc == AXCL_SUCC {
        Ok(())
    } else {
        Err(format!("{op} failed: rc={rc:#x}"))
    }
}

#[cfg(unix)]
struct DevWorkerApi {
    _lib: *mut c_void,
    init: unsafe extern "C" fn() -> i32,
    deinit: unsafe extern "C" fn() -> i32,
    send: unsafe extern "C" fn(*const c_void, u32, i32) -> i32,
    recv: unsafe extern "C" fn(*mut c_void, u32, *mut u32, i32) -> i32,
}

#[cfg(unix)]
unsafe impl Send for DevWorkerApi {}
#[cfg(unix)]
unsafe impl Sync for DevWorkerApi {}

/// Device-side AXCL UserWorker channel (`axclrtWorkerInit`/`Send`/`Recv`).
#[cfg(unix)]
pub(crate) struct DeviceWorkerChannel {
    api: &'static DevWorkerApi,
}

#[cfg(unix)]
impl DeviceWorkerChannel {
    /// Opens `libaxcl_worker_rt.so` on the AX8860P ARM chip and completes handshake.
    pub fn open() -> Result<Self, String> {
        static API: std::sync::OnceLock<Result<DevWorkerApi, String>> = std::sync::OnceLock::new();
        let res = API.get_or_init(|| unsafe {
            let paths = [
                "/opt/lib/libaxclrt_worker.so",
                "libaxclrt_worker.so",
                "/opt/lib/libaxcl_worker_rt.so",
                "/usr/lib/libaxcl_worker_rt.so",
                "/opt/lib/libaxcl_usrwork.so",
                "/opt/lib/libaxcl_rt.so",
                "libaxcl_worker_rt.so",
                "libaxcl_usrwork.so",
                "libaxcl_rt.so",
            ];
            let mut handle = ptr::null_mut();
            let mut last = String::new();
            for p in paths {
                let cs = CString::new(p).map_err(|e| e.to_string())?;
                handle = libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
                if !handle.is_null() {
                    break;
                }
                let ep = libc::dlerror();
                if !ep.is_null() {
                    last = std::ffi::CStr::from_ptr(ep).to_string_lossy().into_owned();
                }
            }
            if handle.is_null() {
                return Err(format!("dlopen device worker runtime failed: {last}"));
            }
            Ok(DevWorkerApi {
                _lib: handle,
                init: load_sym(handle, "axclrtWorkerInit")?,
                deinit: load_sym(handle, "axclrtWorkerDeInit")?,
                send: load_sym(handle, "axclrtWorkerSend")?,
                recv: load_sym(handle, "axclrtWorkerRecv")?,
            })
        });
        let api = res.as_ref().map_err(Clone::clone)?;
        check_rc("axclrtWorkerInit", unsafe { (api.init)() })?;
        Ok(Self { api })
    }

    pub fn send(&self, data: &[u8]) -> Result<(), String> {
        let rc =
            unsafe { (self.api.send)(data.as_ptr().cast(), data.len() as u32, AXCL_NO_TIMEOUT) };
        check_rc("device axclrtWorkerSend", rc)
    }

    pub fn recv(&self, buf: &mut [u8]) -> Result<usize, String> {
        let mut got = 0u32;
        let rc = unsafe {
            (self.api.recv)(
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut got,
                AXCL_NO_TIMEOUT,
            )
        };
        check_rc("device axclrtWorkerRecv", rc)?;
        Ok(got as usize)
    }

    /// Sends a length-prefixed framed message to the host.
    pub fn send_framed(&self, payload: &[u8]) -> Result<(), String> {
        let len_hdr = (payload.len() as u32).to_le_bytes();
        self.send(&len_hdr)?;
        let mut off = 0usize;
        while off < payload.len() {
            let end = (off + USRWORK_CHUNK_MAX).min(payload.len());
            self.send(&payload[off..end])?;
            off = end;
        }
        Ok(())
    }

    /// Receives a length-prefixed framed message from the host.
    pub fn recv_framed(&self) -> Result<Vec<u8>, String> {
        let mut len_hdr = [0u8; 4];
        let got = self.recv(&mut len_hdr)?;
        if got != 4 {
            return Err(format!("device frame header len {got} != 4"));
        }
        let total = u32::from_le_bytes(len_hdr) as usize;
        let mut out = vec![0u8; total];
        let mut off = 0usize;
        while off < total {
            let want = (total - off).min(USRWORK_CHUNK_MAX);
            let n = self.recv(&mut out[off..off + want])?;
            if n == 0 {
                return Err(format!("device frame short read at {off}/{total}"));
            }
            off += n;
        }
        Ok(out)
    }
}

#[cfg(unix)]
impl Drop for DeviceWorkerChannel {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.deinit)();
        }
    }
}
