//! Host `libaxcl_rt.so` PCIe HDMA loader and on-chip worker pipe IPC.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};

pub const MEMCPY_H2D: i32 = 1;
pub const MEMCPY_D2H: i32 = 2;
pub const MSG_READY: u8 = 0x20;
pub const MSG_ERROR: u8 = 0x21;

/// Encodes a worker error message with `MSG_ERROR` header.
pub fn encode_error(msg: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + msg.len());
    out.push(MSG_ERROR);
    out.extend_from_slice(msg.as_bytes());
    out
}

/// Decodes a `MSG_ERROR` payload if present.
pub fn decode_error(pkt: &[u8]) -> Option<String> {
    if pkt.first().copied() == Some(MSG_ERROR) {
        Some(String::from_utf8_lossy(&pkt[1..]).into_owned())
    } else {
        None
    }
}

/// Returns whether AXCL host runtime or device nodes exist.
#[allow(
    clippy::disallowed_methods,
    reason = "AXCL_LIB_PATH locates the host vendor runtime library"
)]
pub fn axcl_present() -> bool {
    if let Some(p) = std::env::var_os("AXCL_LIB_PATH")
        && Path::new(&p).exists()
    {
        return true;
    }
    const LIBS: &[&str] = &[
        "/usr/lib/libaxcl_rt.so",
        "/usr/local/axhelix/lib/libaxcl_rt.so",
    ];
    if LIBS.iter().any(|p| Path::new(p).exists()) {
        return true;
    }
    if let Ok(rd) = std::fs::read_dir("/dev") {
        for entry in rd.flatten() {
            if entry.file_name().to_string_lossy().starts_with("axcl") {
                return true;
            }
        }
    }
    false
}

/// Returns whether on-chip AX8860 or host AXCL runtime exists.
pub fn ax8860_present() -> bool {
    const CHIP_LIBS: &[&str] = &[
        "/opt/lib/libax_interpreter.so",
        "/usr/lib/libax_interpreter.so",
        "/opt/lib/libax_engine.so",
    ];
    CHIP_LIBS.iter().any(|p| Path::new(p).exists()) || axcl_present()
}

#[cfg(unix)]
unsafe fn dlopen_first(candidates: &[String]) -> Result<*mut c_void, String> {
    let mut errs = Vec::new();
    for path in candidates {
        let Ok(cs) = CString::new(path.as_str()) else {
            continue;
        };
        let h = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            return Ok(h);
        }
        let ep = unsafe { libc::dlerror() };
        let msg = if ep.is_null() {
            "unknown dlerror".to_string()
        } else {
            unsafe { CStr::from_ptr(ep) }.to_string_lossy().into_owned()
        };
        errs.push(format!("{path}: {msg}"));
    }
    Err(format!("dlopen failed: {}", errs.join("; ")))
}

#[cfg(unix)]
unsafe fn dlsym_req<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let cs = CString::new(name).map_err(|_| format!("invalid symbol `{name}`"))?;
    let p = unsafe { libc::dlsym(h, cs.as_ptr()) };
    if p.is_null() {
        return Err(format!("missing symbol `{name}`"));
    }
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

#[cfg(unix)]
unsafe fn dlsym_opt<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let cs = CString::new(name).ok()?;
    let p = unsafe { libc::dlsym(h, cs.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&p) })
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DeviceList {
    num: u32,
    devices: [i32; 256],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WorkerAttr {
    dev_id: i32,
    path: *const c_char,
    argv: *const *const c_char,
    argc: i32,
    envp: *const *const c_char,
    envc: i32,
}

type InitFn = unsafe extern "C" fn(*const c_char) -> c_int;
type FinalizeFn = unsafe extern "C" fn() -> c_int;
type DevListFn = unsafe extern "C" fn(*mut DeviceList) -> c_int;
type SetDevFn = unsafe extern "C" fn(i32) -> c_int;
type ResetDevFn = unsafe extern "C" fn(i32) -> c_int;
type MallocFn = unsafe extern "C" fn(*mut *mut c_void, usize, i32) -> c_int;
type FreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type MemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32) -> c_int;
type ExecWorkerFn = unsafe extern "C" fn(*const WorkerAttr, *mut u32) -> c_int;
type SendMsgFn = unsafe extern "C" fn(i32, u32, *const c_void, u32, i32) -> c_int;
type RecvMsgFn = unsafe extern "C" fn(i32, u32, *mut c_void, u32, *mut u32, i32) -> c_int;
type WaitWorkerFn = unsafe extern "C" fn(i32, u32, *mut i32, i32) -> c_int;
type KillWorkerFn = unsafe extern "C" fn(i32, u32, i32) -> c_int;

/// Dynamically loaded host `libaxcl_rt.so` runtime handle.
pub struct AxclHostRuntime {
    #[cfg(unix)]
    handle: *mut c_void,
    init_fn: InitFn,
    finalize_fn: FinalizeFn,
    dev_list_fn: DevListFn,
    set_dev_fn: SetDevFn,
    reset_dev_fn: Option<ResetDevFn>,
    malloc_fn: MallocFn,
    free_fn: FreeFn,
    memcpy_fn: MemcpyFn,
    exec_worker_fn: Option<ExecWorkerFn>,
    send_msg_fn: Option<SendMsgFn>,
    recv_msg_fn: Option<RecvMsgFn>,
    wait_worker_fn: Option<WaitWorkerFn>,
    kill_worker_fn: Option<KillWorkerFn>,
    initialized: bool,
}

unsafe impl Send for AxclHostRuntime {}
unsafe impl Sync for AxclHostRuntime {}

impl AxclHostRuntime {
    /// Opens `libaxcl_rt.so` and initializes the AXCL host runtime.
    #[allow(
        clippy::disallowed_methods,
        reason = "AXCL_LIB_PATH locates the host vendor runtime library"
    )]
    pub fn open() -> Result<Self, String> {
        #[cfg(not(unix))]
        {
            Err("AXCL host runtime requires unix".into())
        }
        #[cfg(unix)]
        {
            let mut paths = Vec::new();
            if let Ok(p) = std::env::var("AXCL_LIB_PATH")
                && !p.is_empty()
            {
                paths.push(p);
            }
            paths.push("/usr/local/axhelix/lib/libaxcl_rt.so".into());
            paths.push("/usr/lib/libaxcl_rt.so".into());
            paths.push("libaxcl_rt.so".into());
            let handle = unsafe { dlopen_first(&paths)? };
            let init_fn = unsafe { dlsym_req::<InitFn>(handle, "axclInit")? };
            let finalize_fn = unsafe { dlsym_req::<FinalizeFn>(handle, "axclFinalize")? };
            let dev_list_fn = unsafe { dlsym_req::<DevListFn>(handle, "axclrtGetDeviceList")? };
            let set_dev_fn = unsafe { dlsym_req::<SetDevFn>(handle, "axclrtSetDevice")? };
            let reset_dev_fn = unsafe { dlsym_opt::<ResetDevFn>(handle, "axclrtResetDevice") };
            let malloc_fn = unsafe { dlsym_req::<MallocFn>(handle, "axclrtMalloc")? };
            let free_fn = unsafe { dlsym_req::<FreeFn>(handle, "axclrtFree")? };
            let memcpy_fn = unsafe { dlsym_req::<MemcpyFn>(handle, "axclrtMemcpy")? };
            let exec_worker_fn = unsafe { dlsym_opt::<ExecWorkerFn>(handle, "axclrtExecWorker") };
            let send_msg_fn = unsafe { dlsym_opt::<SendMsgFn>(handle, "axclrtSendWorkerMsg") };
            let recv_msg_fn = unsafe { dlsym_opt::<RecvMsgFn>(handle, "axclrtRecvWorkerMsg") };
            let wait_worker_fn = unsafe { dlsym_opt::<WaitWorkerFn>(handle, "axclrtWaitWorker") };
            let kill_worker_fn = unsafe { dlsym_opt::<KillWorkerFn>(handle, "axclrtKillWorker") };
            let rc = unsafe { init_fn(null()) };
            if rc != 0 {
                unsafe { libc::dlclose(handle) };
                return Err(format!("axclInit failed: rc={rc:#x}"));
            }
            Ok(Self {
                handle,
                init_fn,
                finalize_fn,
                dev_list_fn,
                set_dev_fn,
                reset_dev_fn,
                malloc_fn,
                free_fn,
                memcpy_fn,
                exec_worker_fn,
                send_msg_fn,
                recv_msg_fn,
                wait_worker_fn,
                kill_worker_fn,
                initialized: true,
            })
        }
    }

    pub fn device_ids(&self) -> Result<Vec<i32>, String> {
        let mut list = DeviceList {
            num: 0,
            devices: [0; 256],
        };
        let rc = unsafe { (self.dev_list_fn)(&mut list) };
        if rc != 0 {
            return Err(format!("axclrtGetDeviceList failed: rc={rc:#x}"));
        }
        let n = (list.num as usize).min(list.devices.len());
        Ok(list.devices[..n].to_vec())
    }

    pub fn set_device(&self, dev_id: i32) -> Result<(), String> {
        let rc = unsafe { (self.set_dev_fn)(dev_id) };
        if rc != 0 {
            return Err(format!("axclrtSetDevice({dev_id}) failed: rc={rc:#x}"));
        }
        Ok(())
    }

    pub fn reset_device(&self, dev_id: i32) -> Result<(), String> {
        if let Some(f) = self.reset_dev_fn {
            let rc = unsafe { f(dev_id) };
            if rc != 0 {
                return Err(format!("axclrtResetDevice({dev_id}) failed: rc={rc:#x}"));
            }
        }
        Ok(())
    }

    pub fn malloc(&self, dev_id: i32, bytes: usize) -> Result<u64, String> {
        self.set_device(dev_id)?;
        let mut ptr: *mut c_void = null_mut();
        let rc = unsafe { (self.malloc_fn)(&mut ptr, bytes.max(64), 0) };
        if rc != 0 || ptr.is_null() {
            return Err(format!("axclrtMalloc(dev={dev_id}, {bytes}) rc={rc:#x}"));
        }
        Ok(ptr as usize as u64)
    }

    pub fn free(&self, dev_id: i32, dev_ptr: u64) -> Result<(), String> {
        if dev_ptr == 0 {
            return Ok(());
        }
        self.set_device(dev_id)?;
        let rc = unsafe { (self.free_fn)(dev_ptr as usize as *mut c_void) };
        if rc != 0 {
            return Err(format!("axclrtFree(dev={dev_id}) rc={rc:#x}"));
        }
        Ok(())
    }

    pub fn h2d(&self, dev_id: i32, dst_phy: u64, src: &[u8]) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        self.set_device(dev_id)?;
        let rc = unsafe {
            (self.memcpy_fn)(
                dst_phy as usize as *mut c_void,
                src.as_ptr().cast(),
                src.len(),
                MEMCPY_H2D,
            )
        };
        if rc != 0 {
            return Err(format!("axclrtMemcpy H2D(dev={dev_id}) rc={rc:#x}"));
        }
        Ok(())
    }

    pub fn d2h(&self, dev_id: i32, src_phy: u64, dst: &mut [u8]) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        self.set_device(dev_id)?;
        let rc = unsafe {
            (self.memcpy_fn)(
                dst.as_mut_ptr().cast(),
                src_phy as usize as *const c_void,
                dst.len(),
                MEMCPY_D2H,
            )
        };
        if rc != 0 {
            return Err(format!("axclrtMemcpy D2H(dev={dev_id}) rc={rc:#x}"));
        }
        Ok(())
    }

    /// Launches an on-chip worker binary via `axclrtExecWorker`.
    pub fn exec_worker(&self, dev_id: i32, path: &str, args: &[String]) -> Result<u32, String> {
        let f = self
            .exec_worker_fn
            .ok_or_else(|| "axclrtExecWorker unavailable".to_string())?;
        let c_path = CString::new(path).map_err(|_| "invalid worker path".to_string())?;
        let mut c_args = Vec::with_capacity(args.len() + 1);
        c_args.push(c_path.clone());
        for a in args {
            c_args.push(CString::new(a.as_str()).map_err(|_| "invalid worker arg".to_string())?);
        }
        let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
        let attr = WorkerAttr {
            dev_id,
            path: c_path.as_ptr(),
            argv: ptrs.as_ptr(),
            argc: ptrs.len() as i32,
            envp: null(),
            envc: 0,
        };
        let mut pid = 0u32;
        let rc = unsafe { f(&attr, &mut pid) };
        if rc != 0 {
            return Err(format!("axclrtExecWorker(dev={dev_id}) rc={rc:#x}"));
        }
        Ok(pid)
    }

    /// Sends one length-prefixed frame to a running device worker.
    pub fn send_msg(
        &self,
        dev_id: i32,
        pid: u32,
        payload: &[u8],
        timeout_ms: i32,
    ) -> Result<(), String> {
        let f = self
            .send_msg_fn
            .ok_or_else(|| "axclrtSendWorkerMsg unavailable".to_string())?;
        let mut frame = Vec::with_capacity(4 + payload.len());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        let rc = unsafe {
            f(
                dev_id,
                pid,
                frame.as_ptr().cast(),
                frame.len() as u32,
                timeout_ms,
            )
        };
        if rc != 0 {
            return Err(format!("axclrtSendWorkerMsg(dev={dev_id}) rc={rc:#x}"));
        }
        Ok(())
    }

    /// Receives one length-prefixed frame from a running device worker.
    pub fn recv_msg(
        &self,
        dev_id: i32,
        pid: u32,
        max_bytes: usize,
        timeout_ms: i32,
    ) -> Result<Vec<u8>, String> {
        let f = self
            .recv_msg_fn
            .ok_or_else(|| "axclrtRecvWorkerMsg unavailable".to_string())?;
        let mut buf = vec![0u8; max_bytes.max(64) + 4];
        let mut got = 0u32;
        let rc = unsafe {
            f(
                dev_id,
                pid,
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut got,
                timeout_ms,
            )
        };
        if rc != 0 {
            return Err(format!("axclrtRecvWorkerMsg(dev={dev_id}) rc={rc:#x}"));
        }
        let n = got as usize;
        if n < 4 {
            return Err(format!("worker frame too short: {n}"));
        }
        let len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        if 4 + len > n {
            return Err(format!("worker frame truncated: need {len}, got {}", n - 4));
        }
        Ok(buf[4..4 + len].to_vec())
    }

    pub fn wait_worker(&self, dev_id: i32, pid: u32, timeout_ms: i32) -> Result<i32, String> {
        let f = self
            .wait_worker_fn
            .ok_or_else(|| "axclrtWaitWorker unavailable".to_string())?;
        let mut status = 0i32;
        let rc = unsafe { f(dev_id, pid, &mut status, timeout_ms) };
        if rc != 0 {
            return Err(format!("axclrtWaitWorker(dev={dev_id}) rc={rc:#x}"));
        }
        Ok(status)
    }

    pub fn kill_worker(&self, dev_id: i32, pid: u32, sig: i32) -> Result<(), String> {
        if let Some(f) = self.kill_worker_fn {
            let rc = unsafe { f(dev_id, pid, sig) };
            if rc != 0 {
                return Err(format!("axclrtKillWorker(dev={dev_id}) rc={rc:#x}"));
            }
        }
        Ok(())
    }

    pub fn finalize_now(&mut self) {
        if self.initialized {
            let _ = unsafe { (self.finalize_fn)() };
            self.initialized = false;
        }
    }
}

impl Drop for AxclHostRuntime {
    fn drop(&mut self) {
        self.finalize_now();
        let _ = self.init_fn;
        #[cfg(unix)]
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
            self.handle = null_mut();
        }
    }
}

/// Owned host-side remote device CMM allocation released on drop.
pub struct AxclDevBuf<'a> {
    rt: &'a AxclHostRuntime,
    pub dev_id: i32,
    pub phy: u64,
    pub size: usize,
}

impl<'a> AxclDevBuf<'a> {
    pub fn alloc(rt: &'a AxclHostRuntime, dev_id: i32, size: usize) -> Result<Self, String> {
        let phy = rt.malloc(dev_id, size)?;
        Ok(Self {
            rt,
            dev_id,
            phy,
            size: size.max(64),
        })
    }

    pub fn upload(&self, data: &[u8]) -> Result<(), String> {
        self.rt.h2d(self.dev_id, self.phy, data)
    }

    pub fn download(&self, dst: &mut [u8]) -> Result<(), String> {
        self.rt.d2h(self.dev_id, self.phy, dst)
    }
}

impl Drop for AxclDevBuf<'_> {
    fn drop(&mut self) {
        if self.phy != 0 {
            let _ = self.rt.free(self.dev_id, self.phy);
            self.phy = 0;
        }
    }
}

type WorkerInitFn = unsafe extern "C" fn() -> c_int;
type WorkerDeinitFn = unsafe extern "C" fn() -> c_int;
type WorkerSendFn = unsafe extern "C" fn(*const c_void, u32, i32) -> c_int;
type WorkerRecvFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32, i32) -> c_int;

/// On-chip AX8860P worker pipe channel over `/opt/lib/libaxclrt_worker.so`.
pub struct AxclWorker {
    #[cfg(unix)]
    handle: *mut c_void,
    deinit_fn: Option<WorkerDeinitFn>,
    send_fn: WorkerSendFn,
    recv_fn: WorkerRecvFn,
}

impl AxclWorker {
    /// Opens `/opt/lib/libaxclrt_worker.so` and initializes the worker channel.
    pub fn open() -> Result<Self, String> {
        #[cfg(not(unix))]
        {
            Err("AXCL worker requires unix".into())
        }
        #[cfg(unix)]
        {
            let paths = vec![
                "/opt/lib/libaxclrt_worker.so".into(),
                "/usr/lib/libaxclrt_worker.so".into(),
                "libaxclrt_worker.so".into(),
            ];
            let handle = unsafe { dlopen_first(&paths)? };
            let init_fn = unsafe { dlsym_req::<WorkerInitFn>(handle, "axclrtWorkerInit")? };
            let deinit_fn = unsafe { dlsym_opt::<WorkerDeinitFn>(handle, "axclrtWorkerDeinit") };
            let send_fn = unsafe { dlsym_req::<WorkerSendFn>(handle, "axclrtWorkerSend")? };
            let recv_fn = unsafe { dlsym_req::<WorkerRecvFn>(handle, "axclrtWorkerRecv")? };
            let rc = unsafe { init_fn() };
            if rc != 0 {
                unsafe { libc::dlclose(handle) };
                return Err(format!("axclrtWorkerInit rc={rc:#x}"));
            }
            Ok(Self {
                handle,
                deinit_fn,
                send_fn,
                recv_fn,
            })
        }
    }

    pub fn send(&self, payload: &[u8], timeout_ms: i32) -> Result<(), String> {
        let mut frame = Vec::with_capacity(4 + payload.len());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(payload);
        let rc = unsafe { (self.send_fn)(frame.as_ptr().cast(), frame.len() as u32, timeout_ms) };
        if rc != 0 {
            return Err(format!("axclrtWorkerSend rc={rc:#x}"));
        }
        Ok(())
    }

    pub fn recv(&self, max_bytes: usize, timeout_ms: i32) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; max_bytes.max(64) + 4];
        let mut got = 0u32;
        let rc = unsafe {
            (self.recv_fn)(
                buf.as_mut_ptr().cast(),
                buf.len() as u32,
                &mut got,
                timeout_ms,
            )
        };
        if rc != 0 {
            return Err(format!("axclrtWorkerRecv rc={rc:#x}"));
        }
        let n = got as usize;
        if n < 4 {
            return Err(format!("host frame too short: {n}"));
        }
        let len = u32::from_le_bytes(buf[0..4].try_into().unwrap()) as usize;
        if 4 + len > n {
            return Err(format!("host frame truncated: need {len}, got {}", n - 4));
        }
        Ok(buf[4..4 + len].to_vec())
    }
}

impl Drop for AxclWorker {
    fn drop(&mut self) {
        if let Some(f) = self.deinit_fn {
            let _ = unsafe { f() };
        }
        #[cfg(unix)]
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
            self.handle = null_mut();
        }
    }
}
