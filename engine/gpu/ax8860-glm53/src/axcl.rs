//! Pure-Rust dynamic FFI bindings for Axera `libaxcl_rt.so` (Host PCIe.

use crate::comm::AllReduceBf16;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::{null, null_mut};
use std::sync::{Arc, OnceLock};
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16};

pub(crate) const AXCL_SUCC: i32 = 0;
pub(crate) const AXCL_NO_TIMEOUT: i32 = -1;

pub(crate) const AXCL_DDR_CMM: u32 = 0;

pub(crate) const AXCL_MEM_MALLOC_HUGE_FIRST: u32 = 0;

pub(crate) const AXCL_MEMCPY_HOST_TO_DEVICE: u32 = 1;

/// Bounded per-packet UserWorker chunk size matching AXCL driver limits.
pub(crate) const USRWORK_CHUNK_MAX: usize = 256 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AxclDevMemDesc {
    pub device_id: i32,
    pub flags: u32,
    pub device_pa: u64,
    pub device_va: u64,
    pub size: u64,
}

#[cfg(unix)]
struct DynLib(*mut c_void);

#[cfg(unix)]
unsafe impl Send for DynLib {}
#[cfg(unix)]
unsafe impl Sync for DynLib {}

#[cfg(unix)]
impl DynLib {
    fn open_any(paths: &[&str]) -> Result<Self, String> {
        let mut last = String::new();
        for p in paths {
            let cs = CString::new(*p).map_err(|e| e.to_string())?;
            let h = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if !h.is_null() {
                return Ok(Self(h));
            }
            let err_p = unsafe { libc::dlerror() };
            if !err_p.is_null() {
                last = unsafe { CStr::from_ptr(err_p) }
                    .to_string_lossy()
                    .into_owned();
            }
        }
        Err(format!("dlopen failed for {paths:?}: {last}"))
    }

    unsafe fn sym<T>(&self, name: &str) -> Result<T, String> {
        let cs = CString::new(name).map_err(|e| e.to_string())?;
        let p = unsafe { libc::dlsym(self.0, cs.as_ptr()) };
        if p.is_null() {
            return Err(format!("missing symbol `{name}`"));
        }
        Ok(unsafe { core::mem::transmute_copy(&p) })
    }
}

/// Host-side `libaxcl_rt.so` API table.
#[cfg(unix)]
pub struct HostAxclApi {
    _lib: DynLib,
    pub init: unsafe extern "C" fn(*const c_char) -> i32,
    pub finalize: unsafe extern "C" fn() -> i32,
    pub get_device_count: unsafe extern "C" fn(*mut u32) -> i32,
    pub set_device: unsafe extern "C" fn(i32) -> i32,
    pub reset_device: unsafe extern "C" fn(i32) -> i32,
    pub create_context: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,
    pub set_current_context: unsafe extern "C" fn(*mut c_void) -> i32,
    pub destroy_context: unsafe extern "C" fn(*mut c_void) -> i32,
    pub sync_device: unsafe extern "C" fn() -> i32,
    pub get_mem_info: unsafe extern "C" fn(u32, *mut usize, *mut usize) -> i32,
    pub malloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
    pub malloc_cached: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> i32,
    pub free: unsafe extern "C" fn(*mut c_void) -> i32,
    pub memset: unsafe extern "C" fn(*mut c_void, u8, usize) -> i32,
    pub memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, u32) -> i32,
    pub mem_get_dev_addr: unsafe extern "C" fn(*const c_void, u64, *mut AxclDevMemDesc) -> i32,
    pub malloc_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> i32,
    pub free_host: unsafe extern "C" fn(*mut c_void) -> i32,
    pub exec_worker:
        unsafe extern "C" fn(*const c_char, *const i32, *const *const c_char, *mut u32) -> i32,
    pub kill_worker: unsafe extern "C" fn(u32) -> i32,
    pub worker_send: unsafe extern "C" fn(u32, *const c_void, u32, i32) -> i32,
    pub worker_recv: unsafe extern "C" fn(u32, *mut c_void, u32, *mut u32, i32) -> i32,
    pub engine_load_from_host_mem:
        Option<unsafe extern "C" fn(*const c_void, u64, *mut u64) -> i32>,
    pub engine_unload: Option<unsafe extern "C" fn(u64) -> i32>,
    pub engine_get_io_info: Option<unsafe extern "C" fn(u64, *mut *mut c_void) -> i32>,
    pub engine_destroy_io_info: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub engine_create_io: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>,
    pub engine_destroy_io: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub engine_set_input_by_idx:
        Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void, u64) -> i32>,
    pub engine_set_output_by_idx:
        Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void, u64) -> i32>,
    pub engine_create_context: Option<unsafe extern "C" fn(u64, *mut u64) -> i32>,
    pub engine_execute: Option<unsafe extern "C" fn(u64, u64, u32, *mut c_void) -> i32>,
}

#[cfg(unix)]
impl HostAxclApi {
    pub fn load() -> Result<&'static Self, String> {
        static API: OnceLock<Result<HostAxclApi, String>> = OnceLock::new();
        let res = API.get_or_init(|| {
            let paths = [
                "/usr/local/axhelix/lib/libaxcl_rt.so",
                "/usr/lib/axcl/libaxcl_rt.so",
                "libaxcl_rt.so",
            ];
            let lib = DynLib::open_any(&paths)?;
            unsafe {
                Ok(Self {
                    init: lib.sym("axclInit")?,
                    finalize: lib.sym("axclFinalize")?,
                    get_device_count: lib.sym("axclrtGetDeviceCount")?,
                    set_device: lib.sym("axclrtSetDevice")?,
                    reset_device: lib.sym("axclrtResetDevice")?,
                    create_context: lib.sym("axclrtCreateContext")?,
                    set_current_context: lib.sym("axclrtSetCurrentContext")?,
                    destroy_context: lib.sym("axclrtDestroyContext")?,
                    sync_device: lib.sym("axclrtSynchronizeDevice")?,
                    get_mem_info: lib.sym("axclrtGetMemInfo")?,
                    malloc: lib.sym("axclrtMalloc")?,
                    malloc_cached: lib.sym("axclrtMallocCached")?,
                    free: lib.sym("axclrtFree")?,
                    memset: lib.sym("axclrtMemset")?,
                    memcpy: lib.sym("axclrtMemcpy")?,
                    mem_get_dev_addr: lib.sym("axclrtMemGetDevAddr")?,
                    malloc_host: lib.sym("axclrtMallocHost")?,
                    free_host: lib.sym("axclrtFreeHost")?,
                    exec_worker: lib.sym("axclrtExecWorker")?,
                    kill_worker: lib.sym("axclrtKillWorker")?,
                    worker_send: lib.sym("axclrtWorkerSend")?,
                    worker_recv: lib.sym("axclrtWorkerRecv")?,
                    engine_load_from_host_mem: lib.sym("axclrtEngineLoadFromHostMem").ok(),
                    engine_unload: lib.sym("axclrtEngineUnload").ok(),
                    engine_get_io_info: lib.sym("axclrtEngineGetIOInfo").ok(),
                    engine_destroy_io_info: lib.sym("axclrtEngineDestroyIOInfo").ok(),
                    engine_create_io: lib.sym("axclrtEngineCreateIO").ok(),
                    engine_destroy_io: lib.sym("axclrtEngineDestroyIO").ok(),
                    engine_set_input_by_idx: lib.sym("axclrtEngineSetInputBufferByIndex").ok(),
                    engine_set_output_by_idx: lib.sym("axclrtEngineSetOutputBufferByIndex").ok(),
                    engine_create_context: lib.sym("axclrtEngineCreateContext").ok(),
                    engine_execute: lib.sym("axclrtEngineExecute").ok(),
                    _lib: lib,
                })
            }
        });
        res.as_ref().map_err(Clone::clone)
    }
}

/// Owned host-side AXCL device CMM allocation (accessible by host.
#[cfg(unix)]
pub struct AxclDevBuf {
    pub dev_id: i32,
    pub ptr: *mut c_void,
    pub phy: u64,
    pub size: usize,
    ctx: *mut c_void,
}

#[cfg(unix)]
unsafe impl Send for AxclDevBuf {}

#[cfg(unix)]
impl AxclDevBuf {
    pub fn alloc(
        rt: &AxclHostRuntime,
        idx: usize,
        size: usize,
        zero: bool,
    ) -> Result<Self, String> {
        let dev_id = rt.dev_ids[idx];
        let ctx = rt.contexts[idx];
        let api = rt.api;
        let sz = size.max(64).next_multiple_of(64);
        unsafe {
            check((api.set_current_context)(ctx), "axclrtSetCurrentContext")?;
            let mut ptr = null_mut();
            check(
                (api.malloc)(&mut ptr, sz, AXCL_MEM_MALLOC_HUGE_FIRST),
                "axclrtMalloc",
            )?;
            if zero {
                check((api.memset)(ptr, 0, sz), "axclrtMemset")?;
            }
            let mut desc = AxclDevMemDesc::default();
            check(
                (api.mem_get_dev_addr)(ptr, sz as u64, &mut desc),
                "axclrtMemGetDevAddr",
            )?;
            Ok(Self {
                dev_id,
                ptr,
                phy: desc.device_pa,
                size: sz,
                ctx,
            })
        }
    }

    /// Copies `data` via PCIe HDMA into `self` starting at.
    pub fn copy_h2d_at(&self, off: usize, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        if off + data.len() > self.size {
            return Err(format!(
                "dev {} HDMA write {}+{} > {}",
                self.dev_id,
                off,
                data.len(),
                self.size
            ));
        }
        let api = HostAxclApi::load()?;
        unsafe {
            check(
                (api.set_current_context)(self.ctx),
                "axclrtSetCurrentContext",
            )?;
            let dst = (self.ptr as *mut u8).add(off) as *mut c_void;
            check(
                (api.memcpy)(
                    dst,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    AXCL_MEMCPY_HOST_TO_DEVICE,
                ),
                "axclrtMemcpy(H2D)",
            )
        }
    }
}

#[cfg(unix)]
impl Drop for AxclDevBuf {
    fn drop(&mut self) {
        if let Ok(api) = HostAxclApi::load() {
            unsafe {
                let _ = (api.set_current_context)(self.ctx);
                let _ = (api.free)(self.ptr);
            }
        }
    }
}

/// Host-side AXCL runtime session across `dev 0..world`.
#[cfg(unix)]
pub struct AxclHostRuntime {
    pub api: &'static HostAxclApi,
    pub contexts: Vec<*mut c_void>,
    pub dev_ids: Vec<i32>,
}

#[cfg(unix)]
unsafe impl Send for AxclHostRuntime {}

#[cfg(unix)]
impl AxclHostRuntime {
    pub fn init(dev_ids: &[i32]) -> Result<Self, String> {
        let api = HostAxclApi::load()?;
        let empty = CString::new("").unwrap();
        unsafe {
            check((api.init)(empty.as_ptr()), "axclInit")?;
            let mut count = 0u32;
            check((api.get_device_count)(&mut count), "axclrtGetDeviceCount")?;
            if (count as usize) < dev_ids.len() {
                let _ = (api.finalize)();
                return Err(format!(
                    "need {} AX8860P devices, found {count}",
                    dev_ids.len()
                ));
            }
            let mut contexts = Vec::with_capacity(dev_ids.len());
            for &d in dev_ids {
                check((api.set_device)(d), "axclrtSetDevice")?;
                let mut ctx = null_mut();
                check((api.create_context)(&mut ctx, d), "axclrtCreateContext")?;
                contexts.push(ctx);
            }
            Ok(Self {
                api,
                contexts,
                dev_ids: dev_ids.to_vec(),
            })
        }
    }

    pub fn cmm_info(&self, idx: usize) -> Result<(usize, usize), String> {
        let (mut free, mut total) = (0usize, 0usize);
        unsafe {
            check(
                (self.api.set_current_context)(self.contexts[idx]),
                "axclrtSetCurrentContext",
            )?;
            check(
                (self.api.get_mem_info)(AXCL_DDR_CMM, &mut free, &mut total),
                "axclrtGetMemInfo",
            )?;
        }
        Ok((free, total))
    }

    pub fn exec_worker(&self, idx: usize, path: &str, args: &[String]) -> Result<u32, String> {
        let c_path = CString::new(path).map_err(|e| e.to_string())?;
        let c_args: Vec<CString> = args
            .iter()
            .map(|a| CString::new(a.as_str()).map_err(|e| e.to_string()))
            .collect::<Result<_, _>>()?;
        let ptrs: Vec<*const c_char> = c_args.iter().map(|s| s.as_ptr()).collect();
        let argc = ptrs.len() as i32;
        let mut pid = 0u32;
        unsafe {
            check(
                (self.api.set_current_context)(self.contexts[idx]),
                "axclrtSetCurrentContext",
            )?;
            check(
                (self.api.exec_worker)(
                    c_path.as_ptr(),
                    &argc,
                    if ptrs.is_empty() {
                        null()
                    } else {
                        ptrs.as_ptr()
                    },
                    &mut pid,
                ),
                "axclrtExecWorker",
            )?;
        }
        Ok(pid)
    }

    pub fn kill_worker(&self, idx: usize, pid: u32) -> Result<(), String> {
        unsafe {
            check(
                (self.api.set_current_context)(self.contexts[idx]),
                "axclrtSetCurrentContext",
            )?;
            check((self.api.kill_worker)(pid), "axclrtKillWorker")
        }
    }

    pub fn worker_send(&self, idx: usize, pid: u32, data: &[u8]) -> Result<(), String> {
        unsafe {
            check(
                (self.api.set_current_context)(self.contexts[idx]),
                "axclrtSetCurrentContext",
            )?;
            check(
                (self.api.worker_send)(
                    pid,
                    data.as_ptr() as *const c_void,
                    data.len() as u32,
                    AXCL_NO_TIMEOUT,
                ),
                "axclrtWorkerSend",
            )
        }
    }

    pub fn worker_recv(&self, idx: usize, pid: u32, buf: &mut [u8]) -> Result<usize, String> {
        self.worker_recv_timeout(idx, pid, buf, AXCL_NO_TIMEOUT)
    }

    pub fn worker_recv_timeout(
        &self,
        idx: usize,
        pid: u32,
        buf: &mut [u8],
        timeout_ms: i32,
    ) -> Result<usize, String> {
        let mut got = 0u32;
        unsafe {
            check(
                (self.api.set_current_context)(self.contexts[idx]),
                "axclrtSetCurrentContext",
            )?;
            check(
                (self.api.worker_recv)(
                    pid,
                    buf.as_mut_ptr() as *mut c_void,
                    buf.len() as u32,
                    &mut got,
                    timeout_ms,
                ),
                "axclrtWorkerRecv",
            )?;
        }
        Ok(got as usize)
    }

    /// Sends a length-prefixed message in bounded 256 KB chunks.
    pub fn worker_send_framed(&self, idx: usize, pid: u32, payload: &[u8]) -> Result<(), String> {
        let hdr = (payload.len() as u32).to_le_bytes();
        self.worker_send(idx, pid, &hdr)?;
        let mut off = 0usize;
        while off < payload.len() {
            let end = (off + USRWORK_CHUNK_MAX).min(payload.len());
            self.worker_send(idx, pid, &payload[off..end])?;
            off = end;
        }
        Ok(())
    }

    /// Receives a length-prefixed chunked message from a worker.
    pub fn worker_recv_framed(&self, idx: usize, pid: u32) -> Result<Vec<u8>, String> {
        self.worker_recv_framed_timeout(idx, pid, AXCL_NO_TIMEOUT)
    }

    /// Receives a length-prefixed chunked message with a per-chunk timeout.
    pub fn worker_recv_framed_timeout(
        &self,
        idx: usize,
        pid: u32,
        timeout_ms: i32,
    ) -> Result<Vec<u8>, String> {
        let mut hdr = [0u8; 4];
        let got = self.worker_recv_timeout(idx, pid, &mut hdr, timeout_ms)?;
        if got != 4 {
            return Err(format!("host frame header len {got} != 4"));
        }
        let total = u32::from_le_bytes(hdr) as usize;
        let mut out = vec![0u8; total];
        let mut off = 0usize;
        while off < total {
            let want = (total - off).min(USRWORK_CHUNK_MAX);
            let n = self.worker_recv_timeout(idx, pid, &mut out[off..off + want], timeout_ms)?;
            if n == 0 {
                return Err(format!("host frame short read at {off}/{total}"));
            }
            off += n;
        }
        Ok(out)
    }
}

#[cfg(unix)]
impl Drop for AxclHostRuntime {
    fn drop(&mut self) {
        unsafe {
            for &ctx in &self.contexts {
                let _ = (self.api.destroy_context)(ctx);
            }
            for &d in &self.dev_ids {
                let _ = (self.api.reset_device)(d);
            }
            let _ = (self.api.finalize)();
        }
    }
}

/// Device-side `axclrtWorker*` runtime API table (loaded on AX8860P ARM chip).
#[cfg(unix)]
pub struct DeviceWorkerApi {
    _lib: DynLib,
    pub init: unsafe extern "C" fn() -> c_int,
    pub deinit: unsafe extern "C" fn() -> c_int,
    pub send: unsafe extern "C" fn(*const c_void, u32, i32) -> c_int,
    pub recv: unsafe extern "C" fn(*mut c_void, u32, *mut u32, i32) -> c_int,
}

#[cfg(unix)]
impl DeviceWorkerApi {
    pub fn load() -> Result<&'static Self, String> {
        static API: OnceLock<Result<DeviceWorkerApi, String>> = OnceLock::new();
        let res = API.get_or_init(|| {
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
            let lib = DynLib::open_any(&paths)?;
            unsafe {
                Ok(Self {
                    init: lib.sym("axclrtWorkerInit")?,
                    deinit: lib.sym("axclrtWorkerDeInit")?,
                    send: lib.sym("axclrtWorkerSend")?,
                    recv: lib.sym("axclrtWorkerRecv")?,
                    _lib: lib,
                })
            }
        });
        res.as_ref().map_err(Clone::clone)
    }
}

/// Active device-side UserWorker channel to the AMD host process.
#[cfg(unix)]
pub struct DeviceWorkerChannel {
    api: &'static DeviceWorkerApi,
}

#[cfg(unix)]
impl DeviceWorkerChannel {
    pub fn open() -> Result<Self, String> {
        let api = DeviceWorkerApi::load()?;
        check(unsafe { (api.init)() }, "axclrtWorkerInit")?;
        Ok(Self { api })
    }

    pub fn send(&self, data: &[u8]) -> Result<(), String> {
        check(
            unsafe {
                (self.api.send)(
                    data.as_ptr() as *const c_void,
                    data.len() as u32,
                    AXCL_NO_TIMEOUT,
                )
            },
            "device axclrtWorkerSend",
        )
    }

    pub fn recv(&self, buf: &mut [u8]) -> Result<usize, String> {
        let mut got = 0u32;
        check(
            unsafe {
                (self.api.recv)(
                    buf.as_mut_ptr() as *mut c_void,
                    buf.len() as u32,
                    &mut got,
                    AXCL_NO_TIMEOUT,
                )
            },
            "device axclrtWorkerRecv",
        )?;
        Ok(got as usize)
    }

    /// Sends a length-prefixed framed message in bounded 256 KB chunks.
    pub fn send_framed(&self, payload: &[u8]) -> Result<(), String> {
        let hdr = (payload.len() as u32).to_le_bytes();
        self.send(&hdr)?;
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
        let mut hdr = [0u8; 4];
        let got = self.recv(&mut hdr)?;
        if got != 4 {
            return Err(format!("device frame header len {got} != 4"));
        }
        let total = u32::from_le_bytes(hdr) as usize;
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

    /// Exchanges 4-chip C2C `RankInfo` through the host orchestrator (`HOST_UW_OP_C2C_HELLO`).
    pub fn exchange_c2c_rank_info(
        &self,
        world: usize,
        local_ep: crate::c2c::RankInfo,
    ) -> Result<Vec<crate::c2c::RankInfo>, String> {
        let mut msg = Vec::with_capacity(30);
        msg.push(UW_OP_C2C_HELLO);
        encode_rank_info(&mut msg, local_ep);
        self.send_framed(&msg)?;
        let resp = self.recv_framed()?;
        if resp.len() != world * 29 {
            return Err(format!("c2c table len {} != {}", resp.len(), world * 29));
        }
        let mut ranks = Vec::with_capacity(world);
        for i in 0..world {
            ranks.push(decode_rank_info(&resp[i * 29..(i + 1) * 29])?);
        }
        Ok(ranks)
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

const UW_OP_ALLREDUCE_BF16: u8 = 0x20;
const UW_OP_ALLREDUCE_F32: u8 = 0x21;
const UW_OP_ARGMAX: u8 = 0x22;
const UW_OP_BARRIER: u8 = 0x23;
const UW_OP_C2C_HELLO: u8 = 0x24;

/// Host-side collective op codes matching `UsrworkAllReduce` / `Glm53WorkerComm`.
pub const HOST_UW_OP_ALLREDUCE_BF16: u8 = UW_OP_ALLREDUCE_BF16;
pub const HOST_UW_OP_ALLREDUCE_F32: u8 = UW_OP_ALLREDUCE_F32;
pub const HOST_UW_OP_ARGMAX: u8 = UW_OP_ARGMAX;
pub const HOST_UW_OP_BARRIER: u8 = UW_OP_BARRIER;
pub const HOST_UW_OP_C2C_HELLO: u8 = UW_OP_C2C_HELLO;

/// Device-side collective over `axclrtWorkerSend`/`axclrtWorkerRecv` mediated in host RAM across.
#[cfg(unix)]
pub struct UsrworkAllReduce {
    rank: usize,
    world: usize,
    pub(crate) ch: Arc<DeviceWorkerChannel>,
    buf: Vec<u8>,
}

#[cfg(unix)]
impl UsrworkAllReduce {
    pub fn new(rank: usize, world: usize, ch: Arc<DeviceWorkerChannel>) -> Self {
        Self {
            rank,
            world,
            ch,
            buf: Vec::new(),
        }
    }
}

#[cfg(unix)]
impl AllReduceBf16 for UsrworkAllReduce {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world
    }

    fn all_reduce_bf16(&mut self, buf: &mut [u16]) -> Result<(), String> {
        if self.world <= 1 || buf.is_empty() {
            return Ok(());
        }
        let n = buf.len();
        self.buf.clear();
        self.buf.reserve(5 + n * 2);
        self.buf.push(UW_OP_ALLREDUCE_BF16);
        self.buf.extend_from_slice(&(n as u32).to_le_bytes());
        for &u in buf.iter() {
            self.buf.extend_from_slice(&u.to_le_bytes());
        }
        self.ch.send_framed(&self.buf)?;
        let resp = self.ch.recv_framed()?;
        if resp.len() != n * 2 {
            return Err(format!(
                "usrwork allreduce bf16 len {} != {}",
                resp.len(),
                n * 2
            ));
        }
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = u16::from_le_bytes([resp[2 * i], resp[2 * i + 1]]);
        }
        Ok(())
    }

    fn all_reduce_f32(&mut self, buf: &mut [f32]) -> Result<(), String> {
        if self.world <= 1 || buf.is_empty() {
            return Ok(());
        }
        let n = buf.len();
        self.buf.clear();
        self.buf.reserve(5 + n * 4);
        self.buf.push(UW_OP_ALLREDUCE_F32);
        self.buf.extend_from_slice(&(n as u32).to_le_bytes());
        for &v in buf.iter() {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
        self.ch.send_framed(&self.buf)?;
        let resp = self.ch.recv_framed()?;
        if resp.len() != n * 4 {
            return Err(format!(
                "usrwork allreduce f32 len {} != {}",
                resp.len(),
                n * 4
            ));
        }
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = f32::from_le_bytes(resp[4 * i..4 * i + 4].try_into().unwrap());
        }
        Ok(())
    }

    fn all_gather_argmax(&mut self, id: u32, val: f32) -> Result<(u32, f32), String> {
        if self.world <= 1 {
            return Ok((id, val));
        }
        let mut msg = [0u8; 9];
        msg[0] = UW_OP_ARGMAX;
        msg[1..5].copy_from_slice(&id.to_le_bytes());
        msg[5..9].copy_from_slice(&val.to_le_bytes());
        self.ch.send_framed(&msg)?;
        let resp = self.ch.recv_framed()?;
        if resp.len() != 8 {
            return Err(format!("usrwork argmax len {} != 8", resp.len()));
        }
        Ok((
            u32::from_le_bytes(resp[0..4].try_into().unwrap()),
            f32::from_le_bytes(resp[4..8].try_into().unwrap()),
        ))
    }

    fn barrier(&mut self) -> Result<(), String> {
        if self.world <= 1 {
            return Ok(());
        }
        self.ch.send_framed(&[UW_OP_BARRIER])?;
        let _ = self.ch.recv_framed()?;
        Ok(())
    }
}

/// Encodes `c2c::RankInfo` into 29 little-endian bytes for host exchange.
pub(crate) fn encode_rank_info(out: &mut Vec<u8>, r: crate::c2c::RankInfo) {
    out.push(r.rank);
    out.extend_from_slice(&r.chip_id.to_le_bytes());
    out.extend_from_slice(&r.buf0_phy.to_le_bytes());
    out.extend_from_slice(&r.buf1_phy.to_le_bytes());
    out.extend_from_slice(&r.sig_phy.to_le_bytes());
}

/// Decodes 29 little-endian bytes into `c2c::RankInfo`.
pub(crate) fn decode_rank_info(b: &[u8]) -> Result<crate::c2c::RankInfo, String> {
    if b.len() < 29 {
        return Err(format!("RankInfo slice too short: {}", b.len()));
    }
    Ok(crate::c2c::RankInfo {
        rank: b[0],
        chip_id: u32::from_le_bytes(b[1..5].try_into().unwrap()),
        buf0_phy: u64::from_le_bytes(b[5..13].try_into().unwrap()),
        buf1_phy: u64::from_le_bytes(b[13..21].try_into().unwrap()),
        sig_phy: u64::from_le_bytes(b[21..29].try_into().unwrap()),
    })
}

/// Host-side in-RAM collective reducer for `world` connected workers.
pub fn reduce_bf16_slices(slices: &[&[u8]], out: &mut [u8]) {
    let n = out.len() / 2;
    let mut acc = vec![0.0f32; n];
    for s in slices {
        for (i, slot) in acc.iter_mut().enumerate() {
            let u = u16::from_le_bytes([s[2 * i], s[2 * i + 1]]);
            *slot += bf16_to_f32(u);
        }
    }
    for (i, &v) in acc.iter().enumerate() {
        let b = f32_to_bf16(v).to_le_bytes();
        out[2 * i] = b[0];
        out[2 * i + 1] = b[1];
    }
}

/// Host-side in-RAM FP32 collective reducer.
pub fn reduce_f32_slices(slices: &[&[u8]], out: &mut [u8]) {
    let n = out.len() / 4;
    let mut acc = vec![0.0f32; n];
    for s in slices {
        for (i, slot) in acc.iter_mut().enumerate() {
            *slot += f32::from_le_bytes(s[4 * i..4 * i + 4].try_into().unwrap());
        }
    }
    for (i, &v) in acc.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn check(rc: i32, op: &str) -> Result<(), String> {
    if rc == AXCL_SUCC {
        Ok(())
    } else {
        Err(format!("{op} failed: rc={rc} ({rc:#x})"))
    }
}
