//! Unified cluster execution trait for MaixStation and 4-chip MaixBlade.

use crate::axcl::{AxclDevBuf, AxclHostRuntime, MSG_READY, decode_error};
use crate::c2c::{C2cRing, MAIXBLADE_RING_DEVS};
use crate::driver::Driver;
use std::path::Path;

const MSG_STEP: u8 = 0x10;
const MSG_RESET_KV: u8 = 0x11;
const MSG_SHUTDOWN: u8 = 0x12;

/// Output of one autoregressive token step across the cluster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepResult {
    pub token_id: u32,
    pub logit: f32,
}

/// Unified cluster control surface for local and PCIe nodes.
pub trait AxCluster {
    fn world_size(&self) -> usize;
    fn device_ids(&self) -> &[i32];
    fn upload_bytes(&mut self, rank: usize, dst_phy: u64, data: &[u8]) -> Result<(), String>;
    fn step_token(&mut self, token_id: u32, pos: usize) -> Result<StepResult, String>;
    fn reset_kv(&mut self) -> Result<(), String>;
    fn shutdown(&mut self) -> Result<(), String>;
}

/// Local single-chip MaixStation cluster backed directly by `Driver`.
pub struct LocalWorker<F> {
    drv: Driver,
    ring: C2cRing,
    dev_ids: [i32; 1],
    stepper: F,
    active: bool,
}

impl<F> LocalWorker<F>
where
    F: FnMut(&Driver, u32, usize) -> Result<StepResult, String>,
{
    pub fn new(drv: Driver, stepper: F) -> Self {
        let ring = C2cRing::discover(0, 1, Path::new("/proc/ax_proc/c2c_map"));
        Self {
            drv,
            ring,
            dev_ids: [0],
            stepper,
            active: true,
        }
    }

    pub fn driver(&self) -> &Driver {
        &self.drv
    }

    pub fn ring(&self) -> &C2cRing {
        &self.ring
    }
}

impl<F> AxCluster for LocalWorker<F>
where
    F: FnMut(&Driver, u32, usize) -> Result<StepResult, String>,
{
    fn world_size(&self) -> usize {
        1
    }

    fn device_ids(&self) -> &[i32] {
        &self.dev_ids
    }

    fn upload_bytes(&mut self, rank: usize, dst_vir: u64, data: &[u8]) -> Result<(), String> {
        if rank != 0 {
            return Err(format!("local worker has rank 0 only, got {rank}"));
        }
        self.drv.upload(dst_vir, data)
    }

    fn step_token(&mut self, token_id: u32, pos: usize) -> Result<StepResult, String> {
        if !self.active {
            return Err("local worker shut down".into());
        }
        (self.stepper)(&self.drv, token_id, pos)
    }

    fn reset_kv(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn shutdown(&mut self) -> Result<(), String> {
        if self.active {
            self.active = false;
            self.drv.drain(false)?;
        }
        Ok(())
    }
}

impl<F> Drop for LocalWorker<F> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = self.drv.drain(false);
        }
    }
}

/// Four-chip MaixBlade host bridge over PCIe HDMA and `axclrtExecWorker`.
pub struct AxclHostBridge {
    rt: AxclHostRuntime,
    dev_ids: Vec<i32>,
    pids: Vec<u32>,
    timeout_ms: i32,
    closed: bool,
}

impl AxclHostBridge {
    /// Opens AXCL, picks ring devices, and launches chip workers.
    pub fn launch(
        rt: AxclHostRuntime,
        worker_path: &str,
        extra_args: &[String],
        timeout_ms: i32,
    ) -> Result<Self, String> {
        let avail = rt.device_ids()?;
        let mut dev_ids = Vec::new();
        for &d in &MAIXBLADE_RING_DEVS {
            let id = d as i32;
            if avail.contains(&id) {
                dev_ids.push(id);
            }
        }
        if dev_ids.is_empty() {
            return Err("AXCL found zero devices".into());
        }
        let world = dev_ids.len();
        let mut pids = Vec::with_capacity(world);
        for (rank, &dev_id) in dev_ids.iter().enumerate() {
            let mut args = vec![
                "--rank".into(),
                rank.to_string(),
                "--world".into(),
                world.to_string(),
            ];
            args.extend_from_slice(extra_args);
            pids.push(rt.exec_worker(dev_id, worker_path, &args)?);
        }
        let mut bridge = Self {
            rt,
            dev_ids,
            pids,
            timeout_ms,
            closed: false,
        };
        bridge.await_ready()?;
        Ok(bridge)
    }

    /// Allocates a remote CMM buffer on `rank` via PCIe AXCL.
    pub fn alloc_remote(&self, rank: usize, bytes: usize) -> Result<AxclDevBuf<'_>, String> {
        let dev_id = *self
            .dev_ids
            .get(rank)
            .ok_or_else(|| format!("rank {rank} out of bounds"))?;
        AxclDevBuf::alloc(&self.rt, dev_id, bytes)
    }

    fn await_ready(&mut self) -> Result<(), String> {
        for (rank, (&dev_id, &pid)) in self.dev_ids.iter().zip(&self.pids).enumerate() {
            let pkt = self.rt.recv_msg(dev_id, pid, 4096, self.timeout_ms)?;
            if let Some(err) = decode_error(&pkt) {
                return Err(format!("rank {rank} worker init error: {err}"));
            }
            if pkt.first().copied() != Some(MSG_READY) {
                return Err(format!("rank {rank} unexpected ready packet"));
            }
        }
        Ok(())
    }
}

impl AxCluster for AxclHostBridge {
    fn world_size(&self) -> usize {
        self.dev_ids.len()
    }

    fn device_ids(&self) -> &[i32] {
        &self.dev_ids
    }

    fn upload_bytes(&mut self, rank: usize, dst_phy: u64, data: &[u8]) -> Result<(), String> {
        let dev_id = *self
            .dev_ids
            .get(rank)
            .ok_or_else(|| format!("rank {rank} out of bounds"))?;
        self.rt.h2d(dev_id, dst_phy, data)
    }

    fn step_token(&mut self, token_id: u32, pos: usize) -> Result<StepResult, String> {
        let mut req = [0u8; 9];
        req[0] = MSG_STEP;
        req[1..5].copy_from_slice(&token_id.to_le_bytes());
        req[5..9].copy_from_slice(&(pos as u32).to_le_bytes());
        for (&dev_id, &pid) in self.dev_ids.iter().zip(&self.pids) {
            self.rt.send_msg(dev_id, pid, &req, self.timeout_ms)?;
        }
        let mut out = StepResult {
            token_id: 0,
            logit: f32::NEG_INFINITY,
        };
        for (rank, (&dev_id, &pid)) in self.dev_ids.iter().zip(&self.pids).enumerate() {
            let pkt = self.rt.recv_msg(dev_id, pid, 4096, self.timeout_ms)?;
            if let Some(err) = decode_error(&pkt) {
                return Err(format!("rank {rank} step error: {err}"));
            }
            if rank == 0 && pkt.len() >= 8 {
                out.token_id = u32::from_le_bytes(pkt[0..4].try_into().unwrap());
                out.logit = f32::from_le_bytes(pkt[4..8].try_into().unwrap());
            }
        }
        Ok(out)
    }

    fn reset_kv(&mut self) -> Result<(), String> {
        for (&dev_id, &pid) in self.dev_ids.iter().zip(&self.pids) {
            self.rt
                .send_msg(dev_id, pid, &[MSG_RESET_KV], self.timeout_ms)?;
        }
        self.await_ready()
    }

    fn shutdown(&mut self) -> Result<(), String> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        // Phase 1: send shutdown request to every rank.
        for (&dev_id, &pid) in self.dev_ids.iter().zip(&self.pids) {
            let _ = self.rt.send_msg(dev_id, pid, &[MSG_SHUTDOWN], 2_000);
        }
        // Phase 2: await worker exit, killing stragglers cleanly.
        for (&dev_id, &pid) in self.dev_ids.iter().zip(&self.pids) {
            if self.rt.wait_worker(dev_id, pid, 5_000).is_err() {
                let _ = self.rt.kill_worker(dev_id, pid, 9);
                let _ = self.rt.wait_worker(dev_id, pid, 2_000);
            }
        }
        // Phase 3: release AXCL runtime state cleanly.
        self.rt.finalize_now();
        Ok(())
    }
}

impl Drop for AxclHostBridge {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}
