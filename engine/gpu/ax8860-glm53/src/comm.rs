//! Multi-chip AllReduce abstraction with TCP fallback and C2C ring hook.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use tessera_ax8860::qwen4::gguf::{bf16_to_f32, f32_to_bf16};

/// Multi-chip collective interface for TP=4 / EP=4 execution.
pub trait AllReduceBf16 {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn all_reduce_bf16(&mut self, buf: &mut [u16]) -> Result<(), String>;
    fn all_reduce_f32(&mut self, buf: &mut [f32]) -> Result<(), String>;
    fn all_gather_argmax(&mut self, id: u32, val: f32) -> Result<(u32, f32), String>;
    fn barrier(&mut self) -> Result<(), String>;
}

/// Star-topology TCP collective backend for instant 4-chip bring-up.
pub struct TcpAllReduce {
    rank: usize,
    world: usize,
    peers: Vec<TcpStream>,
    scratch: Vec<u8>,
}

impl TcpAllReduce {
    /// Connects `world` ranks via coordinator `addr` (rank 0 listens).
    pub fn connect(rank: usize, world: usize, addr: &str) -> Result<Self, String> {
        if world <= 1 {
            return Ok(Self {
                rank: 0,
                world: 1,
                peers: Vec::new(),
                scratch: Vec::new(),
            });
        }
        if rank >= world {
            return Err(format!("rank {rank} >= world {world}"));
        }
        if rank == 0 {
            let listener =
                TcpListener::bind(addr).map_err(|e| format!("bind coord {addr}: {e}"))?;
            let mut slots: Vec<Option<TcpStream>> = (0..world - 1).map(|_| None).collect();
            let mut got = 0usize;
            while got < world - 1 {
                let (mut s, _) = listener.accept().map_err(|e| format!("accept: {e}"))?;
                let _ = s.set_nodelay(true);
                let mut hdr = [0u8; 4];
                s.read_exact(&mut hdr)
                    .map_err(|e| format!("read rank: {e}"))?;
                let r = u32::from_le_bytes(hdr) as usize;
                if r == 0 || r >= world || slots[r - 1].is_some() {
                    return Err(format!("invalid or duplicate peer rank {r}"));
                }
                slots[r - 1] = Some(s);
                got += 1;
            }
            let mut peers = Vec::with_capacity(world - 1);
            for slot in slots {
                peers.push(slot.ok_or("missing peer")?);
            }
            Ok(Self {
                rank,
                world,
                peers,
                scratch: Vec::new(),
            })
        } else {
            let mut s = loop {
                match TcpStream::connect(addr) {
                    Ok(stream) => break stream,
                    Err(_) => std::thread::sleep(std::time::Duration::from_millis(50)),
                }
            };
            let _ = s.set_nodelay(true);
            s.write_all(&(rank as u32).to_le_bytes())
                .map_err(|e| format!("send rank: {e}"))?;
            Ok(Self {
                rank,
                world,
                peers: vec![s],
                scratch: Vec::new(),
            })
        }
    }
}

impl AllReduceBf16 for TcpAllReduce {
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
        let bytes = n * 2;
        self.scratch.resize(bytes, 0);
        if self.rank == 0 {
            let mut acc = vec![0.0f32; n];
            for i in 0..n {
                acc[i] = bf16_to_f32(buf[i]);
            }
            for peer in &mut self.peers {
                peer.read_exact(&mut self.scratch)
                    .map_err(|e| format!("allreduce bf16 recv: {e}"))?;
                for (i, slot) in acc.iter_mut().enumerate() {
                    let u = u16::from_le_bytes([self.scratch[2 * i], self.scratch[2 * i + 1]]);
                    *slot += bf16_to_f32(u);
                }
            }
            for i in 0..n {
                buf[i] = f32_to_bf16(acc[i]);
                let b = buf[i].to_le_bytes();
                self.scratch[2 * i] = b[0];
                self.scratch[2 * i + 1] = b[1];
            }
            for peer in &mut self.peers {
                peer.write_all(&self.scratch)
                    .map_err(|e| format!("allreduce bf16 send: {e}"))?;
            }
        } else {
            for (i, &val) in buf.iter().enumerate() {
                let b = val.to_le_bytes();
                self.scratch[2 * i] = b[0];
                self.scratch[2 * i + 1] = b[1];
            }
            let coord = &mut self.peers[0];
            coord
                .write_all(&self.scratch)
                .map_err(|e| format!("allreduce bf16 send: {e}"))?;
            coord
                .read_exact(&mut self.scratch)
                .map_err(|e| format!("allreduce bf16 recv: {e}"))?;
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = u16::from_le_bytes([self.scratch[2 * i], self.scratch[2 * i + 1]]);
            }
        }
        Ok(())
    }

    fn all_reduce_f32(&mut self, buf: &mut [f32]) -> Result<(), String> {
        if self.world <= 1 || buf.is_empty() {
            return Ok(());
        }
        let n = buf.len();
        let bytes = n * 4;
        self.scratch.resize(bytes, 0);
        if self.rank == 0 {
            for peer in &mut self.peers {
                peer.read_exact(&mut self.scratch)
                    .map_err(|e| format!("allreduce f32 recv: {e}"))?;
                for (i, slot) in buf.iter_mut().enumerate() {
                    let v = f32::from_le_bytes(self.scratch[4 * i..4 * i + 4].try_into().unwrap());
                    *slot += v;
                }
            }
            for (i, &val) in buf.iter().enumerate() {
                let b = val.to_le_bytes();
                self.scratch[4 * i..4 * i + 4].copy_from_slice(&b);
            }
            for peer in &mut self.peers {
                peer.write_all(&self.scratch)
                    .map_err(|e| format!("allreduce f32 send: {e}"))?;
            }
        } else {
            for (i, &val) in buf.iter().enumerate() {
                let b = val.to_le_bytes();
                self.scratch[4 * i..4 * i + 4].copy_from_slice(&b);
            }
            let coord = &mut self.peers[0];
            coord
                .write_all(&self.scratch)
                .map_err(|e| format!("allreduce f32 send: {e}"))?;
            coord
                .read_exact(&mut self.scratch)
                .map_err(|e| format!("allreduce f32 recv: {e}"))?;
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = f32::from_le_bytes(self.scratch[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        Ok(())
    }

    fn all_gather_argmax(&mut self, mut id: u32, mut val: f32) -> Result<(u32, f32), String> {
        if self.world <= 1 {
            return Ok((id, val));
        }
        let mut msg = [0u8; 8];
        if self.rank == 0 {
            for peer in &mut self.peers {
                peer.read_exact(&mut msg)
                    .map_err(|e| format!("argmax recv: {e}"))?;
                let pid = u32::from_le_bytes(msg[0..4].try_into().unwrap());
                let pval = f32::from_le_bytes(msg[4..8].try_into().unwrap());
                if pval > val || (pval == val && pid < id) {
                    id = pid;
                    val = pval;
                }
            }
            msg[0..4].copy_from_slice(&id.to_le_bytes());
            msg[4..8].copy_from_slice(&val.to_le_bytes());
            for peer in &mut self.peers {
                peer.write_all(&msg)
                    .map_err(|e| format!("argmax send: {e}"))?;
            }
            Ok((id, val))
        } else {
            msg[0..4].copy_from_slice(&id.to_le_bytes());
            msg[4..8].copy_from_slice(&val.to_le_bytes());
            let coord = &mut self.peers[0];
            coord
                .write_all(&msg)
                .map_err(|e| format!("argmax send: {e}"))?;
            coord
                .read_exact(&mut msg)
                .map_err(|e| format!("argmax recv: {e}"))?;
            Ok((
                u32::from_le_bytes(msg[0..4].try_into().unwrap()),
                f32::from_le_bytes(msg[4..8].try_into().unwrap()),
            ))
        }
    }

    fn barrier(&mut self) -> Result<(), String> {
        if self.world <= 1 {
            return Ok(());
        }
        let mut tok = [1u8; 1];
        if self.rank == 0 {
            for peer in &mut self.peers {
                peer.read_exact(&mut tok)
                    .map_err(|e| format!("barrier recv: {e}"))?;
            }
            for peer in &mut self.peers {
                peer.write_all(&tok)
                    .map_err(|e| format!("barrier send: {e}"))?;
            }
        } else {
            let coord = &mut self.peers[0];
            coord
                .write_all(&tok)
                .map_err(|e| format!("barrier send: {e}"))?;
            coord
                .read_exact(&mut tok)
                .map_err(|e| format!("barrier recv: {e}"))?;
        }
        Ok(())
    }
}
