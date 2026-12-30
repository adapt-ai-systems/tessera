//! Zero-disk ModelScope / local shard-streaming TCP server for 4-chip.

use std::io::{BufWriter, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use tessera_ax8860_glm53::doorbell::GLM53_HIDDEN;
use tessera_ax8860_glm53::protocol::{
    CpuTensorKind, MSG_CONFIG, MSG_EMBED_REQ, MSG_EMBED_RESP, MSG_SHUTDOWN, MSG_WEIGHTS_DONE,
    STREAM_MAGIC, SlabKind, read_u8, read_u32, write_bytes, write_cpu_bf16, write_cpu_f32,
    write_nvfp4_slab, write_u8,
};
use tessera_ax8860_glm53::streamer::{
    DEFAULT_HTTP_CONNS, DEFAULT_MODELSCOPE_REPO, DEFAULT_PREFETCH, DEFAULT_STAGE_DIR, ShardSink,
    StreamSource, stream_glm53,
};
use tessera_ax8860_glm53::weights::Glm53Config;

struct TcpPushSink {
    ranks: Vec<BufWriter<TcpStream>>,
    embed: Vec<u16>,
    slabs_sent: usize,
    bytes_sent: u64,
}

impl ShardSink for TcpPushSink {
    fn on_config(&mut self, cfg_json: &str, _cfg: &Glm53Config) -> Result<(), String> {
        for wr in &mut self.ranks {
            wr.write_all(&STREAM_MAGIC).map_err(|e| e.to_string())?;
            write_u8(wr, MSG_CONFIG)?;
            write_bytes(wr, cfg_json.as_bytes())?;
            wr.flush().map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    fn on_nvfp4_slab(
        &mut self,
        rank: usize,
        kind: SlabKind,
        layer: usize,
        sub_idx: usize,
        gs: f32,
        w: &[u8],
        s: &[u8],
    ) -> Result<(), String> {
        write_nvfp4_slab(
            &mut self.ranks[rank],
            kind,
            layer as u16,
            sub_idx as u16,
            gs,
            w,
            s,
        )?;
        self.slabs_sent += 1;
        self.bytes_sent += (w.len() + s.len()) as u64;
        Ok(())
    }

    fn on_cpu_f32(
        &mut self,
        rank: usize,
        kind: CpuTensorKind,
        layer: usize,
        vals: &[f32],
    ) -> Result<(), String> {
        write_cpu_f32(&mut self.ranks[rank], kind, layer as u16, vals)?;
        self.bytes_sent += (vals.len() * 4) as u64;
        Ok(())
    }

    fn on_cpu_bf16(
        &mut self,
        rank: usize,
        kind: CpuTensorKind,
        layer: usize,
        vals: &[u16],
    ) -> Result<(), String> {
        write_cpu_bf16(&mut self.ranks[rank], kind, layer as u16, vals)?;
        self.bytes_sent += (vals.len() * 2) as u64;
        Ok(())
    }

    fn on_embed_tokens(&mut self, embed_bf16: Vec<u16>) -> Result<(), String> {
        eprintln!(
            "ax8860_ms_stream_srv: cached embed_tokens in host RAM ({:.2} GiB, 0 bytes in CMM)",
            (embed_bf16.len() * 2) as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        self.embed = embed_bf16;
        Ok(())
    }

    fn finish_weights(&mut self) -> Result<(), String> {
        for wr in &mut self.ranks {
            write_u8(wr, MSG_WEIGHTS_DONE)?;
            wr.flush().map_err(|e| e.to_string())?;
        }
        eprintln!(
            "ax8860_ms_stream_srv: streamed {} slabs ({:.2} GiB total across 4 ranks)",
            self.slabs_sent,
            self.bytes_sent as f64 / (1024.0 * 1024.0 * 1024.0)
        );
        Ok(())
    }
}

fn serve_embed_loop(mut stream: TcpStream, embed: Arc<Vec<u16>>) {
    let mut row_bytes = vec![0u8; GLM53_HIDDEN * 2];
    while let Ok(op) = read_u8(&mut stream) {
        match op {
            MSG_EMBED_REQ => {
                let Ok(tid) = read_u32(&mut stream) else {
                    break;
                };
                let off = (tid as usize) * GLM53_HIDDEN;
                if off + GLM53_HIDDEN > embed.len() {
                    eprintln!("embed lookup out of range: tid={tid}");
                    break;
                }
                for (i, &u) in embed[off..off + GLM53_HIDDEN].iter().enumerate() {
                    let b = u.to_le_bytes();
                    row_bytes[2 * i] = b[0];
                    row_bytes[2 * i + 1] = b[1];
                }
                if write_u8(&mut stream, MSG_EMBED_RESP).is_err()
                    || write_bytes(&mut stream, &row_bytes).is_err()
                    || stream.flush().is_err()
                {
                    break;
                }
            }
            MSG_SHUTDOWN => break,
            _ => break,
        }
    }
}

fn run() -> Result<(), String> {
    let raw: Vec<String> = std::env::args().collect();
    let mut repo = String::from(DEFAULT_MODELSCOPE_REPO);
    let mut base_url: Option<String> = None;
    let mut local_dir: Option<PathBuf> = None;
    let mut stage_dir = PathBuf::from(DEFAULT_STAGE_DIR);
    let mut bind = String::from("0.0.0.0:19910");
    let mut conns = DEFAULT_HTTP_CONNS;
    let mut prefetch = DEFAULT_PREFETCH;
    let mut max_layers: Option<usize> = None;

    let mut i = 1usize;
    while i < raw.len() {
        let next = |idx: &mut usize, fl: &str| -> Result<&str, String> {
            *idx += 1;
            raw.get(*idx)
                .map(String::as_str)
                .ok_or_else(|| format!("{fl} requires value"))
        };
        match raw[i].as_str() {
            "--repo" => repo = next(&mut i, "--repo")?.to_string(),
            "--base-url" => base_url = Some(next(&mut i, "--base-url")?.to_string()),
            "--local-dir" => local_dir = Some(PathBuf::from(next(&mut i, "--local-dir")?)),
            "--stage-dir" => stage_dir = PathBuf::from(next(&mut i, "--stage-dir")?),
            "--bind" => bind = next(&mut i, "--bind")?.to_string(),
            "--conns" => {
                conns = next(&mut i, "--conns")?
                    .parse()
                    .map_err(|_| "bad --conns")?
            }
            "--prefetch" => {
                prefetch = next(&mut i, "--prefetch")?
                    .parse()
                    .map_err(|_| "bad --prefetch")?
            }
            "--max-layers" => {
                max_layers = Some(
                    next(&mut i, "--max-layers")?
                        .parse()
                        .map_err(|_| "bad --max-layers")?,
                );
            }
            "-h" | "--help" => {
                return Err(
                    "usage: ax8860_ms_stream_srv [--repo Inferact/GLM-5.3-NVFP4 | --local-dir <dir>] [--stage-dir /dev/shm/glm53_stage] [--bind 0.0.0.0:19910]"
                        .into(),
                );
            }
            other => return Err(format!("unknown option: {other}")),
        }
        i += 1;
    }

    let listener = TcpListener::bind(&bind).map_err(|e| format!("bind {bind}: {e}"))?;
    eprintln!("ax8860_ms_stream_srv: listening on {bind}, waiting for 4 ranks...");
    let mut slots: Vec<Option<TcpStream>> = (0..4).map(|_| None).collect();
    let mut got = 0usize;
    while got < 4 {
        let (mut s, peer) = listener.accept().map_err(|e| format!("accept: {e}"))?;
        let _ = s.set_nodelay(true);
        let r = read_u32(&mut s)? as usize;
        if r >= 4 || slots[r].is_some() {
            return Err(format!("invalid or duplicate rank {r} from {peer}"));
        }
        eprintln!("ax8860_ms_stream_srv: rank {r} connected from {peer}");
        slots[r] = Some(s);
        got += 1;
    }

    let writers: Vec<BufWriter<TcpStream>> = slots
        .into_iter()
        .map(|s| BufWriter::with_capacity(1 << 20, s.unwrap()))
        .collect();
    let mut sink = TcpPushSink {
        ranks: writers,
        embed: Vec::new(),
        slabs_sent: 0,
        bytes_sent: 0,
    };
    let src = if let Some(dir) = local_dir {
        StreamSource::LocalDir(dir)
    } else if let Some(url) = base_url {
        StreamSource::Remote {
            base_url: url,
            stage_dir,
            conns: conns.max(1),
            prefetch: prefetch.max(1),
        }
    } else {
        StreamSource::modelscope(&repo, stage_dir, conns, prefetch)
    };
    stream_glm53(&src, max_layers, &mut sink)?;

    let embed = Arc::new(sink.embed);
    let mut handles = Vec::with_capacity(4);
    for wr in sink.ranks {
        let stream = wr.into_inner().map_err(|e| e.to_string())?;
        let emb = Arc::clone(&embed);
        handles.push(std::thread::spawn(move || serve_embed_loop(stream, emb)));
    }
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

fn main() -> Result<(), String> {
    run()
}
