use crate::axcl::{decode_rank_info, encode_rank_info};
use crate::c2c::{C2cMap, RankInfo};
use crate::config::Glm53Config;
use crate::doorbell::MAIXBLADE_RING_DEVS;
use crate::protocol::{CpuTensorKind, SlabKind, decode_error, encode_error};
use crate::streamer::{
    ShardSink, StreamSource, download_file_ranged_min, is_needed_key, stream_glm53,
};
use std::io::{Read, Write};
use std::net::TcpListener;

#[test]
fn ranged_http_c2c() {
    let ep = RankInfo {
        rank: 2,
        chip_id: 7,
        buf0_phy: 0x1_2345_6780,
        buf1_phy: 0,
        sig_phy: 0x2414_0200,
    };
    let mut raw = Vec::new();
    encode_rank_info(&mut raw, ep);
    assert_eq!(decode_rank_info(&raw).unwrap(), ep);
    let err = encode_error("c2c mmap failed");
    assert_eq!(decode_error(&err).as_deref(), Some("c2c mmap failed"));
    assert_eq!(MAIXBLADE_RING_DEVS, [0, 1, 3, 2]);
    assert_eq!(
        C2cMap::parse("[03] local 3\n", "", "").local_chip_id,
        Some(3)
    );
    assert_eq!(C2cMap::parse("[02] local\n", "", "").local_chip_id, Some(2));
    assert_eq!(
        C2cMap::parse("[03] local chip 7\n", "", "").local_chip_id,
        Some(7)
    );

    let payload: Vec<u8> = (0..65_536usize)
        .map(|i| ((i * 73 + 19) & 0xff) as u8)
        .collect();
    let total = payload.len();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_data = payload.clone();
    let srv = std::thread::spawn(move || {
        for _ in 0..9 {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            let mut req = [0u8; 2048];
            let n = s.read(&mut req).unwrap_or(0);
            let txt = String::from_utf8_lossy(&req[..n]);
            let range = txt.lines().find_map(|l| {
                let low = l.to_ascii_lowercase();
                let r = low.strip_prefix("range: bytes=")?;
                let (a, b) = r.trim().split_once('-')?;
                Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
            });
            if let Some((a, b)) = range {
                let end = b.min(total - 1);
                let slice = &srv_data[a..=end];
                let hdr = format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {a}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    slice.len()
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(slice);
            }
        }
    });

    let dst = std::path::PathBuf::from(format!("/tmp/glm53_ranged_{}.bin", std::process::id()));
    let got_n = download_file_ranged_min(&format!("http://{addr}/s.bin"), &dst, 8, 1024).unwrap();
    assert_eq!(got_n as usize, total);
    assert_eq!(std::fs::read(&dst).unwrap(), payload);
    let _ = std::fs::remove_file(&dst);
    let _ = srv.join();
}

#[test]
fn glm53_shard_stream() {
    let cfg = Glm53Config::from_json(
        r#"{"num_hidden_layers":78,"first_k_dense_replace":3,"eos_token_id":[154820,154827,154829]}"#,
    )
    .unwrap();
    assert!(cfg.indexes(0) && !cfg.indexes(3) && cfg.indexes(6));
    assert!(cfg.is_eos(154_827) && !cfg.is_eos(42));
    assert!(is_needed_key(
        "model.layers.77.mlp.experts.0.gate_proj.weight",
        78
    ));
    assert!(!is_needed_key("model.layers.78.mlp.gate_proj.weight", 78));

    let dir = std::path::PathBuf::from(format!("/tmp/glm53_st_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"num_hidden_layers":78}"#).unwrap();
    let norm = [0x3f80u16; 8];
    let raw: Vec<u8> = norm.iter().flat_map(|u| u.to_le_bytes()).collect();
    let hdr = format!(
        r#"{{"model.norm.weight":{{"dtype":"BF16","shape":[8],"data_offsets":[0,{}]}}}}"#,
        raw.len()
    );
    let mut st = Vec::new();
    st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st.extend_from_slice(hdr.as_bytes());
    st.extend_from_slice(&raw);
    std::fs::write(dir.join("model.safetensors"), &st).unwrap();

    struct CountSink(usize);
    impl ShardSink for CountSink {
        fn on_config(&mut self, _: &str, _: &Glm53Config) -> Result<(), String> {
            Ok(())
        }
        fn on_nvfp4_slab(
            &mut self,
            _: usize,
            _: SlabKind,
            _: usize,
            _: usize,
            _: f32,
            _: &[u8],
            _: &[u8],
        ) -> Result<(), String> {
            Ok(())
        }
        fn on_cpu_f32(
            &mut self,
            _: usize,
            k: CpuTensorKind,
            _: usize,
            _: &[f32],
        ) -> Result<(), String> {
            if k == CpuTensorKind::FinalNorm {
                self.0 += 1;
            }
            Ok(())
        }
        fn on_cpu_bf16(
            &mut self,
            _: usize,
            _: CpuTensorKind,
            _: usize,
            _: &[u16],
        ) -> Result<(), String> {
            Ok(())
        }
        fn on_embed_tokens(&mut self, _: Vec<u16>) -> Result<(), String> {
            Ok(())
        }
        fn finish_weights(&mut self) -> Result<(), String> {
            Ok(())
        }
    }
    let mut sink = CountSink(0);
    stream_glm53(&StreamSource::LocalDir(dir.clone()), None, &mut sink).unwrap();
    assert_eq!(sink.0, 4);
    let _ = std::fs::remove_dir_all(&dir);
}
