use super::*;
use std::sync::{Arc, Mutex};

struct MockRunner {
    arch: AxArch,
    max_batch: usize,
    mtp: bool,
    resets: Arc<Mutex<Vec<usize>>>,
    calls: Arc<Mutex<usize>>,
}

impl AxModelRunner for MockRunner {
    fn arch(&self) -> AxArch {
        self.arch
    }
    fn device_label(&self) -> String {
        format!("mock-{}", self.arch.spec().name)
    }
    fn eos_token_id(&self) -> u32 {
        self.arch.spec().default_eos_token_id
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn max_seq(&self) -> usize {
        128
    }
    fn bytes(&self) -> u64 {
        self.arch.spec().cluster_mem_bytes / 2
    }
    fn memory(&self) -> u64 {
        self.arch.spec().cluster_mem_bytes
    }
    fn has_mtp(&self) -> bool {
        self.mtp
    }
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.resets.lock().unwrap().push(slot);
        Ok(())
    }
    fn step_batch(&mut self, active: &[(usize, u32, usize)]) -> Result<Vec<u32>, String> {
        *self.calls.lock().unwrap() += 1;
        Ok(active
            .iter()
            .map(|&(s, t, p)| t + (p as u32) + (s as u32) * 100)
            .collect())
    }
    fn step_spec_decode(&mut self, slot: usize, tok: u32, pos: usize) -> Result<Vec<u32>, String> {
        *self.calls.lock().unwrap() += 1;
        let t0 = tok + (pos as u32) + (slot as u32) * 100;
        Ok(vec![t0, t0 + 1])
    }
}

fn row(slot: u32, position: u32, token: u32) -> Row {
    Row {
        slot,
        position,
        token,
    }
}

#[test]
fn ax_multimodel_dispatch() {
    for (arch, mem, batch) in [
        (AxArch::Qwen4, 120u64 << 30, 1usize),
        (AxArch::DeepSeekV41, 480u64 << 30, 8usize),
        (AxArch::Glm53, 480u64 << 30, 1usize),
    ] {
        let resets = Arc::new(Mutex::new(Vec::new()));
        let calls = Arc::new(Mutex::new(0usize));
        let mut eng = AxEngine::from_runner(Box::new(MockRunner {
            arch,
            max_batch: batch,
            mtp: arch == AxArch::DeepSeekV41,
            resets: Arc::clone(&resets),
            calls: Arc::clone(&calls),
        }))
        .unwrap();
        assert_eq!((eng.arch(), eng.memory(), eng.slots()), (arch, mem, batch));
        let out = eng.last(&[row(0, 0, 10), row(0, 1, 20)]).unwrap();
        assert_eq!(out, vec![21]);
        assert_eq!(*resets.lock().unwrap(), vec![0]);
        if arch == AxArch::DeepSeekV41 {
            let p1 = eng.last(&[row(0, 2, 21)]).unwrap();
            let p2 = eng.last(&[row(0, 3, p1[0])]).unwrap();
            assert_eq!((p1[0], p2[0]), (22, 25));
            assert_eq!(*calls.lock().unwrap(), 3);
            let multi = eng.last(&[row(1, 0, 5), row(0, 4, 25)]).unwrap();
            assert_eq!(multi, vec![105, 26]);
        }
    }
    let mut knobs = Knobs::default();
    assert_eq!(c2c_channels(&knobs), 2);
    knobs.parse("ax8860_cluster:c2c_channels=1").unwrap();
    assert_eq!(c2c_channels(&knobs), 1);
}
