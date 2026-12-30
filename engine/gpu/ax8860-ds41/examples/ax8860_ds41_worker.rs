//! On-chip `aarch64` AX8860P resident doorbell + C2C worker for DS4.1-Flash.

#[cfg(feature = "ax8860")]
mod cli {
    use std::path::PathBuf;
    use tessera_ax8860_ds41::turbo_doorbell::{compile_turbo_neu, tier_exp_slices};
    use tessera_ax8860_ds41::turbo_worker::run_worker;

    pub fn run() -> Result<(), String> {
        let raw: Vec<String> = std::env::args().collect();
        let mut rank = 0usize;
        let mut world = 4usize;
        let mut threads = 12usize;
        let mut cache_dir = Some(PathBuf::from("/tmp/tessera-ds41-cache"));
        let mut dry_compile = false;

        let mut i = 1usize;
        while i < raw.len() {
            let next = |idx: &mut usize, fl: &str| -> Result<&str, String> {
                *idx += 1;
                raw.get(*idx)
                    .map(String::as_str)
                    .ok_or_else(|| format!("{fl} requires value"))
            };
            match raw[i].as_str() {
                "--rank" => rank = next(&mut i, "--rank")?.parse().map_err(|_| "bad --rank")?,
                "--world-size" => {
                    world = next(&mut i, "--world-size")?
                        .parse()
                        .map_err(|_| "bad --world-size")?;
                }
                "--threads" => {
                    threads = next(&mut i, "--threads")?
                        .parse()
                        .map_err(|_| "bad --threads")?;
                }
                "--cache-dir" => cache_dir = Some(PathBuf::from(next(&mut i, "--cache-dir")?)),
                "--no-cache" => cache_dir = None,
                "--dry-run-compile" => dry_compile = true,
                "-h" | "--help" => {
                    return Err(
                        "usage: ax8860_ds41_worker --rank <0..3> --world-size 4 [--threads 12] [--cache-dir <dir>] [--dry-run-compile]"
                            .into(),
                    );
                }
                other => return Err(format!("unknown option: {other}")),
            }
            i += 1;
        }

        if dry_compile {
            for b in [1usize, 4, 6, 8] {
                let pb = format!("batch={b}");
                let (lo, hi) = tier_exp_slices(b);
                let plo = format!("exp_lo={lo}");
                let phi = format!("exp_hi={hi}");
                let neu = compile_turbo_neu(&[
                    "n_cores=4",
                    pb.as_str(),
                    plo.as_str(),
                    phi.as_str(),
                    "compressed=0",
                ])?;
                println!("Compiled ds41_turbo B={b} ({lo}/{hi}): {} bytes", neu.len());
            }
            return Ok(());
        }
        run_worker(rank, world, cache_dir, threads)
    }
}

#[cfg(feature = "ax8860")]
fn main() -> std::process::ExitCode {
    if let Err(e) = cli::run() {
        eprintln!("ERROR: {e}");
        return std::process::ExitCode::FAILURE;
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(not(feature = "ax8860"))]
fn main() -> std::process::ExitCode {
    eprintln!("ax8860_ds41_worker requires `--features ax8860`.");
    std::process::ExitCode::from(2)
}
