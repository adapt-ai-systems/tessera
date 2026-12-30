//! Bundled C2C collective kernel sources.

pub(crate) fn read_c2c(name: &str) -> Option<&'static str> {
    Some(match name {
        "c2c_pairs.kernel" => include_str!("c2c_pairs.kernel"),
        "c2c_halving.kernel" => include_str!("c2c_halving.kernel"),
        "c2c_all_reduce_halving.kernel" => include_str!("c2c_all_reduce_halving.kernel"),
        _ => return None,
    })
}
