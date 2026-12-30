use crate::c2c::*;
use std::path::Path;

#[test]
fn c2c_rank_roundtrip() {
    let map = C2cMap::parse(
        "[03] local 7\nchip 0\nchip 1\nchip 7\nchip 2\n",
        "dst=1 link=0 hop=1 off=0x0\n",
        "ddr link0 peer=1 hop=1 base=0x100000000 size=0x40000000\n",
    );
    assert_eq!(map.local_chip_id, Some(7));
    assert_eq!(
        map.static_remote_addr(1, 0x2000, false),
        Some(0x1_0000_2000)
    );
    assert!(to_beats(0x2000, "ok").is_ok());
    assert!(to_beats(0x2004, "bad").is_err());
    let ep = RankInfo {
        rank: 2,
        chip_id: 7,
        buf0_phy: 0x1_2000,
        buf1_phy: 0x3_4000,
        sig_phy: NLSM_PHYS_BASE + 0x200,
    };
    let mut raw = Vec::new();
    encode_rank_info(&mut raw, ep);
    assert_eq!(decode_rank_info(&raw).unwrap(), ep);
    let single = C2cRing::discover(0, 1, Path::new("/nonexistent"));
    assert!(single.is_single_chip());
}
