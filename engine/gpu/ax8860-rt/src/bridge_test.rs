use crate::axcl::{decode_error, encode_error};
use crate::cmm::encode_addr;
use crate::doorbell::select_slots;

#[test]
fn axcl_error_and_slots() {
    let pkt = encode_error("c2c timeout");
    assert_eq!(decode_error(&pkt).as_deref(), Some("c2c timeout"));
    assert_eq!(decode_error(&[0x20]), None);
    assert_eq!(encode_addr(0), [0, 0]);
    assert_eq!(encode_addr(0x40), [2, 0]);
    let (mask, slots, n) = select_slots(9, 8);
    assert_eq!(
        (mask, n, slots[0], slots[1]),
        ((1 << 0) | (1 << 7), 9, 0, 7)
    );
}
