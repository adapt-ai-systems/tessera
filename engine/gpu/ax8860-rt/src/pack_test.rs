use crate::pack::*;

#[test]
fn pack_modelopt_mxfp8_tp() {
    let (w, s, rep) = pack_modelopt_nvfp4(&[0x12u8; 16], &[0x38u8; 2], 0.25, 1, 32);
    assert_eq!((w.len(), s.len(), rep), (256, 32, [0.25; 8]));
    let (mw, ms, gs) = pack_ocp_mxfp8(&[0x38u8; 64], &[127u8; 2], 2, 32, 2, 512, 1);
    assert_eq!((mw.len(), ms.len()), (512, 64));
    assert!(gs > 0.0);
    let tp_r = pack_experts_tp(&[1, 2, 3, 4, 5, 6, 7, 8], &[9, 10, 11, 12], 4, 4, 2, true);
    assert_eq!(tp_r[0].0, vec![1, 2, 3, 4]);
    assert_eq!(tp_r[1].0, vec![5, 6, 7, 8]);
    let tp_c = pack_experts_tp(&[1, 2, 3, 4, 5, 6, 7, 8], &[9, 10, 11, 12], 2, 8, 2, false);
    assert_eq!(tp_c[0].0, vec![1, 2, 5, 6]);
    assert_eq!(tp_c[1].0, vec![3, 4, 7, 8]);
}
