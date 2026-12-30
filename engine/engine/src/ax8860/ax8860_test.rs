use crate::Row;
use crate::ax8860::{DEFAULT_AX_WORKER, group_rows, order_picks, resolve_ax_worker};

#[test]
fn resolve_worker() {
    assert_eq!(resolve_ax_worker(None), DEFAULT_AX_WORKER);
    assert_eq!(resolve_ax_worker(Some("   ")), DEFAULT_AX_WORKER);
    assert_eq!(resolve_ax_worker(Some(" /opt/bin/w ")), "/opt/bin/w");
}

#[test]
fn group_order_rows() {
    let rows = [
        Row {
            slot: 2,
            token: 10,
            position: 0,
        },
        Row {
            slot: 0,
            token: 20,
            position: 5,
        },
        Row {
            slot: 2,
            token: 11,
            position: 1,
        },
    ];
    let groups = group_rows(&rows);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].0, 2);
    assert_eq!(groups[0].1.len(), 2);
    assert_eq!(groups[1].0, 0);
    assert_eq!(groups[1].1.len(), 1);
    let picks = order_picks(&rows, &[(2, 77), (0, 88)]).unwrap();
    assert_eq!(picks, vec![88, 77]);
}
