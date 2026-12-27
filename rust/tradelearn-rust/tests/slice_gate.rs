use _rust::engine::BacktestEngine;
use _rust::types::{OrderSide, OrderType};

// Three bars: open/close = (10, 11), (20, 21), (30, 31).
fn engine(volumes: Vec<f64>, trade_on_close: bool) -> BacktestEngine {
    BacktestEngine::new(
        vec![1, 2, 3],
        vec![10., 20., 30.],
        vec![12., 22., 32.],
        vec![9., 19., 29.],
        vec![11., 21., 31.],
        volumes,
        1_000_000.,
        0.,
        trade_on_close,
        false,
        false,
        0.,
        0.,
        true,
        true,
        false,
        1.,
        1.,
        false,
        false,
        0.,
        0.,
        0.,
        0.,
    )
}

fn submit(e: &mut BacktestEngine, kind: OrderType) -> u64 {
    e.submit_order("data0".into(), OrderSide::Buy, kind, 1., None, None, None, None)
}

#[test]
fn slice_gate_holds_until_a_bar_strictly_after_the_gate() {
    let mut e = engine(vec![100., 100., 100.], false);
    let id = submit(&mut e, OrderType::Market);
    assert!(e.configure_slice_gate(id, 2));
    assert!(e.step_open(1).is_empty(), "bar ts 2 is not strictly after gate 2");
    let fills = e.step_open(2);
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].price, 30.0);
}

#[test]
fn slice_gate_binds_under_trade_on_close() {
    let mut e = engine(vec![100., 100., 100.], true);
    let free = submit(&mut e, OrderType::Market);
    let held = submit(&mut e, OrderType::Market);
    assert!(e.configure_slice_gate(held, 1));
    let fills = e.step_close(0);
    assert_eq!(fills.len(), 1, "only the ungated market fills on the creation bar close");
    assert_eq!(fills[0].order_id, free);
    let fills = e.step_close(1);
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].order_id, held);
    assert_eq!(fills[0].price, 21.0);
}

#[test]
fn slice_gate_refuses_unknown_or_non_market_orders() {
    let mut e = engine(vec![100., 100., 100.], false);
    let limit = e.submit_order("data0".into(), OrderSide::Buy, OrderType::Limit, 1., Some(5.), None, None, None);
    assert!(!e.configure_slice_gate(limit, 2));
    assert!(!e.configure_slice_gate(999, 2));
}

#[test]
fn resize_pending_changes_only_a_pending_market_order() {
    let mut e = engine(vec![100., 100., 100.], false);
    let id = submit(&mut e, OrderType::Market);
    assert!(!e.resize_pending(id, 0.0));
    assert!(!e.resize_pending(id, f64::NAN));
    assert!(!e.resize_pending(777, 1.0));
    assert!(e.resize_pending(id, 2.5));
    let fills = e.step_open(1);
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].size, 2.5);
    assert!(!e.resize_pending(id, 1.0), "a filled order is no longer pending");
}

#[test]
fn removed_slice_forgets_its_gate() {
    let mut e = engine(vec![100., 100., 100.], false);
    let id = submit(&mut e, OrderType::Market);
    e.configure_slice_gate(id, 10);
    assert!(e.remove_order(id));
    assert!(!e.configure_slice_gate(id, 10));
}
