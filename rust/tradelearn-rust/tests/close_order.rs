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
fn close_order_fills_at_next_bar_close_not_next_open() {
    let mut e = engine(vec![1., 1., 1.], false);
    submit(&mut e, OrderType::Close);
    let market = submit(&mut e, OrderType::Market);
    let fills = e.step_open(1);
    let by_id = |id| fills.iter().find(|f| f.order_id == id).unwrap().price;
    assert_eq!(by_id(market), 20.0);
    assert_eq!(by_id(1), 21.0);
}

#[test]
fn close_order_ignores_trade_on_close_on_the_submission_bar() {
    let mut e = engine(vec![1., 1., 1.], true);
    let id = submit(&mut e, OrderType::Close);
    // The close step of the submission bar must not fill it.
    assert!(e.step_close(0).is_empty());
    // It fills at the next bar's close (the open phase of that bar).
    let fills = e.step_open(1);
    assert_eq!(fills.len(), 1);
    assert_eq!(fills[0].order_id, id);
    assert_eq!(fills[0].price, 21.0);
}

#[test]
fn close_order_on_invalid_next_bar_is_rejected_like_market() {
    let mut e = engine(vec![1., 0., 1.], false);
    let id = submit(&mut e, OrderType::Close);
    assert!(e.step_open(1).is_empty());
    assert!(e.drain_order_events().contains(&(id, "rejected".to_string())));
    assert!(e.step_open(2).is_empty());
}
