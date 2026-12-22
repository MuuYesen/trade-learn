use _rust::matching::{match_order, match_order_smart};
use _rust::types::{
    BarEvent, CNAStockCommission, CommissionModel, ExecutionOptions, FixedCommission,
    FixedSlippage, OrderEvent, OrderSide, OrderType, PercentCommission, PercentSlippage,
    SlippageModel,
};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-12,
        "actual={actual}, expected={expected}"
    );
}

fn bar() -> BarEvent {
    BarEvent {
        ts: 2,
        symbol: "AAPL".to_string(),
        open: 10.0,
        high: 12.0,
        low: 8.0,
        close: 11.0,
        volume: 1000.0,
    }
}

fn non_tradable_bar() -> BarEvent {
    BarEvent {
        volume: 0.0,
        ..bar()
    }
}

fn order(order_type: OrderType, side: OrderSide) -> OrderEvent {
    OrderEvent {
        order_id: 7,
        symbol: "AAPL".to_string(),
        side,
        order_type,
        size: 100.0,
        limit_price: None,
        stop_price: None,
        created_ts: 1,
        trail_amount: None,
        trail_percent: None,
        trail_watermark: None,
        trail_triggered: false,
    }
}

fn options() -> ExecutionOptions {
    ExecutionOptions {
        preserve_input_precision: false,
        trade_on_close: false,
        smart_matching: false,
        cheat_on_close: false,
        cheat_on_open: false,
        slip_perc: 0.0,
        slip_fixed: 0.0,
        slip_match: true,
        slip_limit: true,
        slip_out: false,
        slippage: SlippageModel::Fixed(FixedSlippage { amount: 0.0 }),
        commission: CommissionModel::Fixed(FixedCommission { amount: 0.0 }),
        mult: 1.0,
        margin: 1.0,
    }
}

#[test]
fn market_orders_fill_at_open_or_close_with_side_aware_slippage() {
    let mut buy = order(OrderType::Market, OrderSide::Buy);
    let mut sell = order(OrderType::Market, OrderSide::Sell);
    let open_options = ExecutionOptions {
        slippage: SlippageModel::Fixed(FixedSlippage { amount: 0.25 }),
        ..options()
    };
    let close_options = ExecutionOptions {
        preserve_input_precision: false,
        trade_on_close: true,
        slippage: SlippageModel::Percent(PercentSlippage { ratio: 0.10 }),
        ..options()
    };

    let buy_fill = match_order(&buy, &bar(), &open_options).expect("buy market fills");
    let sell_fill = match_order(&sell, &bar(), &open_options).expect("sell market fills");
    buy.order_id = 8;
    sell.order_id = 9;
    let close_buy = match_order(&buy, &bar(), &close_options).expect("close buy fills");
    let close_sell = match_order(&sell, &bar(), &close_options).expect("close sell fills");

    assert_close(buy_fill.price, 10.25);
    assert_close(sell_fill.price, 9.75);
    assert_close(close_buy.price, 12.1);
    assert_close(close_sell.price, 9.9);
}

#[test]
fn orders_do_not_fill_on_zero_volume_bars() {
    let buy = order(OrderType::Market, OrderSide::Buy);
    let mut limit_sell = order(OrderType::Limit, OrderSide::Sell);
    limit_sell.limit_price = Some(11.0);

    assert!(match_order(&buy, &non_tradable_bar(), &options()).is_none());
    assert!(match_order_smart(&buy, &non_tradable_bar(), &options()).is_none());
    assert!(match_order(&limit_sell, &non_tradable_bar(), &options()).is_none());
}

#[test]
fn limit_orders_fill_only_when_bar_crosses_limit_price() {
    let mut buy = order(OrderType::Limit, OrderSide::Buy);
    buy.limit_price = Some(9.0);
    let mut sell = order(OrderType::Limit, OrderSide::Sell);
    sell.limit_price = Some(11.0);
    let mut missed_buy = order(OrderType::Limit, OrderSide::Buy);
    missed_buy.limit_price = Some(7.5);
    let mut missed_sell = order(OrderType::Limit, OrderSide::Sell);
    missed_sell.limit_price = Some(12.5);

    let buy_fill = match_order(&buy, &bar(), &options()).expect("buy limit fills");
    let sell_fill = match_order(&sell, &bar(), &options()).expect("sell limit fills");

    assert_eq!(buy_fill.price, 9.0);
    assert_eq!(sell_fill.price, 11.0);
    assert!(match_order(&missed_buy, &bar(), &options()).is_none());
    assert!(match_order(&missed_sell, &bar(), &options()).is_none());
}

#[test]
fn stop_orders_trigger_to_market_and_stop_limit_requires_both_prices() {
    let mut stop_buy = order(OrderType::Stop, OrderSide::Buy);
    stop_buy.stop_price = Some(11.5);
    let mut stop_sell = order(OrderType::Stop, OrderSide::Sell);
    stop_sell.stop_price = Some(8.5);
    let mut missed_stop = order(OrderType::Stop, OrderSide::Buy);
    missed_stop.stop_price = Some(12.5);
    let mut stop_limit = order(OrderType::StopLimit, OrderSide::Buy);
    stop_limit.stop_price = Some(11.5);
    stop_limit.limit_price = Some(9.5);

    let stop_buy_fill = match_order(&stop_buy, &bar(), &options()).expect("buy stop fills");
    let stop_sell_fill = match_order(&stop_sell, &bar(), &options()).expect("sell stop fills");
    let stop_limit_fill = match_order(&stop_limit, &bar(), &options()).expect("stop limit fills");

    // Intrabar triggers cannot execute at the earlier, more favorable open.
    assert_eq!(stop_buy_fill.price, 11.5);
    assert_eq!(stop_sell_fill.price, 8.5);
    assert_eq!(stop_limit_fill.price, 9.5);
    assert!(match_order(&missed_stop, &bar(), &options()).is_none());
}

#[test]
fn commission_models_are_applied_to_fill_events() {
    let order = order(OrderType::Market, OrderSide::Buy);
    let fixed = ExecutionOptions {
        commission: CommissionModel::Fixed(FixedCommission { amount: 5.0 }),
        ..options()
    };
    let percent = ExecutionOptions {
        commission: CommissionModel::Percent(PercentCommission { ratio: 0.001 }),
        ..options()
    };

    let fixed_fill = match_order(&order, &bar(), &fixed).expect("fixed commission fills");
    let percent_fill = match_order(&order, &bar(), &percent).expect("percent commission fills");

    assert_eq!(fixed_fill.commission, 5.0);
    assert_eq!(percent_fill.commission, 1.0);
}

#[test]
fn cn_a_stock_commission_applies_minimum_transfer_and_sell_stamp_tax() {
    let mut buy = order(OrderType::Market, OrderSide::Buy);
    buy.size = 100.0;
    let mut sell = order(OrderType::Market, OrderSide::Sell);
    sell.size = 100.0;
    let options = ExecutionOptions {
        commission: CommissionModel::CNAStock(CNAStockCommission {
            commission_rate: 0.00025,
            min_commission: 5.0,
            stamp_tax_rate: 0.001,
            transfer_fee_rate: 0.00002,
        }),
        ..options()
    };

    let buy_fill = match_order(&buy, &bar(), &options).expect("buy fills");
    let sell_fill = match_order(&sell, &bar(), &options).expect("sell fills");

    assert_eq!(buy_fill.commission, 5.02);
    assert_eq!(sell_fill.commission, 6.02);
}

#[test]
fn fill_precision_is_frozen_after_slippage_before_commission() {
    let mut order = order(OrderType::Market, OrderSide::Buy);
    order.size = 3.333333333;
    let bar = BarEvent {
        open: 10.0000004,
        ..bar()
    };
    let options = ExecutionOptions {
        slippage: SlippageModel::Fixed(FixedSlippage { amount: 0.0000004 }),
        commission: CommissionModel::Percent(PercentCommission { ratio: 0.001 }),
        ..options()
    };

    let fill = match_order(&order, &bar, &options).expect("market fills");

    assert_eq!(fill.size, 3.333333);
    assert_eq!(fill.price, 10.000001);
    assert_eq!(fill.slippage, 0.000001);
    assert_eq!(fill.commission, 0.033333);
}

#[test]
fn smart_matching_follows_bullish_open_low_high_close_path() {
    let mut buy_limit = order(OrderType::Limit, OrderSide::Buy);
    buy_limit.limit_price = Some(9.0);
    let mut sell_limit = order(OrderType::Limit, OrderSide::Sell);
    sell_limit.limit_price = Some(11.0);
    let mut sell_stop = order(OrderType::Stop, OrderSide::Sell);
    sell_stop.stop_price = Some(8.5);
    let mut buy_stop = order(OrderType::Stop, OrderSide::Buy);
    buy_stop.stop_price = Some(11.5);

    let buy_limit_fill =
        match_order_smart(&buy_limit, &bar(), &options()).expect("buy limit fills on low leg");
    let sell_limit_fill =
        match_order_smart(&sell_limit, &bar(), &options()).expect("sell limit fills on high leg");
    let sell_stop_fill =
        match_order_smart(&sell_stop, &bar(), &options()).expect("sell stop fills on low leg");
    let buy_stop_fill =
        match_order_smart(&buy_stop, &bar(), &options()).expect("buy stop fills on high leg");

    assert_eq!(buy_limit_fill.price, 9.0);
    assert_eq!(sell_limit_fill.price, 11.0);
    assert_eq!(sell_stop_fill.price, 8.5);
    assert_eq!(buy_stop_fill.price, 11.5);
}

#[test]
fn stop_orders_fill_at_open_when_the_market_gaps_beyond_the_trigger() {
    let mut buy = order(OrderType::Stop, OrderSide::Buy);
    buy.stop_price = Some(11.5);
    let mut sell = order(OrderType::Stop, OrderSide::Sell);
    sell.stop_price = Some(8.5);
    let gap_up = BarEvent {
        open: 13.0,
        high: 14.0,
        low: 12.0,
        close: 13.5,
        ..bar()
    };
    let gap_down = BarEvent {
        open: 7.0,
        high: 8.0,
        low: 6.0,
        close: 6.5,
        ..bar()
    };
    for smart in [false, true] {
        let matcher = if smart {
            match_order_smart
        } else {
            match_order
        };
        assert_eq!(
            matcher(&buy, &gap_up, &options())
                .expect("gap buy fills")
                .price,
            13.0
        );
        assert_eq!(
            matcher(&sell, &gap_down, &options())
                .expect("gap sell fills")
                .price,
            7.0
        );
    }
}

#[test]
fn smart_stop_limit_never_uses_a_pre_trigger_limit_touch() {
    let mut buy = order(OrderType::StopLimit, OrderSide::Buy);
    buy.stop_price = Some(11.0);
    buy.limit_price = Some(10.0);
    let buy_bar = BarEvent {
        open: 10.0,
        low: 9.0,
        high: 12.0,
        close: 11.0,
        ..bar()
    };
    assert!(match_order_smart(&buy, &buy_bar, &options()).is_none());
    let mut sell = order(OrderType::StopLimit, OrderSide::Sell);
    sell.stop_price = Some(9.0);
    sell.limit_price = Some(10.0);
    let sell_bar = BarEvent {
        open: 10.0,
        high: 11.0,
        low: 8.0,
        close: 9.0,
        ..bar()
    };
    assert!(match_order_smart(&sell, &sell_bar, &options()).is_none());
    // Exact mode intentionally retains its documented unordered OHLC contract.
    assert!(match_order(&buy, &buy_bar, &options()).is_some());
    assert!(match_order(&sell, &sell_bar, &options()).is_some());
}

#[test]
fn stop_limit_activation_survives_into_a_later_bar() {
    use _rust::engine::BacktestEngine;
    for smart in [false, true] {
        for side in [OrderSide::Buy, OrderSide::Sell] {
            let mut engine = BacktestEngine::new(
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                vec![],
                100_000.0,
                0.0,
                false,
                false,
                false,
                0.0,
                0.0,
                true,
                true,
                false,
                1.0,
                1.0,
                smart,
                false,
                0.0,
                0.0,
                0.0,
                0.0,
            );
            let (stop, limit, trigger, later) = if side == OrderSide::Buy {
                (
                    11.0,
                    10.0,
                    BarEvent {
                        ts: 1,
                        open: 11.5,
                        low: 11.0,
                        high: 12.0,
                        close: 11.5,
                        ..bar()
                    },
                    BarEvent {
                        ts: 2,
                        open: 9.5,
                        low: 9.0,
                        high: 10.0,
                        close: 9.5,
                        ..bar()
                    },
                )
            } else {
                (
                    9.0,
                    10.0,
                    BarEvent {
                        ts: 1,
                        open: 8.5,
                        low: 8.0,
                        high: 9.0,
                        close: 8.5,
                        ..bar()
                    },
                    BarEvent {
                        ts: 2,
                        open: 10.5,
                        low: 10.0,
                        high: 11.0,
                        close: 10.5,
                        ..bar()
                    },
                )
            };
            engine.submit_order(
                "AAPL".into(),
                side,
                OrderType::StopLimit,
                1.0,
                Some(limit),
                Some(stop),
                None,
                None,
            );
            assert!(engine.step_open_bars(vec![trigger]).is_empty());
            let expected = later.open;
            let fills = engine.step_open_bars(vec![later]);
            assert_eq!(fills.len(), 1, "smart={smart}, side={side:?}");
            assert_eq!(fills[0].price, expected);
        }
    }
}

#[test]
fn bt_precision_retains_input_quantity_price_and_fee_without_rounding() {
    let mut submitted = order(OrderType::Market, OrderSide::Buy);
    submitted.size = 0.00000001;
    let mut current = bar();
    current.open = 105.21052631578948;
    current.high = 106.0;
    current.low = 100.0;
    current.close = 105.0;
    let mut exact = options();
    exact.preserve_input_precision = true;
    exact.commission = CommissionModel::Percent(PercentCommission { ratio: 0.00123456789 });
    let fill = match_order(&submitted, &current, &exact).unwrap();
    assert_eq!(fill.size, submitted.size);
    assert_eq!(fill.price, current.open);
    assert_close(fill.commission, current.open * submitted.size * 0.00123456789);
    assert!(fill.commission > 0.0);
    // An unchanged direct/Lite policy still has its existing six-place price.
    submitted.size = 0.125;
    let legacy = match_order(&submitted, &current, &options()).unwrap();
    assert_eq!(legacy.price, 105.210526);
}

#[test]
fn close_orders_fill_at_the_bar_close_regardless_of_trade_on_close() {
    let buy = order(OrderType::Close, OrderSide::Buy);
    let sell = order(OrderType::Close, OrderSide::Sell);
    let coc = ExecutionOptions {
        trade_on_close: true,
        ..options()
    };
    let slipped = ExecutionOptions {
        slippage: SlippageModel::Fixed(FixedSlippage { amount: 0.25 }),
        ..options()
    };

    assert_close(match_order(&buy, &bar(), &options()).unwrap().price, 11.0);
    assert_close(match_order(&sell, &bar(), &coc).unwrap().price, 11.0);
    assert_close(match_order(&buy, &bar(), &slipped).unwrap().price, 11.25);
    assert_close(match_order(&sell, &bar(), &slipped).unwrap().price, 10.75);
    assert_close(match_order_smart(&buy, &bar(), &options()).unwrap().price, 11.0);
    assert_close(match_order_smart(&sell, &bar(), &coc).unwrap().price, 11.0);
}

#[test]
fn close_orders_do_not_fill_on_invalid_bars() {
    let buy = order(OrderType::Close, OrderSide::Buy);
    assert!(match_order(&buy, &non_tradable_bar(), &options()).is_none());
    assert!(match_order_smart(&buy, &non_tradable_bar(), &options()).is_none());
}
