use crate::types::*;

fn is_tradable_bar(bar: &BarEvent) -> bool {
    bar.volume > 0.0
        && bar.open.is_finite()
        && bar.high.is_finite()
        && bar.low.is_finite()
        && bar.close.is_finite()
}

pub fn match_order_at_price(
    order: &OrderEvent,
    price: f64,
    bar: &BarEvent,
    options: &ExecutionOptions,
) -> Option<FillEvent> {
    if !is_tradable_bar(bar) || !price.is_finite() {
        return None;
    }

    let fill_price = match order.order_type {
        OrderType::Market | OrderType::Close => Some(price),
        OrderType::Limit => {
            if order.side == OrderSide::Buy {
                if price <= order.limit_price? {
                    Some(price)
                } else {
                    None
                }
            } else {
                if price >= order.limit_price? {
                    Some(price)
                } else {
                    None
                }
            }
        }
        OrderType::Stop => {
            if order.side == OrderSide::Buy {
                if price >= order.stop_price? {
                    Some(price)
                } else {
                    None
                }
            } else {
                if price <= order.stop_price? {
                    Some(price)
                } else {
                    None
                }
            }
        }
        OrderType::StopLimit => {
            // Complex. For simplicity, match against the current point price.
            // If stop is hit, it becomes a limit order.
            let stop = order.stop_price?;
            let limit = order.limit_price?;
            if order.side == OrderSide::Buy {
                if (order.trail_triggered || price >= stop) && price <= limit {
                    Some(price)
                } else {
                    None
                }
            } else {
                if (order.trail_triggered || price <= stop) && price >= limit {
                    Some(price)
                } else {
                    None
                }
            }
        }
        OrderType::StopTrail | OrderType::StopTrailLimit => {
            let triggered = order.trail_triggered
                || trailing_stop_price(order).is_some_and(|stop| match order.side {
                    OrderSide::Buy => price >= stop,
                    OrderSide::Sell => price <= stop,
                });
            let within_limit = order.order_type != OrderType::StopTrailLimit
                || match order.side {
                    OrderSide::Buy => price <= order.limit_price?,
                    OrderSide::Sell => price >= order.limit_price?,
                };
            (triggered && within_limit).then_some(price)
        }
    }?;

    let size = execution_precision(signed_order_size(order), options);
    Some(FillEvent {
        order_id: order.order_id,
        symbol: order.symbol.clone(),
        size,
        price: execution_precision(fill_price, options),
        commission: execution_precision(calculate_commission(
            fill_price,
            size,
            order.side,
            options.commission,
            options.mult,
        ), options),
        slippage: 0.0,
        ts: bar.ts,
    })
}

fn slipped_price(price: f64, side: OrderSide, model: SlippageModel) -> f64 {
    match model {
        SlippageModel::Fixed(model) => match side {
            OrderSide::Buy => price + model.amount,
            OrderSide::Sell => price - model.amount,
        },
        SlippageModel::Percent(model) => match side {
            OrderSide::Buy => price * (1.0 + model.ratio),
            OrderSide::Sell => price * (1.0 - model.ratio),
        },
    }
}

pub(crate) fn fill_from_raw_price(
    order: &OrderEvent,
    raw_price: f64,
    bar: &BarEvent,
    options: &ExecutionOptions,
) -> Option<FillEvent> {
    let size = execution_precision(signed_order_size(order), options);
    let adjusted = slipped_price(raw_price, order.side, options.slippage);
    let mut fill_price = execution_precision(adjusted, options);
    if adjusted != raw_price && matches!(
        order.order_type, OrderType::Limit | OrderType::StopLimit | OrderType::StopTrailLimit
    ) {
        let limit = order.limit_price?;
        fill_price = match order.side {
            OrderSide::Buy => fill_price.min(limit),
            OrderSide::Sell => fill_price.max(limit),
        };
    }
    if !fill_price.is_finite() || fill_price <= 0.0 {
        return None;
    }
    let slippage = execution_precision(fill_price - raw_price, options);
    Some(FillEvent {
        order_id: order.order_id,
        symbol: order.symbol.clone(),
        size,
        price: fill_price,
        commission: execution_precision(calculate_commission(
            fill_price,
            size,
            order.side,
            options.commission,
            options.mult,
        ), options),
        slippage,
        ts: bar.ts,
    })
}

pub fn match_order(
    order: &OrderEvent,
    bar: &BarEvent,
    options: &ExecutionOptions,
) -> Option<FillEvent> {
    if !is_tradable_bar(bar) {
        return None;
    }

    let execution_price = if options.trade_on_close {
        bar.close
    } else {
        bar.open
    };

    let raw_price = match order.order_type {
        OrderType::Market => Some(execution_price),
        OrderType::Close => Some(bar.close),
        OrderType::Limit => {
            let limit = order.limit_price?;
            match order.side {
                OrderSide::Buy if bar.low <= limit => Some(execution_price.min(limit)),
                OrderSide::Sell if bar.high >= limit => Some(execution_price.max(limit)),
                _ => None,
            }
        }
        OrderType::Stop => {
            let stop = order.stop_price?;
            match order.side {
                // Stop Buy（突破买入）：跳空高开按 open，盘中突破按 stop；成交价=max(execution, stop)
                OrderSide::Buy if bar.high >= stop => Some(execution_price.max(stop)),
                // Stop Sell（止损卖出）：跳空低开按 open，盘中跌破按 stop；成交价=min(execution, stop)
                OrderSide::Sell if bar.low <= stop => Some(execution_price.min(stop)),
                _ => None,
            }
        }
        OrderType::StopLimit => {
            let stop = order.stop_price?;
            let limit = order.limit_price?;
            // An armed order, or one triggered at the open, can use the
            // ordinary limit rule. An intrabar trigger cannot use the open.
            match order.side {
                OrderSide::Buy if order.trail_triggered || bar.open >= stop => {
                    (bar.low <= limit).then_some(execution_price.min(limit))
                }
                OrderSide::Sell if order.trail_triggered || bar.open <= stop => {
                    (bar.high >= limit).then_some(execution_price.max(limit))
                }
                OrderSide::Buy if bar.high >= stop => {
                    if stop <= limit {
                        Some(stop)
                    } else {
                        (bar.close < bar.open && bar.close <= limit).then_some(limit)
                    }
                }
                OrderSide::Sell if bar.low <= stop => {
                    if stop >= limit {
                        Some(stop)
                    } else {
                        (bar.open <= bar.close && bar.close >= limit).then_some(limit)
                    }
                }
                _ => None,
            }
        }
        // Evaluate the saved watermark; current-bar extrema apply only to the next bar.
        OrderType::StopTrail => {
            let effective_stop = trailing_stop_price(order)?;
            match order.side {
                // 卖出跟踪止损（多头持仓）：跌破跟踪线触发，成交价取 min(execution, 跟踪线)
                OrderSide::Sell if bar.low <= effective_stop => {
                    Some(execution_price.min(effective_stop))
                }
                // 买入跟踪止损（空头持仓）：涨破跟踪线触发
                OrderSide::Buy if bar.high >= effective_stop => {
                    Some(execution_price.max(effective_stop))
                }
                _ => None,
            }
        }
        // Use the deterministic intrabar path so a pre-trigger limit touch cannot fill.
        OrderType::StopTrailLimit => smart_match_price(order, bar, options).map(|(_, price)| price),
    }?;

    fill_from_raw_price(order, raw_price, bar, options)
}

pub fn match_order_smart(
    order: &OrderEvent,
    bar: &BarEvent,
    options: &ExecutionOptions,
) -> Option<FillEvent> {
    let raw_price = smart_match_price(order, bar, options)?.1;
    fill_from_raw_price(order, raw_price, bar, options)
}

pub(crate) fn smart_match_price(
    order: &OrderEvent,
    bar: &BarEvent,
    options: &ExecutionOptions,
) -> Option<(f64, f64)> {
    if !is_tradable_bar(bar) {
        return None;
    }

    if order.order_type == OrderType::Close {
        return Some((3.0, bar.close));
    }

    if options.trade_on_close {
        if order.order_type == OrderType::Market {
            return Some((3.0, bar.close));
        }
    }

    let path = if bar.close >= bar.open {
        [bar.open, bar.low, bar.high, bar.close]
    } else {
        [bar.open, bar.high, bar.low, bar.close]
    };

    if order.order_type == OrderType::Market {
        return Some((0.0, path[0]));
    }

    let mut stop_limit_armed = matches!(
        order.order_type,
        OrderType::StopLimit | OrderType::StopTrailLimit
    ) && order.trail_triggered;
    for (segment_idx, pair) in path.windows(2).enumerate() {
        let start = pair[0];
        let end = pair[1];
        match order.order_type {
            OrderType::Limit => {
                let limit = order.limit_price?;
                if let Some(price) = limit_cross_price(order.side, limit, start, end) {
                    return Some((smart_segment_rank(segment_idx, start, end, price), price));
                }
            }
            OrderType::Stop => {
                let stop = order.stop_price?;
                if let Some(price) = stop_cross_price(order.side, stop, start, end) {
                    return Some((smart_segment_rank(segment_idx, start, end, price), price));
                }
            }
            OrderType::StopLimit => {
                let stop = order.stop_price?;
                let limit = order.limit_price?;
                let limit_start = if stop_limit_armed {
                    start
                } else {
                    let Some(trigger_price) = stop_cross_price(order.side, stop, start, end) else {
                        continue;
                    };
                    stop_limit_armed = true;
                    trigger_price
                };
                // Do not reuse prices visited before the stop activated.
                if let Some(price) = limit_cross_price(order.side, limit, limit_start, end) {
                    return Some((smart_segment_rank(segment_idx, start, end, price), price));
                }
            }
            OrderType::Market | OrderType::Close => unreachable!(),
            OrderType::StopTrail => {
                let stop = trailing_stop_price(order)?;
                if let Some(price) = stop_cross_price(order.side, stop, start, end) {
                    return Some((smart_segment_rank(segment_idx, start, end, price), price));
                }
            }
            OrderType::StopTrailLimit => {
                let limit = order.limit_price?;
                let limit_start = if stop_limit_armed {
                    start
                } else {
                    let stop = trailing_stop_price(order)?;
                    let Some(trigger_price) = stop_cross_price(order.side, stop, start, end) else {
                        continue;
                    };
                    stop_limit_armed = true;
                    trigger_price
                };
                // Only the remainder of this segment occurs after activation.
                if let Some(price) = limit_cross_price(order.side, limit, limit_start, end) {
                    return Some((smart_segment_rank(segment_idx, start, end, price), price));
                }
            }
        }
    }
    None
}

fn limit_cross_price(side: OrderSide, limit: f64, start: f64, end: f64) -> Option<f64> {
    match side {
        OrderSide::Buy if start <= limit => Some(start),
        OrderSide::Buy if segment_contains(start, end, limit) => Some(limit),
        OrderSide::Sell if start >= limit => Some(start),
        OrderSide::Sell if segment_contains(start, end, limit) => Some(limit),
        _ => None,
    }
}

fn stop_cross_price(side: OrderSide, stop: f64, start: f64, end: f64) -> Option<f64> {
    match side {
        OrderSide::Buy if start >= stop => Some(start),
        OrderSide::Buy if segment_contains(start, end, stop) => Some(stop),
        OrderSide::Sell if start <= stop => Some(start),
        OrderSide::Sell if segment_contains(start, end, stop) => Some(stop),
        _ => None,
    }
}

/// 计算跟踪止损的当前有效止损线。
///
/// 水位（watermark）为持仓期间的最优价：
///   - Sell（多头止盈/止损）：水位 = 历史最高价，止损线 = 水位 - 回撤；
///   - Buy （空头止损）    ：水位 = 历史最低价，止损线 = 水位 + 回撤。
///
/// 水位来源优先级：
///   1. `trail_watermark`（上一次撮合后持久化的水位）；
///   2. `stop_price`（下单时给定的参考价/入场价基准）；
/// 二者都缺失时不触发（返回 `None`），从而避免用「当前 bar 极值」兜底
/// 造成 bar 内前视（先拿本 bar 的 high 抬水位，再用本 bar 的 low 触发）。
///
/// 回撤量优先取 `trail_amount`（绝对价差），否则用 `trail_percent`（相对水位比例）。
fn trailing_stop_price(order: &OrderEvent) -> Option<f64> {
    let watermark = order.trail_watermark.or(order.stop_price)?;

    if let Some(amount) = order.trail_amount {
        if amount <= 0.0 {
            return None;
        }
        return Some(match order.side {
            OrderSide::Sell => watermark - amount,
            OrderSide::Buy => watermark + amount,
        });
    }

    if let Some(percent) = order.trail_percent {
        if percent <= 0.0 {
            return None;
        }
        return Some(match order.side {
            OrderSide::Sell => watermark * (1.0 - percent),
            OrderSide::Buy => watermark * (1.0 + percent),
        });
    }

    None
}

/// Advance a surviving order only after matching against the old watermark.
/// A triggered trailing limit remains a limit order and never trails again.
pub(crate) fn advance_trailing_order(order: &mut OrderEvent, bar: &BarEvent) {
    // The persisted flag also represents ordinary StopLimit activation. Once
    // armed, either kind remains a limit order across subsequent bars.
    if order.order_type == OrderType::StopLimit {
        if is_tradable_bar(bar) {
            order.trail_triggered |= order.stop_price.is_some_and(|stop| match order.side {
                OrderSide::Buy => bar.high >= stop,
                OrderSide::Sell => bar.low <= stop,
            });
        }
        return;
    }
    if !is_tradable_bar(bar)
        || !matches!(
            order.order_type,
            OrderType::StopTrail | OrderType::StopTrailLimit
        )
        || order.trail_triggered
    {
        return;
    }
    if order.order_type == OrderType::StopTrailLimit {
        let triggered = trailing_stop_price(order).is_some_and(|stop| match order.side {
            OrderSide::Sell => bar.low <= stop,
            OrderSide::Buy => bar.high >= stop,
        });
        if triggered {
            order.trail_triggered = true;
            return;
        }
    }
    let previous_stop = trailing_stop_price(order);
    let previous = order.trail_watermark.or(order.stop_price);
    order.trail_watermark = Some(trailing_watermark(order.side, bar, previous));
    if order.order_type == OrderType::StopTrailLimit {
        if let (Some(limit), Some(before), Some(after)) =
            (order.limit_price, previous_stop, trailing_stop_price(order))
        {
            // Initial trigger/limit were compiled together. Preserve their
            // absolute difference even for a percentage trailing trigger.
            order.limit_price = Some(limit + after - before);
        }
    }
}

pub(crate) fn trailing_watermark(side: OrderSide, bar: &BarEvent, prev: Option<f64>) -> f64 {
    match side {
        OrderSide::Sell => prev.unwrap_or(bar.close).max(bar.close),
        OrderSide::Buy => prev.unwrap_or(bar.close).min(bar.close),
    }
}

fn segment_contains(start: f64, end: f64, price: f64) -> bool {
    let low = start.min(end);
    let high = start.max(end);
    low <= price && price <= high
}

fn smart_segment_rank(segment_idx: usize, start: f64, end: f64, price: f64) -> f64 {
    let span = (end - start).abs();
    let ratio = if span < f64::EPSILON {
        0.0
    } else {
        (price - start).abs() / span
    };
    segment_idx as f64 + ratio
}

pub(crate) fn calculate_commission(
    price: f64,
    size: f64,
    side: OrderSide,
    commission: CommissionModel,
    mult: f64,
) -> f64 {
    match commission {
        CommissionModel::Fixed(model) => model.amount,
        CommissionModel::FixedPerUnit(model) => model.amount * size.abs(),
        CommissionModel::Percent(model) => price * size.abs() * model.ratio * mult,
        CommissionModel::CNAStock(model) => {
            let notional = price * size.abs() * mult;
            let commission = (notional * model.commission_rate).max(model.min_commission);
            let transfer_fee = notional * model.transfer_fee_rate;
            let stamp_tax = if side == OrderSide::Sell {
                notional * model.stamp_tax_rate
            } else {
                0.0
            };
            commission + transfer_fee + stamp_tax
        }
    }
}

pub(crate) fn execution_precision(value: f64, options: &ExecutionOptions) -> f64 {
    if options.preserve_input_precision { value } else { round_precision(value) }
}

fn round_precision(value: f64) -> f64 {
    const SCALE: f64 = 1_000_000.0;
    (value * SCALE).round() / SCALE
}

pub(crate) fn signed_order_size(order: &OrderEvent) -> f64 {
    match order.side {
        OrderSide::Buy => order.size.abs(),
        OrderSide::Sell => -order.size.abs(),
    }
}

pub(crate) fn smart_order_priority(order: &OrderEvent) -> u8 {
    match order.order_type {
        OrderType::Stop => 0,
        OrderType::StopLimit => 1,
        // 跟踪止损与一般 Stop 同级对待（触发后按市价优先撮合）
        OrderType::StopTrail => 0,
        OrderType::StopTrailLimit => 1,
        OrderType::Market | OrderType::Close => 2,
        OrderType::Limit => 3,
    }
}

pub(crate) fn is_exit_fill(old_size: f64, fill_size: f64) -> bool {
    old_size.abs() > 1e-9 && old_size.signum() != fill_size.signum()
}

pub(crate) fn is_exit_order_for_position(old_size: f64, order: &OrderEvent) -> bool {
    old_size.abs() > 1e-9 && old_size.signum() != signed_order_size(order).signum()
}

#[cfg(test)]
mod bt_trailing_contracts {
    use super::*;

    #[test]
    fn bt_trailing_limit_keeps_original_delta_and_uses_completed_close() {
        for (side, initial_limit, close, want_trigger, want_limit) in [
            (OrderSide::Sell, 97.0, 110.0, 109.0, 107.0),
            (OrderSide::Buy, 103.0, 90.0, 91.0, 93.0),
        ] {
            let mut order = OrderEvent {
                order_id: 1,
                symbol: "DATA".into(),
                side,
                order_type: OrderType::StopTrailLimit,
                size: 1.0,
                limit_price: Some(initial_limit),
                stop_price: Some(100.0),
                created_ts: 0,
                trail_amount: Some(1.0),
                trail_percent: None,
                trail_watermark: Some(100.0),
                trail_triggered: false,
            };
            // Extreme is deliberately different from close, without triggering
            // the old stop. BT trails once from completed close, not high/low.
            let bar = BarEvent {
                ts: 1,
                symbol: "DATA".into(),
                open: 100.0,
                high: if side == OrderSide::Sell {
                    120.0
                } else {
                    100.5
                },
                low: if side == OrderSide::Buy { 80.0 } else { 99.5 },
                close,
                volume: 10.0,
            };
            advance_trailing_order(&mut order, &bar);
            assert_eq!(trailing_stop_price(&order), Some(want_trigger));
            assert_eq!(order.limit_price, Some(want_limit));
            order.trail_triggered = true;
            advance_trailing_order(
                &mut order,
                &BarEvent {
                    close: 200.0,
                    ..bar
                },
            );
            assert_eq!(order.limit_price, Some(want_limit));
        }
    }

    #[test]
    fn bt_percent_trailing_limit_keeps_price_delta_not_percent_delta() {
        let mut order = OrderEvent {
            order_id: 1,
            symbol: "DATA".into(),
            side: OrderSide::Sell,
            order_type: OrderType::StopTrailLimit,
            size: 1.0,
            limit_price: Some(88.0),
            stop_price: Some(100.0),
            created_ts: 0,
            trail_amount: None,
            trail_percent: Some(0.1),
            trail_watermark: Some(100.0),
            trail_triggered: false,
        };
        let bar = BarEvent {
            ts: 1,
            symbol: "DATA".into(),
            open: 100.0,
            high: 120.0,
            low: 99.0,
            close: 110.0,
            volume: 10.0,
        };
        advance_trailing_order(&mut order, &bar);
        assert!((trailing_stop_price(&order).unwrap() - 99.0).abs() < 1e-12);
        assert!((order.limit_price.unwrap() - 97.0).abs() < 1e-12);
    }
}
