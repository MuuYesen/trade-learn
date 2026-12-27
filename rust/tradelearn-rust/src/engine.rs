use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use crate::matching::{
    advance_trailing_order, calculate_commission, execution_precision, fill_from_raw_price, is_exit_fill, is_exit_order_for_position,
    match_order, match_order_smart, signed_order_size, smart_match_price, smart_order_priority,
};
use crate::types::*;

#[derive(Clone, Debug)]
pub struct EquityRecord {
    pub ts: Timestamp,
    pub cash: f64,
    pub value: f64,
}

#[derive(Clone, Debug)]
pub struct FillRecord {
    pub order_id: OrderId,
    pub ts: Timestamp,
    pub side: OrderSide,
    pub size: f64,
    pub price: f64,
    pub commission: f64,
    pub slippage: f64,
    pub pnl: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct LiquidationRecord {
    pub episode: u64,
    pub phase: &'static str,
    pub ts: Timestamp,
    pub symbol: Option<String>,
    pub order_id: Option<OrderId>,
    pub requested: f64,
    pub signed_size: f64,
    pub price: Option<f64>,
    pub commission: f64,
    pub before: (f64, f64),
    pub after: (f64, f64),
    pub level: f64,
    pub detail: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub(crate) struct SwapRecord {
    pub ts: Timestamp,
    pub first_day: i64,
    pub days: i64,
    pub symbol: String,
    pub size: f64,
    pub mark: f64,
    pub basis: &'static str,
    pub notional: f64,
    pub rate: f64,
    pub amount: f64,
}

#[derive(Clone, Debug, Default)]
pub struct BacktestResults {
    pub equity: Vec<EquityRecord>,
    pub fills: Vec<FillRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DeliveryInput {
    turn: u64,
    clock: Timestamp,
    source_ts: Timestamp,
    values: [u64; 10],
}

#[derive(Debug)]
pub struct BacktestEngine {
    // OHLCV data (columnar)
    timestamps: Vec<i64>,
    opens: Vec<f64>,
    highs: Vec<f64>,
    lows: Vec<f64>,
    closes: Vec<f64>,
    volumes: Vec<f64>,
    total_bars: usize,

    // Portfolio state
    portfolio: Portfolio,

    // Execution config
    options: ExecutionOptions,

    // Pending orders
    pending: Vec<OrderEvent>,
    next_order_id: OrderId,
    last_open_timestamps: HashMap<String, Timestamp>,
    active_delivery_inputs: HashMap<String, DeliveryInput>,
    last_delivery_inputs: HashMap<String, DeliveryInput>,
    open_clock: HashMap<String, Timestamp>,
    deadlines: HashMap<OrderId, (Timestamp, bool)>,
    oco_links: HashMap<OrderId, HashSet<OrderId>>,
    terminal_events: Vec<(OrderId, String)>,
    pending_cash: Vec<(u64, f64)>,
    applied_cash: Vec<(u64, String, f64, f64)>,
    last_cash_command: u64,
    cash_error: bool,
    submission_checks: HashMap<OrderId, f64>,
    market_close_references: HashMap<OrderId, (f64, Option<f64>)>,
    spreads: HashMap<String, (Vec<Timestamp>, Vec<f64>)>,
    initial_reserves: HashMap<OrderId, f64>,
    /// TWAP slices held until a bar strictly after the gate (independent of `trade_on_close`).
    slice_gates: HashMap<OrderId, Timestamp>,
    stopout: Option<f64>,
    liquidation_episode: u64,
    liquidating: bool,
    liquidations: Vec<LiquidationRecord>,
    swap_rates: Option<(f64, f64)>,
    swap_on_average_price: bool,
    swap_day: Option<i64>,
    swap_records: Vec<SwapRecord>,
    day_ticks: i64,
    filler_perc: Option<f64>,
    filler_steps: HashMap<String, f64>,
    bar_volume_used: HashMap<String, (Timestamp, f64)>,
    flat_commission_charged: HashSet<OrderId>,

    // Records
    results: BacktestResults,
}

impl BacktestEngine {
    pub fn new(
        timestamps: Vec<i64>,
        opens: Vec<f64>,
        highs: Vec<f64>,
        lows: Vec<f64>,
        closes: Vec<f64>,
        volumes: Vec<f64>,
        cash: f64,
        commission_ratio: f64,
        trade_on_close: bool,
        cheat_on_close: bool,
        cheat_on_open: bool,
        slip_perc: f64,
        slip_fixed: f64,
        slip_match: bool,
        slip_limit: bool,
        slip_out: bool,
        mult: f64,
        margin: f64,
        smart_matching: bool,
        cn_a_stock_commission: bool,
        cn_commission_rate: f64,
        cn_min_commission: f64,
        cn_stamp_tax_rate: f64,
        cn_transfer_fee_rate: f64,
    ) -> Self {
        let total_bars = timestamps.len();
        let commission = if cn_a_stock_commission {
            CommissionModel::CNAStock(CNAStockCommission {
                commission_rate: cn_commission_rate,
                min_commission: cn_min_commission,
                stamp_tax_rate: cn_stamp_tax_rate,
                transfer_fee_rate: cn_transfer_fee_rate,
            })
        } else {
            CommissionModel::Percent(PercentCommission {
                ratio: commission_ratio,
            })
        };
        Self {
            timestamps,
            opens,
            highs,
            lows,
            closes,
            volumes,
            total_bars,
            portfolio: Portfolio::new(cash),
            options: ExecutionOptions {
                preserve_input_precision: false,
                trade_on_close,
                smart_matching,
                cheat_on_close,
                cheat_on_open,
                slip_perc,
                slip_fixed,
                slip_match,
                slip_limit,
                slip_out,
                slippage: SlippageModel::Fixed(FixedSlippage { amount: 0.0 }),
                commission,
                mult,
                margin,
            },
            pending: Vec::new(),
            next_order_id: 1,
            last_open_timestamps: HashMap::new(),
            active_delivery_inputs: HashMap::new(),
            last_delivery_inputs: HashMap::new(),
            open_clock: HashMap::new(),
            deadlines: HashMap::new(),
            oco_links: HashMap::new(),
            terminal_events: Vec::new(),
            pending_cash: Vec::new(),
            applied_cash: Vec::new(),
            last_cash_command: 0,
            cash_error: false,
            submission_checks: HashMap::new(),
            market_close_references: HashMap::new(),
            spreads: HashMap::new(),
            initial_reserves: HashMap::new(),
            slice_gates: HashMap::new(),
            stopout: None,
            liquidation_episode: 0,
            liquidating: false,
            liquidations: Vec::new(),
            swap_rates: None,
            swap_on_average_price: false,
            swap_day: None,
            swap_records: Vec::new(),
            day_ticks: 86_400,
            filler_perc: None,
            filler_steps: HashMap::new(),
            bar_volume_used: HashMap::new(),
            flat_commission_charged: HashSet::new(),
            results: BacktestResults::default(),
        }
    }

    pub fn total_bars(&self) -> usize {
        self.total_bars
    }

    fn bar_at(&self, cursor: usize) -> BarEvent {
        BarEvent {
            ts: self.timestamps[cursor],
            symbol: "data0".to_string(),
            open: self.opens[cursor],
            high: self.highs[cursor],
            low: self.lows[cursor],
            close: self.closes[cursor],
            volume: self.volumes[cursor],
        }
    }

    /// Process pending orders against the bar at `cursor`.
    /// Returns list of fills that occurred.
    pub fn step(&mut self, cursor: usize) -> Vec<FillRecord> {
        let bar = self.bar_at(cursor);
        self.run_single_bar(&bar, self.options.trade_on_close, true)
    }

    pub fn step_close(&mut self, cursor: usize) -> Vec<FillRecord> {
        let bar = self.bar_at(cursor);
        let mut options = self.options;
        options.trade_on_close = true;
        let mut fills = self.match_all_pending_internal(&bar, &options);
        if self.portfolio.margin_model.is_some() {
            self.portfolio.mark_to_market(std::slice::from_ref(&bar), self.options.mult);
            fills.extend(self.liquidate(std::slice::from_ref(&bar), bar.ts));
            self.record_equity(bar.ts);
        }
        fills
    }

    pub fn step_open(&mut self, cursor: usize) -> Vec<FillRecord> {
        let bar = self.bar_at(cursor);
        self.run_single_bar(&bar, false, self.portfolio.margin_model.is_some())
    }

    fn run_single_bar(&mut self, bar: &BarEvent, trade_on_close: bool, record_equity: bool) -> Vec<FillRecord> {
        let mut options = self.options;
        options.trade_on_close = trade_on_close;
        self.last_open_timestamps.insert(bar.symbol.clone(), bar.ts);
        self.accrue_swap(bar.ts);
        self.check_submissions();
        let mut fills = self.match_all_pending_internal(bar, &options);
        self.apply_pending_cash();
        self.portfolio.mark_to_market(std::slice::from_ref(bar), self.options.mult);
        fills.extend(self.liquidate(std::slice::from_ref(bar), bar.ts));
        if record_equity {
            self.record_equity(bar.ts);
        }
        fills
    }

    pub(crate) fn configure_margin(
        &mut self,
        model: MarginModel,
        fixed_commission: Option<f64>,
        stopout: Option<f64>,
    ) -> Result<(), String> {
        if !model.initial.is_finite() || !model.maintenance.is_finite()
            || model.initial <= 0.0 || model.maintenance <= 0.0
            || model.maintenance > model.initial || (!model.fixed && model.initial > 1.0)
            || !model.leverage.is_finite() || model.leverage < 1.0
            || stopout.is_some_and(|value| !value.is_finite() || value <= 0.0)
            || fixed_commission.is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err("invalid historical margin configuration".into());
        }
        self.portfolio.margin_model = Some(model);
        if let Some(amount) = fixed_commission {
            self.options.commission = CommissionModel::FixedPerUnit(FixedCommission { amount });
        }
        self.stopout = stopout;
        Ok(())
    }

    /// Daily financing on open positions, for margin and cash accounts alike.
    pub(crate) fn configure_swap(
        &mut self, rates: (f64, f64), on_average_price: bool, nanos: bool,
    ) -> Result<(), String> {
        if !rates.0.is_finite() || !rates.1.is_finite() {
            return Err("invalid swap rates".into());
        }
        self.swap_rates = Some(rates);
        self.swap_on_average_price = on_average_price;
        self.day_ticks = if nanos { 86_400_000_000_000 } else { 86_400 };
        Ok(())
    }

    /// Backtrader `FixedBarPerc`: every symbol's bar can execute at most `perc`% of its volume,
    /// shared by all orders (and stop-out fills) of that bar, in whole units or `size_increment`s.
    pub(crate) fn configure_filler(&mut self, perc: f64, steps: HashMap<String, f64>) -> Result<(), String> {
        if !perc.is_finite() || !(0.0..=100.0).contains(&perc)
            || steps.values().any(|step| !step.is_finite() || *step <= 0.0)
        {
            return Err("invalid bar volume filler".into());
        }
        self.filler_perc = Some(perc);
        self.filler_steps = steps;
        Ok(())
    }

    /// Volume this bar can still execute; `None` when no filler is configured.
    fn bar_volume_available(&self, bar: &BarEvent) -> Option<f64> {
        let perc = self.filler_perc?;
        let step = self.filler_steps.get(&bar.symbol).copied().unwrap_or(1.0);
        let capacity = if bar.volume.is_finite() && bar.volume > 0.0 {
            ((bar.volume * perc / 100.0 / step) + 1e-9).floor() * step
        } else {
            0.0
        };
        let used = self.bar_volume_used.get(&bar.symbol)
            .filter(|(ts, _)| *ts == bar.ts).map_or(0.0, |(_, used)| *used);
        Some((capacity - used).max(0.0))
    }

    /// Cut a match to the bar's remaining volume. `None` means no volume is left this bar;
    /// the second value is the order's unfilled remainder, which stays pending unchanged.
    fn clip_fill(
        &self, order: &OrderEvent, mut fill: FillEvent, bar: &BarEvent, options: &ExecutionOptions,
    ) -> Option<(FillEvent, Option<OrderEvent>)> {
        let Some(available) = self.bar_volume_available(bar) else { return Some((fill, None)) };
        let mut rest = None;
        if available <= 1e-12 {
            return None;
        }
        if fill.size.abs() > available + 1e-12 {
            fill.size = fill.size.signum() * available;
            fill.commission = execution_precision(
                calculate_commission(fill.price, fill.size, order.side, options.commission, options.mult),
                options,
            );
            let mut remainder = order.clone();
            remainder.size = order.size - available;
            rest = Some(remainder);
        }
        if matches!(options.commission, CommissionModel::Fixed(_))
            && self.flat_commission_charged.contains(&order.order_id)
        {
            fill.commission = 0.0;
        }
        Some((fill, rest))
    }

    /// Charge the executed volume to the bar and keep flat per-order commission single.
    fn settle_volume(&mut self, bar: &BarEvent, order_id: OrderId, size: f64) {
        if self.filler_perc.is_none() {
            return;
        }
        let entry = self.bar_volume_used.entry(bar.symbol.clone()).or_insert((bar.ts, 0.0));
        if entry.0 != bar.ts {
            *entry = (bar.ts, 0.0);
        }
        entry.1 += size;
        self.flat_commission_charged.insert(order_id);
    }

    /// Re-reserve initial margin for the part of a partially filled order that stays pending.
    fn keep_remainder(
        &mut self, rest: OrderEvent, reserve: Option<f64>, whole: f64, remaining: &mut Vec<OrderEvent>,
    ) {
        if let Some(reserve) = reserve {
            self.initial_reserves.insert(rest.order_id, reserve * rest.size / whole);
        }
        remaining.push(rest);
    }

    /// Backtrader `shortcash=False` for cash accounts.
    pub(crate) fn configure_short_cash(&mut self, proceeds_are_cash: bool) {
        self.portfolio.hold_short_collateral = !proceeds_are_cash;
    }

    pub(crate) fn account_margins(&self) -> (f64, f64, f64) {
        (self.portfolio.cash(), self.initial_reserves.values().sum(),
         self.portfolio.maintenance_margin(self.options.mult))
    }

    pub(crate) fn drain_liquidations(&mut self) -> Vec<LiquidationRecord> {
        std::mem::take(&mut self.liquidations)
    }

    pub(crate) fn drain_swap(&mut self) -> Vec<SwapRecord> {
        std::mem::take(&mut self.swap_records)
    }

    fn accrue_swap(&mut self, ts: Timestamp) {
        let Some((long, short)) = self.swap_rates else { return };
        let day = ts.div_euclid(self.day_ticks);
        let Some(previous) = self.swap_day else {
            self.swap_day = Some(day);
            return;
        };
        if day <= previous {
            return;
        }
        let days = day - previous;
        let mut change = 0.0;
        let mut records = Vec::new();
        for position in self.portfolio.open_positions() {
            let rate = if position.size > 0.0 { long } else { short };
            // Backtrader's interest is `days * price * abs(size) * rate` on the average entry price.
            let (basis, price, mult) = if self.swap_on_average_price {
                ("avg_price", position.avg_price, 1.0)
            } else {
                ("mark", position.mark_price, self.options.mult)
            };
            let notional = position.size.abs() * price * mult;
            let amount = notional * rate * days as f64;
            change += amount;
            records.push(SwapRecord {
                ts, first_day: previous + 1, days, symbol: position.symbol.clone(),
                size: position.size, mark: position.mark_price, basis, notional, rate, amount,
            });
        }
        let balance = self.portfolio.cash() + change;
        if !balance.is_finite() {
            self.cash_error = true;
            return;
        }
        self.portfolio.set_cash(balance);
        self.swap_day = Some(day);
        self.swap_records.extend(records);
    }

    fn margin_level(&self) -> (f64, f64) {
        (self.get_equity(), self.portfolio.maintenance_margin(self.options.mult))
    }

    fn record_equity(&mut self, ts: Timestamp) {
        let record = EquityRecord { ts, cash: self.get_cash(), value: self.get_equity() };
        if self.portfolio.margin_model.is_some()
            && self.results.equity.last().is_some_and(|last| last.ts == ts)
        {
            *self.results.equity.last_mut().unwrap() = record;
        } else {
            self.results.equity.push(record);
        }
    }

    fn liquidate(&mut self, bars: &[BarEvent], ts: Timestamp) -> Vec<FillRecord> {
        let Some(level) = self.stopout else { return Vec::new() };
        let mut before = self.margin_level();
        if !self.liquidating {
            if before.1 == 0.0 || before.0 >= level * before.1 {
                return Vec::new();
            }
            self.liquidating = true;
            self.liquidation_episode += 1;
            self.liquidations.push(LiquidationRecord {
                episode: self.liquidation_episode, phase: "triggered", ts, symbol: None,
                order_id: None, requested: 0.0, signed_size: 0.0, price: None, commission: 0.0,
                before, after: before, level, detail: None,
            });
            let ids: Vec<_> = self.pending.iter().map(|order| order.order_id).collect();
            for id in ids {
                self.remove_order(id);
                self.terminal_events.push((id, "canceled".into()));
            }
        }

        let mut ranks: Vec<_> = self.portfolio.open_positions().map(|position| {
            (position.unrealized_pnl, position.symbol.clone(), position.size)
        }).collect();
        ranks.sort_by(|left, right| left.0.total_cmp(&right.0).then(left.1.cmp(&right.1)));
        let mut fills = Vec::new();
        for (_, symbol, size) in ranks {
            if before.1 == 0.0 || before.0 >= level * before.1 {
                break;
            }
            let mut record = LiquidationRecord {
                episode: self.liquidation_episode, phase: "deferred", ts,
                symbol: Some(symbol.clone()), order_id: None, requested: size.abs(),
                signed_size: 0.0, price: None, commission: 0.0, before, after: before,
                level, detail: Some("no_fresh_tradable_bar"),
            };
            let bar = bars.iter().find(|bar| bar.symbol == symbol && bar.volume > 0.0);
            if let Some(bar) = bar {
                let side = if size > 0.0 { OrderSide::Sell } else { OrderSide::Buy };
                let id = self.submit_order(symbol, side, OrderType::Close, size.abs(), None, None, None, None);
                let order = self.pending.pop().expect("new liquidation order");
                let (pricing, options) = self.order_pricing(&order, bar, &self.options);
                let matched = match_order(&order, &pricing, &options)
                    .and_then(|fill| self.clip_fill(&order, fill, bar, &options).map(|(fill, _)| fill));
                if self.filler_perc.is_some() && matched.is_none() {
                    record.detail = Some("bar_volume_exhausted");
                }
                if let Some(fill) = matched {
                    record.phase = "filled";
                    record.detail = None;
                    record.order_id = Some(id);
                    record.signed_size = fill.size;
                    record.price = Some(fill.price);
                    record.commission = fill.commission;
                    let taken = fill.size.abs();
                    fills.push(self.commit_fill(fill, side));
                    self.settle_volume(bar, id, taken);
                    self.portfolio.mark_to_market(std::slice::from_ref(bar), self.options.mult);
                    record.after = self.margin_level();
                }
            }
            let deferred = record.phase == "deferred";
            before = record.after;
            self.liquidations.push(record);
            if deferred {
                break;
            }
        }
        if before.1 == 0.0 || before.0 >= level * before.1 {
            self.liquidating = false;
            self.liquidations.push(LiquidationRecord {
                episode: self.liquidation_episode, phase: "resolved", ts, symbol: None,
                order_id: None, requested: 0.0, signed_size: 0.0, price: None, commission: 0.0,
                before, after: before, level,
                detail: if before.0 < 0.0 { Some("negative_balance") } else { None },
            });
        }
        fills
    }

    fn commit_fill(&mut self, fill: FillEvent, side: OrderSide) -> FillRecord {
        let (old_size, old_price) = self.get_position_for_symbol(&fill.symbol);
        let pnl = realized_pnl(old_size, old_price, fill.size, fill.price, self.options.mult);
        self.portfolio.apply_fill(&fill, self.options.mult);
        self.initial_reserves.remove(&fill.order_id);
        let record = FillRecord {
            order_id: fill.order_id, ts: fill.ts, side, size: fill.size, price: fill.price,
            commission: fill.commission, slippage: fill.slippage, pnl,
        };
        self.results.fills.push(record.clone());
        record
    }

    pub(crate) fn configure_spreads(
        &mut self,
        profiles: Vec<(String, Vec<Timestamp>, Vec<f64>)>,
    ) -> Result<(), String> {
        let mut spreads = HashMap::new();
        for (symbol, times, values) in profiles {
            if times.len() != values.len()
                || times.windows(2).any(|pair| pair[0] >= pair[1])
                || values.iter().any(|value| !value.is_finite() || *value < 0.0)
                || spreads.insert(symbol, (times, values)).is_some()
            {
                return Err("invalid or duplicate spread profile".into());
            }
        }
        self.spreads = spreads;
        Ok(())
    }

    fn spread_at(&self, symbol: &str, ts: Timestamp) -> Option<f64> {
        let (times, values) = self.spreads.get(symbol)?;
        let index = times.binary_search(&ts).ok()?;
        Some(values[index])
    }

    fn order_pricing<'a>(
        &self,
        order: &OrderEvent,
        bar: &'a BarEvent,
        options: &ExecutionOptions,
    ) -> (Cow<'a, BarEvent>, ExecutionOptions) {
        let mut options = *options;
        let close_reference = self.market_close_references.get(&order.order_id).copied();
        let spread = match close_reference {
            Some((_, spread)) => spread,
            None => self.spread_at(&bar.symbol, bar.ts),
        };
        if close_reference.is_none() && spread.is_none() {
            return (Cow::Borrowed(bar), options);
        }
        let mut priced = bar.clone();
        if let Some((close, _)) = close_reference {
            priced.close = close;
            options.trade_on_close = true;
        }
        if let Some(spread) = spread {
            let offset = if order.side == OrderSide::Buy { spread / 2.0 } else { -spread / 2.0 };
            priced.open += offset;
            priced.high += offset;
            priced.low += offset;
            priced.close += offset;
            if order.order_type == OrderType::Market {
                options.trade_on_close = true;
            }
        }
        (Cow::Owned(priced), options)
    }

    fn match_all_pending_internal(
        &mut self,
        bar: &BarEvent,
        options: &ExecutionOptions,
    ) -> Vec<FillRecord> {
        let mut fills = Vec::new();
        let mut remaining = Vec::new();
        let current_pending = std::mem::take(&mut self.pending);

        if options.smart_matching {
            return self.match_all_pending_smart(bar, options, current_pending);
        }

        let mut excluded = HashSet::new();
        for order in current_pending {
            if excluded.contains(&order.order_id) {
                continue;
            }
            if order.symbol != bar.symbol {
                remaining.push(order);
                continue;
            }
            if self.expire_order(&order, bar.ts, &mut excluded) {
                continue;
            }
            if options.trade_on_close && order.order_type != OrderType::Market {
                remaining.push(order);
                continue;
            }
            if self.slice_held(&order, bar.ts) || !Self::market_eligible(&order, bar, options) {
                remaining.push(order);
                continue;
            }
            // 跟踪止损单：先用「上一根 bar 的水位」参与撮合判定，
            // 避免同一根 bar 先拿 high 抬水位、再用自己的 low 触发（bar 内前视）。
            let (pricing, pricing_options) = self.order_pricing(&order, bar, options);
            let matched = match_order(&order, &pricing, &pricing_options);
            if let Some(fill_event) = matched {
                let Some((fill_event, rest)) = self.clip_fill(&order, fill_event, bar, options) else {
                    remaining.push(order);
                    continue;
                };
                if !self.can_apply_fill(&fill_event, options.mult) {
                    self.initial_reserves.remove(&order.order_id);
                    self.terminal_events.push((order.order_id, "margin".into()));
                    continue;
                }
                let reserve = self.initial_reserves.get(&order.order_id).copied();
                let taken = fill_event.size.abs();
                fills.push(self.commit_fill(fill_event, order.side));
                self.settle_volume(bar, order.order_id, taken);
                excluded.extend(self.cancel_oco(order.order_id));
                if let Some(rest) = rest {
                    self.keep_remainder(rest, reserve, order.size, &mut remaining);
                }
            } else {
                // 未成交的跟踪单：用当前 bar 极值推进水位后回写，供下一根 bar 使用。
                let mut carried = order;
                if carried.order_type.is_unconditional() {
                    self.terminal_events
                        .push((carried.order_id, "rejected".into()));
                    continue;
                }
                advance_trailing_order(&mut carried, &pricing);
                remaining.push(carried);
            }
        }
        remaining.retain(|order| !excluded.contains(&order.order_id));
        self.pending = remaining;
        self.release_inactive_reserves();
        fills
    }

    fn match_all_pending_smart(
        &mut self,
        bar: &BarEvent,
        options: &ExecutionOptions,
        current_pending: Vec<OrderEvent>,
    ) -> Vec<FillRecord> {
        let mut fills = Vec::new();
        let mut candidates = Vec::new();

        let mut current_pending = current_pending;
        let mut expired = HashSet::new();
        for order in &current_pending {
            if order.symbol == bar.symbol {
                self.expire_order(order, bar.ts, &mut expired);
            }
        }
        current_pending.retain(|order| !expired.contains(&order.order_id));
        for (idx, order) in current_pending.iter().enumerate() {
            if order.symbol != bar.symbol
                || self.slice_held(order, bar.ts)
                || !Self::market_eligible(order, bar, options)
                || (options.trade_on_close && order.order_type != OrderType::Market)
            {
                continue;
            }
            let (pricing, pricing_options) = self.order_pricing(order, bar, options);
            if let Some((rank, raw_price)) = smart_match_price(order, &pricing, &pricing_options) {
                if let Some(fill_event) = fill_from_raw_price(order, raw_price, &pricing, &pricing_options) {
                    candidates.push((rank, smart_order_priority(order), idx, fill_event));
                }
            }
        }
        candidates.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(&b.2))
        });

        let mut filled = HashSet::new();
        let mut canceled = HashSet::new();
        let mut partial: HashMap<usize, OrderEvent> = HashMap::new();
        for (_, _, idx, fill_event) in candidates {
            if filled.contains(&idx) || canceled.contains(&idx) {
                continue;
            }
            let order = &current_pending[idx];
            let Some((fill_event, rest)) = self.clip_fill(order, fill_event, bar, options) else {
                continue;
            };
            if !self.can_apply_fill(&fill_event, options.mult) {
                self.initial_reserves.remove(&order.order_id);
                self.terminal_events.push((order.order_id, "margin".into()));
                filled.insert(idx);
                continue;
            }
            let old_size = self.get_position_for_symbol(&order.symbol).0;
            let fill_size = fill_event.size;
            let reserve = self.initial_reserves.get(&order.order_id).copied();
            let taken = fill_event.size.abs();
            fills.push(self.commit_fill(fill_event, order.side));
            self.settle_volume(bar, order.order_id, taken);
            filled.insert(idx);
            if let Some(rest) = rest {
                let mut carried = Vec::new();
                self.keep_remainder(rest, reserve, order.size, &mut carried);
                partial.extend(carried.into_iter().map(|rest| (idx, rest)));
            }

            let siblings = self.cancel_oco(order.order_id);
            // Preserve the existing smart-mode protective-exit behavior. Explicit
            // OCO additionally works in exact mode and across symbols.
            let new_size = self
                .portfolio
                .position(&order.symbol)
                .map(|p| p.size)
                .unwrap_or(0.0);
            if is_exit_fill(old_size, fill_size) && new_size.abs() < 1e-9 {
                for (other_idx, other) in current_pending.iter().enumerate() {
                    if other_idx != idx
                        && !filled.contains(&other_idx)
                        && !canceled.contains(&other_idx)
                        && other.symbol == order.symbol
                        && other.side == order.side
                        && is_exit_order_for_position(old_size, other)
                    {
                        canceled.insert(other_idx);
                        if !siblings.contains(&other.order_id) {
                            self.terminal_events
                                .push((other.order_id, "canceled".into()));
                        }
                    }
                }
            }
            for (other_idx, other) in current_pending.iter().enumerate() {
                if siblings.contains(&other.order_id) {
                    canceled.insert(other_idx);
                }
            }
        }

        self.pending = current_pending
            .into_iter()
            .enumerate()
            .filter_map(|(idx, mut order)| {
                if let Some(rest) = partial.remove(&idx) {
                    if !canceled.contains(&idx) {
                        return Some(rest);
                    }
                }
                if filled.contains(&idx) || canceled.contains(&idx) {
                    None
                } else {
                    if order.symbol == bar.symbol && !options.trade_on_close {
                        if self.slice_held(&order, bar.ts) || !Self::market_eligible(&order, bar, options) {
                            return Some(order);
                        }
                        if order.order_type.is_unconditional() {
                            self.terminal_events
                                .push((order.order_id, "rejected".into()));
                            return None;
                        }
                        let (pricing, _) = self.order_pricing(&order, bar, options);
                        advance_trailing_order(&mut order, &pricing);
                    }
                    Some(order)
                }
            })
            .collect();
        self.release_inactive_reserves();
        fills
    }

    fn can_apply_fill(&self, fill: &FillEvent, mult: f64) -> bool {
        if self.portfolio.margin_model.is_none() {
            return self.portfolio.can_apply_fill(fill, mult);
        }
        let closing = self.portfolio.closing_quantity(&fill.symbol, fill.size);
        if self.liquidating && closing < fill.size.abs() {
            return false;
        }
        let reserved = self.initial_reserves.iter()
            .filter(|(id, _)| **id != fill.order_id)
            .map(|(_, value)| *value)
            .sum();
        self.portfolio.can_apply_margin_fill(fill, mult, reserved)
    }

    pub fn step_open_bars(&mut self, bars: Vec<BarEvent>) -> Vec<FillRecord> {
        self.step_bars_with_trade_on_close(bars, false)
    }

    pub fn step_close_bars(&mut self, bars: Vec<BarEvent>) -> Vec<FillRecord> {
        self.step_bars_with_trade_on_close(bars, true)
    }

    fn step_bars_with_trade_on_close(
        &mut self,
        bars: Vec<BarEvent>,
        trade_on_close: bool,
    ) -> Vec<FillRecord> {
        self.step_bars_with_quotes(bars, &[], trade_on_close)
    }

    // BT feeds expose execution ticks separately from the current valuation
    // bar, notably on EOF delivery. Both still use this one matching cycle.
    /// Private delivery metadata for BT replay. Quotes retain their source
    /// timestamp; date-gated admission/expiry uses the visible BT date instead.
    /// Each turn is scoped to one native symbol and must be immutable on replay.
    pub fn step_bars_with_quote_views(
        &mut self,
        bars: Vec<BarEvent>,
        quotes: &[BarEvent],
        views: &HashMap<String, (u64, Timestamp)>,
        trade_on_close: bool,
    ) -> Result<Vec<FillRecord>, String> {
        if views.is_empty() {
            return Ok(self.step_bars_with_quotes(bars, quotes, trade_on_close));
        }
        let symbols: HashSet<&str> = bars.iter().map(|bar| bar.symbol.as_str()).collect();
        if symbols.len() != bars.len() || views.keys().any(|key| !symbols.contains(key.as_str())) {
            return Err("delivery view has a foreign or duplicate symbol".into());
        }
        let mut inputs = HashMap::new();
        let mut fresh = false;
        for bar in &bars {
            let quote = quotes.iter().find(|quote| quote.symbol == bar.symbol && quote.ts == bar.ts)
                .ok_or_else(|| "delivery view requires its original execution quote".to_string())?;
            if ![quote.open, quote.high, quote.low, quote.close].iter().all(|value| value.is_finite()) {
                return Err("delivery execution quote must be finite".into());
            }
            if let Some(&(turn, clock)) = views.get(&bar.symbol) {
                if turn == 0 { return Err("delivery turn must be positive".into()); }
                let input = DeliveryInput { turn, clock, source_ts: bar.ts, values: [
                    bar.open, bar.high, bar.low, bar.close, bar.volume,
                    quote.open, quote.high, quote.low, quote.close, quote.volume,
                ].map(f64::to_bits) };
                let prior = self.last_delivery_inputs.get(&bar.symbol);
                if let Some(prior) = prior {
                    if turn < prior.turn || (turn == prior.turn && &input != prior) {
                        return Err("delivery turn is stale or conflicts with its frozen input".into());
                    }
                }
                if trade_on_close && prior != Some(&input) {
                    return Err("delivery close requires the same admitted open turn".into());
                }
                fresh |= prior != Some(&input);
                inputs.insert(bar.symbol.clone(), input);
            } else {
                fresh |= self.last_open_timestamps.get(&bar.symbol) != Some(&bar.ts);
            }
        }
        // An exact repeated delivery is not another account valuation/cash turn.
        if !trade_on_close && !fresh { return Ok(Vec::new()); }
        self.active_delivery_inputs = inputs;
        let result = self.step_bars_with_quotes(bars, quotes, trade_on_close);
        self.active_delivery_inputs.clear();
        Ok(result)
    }

    pub fn step_bars_with_quotes(
        &mut self,
        bars: Vec<BarEvent>,
        quotes: &[BarEvent],
        trade_on_close: bool,
    ) -> Vec<FillRecord> {
        let mut options = self.options;
        options.trade_on_close = trade_on_close;
        let clock = bars.first().map(|bar| bar.ts);
        // Validity follows the primary runtime clock even when a target feed
        // has no new bar. Expire all intents before matching or OCO resolution.
        if let Some(ts) = clock {
            let mut pending = std::mem::take(&mut self.pending);
            let mut expired = HashSet::new();
            for order in &pending {
                let target_clock = self.deadlines.get(&order.order_id).is_some_and(|(_, target)| *target);
                if !target_clock {
                    self.expire_order(order, ts, &mut expired);
                }
            }
            pending.retain(|order| !expired.contains(&order.order_id));
            self.pending = pending;
        }
        let matching_bars: Vec<BarEvent> = bars
            .iter()
            .filter(|bar| {
                if trade_on_close {
                    return self.open_clock.get(&bar.symbol).copied() == clock;
                }
                if let Some(input) = self.active_delivery_inputs.get(&bar.symbol).cloned() {
                    if self.last_delivery_inputs.get(&bar.symbol) == Some(&input) { return false; }
                    self.last_delivery_inputs.insert(bar.symbol.clone(), input);
                } else if self.last_open_timestamps.get(&bar.symbol) == Some(&bar.ts) {
                    return false;
                }
                self.last_open_timestamps.insert(bar.symbol.clone(), bar.ts);
                if let Some(clock) = clock {
                    self.open_clock.insert(bar.symbol.clone(), clock);
                }
                true
            })
            .map(|bar| {
                quotes
                    .iter()
                    .find(|quote| quote.symbol == bar.symbol && quote.ts == bar.ts)
                    .unwrap_or(bar)
                    .clone()
            })
            .collect();
        if !trade_on_close {
            if let Some(ts) = clock {
                self.accrue_swap(ts);
            }
            self.check_submissions();
        }
        let mut all_fills = self.match_all_pending_against_bars(&matching_bars, &options);
        if !trade_on_close { self.apply_pending_cash(); }
        self.portfolio.mark_to_market(&bars, self.options.mult);
        if let Some(ts) = clock {
            all_fills.extend(self.liquidate(&matching_bars, ts));
            self.record_equity(ts);
        }
        all_fills
    }

    fn match_all_pending_against_bars(
        &mut self,
        bars: &[BarEvent],
        options: &ExecutionOptions,
    ) -> Vec<FillRecord> {
        let mut fills = Vec::new();
        let mut remaining = Vec::new();
        let bars_by_symbol: HashMap<&str, &BarEvent> =
            bars.iter().map(|bar| (bar.symbol.as_str(), bar)).collect();
        let current_pending = std::mem::take(&mut self.pending);

        let mut excluded = HashSet::new();
        let mut current_pending = current_pending;
        if options.smart_matching {
            for order in &current_pending {
                if let Some(bar) = bars_by_symbol.get(order.symbol.as_str()) {
                    let clock = self.active_delivery_inputs.get(&bar.symbol)
                        .map_or(bar.ts, |input| input.clock);
                    self.expire_order(order, clock, &mut excluded);
                }
            }
            current_pending.sort_by(|a, b| {
                let rank = |o: &OrderEvent| {
                    bars_by_symbol
                        .get(o.symbol.as_str())
                        .and_then(|bar| {
                            let (pricing, pricing_options) = self.order_pricing(o, bar, options);
                            smart_match_price(o, &pricing, &pricing_options)
                        })
                        .map(|(rank, _)| rank)
                        .unwrap_or(f64::INFINITY)
                };
                rank(a)
                    .partial_cmp(&rank(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(smart_order_priority(a).cmp(&smart_order_priority(b)))
            });
        }
        for order in current_pending {
            if excluded.contains(&order.order_id) {
                continue;
            }
            let Some(bar) = bars_by_symbol.get(order.symbol.as_str()) else {
                remaining.push(order);
                continue;
            };
            let admission_clock = self.active_delivery_inputs.get(&bar.symbol).map(|input| input.clock).unwrap_or(bar.ts);
            if self.expire_order(&order, admission_clock, &mut excluded) {
                continue;
            }
            if options.trade_on_close && order.order_type != OrderType::Market {
                remaining.push(order);
                continue;
            }
            let captured_close=self.market_close_references.get(&order.order_id).copied();
            if self.slice_held(&order, admission_clock)
                || (captured_close.is_none() && !Self::market_eligible_at(&order, admission_clock, options))
            {
                remaining.push(order);
                continue;
            }
            // 跟踪止损单：先用「上一根 bar 的水位」参与撮合判定，未成交再推进水位，
            // 避免同一根 bar 用自身极值制造 bar 内前视。
            // BT COC captures the creating logical bar's close, which may
            // differ from the raw quote being delivered during replay.
            // This per-order price reference never replaces the source quote.
            let (pricing, pricing_options) = self.order_pricing(&order, bar, options);
            let matched = if pricing_options.smart_matching {
                match_order_smart(&order, &pricing, &pricing_options)
            } else {
                match_order(&order, &pricing, &pricing_options)
            };
            if let Some(fill_event) = matched {
                let Some((fill_event, rest)) = self.clip_fill(&order, fill_event, bar, options) else {
                    remaining.push(order);
                    continue;
                };
                if !self.can_apply_fill(&fill_event, options.mult) {
                    self.initial_reserves.remove(&order.order_id);
                    self.terminal_events.push((order.order_id, "margin".into()));
                    continue;
                }
                let reserve = self.initial_reserves.get(&order.order_id).copied();
                let taken = fill_event.size.abs();
                fills.push(self.commit_fill(fill_event, order.side));
                self.settle_volume(bar, order.order_id, taken);
                excluded.extend(self.cancel_oco(order.order_id));
                if let Some(rest) = rest {
                    self.keep_remainder(rest, reserve, order.size, &mut remaining);
                }
            } else {
                // 未成交的跟踪单：用当前 bar 极值推进水位后回写，供下一根 bar 使用。
                let mut carried = order;
                if carried.order_type.is_unconditional() {
                    self.terminal_events
                        .push((carried.order_id, "rejected".into()));
                    continue;
                }
                advance_trailing_order(&mut carried, &pricing);
                remaining.push(carried);
            }
        }
        remaining.retain(|order| !excluded.contains(&order.order_id));
        self.pending = remaining;
        self.release_inactive_reserves();
        self.market_close_references.retain(|id,_|self.pending.iter().any(|order|order.order_id==*id));
        fills
    }

    /// Submit a new order (called from Python's strategy.buy()/sell()).
    pub fn submit_order(
        &mut self,
        symbol: String,
        side: OrderSide,
        order_type: OrderType,
        size: f64,
        limit_price: Option<f64>,
        stop_price: Option<f64>,
        trail_amount: Option<f64>,
        trail_percent: Option<f64>,
    ) -> OrderId {
        let order_id = self.next_order_id;
        self.next_order_id += 1;
        self.pending.push(OrderEvent {
            order_id,
            symbol,
            side,
            order_type,
            size: size.abs(),
            limit_price,
            stop_price,
            // Unconfigured (Lite/native direct) orders have no BT date gate.
            created_ts: i64::MIN,
            trail_amount,
            trail_percent,
            trail_watermark: stop_price,
            trail_triggered: false,
        });
        order_id
    }

    pub fn configure_market_close_reference(&mut self, order_id: OrderId, price: f64) -> Result<(), String> {
        if !price.is_finite() { return Err("market close reference must be finite".into()); }
        let order = self.pending.iter()
            .find(|order| order.order_id == order_id && order.order_type == OrderType::Market)
            .ok_or("market close reference requires a pending market order")?;
        let spread = self.last_open_timestamps.get(&order.symbol)
            .and_then(|ts| self.spread_at(&order.symbol, *ts));
        self.market_close_references.insert(order_id, (price, spread));
        Ok(())
    }

    pub(crate) fn configure_slippage(&mut self, model: SlippageModel) {
        self.options.slippage = model;
    }

    pub fn configure_bt_precision(&mut self, preserve: bool) {
        // Selected by the existing private broker command boundary, not a new
        // Engine user option. Legacy Lite/native direct callers keep their policy.
        self.options.preserve_input_precision = preserve;
    }

    pub fn configure_market_eligibility(&mut self, order_id: OrderId, after: Timestamp) {
        if let Some(order) = self
            .pending
            .iter_mut()
            .find(|order| order.order_id == order_id)
        {
            if order.order_type.is_unconditional() {
                // Upper raw-tick boundary of BT's public creation date. Actual
                // submission clocks remain in the Python/raw event facts.
                order.created_ts = after;
            }
        }
    }

    /// Hold a pending Market slice until a bar strictly later than `after`. Unlike
    /// `configure_market_eligibility` this also binds under `trade_on_close`.
    pub fn configure_slice_gate(&mut self, order_id: OrderId, after: Timestamp) -> bool {
        let known = self
            .pending
            .iter()
            .any(|order| order.order_id == order_id && order.order_type == OrderType::Market);
        if known {
            if self.slice_gates.len() > 1024 {
                let pending = &self.pending;
                self.slice_gates
                    .retain(|id, _| pending.iter().any(|order| order.order_id == *id));
            }
            self.slice_gates.insert(order_id, after);
        }
        known
    }

    /// Change the size of a still-pending Market order (TWAP refill of the last slice).
    /// The initial-margin reserve scales with the size; filled or unknown orders are refused.
    pub fn resize_pending(&mut self, order_id: OrderId, size: f64) -> bool {
        if !size.is_finite() || size <= 0.0 {
            return false;
        }
        let Some(order) = self.pending.iter_mut().find(|order| {
            order.order_id == order_id && order.order_type == OrderType::Market
        }) else {
            return false;
        };
        let whole = order.size;
        order.size = size.abs();
        if let Some(reserve) = self.initial_reserves.get_mut(&order_id) {
            if whole > 0.0 {
                *reserve *= order.size / whole;
            }
        }
        true
    }

    fn slice_held(&self, order: &OrderEvent, clock: Timestamp) -> bool {
        self.slice_gates
            .get(&order.order_id)
            .is_some_and(|after| clock <= *after)
    }

    fn market_eligible(order: &OrderEvent, bar: &BarEvent, options: &ExecutionOptions) -> bool {
        Self::market_eligible_at(order, bar.ts, options)
    }

    fn market_eligible_at(order: &OrderEvent, clock: Timestamp, options: &ExecutionOptions) -> bool {
        match order.order_type {
            // Close always waits for a later bar, with or without trade_on_close.
            OrderType::Close => clock > order.created_ts,
            OrderType::Market => options.trade_on_close || clock > order.created_ts,
            _ => true,
        }
    }

    pub fn configure_order(
        &mut self,
        order_id: OrderId,
        deadline: Option<Timestamp>,
        peer: Option<OrderId>,
    ) {
        if let Some(ts) = deadline {
            let target_clock = self
                .deadlines
                .get(&order_id)
                .is_some_and(|(_, target)| *target);
            self.deadlines.insert(order_id, (ts, target_clock));
        }
        if let Some(peer) = peer {
            let mut group = self.oco_links.get(&order_id).cloned().unwrap_or_default();
            group.extend(self.oco_links.get(&peer).cloned().unwrap_or_default());
            group.insert(order_id);
            group.insert(peer);
            for member in &group {
                self.oco_links.insert(*member, group.clone());
            }
        }
    }

    pub fn configure_order_expiry_clock(&mut self, order_id: OrderId, target_clock: bool) {
        if let Some((_, target)) = self.deadlines.get_mut(&order_id) {
            *target = target_clock;
        }
    }

    fn expire_order(
        &mut self,
        order: &OrderEvent,
        ts: Timestamp,
        excluded: &mut HashSet<OrderId>,
    ) -> bool {
        if !excluded.contains(&order.order_id)
            && self.deadlines.get(&order.order_id).is_some_and(|(deadline, _)| ts > *deadline)
        {
            self.terminal_events.push((order.order_id, "expired".into()));
            excluded.insert(order.order_id);
            excluded.extend(self.cancel_oco(order.order_id));
            true
        } else {
            false
        }
    }

    fn cancel_oco(&mut self, order_id: OrderId) -> HashSet<OrderId> {
        let mut group = self.oco_links.remove(&order_id).unwrap_or_default();
        group.remove(&order_id);
        for peer in &group {
            self.oco_links.remove(peer);
            self.deadlines.remove(peer);
            self.submission_checks.remove(peer);
            self.terminal_events.push((*peer, "canceled".into()));
        }
        self.deadlines.remove(&order_id);
        group
    }

    pub fn drain_order_events(&mut self) -> Vec<(OrderId, String)> {
        std::mem::take(&mut self.terminal_events)
    }

    /// Remove a pending order from the matching queue (called by Python cancel()).
    /// Returns true if the order was found and removed.
    pub fn remove_order(&mut self, order_ref: u64) -> bool {
        self.submission_checks.remove(&order_ref);
        self.market_close_references.remove(&order_ref);
        self.initial_reserves.remove(&order_ref);
        self.slice_gates.remove(&order_ref);
        let before = self.pending.len();
        self.pending.retain(|o| o.order_id != order_ref);
        self.pending.len() != before
    }

    pub fn get_position(&self) -> (f64, f64) {
        self.get_position_for_symbol("data0")
    }

    pub fn get_position_for_symbol(&self, symbol: &str) -> (f64, f64) {
        self.portfolio
            .position(symbol)
            .map(|p| (p.size, p.avg_price))
            .unwrap_or((0.0, 0.0))
    }

    pub fn configure_submission_check(&mut self, order_id: OrderId, price: f64) -> Result<(), String> {
        if !price.is_finite() { return Err("finite submission reference required".into()); }
        if self.pending.iter().any(|order| order.order_id == order_id) {
            self.submission_checks.insert(order_id, price);
        }
        Ok(())
    }

    fn check_submissions(&mut self) {
        if let Some(model) = self.portfolio.margin_model {
            self.check_margin_submissions(model);
            return;
        }
        // BT's stock-like admission is a temporary budget, not a second
        // portfolio or a fill. The real portfolio changes only on real matches.
        let mut budget = self.portfolio.cash();
        let mut overlay: HashMap<String, Position> = HashMap::new();
        let mut canceled = HashSet::new();
        let mut admitted = Vec::with_capacity(self.pending.len());
        for order in std::mem::take(&mut self.pending) {
            if canceled.contains(&order.order_id) {
                self.submission_checks.remove(&order.order_id);
                continue;
            }
            if let Some(price) = self.submission_checks.remove(&order.order_id) {
                let signed = if order.side == OrderSide::Buy { order.size } else { -order.size };
                let commission =
                    calculate_commission(price, signed, order.side, self.options.commission, self.options.mult);
                if self.portfolio.hold_short_collateral {
                    let base = overlay.get(&order.symbol).or_else(|| self.portfolio.position(&order.symbol));
                    let (delta, position) = self.portfolio.project_cash_fill(
                        base, &order.symbol, signed, price, commission, self.options.mult);
                    budget += delta;
                    overlay.insert(order.symbol.clone(), position);
                } else {
                    budget -= signed * price * self.options.mult + commission;
                }
                if budget < 0.0 {
                    self.terminal_events.push((order.order_id, "submission_margin".into()));
                    canceled.extend(self.cancel_oco(order.order_id));
                    continue;
                }
            }
            admitted.push(order);
        }
        self.pending = admitted.into_iter().filter(|order| !canceled.contains(&order.order_id)).collect();
    }

    fn check_margin_submissions(&mut self, model: MarginModel) {
        let mult = self.options.mult;
        let mut budget = self.portfolio.cash() - self.portfolio.maintenance_margin(mult)
            - self.initial_reserves.values().sum::<f64>();
        let mut canceled = HashSet::new();
        let mut admitted = Vec::with_capacity(self.pending.len());
        for order in std::mem::take(&mut self.pending) {
            if canceled.contains(&order.order_id) {
                continue;
            }
            if let Some(reference) = self.submission_checks.remove(&order.order_id) {
                let price = order.limit_price.or(order.stop_price).unwrap_or(reference);
                let size = signed_order_size(&order);
                let opening = size.abs() - self.portfolio.closing_quantity(&order.symbol, size);
                let required = model.initial(opening, price, mult);
                let fee = calculate_commission(price, size, order.side, self.options.commission, mult);
                if opening > 0.0 && (self.liquidating || !required.is_finite()
                    || !fee.is_finite() || budget + 1e-9 < required + fee)
                {
                    self.terminal_events.push((order.order_id, "submission_margin".into()));
                    canceled.extend(self.cancel_oco(order.order_id));
                    continue;
                }
                budget -= required;
                self.initial_reserves.insert(order.order_id, required);
            }
            admitted.push(order);
        }
        admitted.retain(|order| !canceled.contains(&order.order_id));
        self.pending = admitted;
        self.release_inactive_reserves();
    }

    fn release_inactive_reserves(&mut self) {
        if self.portfolio.margin_model.is_some() {
            self.initial_reserves.retain(|id, _| self.pending.iter().any(|order| order.order_id == *id));
        }
    }

    /// Commands affect this one portfolio; no strategy-side account is created.
    pub fn apply_cash_controls(&mut self, commands: Vec<(u64, String, f64)>) -> Result<(), String> {
        let mut previous = self.last_cash_command;
        let mut projected = self.portfolio.cash();
        let mut queued: f64 = self.pending_cash.iter().map(|(_, amount)| *amount).sum();
        projected += queued;
        let additions = commands.iter().filter(|(_, kind, _)| kind == "add").count();
        if self.pending_cash.len() + additions > 4096 || self.applied_cash.len() + commands.len() > 4096 || self.cash_error {
            return Err("native cash command capacity or prior failure".into());
        }
        for (id, kind, amount) in &commands {
            if *id <= previous || !amount.is_finite() || (kind != "set" && kind != "add") {
                return Err("invalid or repeated native cash command".into());
            }
            if kind == "set" { projected = *amount + queued; }
            else { queued += *amount; projected += *amount; }
            if !projected.is_finite() { return Err("native cash command overflows account".into()); }
            previous = *id;
        }
        for (id, kind, amount) in commands {
            if kind == "set" {
                self.portfolio.set_cash(amount);
                self.applied_cash.push((id, kind, amount, self.portfolio.cash()));
            } else {
                self.pending_cash.push((id, amount));
            }
            self.last_cash_command = id;
        }
        Ok(())
    }

    fn apply_pending_cash(&mut self) {
        let mut balance = self.portfolio.cash();
        for (_, amount) in &self.pending_cash {
            balance += amount;
            if !balance.is_finite() { self.cash_error = true; return; }
        }
        for (id, amount) in std::mem::take(&mut self.pending_cash) {
            self.portfolio.set_cash(self.portfolio.cash() + amount);
            self.applied_cash.push((id, "add".into(), amount, self.portfolio.cash()));
        }
    }

    pub fn drain_cash_events(&mut self) -> Result<Vec<(u64, String, f64, f64)>, String> {
        if self.cash_error { return Err("native cash application overflow; account unchanged".into()); }
        Ok(std::mem::take(&mut self.applied_cash))
    }

    pub fn get_cash(&self) -> f64 {
        let (balance, initial, maintenance) = self.account_margins();
        if balance > 0.0 {
            (balance - initial - maintenance).max(0.0)
        } else {
            balance
        }
    }

    /// Observe the one account's selected positions. BT's explicit data
    /// valuation settles already-authorized cash additions at this boundary.
    pub fn observe_valuation(&mut self, symbols: Option<&[String]>, include_cash: bool, settle_cash: bool)
        -> Result<(f64,f64,f64),String> {
        let market=self.portfolio.at_risk_value(symbols,self.options.mult);
        let projected=self.portfolio.cash()+if settle_cash { self.pending_cash.iter().map(|(_,amount)|*amount).sum::<f64>() } else {0.};
        let value=market+if include_cash {projected} else {0.};
        if !market.is_finite() || !projected.is_finite() || !value.is_finite() {
            return Err("native selected valuation is not finite; cash settlement unchanged".into());
        }
        if settle_cash {self.apply_pending_cash();}
        if self.cash_error {return Err("native cash settlement unavailable".into());}
        Ok((self.get_cash(),value,market))
    }

    pub fn get_equity(&self) -> f64 {
        self.portfolio.equity(self.options.mult)
    }

    pub fn get_results(&self) -> &BacktestResults {
        &self.results
    }
}

fn realized_pnl(old_size: f64, old_price: f64, fill_size: f64, fill_price: f64, mult: f64) -> f64 {
    if old_size == 0.0 || old_size.signum() == fill_size.signum() {
        return 0.0;
    }
    let closing_size = old_size.abs().min(fill_size.abs());
    (fill_price - old_price) * closing_size * old_size.signum() * mult
}
