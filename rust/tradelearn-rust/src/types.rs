use std::collections::BTreeMap;

pub type Timestamp = i64;
pub type OrderId = u64;

#[derive(Clone, Debug, PartialEq)]
pub struct BarEvent {
    pub ts: Timestamp,
    pub symbol: String,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BarBatch {
    pub ts: Vec<Timestamp>,
    pub symbol: Vec<String>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CallbackBatch {
    pub sequence: usize,
    pub bars: BarBatch,
}

#[derive(Debug)]
pub struct CallbackBatcher {
    callback_batch: usize,
    next_sequence: usize,
    pending: Vec<BarEvent>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderSide {
    Buy,
    Sell,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OrderType {
    Market,
    /// 下一根 K 线收盘价成交（backtrader `Order.Close`）；不受 `trade_on_close` 影响。
    Close,
    Limit,
    Stop,
    StopLimit,
    /// 跟踪止损：止损价随有利方向自适应移动（回撤 trail 触发）。
    StopTrail,
    /// 跟踪止损限价：触发后按限价撮合。
    StopTrailLimit,
}

impl OrderType {
    /// 无价格条件、必须在下一根有效 K 线成交，否则作废的订单类型。
    pub fn is_unconditional(self) -> bool {
        matches!(self, OrderType::Market | OrderType::Close)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OrderEvent {
    pub order_id: OrderId,
    pub symbol: String,
    pub side: OrderSide,
    pub order_type: OrderType,
    pub size: f64,
    pub limit_price: Option<f64>,
    pub stop_price: Option<f64>,
    pub created_ts: Timestamp,
    /// 跟踪止损的绝对回撤量（价格单位）。
    pub trail_amount: Option<f64>,
    /// 跟踪止损的百分比回撤（如 0.035 表示 3.5%）。
    pub trail_percent: Option<f64>,
    /// 跟踪止损的当前水位（持仓期间最优价），跨 bar 持久化。
    pub trail_watermark: Option<f64>,
    pub trail_triggered: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FillEvent {
    pub order_id: OrderId,
    pub symbol: String,
    pub size: f64,
    pub price: f64,
    pub commission: f64,
    pub slippage: f64,
    pub ts: Timestamp,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    pub symbol: String,
    pub size: f64,
    pub avg_price: f64,
    pub realized_pnl: f64,
    pub unrealized_pnl: f64,
    pub mark_price: f64,
}

#[derive(Debug)]
pub struct Portfolio {
    pub(crate) margin_model: Option<MarginModel>,
    /// Backtrader `shortcash=False`: short proceeds are not cash; entry-cost collateral is
    /// debited instead. Equity is unchanged; only the cash/position split differs.
    pub(crate) hold_short_collateral: bool,
    cash: f64,
    positions: BTreeMap<String, Position>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DataFeedBar {
    pub feed_index: usize,
    pub feed_name: String,
    pub bar: BarEvent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BarDataFeed {
    pub(crate) name: String,
    pub(crate) bars: Vec<BarEvent>,
    pub(crate) cursor: usize,
}

#[derive(Default, Debug)]
pub struct MultiDataFeed {
    pub(crate) feeds: Vec<BarDataFeed>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedSlippage {
    pub amount: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PercentSlippage {
    pub ratio: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SlippageModel {
    Fixed(FixedSlippage),
    Percent(PercentSlippage),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedCommission {
    pub amount: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PercentCommission {
    pub ratio: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CNAStockCommission {
    pub commission_rate: f64,
    pub min_commission: f64,
    pub stamp_tax_rate: f64,
    pub transfer_fee_rate: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CommissionModel {
    Fixed(FixedCommission),
    FixedPerUnit(FixedCommission),
    Percent(PercentCommission),
    CNAStock(CNAStockCommission),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MarginModel {
    pub initial: f64,
    pub maintenance: f64,
    pub leverage: f64,
    pub fixed: bool,
}

impl MarginModel {
    fn basis(&self, quantity: f64, price: f64, mult: f64) -> f64 {
        let unit_value = if self.fixed { 1.0 } else { (price * mult).abs() };
        quantity.abs() * unit_value / self.leverage
    }

    pub(crate) fn initial(&self, quantity: f64, price: f64, mult: f64) -> f64 {
        self.basis(quantity, price, mult) * self.initial
    }

    pub(crate) fn maintenance(&self, quantity: f64, price: f64, mult: f64) -> f64 {
        self.basis(quantity, price, mult) * self.maintenance
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExecutionOptions {
    pub preserve_input_precision: bool,
    pub trade_on_close: bool,
    pub smart_matching: bool,
    pub cheat_on_close: bool,
    pub cheat_on_open: bool,
    pub slip_perc: f64,
    pub slip_fixed: f64,
    pub slip_match: bool,
    pub slip_limit: bool,
    pub slip_out: bool,
    pub slippage: SlippageModel,
    pub commission: CommissionModel,
    pub mult: f64,
    pub margin: f64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CancelEvent {
    pub order_id: OrderId,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectEvent {
    pub order_id: OrderId,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimerEvent {
    pub ts: Timestamp,
    pub name: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TickEvent {
    pub ts: Timestamp,
    pub symbol: String,
    pub price: f64,
    pub size: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Bar(BarEvent),
    Order(OrderEvent),
    Fill(FillEvent),
    Cancel(CancelEvent),
    Reject(RejectEvent),
    Timer(TimerEvent),
    Tick(TickEvent),
}

pub trait Broker {
    fn submit_order(&mut self, order: OrderEvent) -> Event;
}

pub trait DataFeed {
    fn next_bar(&mut self) -> Option<BarEvent>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct QueuedEvent {
    pub timestamp: Timestamp,
    pub sequence: u64,
    pub event: Event,
}

#[derive(Default, Debug)]
pub struct EventQueue {
    next_sequence: u64,
    events: BTreeMap<(Timestamp, u64), Event>,
}

impl EventQueue {
    pub fn push(&mut self, timestamp: Timestamp, event: Event) -> u64 {
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        self.events.insert((timestamp, sequence), event);
        sequence
    }

    pub fn pop_next(&mut self) -> Option<QueuedEvent> {
        let key = *self.events.keys().next()?;
        let event = self.events.remove(&key)?;
        Some(QueuedEvent {
            timestamp: key.0,
            sequence: key.1,
            event,
        })
    }

    pub fn len(&self) -> usize {
        self.events.len()
    }

    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

impl BarBatch {
    pub fn from_bars(bars: &[BarEvent]) -> Self {
        let mut batch = Self {
            ts: Vec::with_capacity(bars.len()),
            symbol: Vec::with_capacity(bars.len()),
            open: Vec::with_capacity(bars.len()),
            high: Vec::with_capacity(bars.len()),
            low: Vec::with_capacity(bars.len()),
            close: Vec::with_capacity(bars.len()),
            volume: Vec::with_capacity(bars.len()),
        };
        for bar in bars {
            batch.ts.push(bar.ts);
            batch.symbol.push(bar.symbol.clone());
            batch.open.push(bar.open);
            batch.high.push(bar.high);
            batch.low.push(bar.low);
            batch.close.push(bar.close);
            batch.volume.push(bar.volume);
        }
        batch
    }

    pub fn len(&self) -> usize {
        self.ts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ts.is_empty()
    }

    pub fn bar(&self, index: usize) -> Option<BarEvent> {
        Some(BarEvent {
            ts: *self.ts.get(index)?,
            symbol: self.symbol.get(index)?.clone(),
            open: *self.open.get(index)?,
            high: *self.high.get(index)?,
            low: *self.low.get(index)?,
            close: *self.close.get(index)?,
            volume: *self.volume.get(index)?,
        })
    }
}

impl CallbackBatcher {
    pub fn new(callback_batch: usize) -> Self {
        Self {
            callback_batch: callback_batch.max(1),
            next_sequence: 0,
            pending: Vec::new(),
        }
    }

    pub fn push_bar(&mut self, bar: BarEvent) -> Option<CallbackBatch> {
        self.pending.push(bar);
        if self.pending.len() >= self.callback_batch {
            self.drain_pending()
        } else {
            None
        }
    }

    pub fn flush(&mut self) -> Option<CallbackBatch> {
        if self.pending.is_empty() {
            None
        } else {
            self.drain_pending()
        }
    }

    pub fn callback_batch(&self) -> usize {
        self.callback_batch
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    fn drain_pending(&mut self) -> Option<CallbackBatch> {
        if self.pending.is_empty() {
            return None;
        }
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        let bars = BarBatch::from_bars(&self.pending);
        self.pending.clear();
        Some(CallbackBatch { sequence, bars })
    }
}

impl Portfolio {
    pub fn new(cash: f64) -> Self {
        Self {
            cash,
            margin_model: None,
            hold_short_collateral: false,
            positions: BTreeMap::new(),
        }
    }

    pub fn apply_fill(&mut self, fill: &FillEvent, mult: f64) {
        let position = self
            .positions
            .entry(fill.symbol.clone())
            .or_insert_with(|| Position::new(fill.symbol.clone()));
        let previous_pnl = position.realized_pnl;
        let collateral_before = short_collateral(self.hold_short_collateral, position, mult);
        position.apply_fill(fill.size, fill.price, mult);
        if self.margin_model.is_some() {
            self.cash += position.realized_pnl - previous_pnl - fill.commission;
        } else {
            let collateral_after = short_collateral(self.hold_short_collateral, position, mult);
            self.cash -= fill.price * fill.size * mult + fill.commission
                + (collateral_after - collateral_before);
        }
    }

    /// Cash change and resulting position of one fill on a cash account, without applying it.
    pub(crate) fn project_cash_fill(
        &self, base: Option<&Position>, symbol: &str, size: f64, price: f64, commission: f64, mult: f64,
    ) -> (f64, Position) {
        let mut position = base.cloned().unwrap_or_else(|| Position::new(symbol.to_string()));
        let before = short_collateral(self.hold_short_collateral, &position, mult);
        position.apply_fill(size, price, mult);
        let after = short_collateral(self.hold_short_collateral, &position, mult);
        (-(price * size * mult + commission) - (after - before), position)
    }

    pub(crate) fn maintenance_margin(&self, mult: f64) -> f64 {
        let Some(model) = self.margin_model else { return 0.0 };
        self.positions.values()
            .map(|position| model.maintenance(position.size, position.avg_price, mult))
            .sum()
    }

    pub(crate) fn closing_quantity(&self, symbol: &str, size: f64) -> f64 {
        self.position(symbol).filter(|position| position.size * size < 0.0)
            .map_or(0.0, |position| position.size.abs().min(size.abs()))
    }

    pub(crate) fn can_apply_margin_fill(&self, fill: &FillEvent, mult: f64, other_initial: f64) -> bool {
        let model = self.margin_model.expect("margin fill under a margin model");
        let closing = self.closing_quantity(&fill.symbol, fill.size);
        let opening = fill.size.abs() - closing;
        if opening == 0.0 {
            return true;
        }
        let (released, pnl) = self.position(&fill.symbol).map_or((0.0, 0.0), |position| {
            let released = model.maintenance(closing, position.avg_price, mult);
            let pnl = (fill.price - position.avg_price) * closing * position.size.signum() * mult;
            (released, pnl)
        });
        let required = model.initial(opening, fill.price, mult) + fill.commission;
        let available = self.cash + pnl + released - self.maintenance_margin(mult) - other_initial;
        required.is_finite() && available.is_finite() && available + 1e-9 >= required
    }

    pub(crate) fn open_positions(&self) -> impl Iterator<Item = &Position> {
        self.positions.values().filter(|position| position.size != 0.0)
    }

    pub fn mark_to_market(&mut self, bars: &[BarEvent], mult: f64) {
        for bar in bars {
            if let Some(position) = self.positions.get_mut(&bar.symbol) {
                position.mark(bar.close, mult);
            }
        }
    }

    pub fn cash(&self) -> f64 {
        self.cash
    }

    pub(crate) fn set_cash(&mut self, cash: f64) {
        self.cash = cash;
    }


    /// Keep short proceeds and equal entry-cost collateral unavailable to new
    /// exposure. Book cash remains unchanged; only fill admission uses this reserve.
    pub(crate) fn can_apply_fill(&self, fill: &FillEvent, mult: f64) -> bool {
        if self.hold_short_collateral {
            let (delta, _) = self.project_cash_fill(
                self.positions.get(&fill.symbol), &fill.symbol, fill.size, fill.price, fill.commission, mult);
            let cash_after = self.cash + delta;
            return cash_after.is_finite() && cash_after >= -1e-9;
        }
        let cash_after = self.cash - fill.price * fill.size * mult - fill.commission;
        if !cash_after.is_finite() || cash_after < -1e-9 {
            return false;
        }
        let mut projected = self
            .positions
            .get(&fill.symbol)
            .cloned()
            .unwrap_or_else(|| Position::new(fill.symbol.clone()));
        let reduces_only =
            projected.size * fill.size < 0.0 && fill.size.abs() <= projected.size.abs();
        // A losing cover may leave a collateral deficit. Permit pure risk
        // reduction if cash stays nonnegative; never grant new exposure on it.
        if reduces_only {
            return true;
        }
        projected.apply_fill(fill.size, fill.price, mult);
        let reserve =
            |position: &Position| (-position.size).max(0.0) * position.avg_price * mult * 2.0;
        let reserved_after = self
            .positions
            .values()
            .filter(|position| position.symbol != fill.symbol)
            .map(reserve)
            .sum::<f64>()
            + reserve(&projected);
        reserved_after.is_finite() && cash_after + 1e-9 >= reserved_after
    }

    pub fn position_value(&self, symbols: Option<&[String]>, mult: f64) -> f64 {
        let value = |position: &Position| {
            position.size * position.mark_price * mult
                + short_collateral(self.hold_short_collateral, position, mult)
        };
        match symbols {
            Some(names)=>names.iter().filter_map(|name|self.positions.get(name)).map(value).sum(),
            None=>self.positions.values().map(value).sum(),
        }
    }

    pub fn equity(&self, mult: f64) -> f64 {
        self.cash + if self.margin_model.is_some() {
            self.unrealized_pnl()
        } else {
            self.position_value(None, mult)
        }
    }

    pub(crate) fn at_risk_value(&self, symbols: Option<&[String]>, mult: f64) -> f64 {
        if self.margin_model.is_none() {
            return self.position_value(symbols, mult);
        }
        self.positions.values()
            .filter(|position| symbols.is_none_or(|names| names.contains(&position.symbol)))
            .map(|position| position.unrealized_pnl)
            .sum()
    }

    pub fn margin_used(&self, mult: f64, margin: f64) -> f64 {
        self.positions
            .values()
            .map(|position| (position.size * position.mark_price).abs() * mult * margin)
            .sum()
    }

    pub fn realized_pnl(&self) -> f64 {
        self.positions
            .values()
            .map(|position| position.realized_pnl)
            .sum()
    }

    pub fn unrealized_pnl(&self) -> f64 {
        self.positions
            .values()
            .map(|position| position.unrealized_pnl)
            .sum()
    }

    pub fn position(&self, symbol: &str) -> Option<&Position> {
        self.positions.get(symbol)
    }
}

impl Position {
    fn new(symbol: String) -> Self {
        Self {
            symbol,
            size: 0.0,
            avg_price: 0.0,
            realized_pnl: 0.0,
            unrealized_pnl: 0.0,
            mark_price: 0.0,
        }
    }

    fn apply_fill(&mut self, fill_size: f64, fill_price: f64, mult: f64) {
        if self.size == 0.0 || self.size.signum() == fill_size.signum() {
            let total_size = self.size + fill_size;
            self.avg_price = weighted_average(self.size, self.avg_price, fill_size, fill_price);
            self.size = total_size;
            self.mark_price = fill_price;
            self.mark(fill_price, mult);
            return;
        }

        let existing_sign = self.size.signum();
        let closing_size = self.size.abs().min(fill_size.abs());
        self.realized_pnl += (fill_price - self.avg_price) * closing_size * existing_sign * mult;
        let remaining_size = self.size + fill_size;
        self.size = remaining_size;
        if remaining_size == 0.0 {
            self.avg_price = 0.0;
        } else if remaining_size.signum() != existing_sign {
            self.avg_price = fill_price;
        }
        self.mark_price = fill_price;
        self.mark(fill_price, mult);
    }

    fn mark(&mut self, price: f64, mult: f64) {
        self.mark_price = price;
        self.unrealized_pnl = (price - self.avg_price) * self.size * mult;
    }
}

/// Entry-cost collateral held against a short when ``shortcash`` is off (twice the entry
/// notional: the sale proceeds Backtrader does not credit, plus the cost it debits).
fn short_collateral(enabled: bool, position: &Position, mult: f64) -> f64 {
    if enabled && position.size < 0.0 {
        2.0 * position.size.abs() * position.avg_price * mult
    } else {
        0.0
    }
}

fn weighted_average(
    existing_size: f64,
    existing_price: f64,
    fill_size: f64,
    fill_price: f64,
) -> f64 {
    let total_abs_size = existing_size.abs() + fill_size.abs();
    if total_abs_size == 0.0 {
        0.0
    } else {
        (existing_size.abs() * existing_price + fill_size.abs() * fill_price) / total_abs_size
    }
}
