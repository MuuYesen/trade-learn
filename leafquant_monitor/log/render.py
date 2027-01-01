"""The only renderer of the trading log format (console, ``tradelearn logs``, Ledger log page share it).

Presentation only: it never computes timing or economic values from raw clocks. Delay values come from
``leafquant_monitor.log.timing.TimingIndex`` (``timing``); without ``timing`` no delay is shown, with ``timing``
missing values show ``NA`` with the reason from ``timing``. Times are Tokyo time.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
import json
import math
import re
import sys
import unicodedata

from .decode import InvalidRecord, Record, RetiredKind, decode_line, run_start_of
from .execution import format_slippage_bps
from .reports import used_margin
from .timing import TimingIndex

JST = timezone(timedelta(hours=9), "JST")

# Unified Chinese event / navigation stage names (one table shared by console, CLI, and Ledger).
NAMES = {
    "run_start": "运行开始",
    "order_intent": "下单意图",
    "market_quote": "提交时报价",
    "order_initialized": "订单创建",
    "order_submitted": "订单提交",
    "order_accepted": "交易所确认",
    "order_notify": "订单通知",
    "order_filled": "订单成交",
    "fill_detail": "成交明细",
    "order_fill_voided": "成交作废",
    "order_rejected": "订单被拒",
    "order_denied": "订单拒绝(本地)",
    "order_canceled": "订单撤销",
    "order_expired": "订单过期",
    "order_updated": "订单修改",
    "order_pending_update": "改单中",
    "order_pending_cancel": "撤单中",
    "order_modify_rejected": "改单被拒",
    "order_cancel_rejected": "撤单被拒",
    "order_triggered": "订单触发",
    "order_emulated": "模拟单",
    "order_released": "订单释放",
    "account_snapshot": "账户快照",
    "session_close": "收盘记录",
    "bar": "K线",
    "heartbeat": "心跳",
    "market_health": "行情健康",
    "risk_check": "风控检查",
    "signal": "信号",
    "calculation": "计算",
    "exception": "异常",
    "lifecycle": "运行状态",
    "rebalance_batch": "调仓批次",
    "instrument_status": "品种状态",
    "ext": "扩展信息",
}
STAGE_NAMES = NAMES

DEFAULT_KINDS = frozenset({
    "run_start",
    "order_intent",
    "market_quote",
    "order_filled",
    "fill_detail",
    "order_fill_voided",
    "order_rejected",
    "order_denied",
    "order_modify_rejected",
    "order_cancel_rejected",
    "order_canceled",
    "order_expired",
    "exception",
    "lifecycle",
    "signal",
    "risk_check",
    "session_close",
    "rebalance_batch",
})

ATTENTION_KINDS = frozenset({
    "order_rejected",
    "order_denied",
    "order_modify_rejected",
    "order_cancel_rejected",
    "order_expired",
    "exception",
})

# Single category table shared by Rendered/RenderedLine and Ledger row coloring.
# Rows matching ``is_attention(record)`` (which uses ``ATTENTION_KINDS`` + abnormal lifecycle) override to "danger".
CATEGORIES = {
    "run_start": "other",
    "order_intent": "trade",
    "market_quote": "trade",
    "order_initialized": "trade",
    "order_submitted": "trade",
    "order_accepted": "trade",
    "order_notify": "trade",
    "order_filled": "trade",
    "fill_detail": "trade",
    "order_fill_voided": "trade",
    "order_rejected": "danger",
    "order_denied": "danger",
    "order_canceled": "trade",
    "order_expired": "danger",
    "order_updated": "trade",
    "order_pending_update": "trade",
    "order_pending_cancel": "trade",
    "order_modify_rejected": "danger",
    "order_cancel_rejected": "danger",
    "order_triggered": "trade",
    "order_emulated": "trade",
    "order_released": "trade",
    "account_snapshot": "account",
    "session_close": "account",
    "bar": "market",
    "heartbeat": "other",
    "market_health": "market",
    "risk_check": "signal_risk",
    "signal": "signal_risk",
    "calculation": "signal_risk",
    "exception": "danger",
    "lifecycle": "other",
    "rebalance_batch": "trade",
    "instrument_status": "market",
    "ext": "other",
}

_ABNORMAL_LIFECYCLE_PHASES = frozenset({
    "fatal_stop",
    "reduce_only",
    "trading_disabled",
    "halt",
    "halted",
    "error",
    "abnormal_exit",
    "crashed",
    "failed",
})
_ABNORMAL_LIFECYCLE_KEYWORDS = (
    "fatal",
    "halt",
    "reduce_only",
    "trading_disabled",
    "disable_trading",
    "stop_trading",
    "error",
    "exception",
    "fail",
    "crash",
    "reject",
    "denied",
    "abort",
    "熔断",
    "只减仓",
    "停止交易",
    "异常",
)
_NORMAL_LIFECYCLE_REASONS = frozenset({
    "",
    "completed",
    "finished",
    "normal",
    "shutdown",
    "user",
    "manual",
    "started",
    "resumed",
    "stopped",
    "start",
    "stop",
    "reset",
    "disposed",
    "released",
    "startup_flatten",
    "process_stopping",  # the executor's own SIGTERM stop
})

# Single translation table for all protocol/adapter enums, purposes, statuses, and phases.
ENUMS = {
    "BUY": "买入",
    "SELL": "卖出",
    "MARKET": "市价",
    "LIMIT": "限价",
    "STOP_MARKET": "止损市价",
    "STOP_LIMIT": "止损限价",
    "TAKER": "吃单",
    "MAKER": "挂单",
    "NO_LIQUIDITY_SIDE": "未知",
    "LONG": "多",
    "SHORT": "空",
    "FLAT": "空仓",
    "trade": "交易",
    "rebalance": "调仓",
    "not_applicable": "—（开仓）",
    "unknown": "未知",
    "market_data": "行情",
    "delayed": "延迟",
    "error": "错误",
    "exception": "异常",
    "started": "启动",
    "resumed": "恢复",
    "stopped": "停止",
    "reset": "重置",
    "disposed": "释放",
    "start": "开始",
    "stop": "结束",
    "closed": "已关闭",
    "startup_flatten": "启动清仓",
    "fatal_stop": "熔断停机",
    "risk_state": "本地风控",
    "engaged": "触发",
    "released": "解除",
    "selling": "卖出",
    "buying": "买入",
    "completed": "完成",
    "aborted": "中止",
    "succeeded": "成功",
    "partial": "部分完成",
    "failed": "失败",
    # Backtrader Order.Status codes (0..8) and Nautilus order status names
    "0": "已创建",
    "1": "已提交",
    "2": "已受理",
    "3": "部分成交",
    "4": "已完成",
    "5": "已撤销",
    "6": "已过期",
    "7": "保证金不足",
    "8": "已拒绝",
    "INITIALIZED": "已创建",
    "SUBMITTED": "已提交",
    "ACCEPTED": "已受理",
    "PARTIALLY_FILLED": "部分成交",
    "FILLED": "已完成",
    "CANCELED": "已撤销",
    "EXPIRED": "已过期",
    "DENIED": "已拒绝",
    "REJECTED": "已拒绝",
}

# Reason classes (format.json reason_class) and broker reason codes read in Chinese from one place.
REASON_CLASS_ZH = {"limit_up": "涨停", "limit_down": "跌停", "suspended": "停牌", "price_band": "价格带限制", "other": "其他"}
REASON_CODE_ZH = {
    # Runner, executor and market-data reasons.
    "completed": "完成",
    "done_confirmed": "已确认完成",
    "execution_unconfirmed": "成交未确认",
    "process_stopping": "进程停机",
    "budget_expired": "超出时限",
    "terminal_order_failure": "订单终态失败",
    "maintenance_margin_stopout": "维持保证金强平",
    "login failed": "登录失败",
    "owned position at start": "启动时已有持仓",
    "realtime_quote_unavailable": "无实时行情",
    "api_market_data_not_subscribed": "未订阅 API 行情",
    "session open": "开市",
    "trade session closed": "休市",
    "session_window_closed": "交易时段已结束",
    "outside session table": "不在交易时段表内",
    # MetaTrader 5: https://www.mql5.com/en/docs/constants/errorswarnings/enum_trade_return_codes
    "mt5 10004": "重新报价",
    "mt5 10006": "请求被拒",
    "mt5 10007": "交易者取消请求",
    "mt5 10008": "订单已下达",
    "mt5 10009": "请求已完成",
    "mt5 10010": "请求部分完成",
    "mt5 10011": "请求处理错误",
    "mt5 10012": "请求超时取消",
    "mt5 10013": "无效的请求",
    "mt5 10014": "无效的交易量",
    "mt5 10015": "无效的价格",
    "mt5 10016": "无效的止损或止盈设置",
    "mt5 10017": "禁止交易",
    "mt5 10018": "市场休市",
    "mt5 10019": "资金不足",
    "mt5 10020": "价格已变动",
    "mt5 10021": "无可用报价",
    "mt5 10022": "无效的订单到期时间",
    "mt5 10023": "订单状态已变更",
    "mt5 10024": "请求过于频繁",
    "mt5 10025": "请求无变更",
    "mt5 10026": "服务器禁用自动交易",
    "mt5 10027": "客户端禁用自动交易",
    "mt5 10028": "请求已锁定，正在处理",
    "mt5 10029": "订单或持仓已冻结",
    "mt5 10030": "无效的订单成交方式",
    "mt5 10031": "未连接交易服务器",
    "mt5 10032": "仅实盘账户可执行",
    "mt5 10033": "挂单数已达上限",
    "mt5 10034": "该品种订单和持仓的总交易量已达上限",
    "mt5 10035": "订单类型无效或被禁止",
    "mt5 10036": "指定持仓已平仓",
    "mt5 10038": "平仓量超过当前持仓量",
    "mt5 10039": "已有针对该持仓的平仓单",
    "mt5 10040": "持仓数已达上限",
    "mt5 10041": "挂单激活被拒，订单已取消",
    "mt5 10042": "该品种只允许做多",
    "mt5 10043": "该品种只允许做空",
    "mt5 10044": "该品种只允许平仓",
    "mt5 10045": "该账户只能按先进先出顺序平仓",
    "mt5 10046": "禁止对冲持仓",
    # cTrader: https://help.ctrader.com/open-api/model-messages/#protooaerrorcode
    "market_closed": "市场休市",
    "symbol_has_holiday": "品种因假期休市",
    "not_enough_money": "资金不足",
    "max_exposure_reached": "敞口已达上限",
    "position_not_found": "找不到持仓",
    "order_not_found": "找不到订单",
    "position_not_open": "持仓未开立或已平仓",
    "position_locked": "当前持仓状态不允许此操作",
    "too_many_positions": "账户持仓或挂单数已达上限",
    "trading_bad_volume": "无效的交易量",
    "trading_bad_stops": "无效的止损或止盈价格",
    "trading_bad_prices": "无效的价格",
    "trading_bad_expiration_date": "无效的订单到期时间",
    "protection_is_too_close_to_market": "保护价格过于接近市价",
    "no_quotes": "无可用报价",
    "trading_disabled": "禁止交易",
    "trading_not_allowed": "交易账户只读",
    "unable_to_cancel_order": "无法撤单",
    "unable_to_amend_order": "无法改单",
    "short_selling_not_allowed": "禁止做空",
    "request_frequency_exceeded": "请求过于频繁",
    "broker native rejection": "券商拒单",
    # IBKR TWS API: https://interactivebrokers.github.io/tws-api/message_codes.html
    "ibkr 103": "订单编号重复",
    "ibkr 104": "已成交的订单不能修改",
    "ibkr 105": "改单与原订单不匹配",
    "ibkr 107": "订单缺少必填字段",
    "ibkr 109": "价格超出允许范围",
    "ibkr 110": "价格不符合最小变动单位",
    "ibkr 111": "订单类型与有效期不兼容",
    "ibkr 200": "找不到证券定义或合约定义有歧义",
    "ibkr 201": "订单被拒",
    "ibkr 202": "订单已撤销",
    "ibkr 203": "该账户不可交易此证券",
    "ibkr 321": "服务器校验请求失败",
    "ibkr 354": "未订阅请求的行情",
    "ibkr 10147": "找不到要撤销的订单",
    "ibkr 10148": "订单当前状态不允许撤销",
    "ib reports inactive after a venue notice": "收到券商通知后，订单状态为未激活",
    "order rejected - reason": "订单被拒",
    "order cancelled - reason": "订单已撤销",
    # Lifecycle and local risk. Reuse labels for reasons that are also lifecycle enums.
    **{code: ENUMS[code] for code in ("fatal_stop", "failed", "completed")},
    "reduce_only": "只减仓",
    "halt": "停止交易",
    "halted": "已停止交易",
    "disable_trading": "禁止交易",
    "stop_trading": "停止交易",
    "normal": "正常",
    "shutdown": "关闭进程",
    "crashed": "进程崩溃",
    "abnormal_exit": "异常退出",
    "error": "错误",
    "exception": "异常",
    "order rejected": "订单被拒",
    "order denied": "本地拒单",
    "order canceled or partially filled": "订单已撤销或部分成交",
    "terminal order closed without expected position state": "订单已结束，持仓状态与预期不符",
    "submission failed": "提交订单失败",
    "mt5 demo order policy": "MT5 模拟盘下单规则",
    "max_position": "持仓上限",
    "max_weight": "权重上限",
    "max_gross_exposure": "总敞口上限",
    "max_daily_loss": "日内亏损上限",
    "max_drawdown": "总回撤上限",
    "max_orders_per_day": "每日订单数上限",
    "quote_max_age_ms": "报价时效上限（毫秒）",
    "max_spread_ticks": "点差上限（跳）",
    "max_order_rate": "下单频率上限",
    "max_notional_per_order": "单笔订单名义金额上限",
}
_NATIVE_MT5_REJECTION = re.compile(r"(MT5 rejected the order) \(([0-9]+)\)")
_NUMERIC_REASON = re.compile(r"(?:(mt5|ibkr)\s+)?([0-9]+)", re.IGNORECASE)
_SYMBOLIC_REASON = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")
_TERMINAL_ORDER_KINDS = frozenset({"order_rejected", "order_denied", "order_canceled", "order_expired"})
_TERMINAL_NOTIFY_STATUSES = frozenset({"4", "5", "6", "7", "8", "FILLED", "CANCELED", "EXPIRED", "DENIED", "REJECTED"})


@dataclass(frozen=True)
class Rendered:
    text: str
    kind: str
    stage: str
    hidden_by_default: bool
    timestamp: str
    date: str
    time: str = ""
    body: str = ""
    category: str = "other"
    attention: bool = False


@dataclass(frozen=True)
class RenderedLine:
    raw: str
    text: str
    kind: str
    stage: str
    hidden_by_default: bool
    timestamp: str
    date: str
    time: str = ""
    body: str = ""
    category: str = "other"
    attention: bool = False
    need: str | None = None
    run: str | None = None
    strategy_id: str | None = None
    account_id: str | None = None
    clock_ns: int | None = None
    invalid: bool = False
    missing_run_start: bool = False


def format_date_banner(date_str: str, strategy_id: str | None = None, account_id: str | None = None) -> str:
    """Startup / cross-day date banner: '── 2026-12-28（东京）  <策略> / 账户 <账户> ──'."""
    if strategy_id and account_id:
        return f"── {date_str}（东京）  {strategy_id} / 账户 {account_id} ──"
    if strategy_id:
        return f"── {date_str}（东京）  {strategy_id} ──"
    return f"── {date_str}（东京） ──"


class AccountChangeFilter:
    """Stateful filter that admits ``account_snapshot`` only when balance, margin_used, position count,
    or gross exposure changes relative to the last shown snapshot for that (run, account_id)."""

    def __init__(self, *, max_keys: int = 256):
        self._max_keys = max_keys
        self._last: OrderedDict[tuple[str, str], tuple] = OrderedDict()

    @staticmethod
    def _key(record: Record) -> tuple[str, str]:
        account_id = record.identity.get("account_id") or ""
        return (record.run, str(account_id))

    @staticmethod
    def _signature(record: Record) -> tuple:
        account = record.ext.get("account") or {}
        exposure = record.ext.get("gross_exposure") or {}
        positions = record.payload.get("positions") or {}
        reports = positions.get("reports") or []
        return (
            account.get("balance"),
            account.get("margin_used"),
            len(reports),
            exposure.get("value"),
            exposure.get("ccy"),
        )

    def admit(self, record: Record) -> bool:
        if record.kind != "account_snapshot":
            return True
        key = self._key(record)
        sig = self._signature(record)
        if key in self._last and self._last[key] == sig:
            self._last.move_to_end(key)
            return False
        self._last[key] = sig
        self._last.move_to_end(key)
        while len(self._last) > self._max_keys:
            self._last.popitem(last=False)
        return True

    def clone(self) -> AccountChangeFilter:
        copy = AccountChangeFilter(max_keys=self._max_keys)
        copy._last = OrderedDict(self._last)
        return copy

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "last": [
                {"run": r, "account_id": a, "sig": list(sig)}
                for (r, a), sig in self._last.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict, *, max_keys: int = 256) -> AccountChangeFilter:
        inst = cls(max_keys=max_keys)
        for item in (data or {}).get("last", ()):
            key = (str(item["run"]), str(item.get("account_id", "")))
            inst._last[key] = tuple(item["sig"])
        while len(inst._last) > inst._max_keys:
            inst._last.popitem(last=False)
        return inst


def tokyo(ns: int) -> str:
    """Tokyo wall time with nanoseconds: 2026-12-19 21:30:15.449382900 JST."""
    seconds, nanos = divmod(int(ns), 1_000_000_000)
    return datetime.fromtimestamp(seconds, JST).strftime("%Y-%m-%d %H:%M:%S") + f".{nanos:09d} JST"


def _tokyo_parts(ns: int) -> tuple[str, str, str]:
    seconds, nanos = divmod(int(ns), 1_000_000_000)
    dt = datetime.fromtimestamp(seconds, JST)
    date_str = dt.strftime("%Y-%m-%d")
    time_ms = f"{dt:%H:%M:%S}.{nanos // 1_000_000:03d}"
    full = f"{date_str} {dt:%H:%M:%S}.{nanos:09d} JST"
    return date_str, time_ms, full


def display_width(text: str) -> int:
    """Terminal display column width (CJK W/F = 2, combining = 0, ASCII & EAW Ambiguous 'A' like '…'/'—' = 1)."""
    width = 0
    for ch in text:
        if unicodedata.category(ch) in ("Mn", "Me", "Cf"):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


_display_width = display_width
_STAGE_COL_WIDTH = max(display_width(name) for name in NAMES.values())


def _pad_stage(stage: str) -> str:
    return stage + " " * max(2, _STAGE_COL_WIDTH + 2 - display_width(stage))


def _is_abnormal_lifecycle(p: dict) -> bool:
    state = str(p.get("state") or "").strip().lower()
    if state == "released":
        return False
    phase = str(p.get("phase") or "").strip().lower()
    event = str(p.get("event") or "").strip().lower()
    reason = str(p.get("reason") or "").strip()
    reason_lower = reason.lower()
    if phase in _ABNORMAL_LIFECYCLE_PHASES or event in _ABNORMAL_LIFECYCLE_PHASES:
        return True
    if state and state not in ("engaged", "normal", "ok") and any(k in state for k in _ABNORMAL_LIFECYCLE_KEYWORDS):
        return True
    if reason and reason_lower not in _NORMAL_LIFECYCLE_REASONS:
        if phase in ("stopped", "stop", "closed") or any(k in reason_lower for k in _ABNORMAL_LIFECYCLE_KEYWORDS):
            return True
    return False


def is_attention(record: Record) -> bool:
    """Single source of truth for attention/danger rows (shared by ATTENTION_KINDS, category='danger', Rendered.attention)."""
    if record.kind in ATTENTION_KINDS:
        return True
    if record.kind == "lifecycle":
        return _is_abnormal_lifecycle(record.payload)
    return False


def record_category(record: Record) -> str:
    """Single lookup for row category: danger (via is_attention) -> CATEGORIES table -> 'other'."""
    if is_attention(record):
        return "danger"
    return CATEGORIES.get(record.kind, "other")


def _val(value) -> str:
    return ENUMS.get(value, str(value)) if isinstance(value, str) else str(value)


def short_order_id(cid: str) -> str:
    """Abbreviate long client order ids as '<prefix>…<last4>' (e.g. M1798303454002096164819 -> M…4819)."""
    if not isinstance(cid, str) or len(cid) <= 6:
        return str(cid)
    return f"{cid[0]}…{cid[-4:]}" if cid[0].isalnum() else f"…{cid[-4:]}"


def _clean_qty(value) -> str:
    text = str(value)
    try:
        if Decimal(text) == 0:
            return text.lstrip("-") or "0"
    except (InvalidOperation, ValueError):
        pass
    return text


_CURRENCY_DECIMALS = {
    "USD": 2, "USDT": 2, "USDC": 2, "EUR": 2, "GBP": 2, "AUD": 2, "CAD": 2,
    "CHF": 2, "NZD": 2, "HKD": 2, "CNY": 2, "CNH": 2, "SGD": 2, "JPY": 0,
}


def _instrument_meta(record: Record, instrument_id: str | None) -> dict | None:
    if not instrument_id:
        return None
    instruments = record.identity.get("instruments") if isinstance(record.identity, dict) else None
    if not isinstance(instruments, list):
        instruments = record.payload.get("instruments")
    if not isinstance(instruments, list):
        return None
    for item in instruments:
        if isinstance(item, dict) and item.get("id") == instrument_id:
            return item
    return None


def _price_precision(record: Record, instrument_id: str | None) -> int | None:
    meta = _instrument_meta(record, instrument_id)
    if meta is None:
        return None
    prec = meta.get("price_precision")
    if type(prec) is int and prec >= 0:
        return prec
    inc = meta.get("price_increment")
    if inc is not None:
        try:
            dec = Decimal(str(inc))
            if dec.is_finite() and dec > 0:
                exp = dec.as_tuple().exponent
                return max(0, -exp) if isinstance(exp, int) else None
        except (InvalidOperation, ValueError):
            return None
    return None


def _currency_precision(record: Record, instrument_id: str | None, currency: str | None) -> int | None:
    if isinstance(currency, str) and currency in _CURRENCY_DECIMALS:
        return _CURRENCY_DECIMALS[currency]
    meta = _instrument_meta(record, instrument_id)
    if meta is not None and currency in (None, meta.get("quote_currency"), meta.get("settlement_currency")):
        return _price_precision(record, instrument_id)
    return None


_FLOAT_STR_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+(?:[eE][+-]?\d+)?|[eE][+-]?\d+)")

_PRICE_FIELD_EXACT = frozenset({
    "mid_price", "price", "bid_price", "ask_price", "bid", "ask", "last_price", "mark_price",
    "limit_price", "stop_price", "open", "high", "low", "close", "fast", "slow", "ma", "ema", "sma", "vwap",
})
_PRICE_FIELD_SUFFIXES = ("_price", "_px", "_bid", "_ask", "_mid", "_ma", "_ema", "_sma", "_vwap")


def _is_price_field(name) -> bool:
    return isinstance(name, str) and (name in _PRICE_FIELD_EXACT or name.endswith(_PRICE_FIELD_SUFFIXES))


def _format_plain_decimal(dec: Decimal) -> str:
    if dec == 0:
        return "0"
    return format(dec.normalize(), "f")


def _clean_float_value(value) -> str:
    """Format binary floats (and float-repr strings) to 12 sig digits without trailing zeros; keep ints/Decimals intact."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            return str(value)
        if value == 0:
            return "0"
        return format(value, "f")
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value == 0:
            return "0"
        if value.is_integer():
            return str(int(value))
        with localcontext() as ctx:
            ctx.prec = 12
            ctx.rounding = ROUND_HALF_EVEN
            dec = Decimal(repr(value)) + Decimal(0)
        return _format_plain_decimal(dec)
    if isinstance(value, str):
        if not _FLOAT_STR_RE.fullmatch(value):
            return value
        mantissa = value.split("e", 1)[0].split("E", 1)[0]
        sig_digits = mantissa.lstrip("-").replace(".", "").lstrip("0")
        if "e" not in value and "E" not in value and len(sig_digits) < 14:
            return value
        try:
            fval = float(value)
        except ValueError:
            return value
        if not math.isfinite(fval):
            return value
        # Preserve exact >17-digit Decimal strings whose float round-trip loses digits.
        if repr(fval) != value:
            return value
        if fval == 0:
            return "0"
        with localcontext() as ctx:
            ctx.prec = 12
            ctx.rounding = ROUND_HALF_EVEN
            dec = Decimal(repr(fval)) + Decimal(0)
        return _format_plain_decimal(dec)
    return str(value)


def _format_field_value(record: Record, instrument_id: str | None, key, value) -> str:
    if value is None or isinstance(value, bool):
        return str(value)
    if _is_price_field(key) and isinstance(value, (int, float, Decimal, str)):
        px_prec = _price_precision(record, instrument_id)
        if px_prec is not None:
            formatted = _fmt_decimal(value, px_prec)
            if formatted is not None:
                return formatted
    return _clean_float_value(value)


def _clean_signal_payload(record: Record, p: dict) -> dict:
    sym = p.get("instrument_id")
    cleaned = {}
    for k, v in p.items():
        if v is None or isinstance(v, (dict, list, bool)):
            cleaned[k] = v
        elif k in ("side", "instrument_id", "currency", "trace_id", "calculation_id"):
            cleaned[k] = v
        else:
            cleaned[k] = _format_field_value(record, sym, k, v)
    return cleaned


def _fmt_decimal(value, prec: int | None) -> str | None:
    if value is None:
        return None
    if prec is None:
        cleaned = _clean_float_value(value)
        try:
            dec = Decimal(cleaned)
        except (InvalidOperation, ValueError):
            return cleaned
        if not dec.is_finite():
            return cleaned
        if dec == 0:
            return cleaned.lstrip("-") or "0"
        return cleaned
    text = str(value)
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError):
        return text
    if not dec.is_finite():
        return text
    quant = Decimal(10) ** -prec
    rounded = dec.quantize(quant, rounding=ROUND_HALF_EVEN)
    if rounded == 0:
        return format(Decimal(0).quantize(quant), "f")
    return format(rounded, "f")


def _decimal_places(value) -> int:
    try:
        exp = Decimal(str(value)).as_tuple().exponent
        return max(0, -exp) if isinstance(exp, int) else 0
    except (InvalidOperation, ValueError):
        return 0


def _net_fee(realized: dict, prec: int | None = None) -> str | None:
    paid = realized.get("fee_gross_paid")
    rebate = realized.get("fee_gross_rebate")
    if paid is None and rebate is None:
        return None
    try:
        paid_dec = Decimal(str(paid or "0"))
        rebate_dec = Decimal(str(rebate or "0"))
        net = paid_dec - rebate_dec
        target_prec = prec
        if target_prec is None:
            places = max(_decimal_places(paid) if paid is not None else 0,
                         _decimal_places(rebate) if rebate is not None else 0)
            target_prec = places if places > 0 else None
        return _fmt_decimal(net, target_prec)
    except (InvalidOperation, ValueError):
        return str(paid or rebate)


def _format_commission(commission: str, record: Record, instrument_id: str | None) -> str:
    amount, sep, ccy = str(commission).partition(" ")
    prec = _currency_precision(record, instrument_id, ccy or None)
    formatted = _fmt_decimal(amount, prec) or amount
    return f"{formatted} {ccy}" if sep and ccy else formatted


def _ms_num(value) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        d = Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN)
        return format(d, "f")
    if isinstance(value, Decimal) and value.is_finite() and value >= 0:
        return format(value.quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN), "f")
    if isinstance(value, str):
        try:
            d = Decimal(value)
            if d.is_finite() and d >= 0:
                return format(d.quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN), "f")
        except InvalidOperation:
            pass
    return None


def _merge_na_label(labels: list[str]) -> str:
    if labels == ["滑点", "决策", "应答", "成交"]:
        return "滑点/延迟"
    if labels == ["决策", "应答", "成交"]:
        return "延迟"
    return "/".join(labels)


def _format_timing(timing: dict) -> str:
    why = timing.get("why", {}) if isinstance(timing, dict) else {}
    entries: list[tuple[str, bool, str]] = []  # (label_or_rendered, is_na, reason)
    slip = format_slippage_bps(timing.get("slippage_bps") if isinstance(timing, dict) else None)
    if slip == "NA":
        entries.append(("滑点", True, str(why.get("slippage_bps") or "")))
    else:
        entries.append((f"滑点 {slip} bps", False, ""))
    has_ms = False
    for label, key in (("决策", "decision_ms"), ("应答", "response_ms"), ("成交", "reported_ms")):
        num = _ms_num(timing.get(key) if isinstance(timing, dict) else None)
        if num is not None:
            has_ms = True
            entries.append((f"{label} {num}", False, ""))
        else:
            entries.append((label, True, str(why.get(key) or "")))

    parts: list[str] = []
    idx = 0
    while idx < len(entries):
        text_or_label, is_na, reason = entries[idx]
        if not is_na:
            parts.append(text_or_label)
            idx += 1
            continue
        labels = [text_or_label]
        idx += 1
        while idx < len(entries) and entries[idx][1] and entries[idx][2] == reason:
            labels.append(entries[idx][0])
            idx += 1
        merged = _merge_na_label(labels)
        parts.append(f"{merged} NA（{reason}）" if reason else f"{merged} NA")
    return " / ".join(parts) + (" ms" if has_ms else "")


def _batch_label(batch_id) -> str:
    """A generated 32-hex batch id reads as its first 8 characters; any other id is shown as written."""
    text = str(batch_id)
    return text[:8] if re.fullmatch(r"[0-9a-f]{32}", text) else text


def _ccy(value) -> str:
    """A currency as recorded; "" when there is none (producers up to 0.5.x wrote the string ``None``)."""
    return "" if value in (None, "None") else str(value)


def reason_text(reason: str, *, venue: str = "") -> str:
    """Translate an exact reason and keep broker-supplied details and numeric codes."""
    if match := _NATIVE_MT5_REJECTION.fullmatch(reason):
        original, code = match.groups()
        return f"{REASON_CODE_ZH.get(f'mt5 {code}', original)}（{code}）"

    head, _, detail = reason.partition(":")
    head, detail = head.strip(), detail.strip()
    if match := _NUMERIC_REASON.fullmatch(head):
        broker, code = match.groups()
        label = REASON_CODE_ZH.get(f"{(broker or venue).lower()} {code}")
        if label is not None:
            evidence = f"{code}：{detail}" if detail else code
            return f"{label}（{evidence}）"
        return f"{detail}（{code}）" if detail else reason

    label = REASON_CODE_ZH.get(head.lower())
    if label is not None:
        return f"{label}（{REASON_CODE_ZH.get(detail.lower(), detail)}）" if detail else label
    if head.startswith("EXC_"):  # an uncaught exception ended the run; its class name is the evidence
        return f"程序异常（{head[4:]}）"
    if detail and _SYMBOLIC_REASON.fullmatch(head):
        return f"{detail}（{head}）"
    # Lifecycle producers also use "submission failed (RuntimeError)".
    head, sep, detail = reason.partition(" (")
    if sep and detail.endswith(")") and (label := REASON_CODE_ZH.get(head.lower())):
        return f"{label}（{detail[:-1]}）"
    return reason


def record_need(record: Record, *, account_filter: AccountChangeFilter | None = None) -> str | None:
    """Visibility category of ``record``: None (default), 'account' (--account), 'market' (--market), or 'all' (--all)."""
    kind = record.kind
    if kind == "run_start":
        return None if record.payload.get("segment") in (None, 1) else "all"
    if kind == "account_snapshot":
        if account_filter is None or account_filter.admit(record):
            return None
        return "account"
    if kind in DEFAULT_KINDS:
        return None
    if kind in {"bar", "market_health"}:
        return "market"
    return "all"


def should_show(record: Record, *, account: bool = False, market: bool = False, show_all: bool = False,
                account_filter: AccountChangeFilter | None = None) -> bool:
    """Console & CLI default filter; ``account`` shows all snapshots, ``market`` shows bars and market health."""
    if show_all:
        if record.kind == "account_snapshot" and account_filter is not None:
            account_filter.admit(record)
        return True
    if record.kind == "account_snapshot":
        if account:
            if account_filter is not None:
                account_filter.admit(record)
            return True
        return account_filter.admit(record) if account_filter is not None else True
    if record.kind == "run_start":
        return record.payload.get("segment") in (None, 1)
    if record.kind in DEFAULT_KINDS:
        return True
    return market and record.kind in {"bar", "market_health"}


def _render_order_event(record: Record, timing: dict | None) -> list[str]:
    kind, p = record.kind, record.payload
    fields: list[str] = []
    side = _val(p["order_side"]) if p.get("order_side") else None
    qty = p.get("last_qty") or p.get("quantity")
    sym = p.get("instrument_id")
    px_raw = p.get("last_px") or p.get("price")
    px_prec = _price_precision(record, sym)
    px = _fmt_decimal(px_raw, px_prec) if px_raw is not None else None
    head = " ".join(part for part in (side, str(qty) if qty is not None else None, sym) if part)
    if px is not None:
        head = f"{head} @{px}" if head else f"@{px}"
    if head:
        fields.append(head)
    if kind == "order_initialized" and p.get("order_type"):
        fields.append(f"类型 {_val(p['order_type'])}")
    if kind == "order_filled":
        if p.get("commission"):
            fields.append(f"费用 {_format_commission(p['commission'], record, sym)}")
        if p.get("liquidity_side") and p["liquidity_side"] != "NO_LIQUIDITY_SIDE":
            fields.append(f"流动性 {_val(p['liquidity_side'])}")
    elif kind == "order_fill_voided" and p.get("trade_id"):
        fields.append(f"成交 {p['trade_id']}")
    elif kind == "order_accepted" and p.get("venue_order_id"):
        fields.append(f"交易所单 {p['venue_order_id']}")
    if isinstance(p.get("reason"), str) and p["reason"]:
        venue = sym.rpartition(".")[2].lower() if sym else ""
        if venue not in {"mt5", "ibkr"}:
            venue = record.identity.get("adapter") or record.identity.get("source", "")
        fields.append(f"原因 {reason_text(p['reason'], venue=venue)}")
    if p.get("reason_class") in REASON_CLASS_ZH:
        fields.append(f"类别 {REASON_CLASS_ZH[p['reason_class']]}")
    if p.get("client_order_id"):
        fields.append(f"订单 {short_order_id(p['client_order_id'])}")
    if kind == "order_filled" and timing is not None:
        fields.append(_format_timing(timing))
    return fields


def _render_fields(record: Record, timing: dict | None) -> list[str]:
    kind, p = record.kind, record.payload
    if kind.startswith("order_") and kind not in ("order_intent", "order_notify"):
        return _render_order_event(record, timing)
    if kind == "order_intent":
        fields = []
        sym = p.get("instrument_id")
        px_prec = _price_precision(record, sym)
        head = " ".join(part for part in (_val(p["side"]) if p.get("side") else None, p.get("quantity"), sym) if part)
        if p.get("price") is not None:
            px_txt = _fmt_decimal(p["price"], px_prec)
            head = f"{head} @{px_txt}" if head else f"@{px_txt}"
        if head:
            fields.append(head)
        if "quote" in p and isinstance(p["quote"], dict):
            q = p["quote"]
            q_px = _fmt_decimal(q.get("price"), px_prec) if q.get("price") is not None else "NA"
            ref = f"{q_px} {q.get('price_currency', '')}".rstrip()
            fields.append(f"参考价 {ref}")
        if "pre_position" in p and isinstance(p["pre_position"], dict):
            pre = p["pre_position"]
            pre_side = pre.get("side")
            pre_text = _val(pre_side) if pre_side == "FLAT" else f"{_val(pre_side)} {pre.get('quantity', '')}".rstrip()
            fields.append(f"下单前 {pre_text}")
        if p.get("purpose"):
            fields.append(f"用途 {_val(p['purpose'])}")
        if p.get("client_order_id"):
            fields.append(f"订单 {short_order_id(p['client_order_id'])}")
        return fields
    if kind == "market_quote":
        fields = []
        sym = p.get("instrument_id")
        px_prec = _price_precision(record, sym)
        if sym:
            fields.append(sym)
        bid_txt = _fmt_decimal(p["bid_price"], px_prec)
        ask_txt = _fmt_decimal(p["ask_price"], px_prec)
        fields.append(f"买一 {bid_txt} / 卖一 {ask_txt}")
        if p.get("client_order_id"):
            fields.append(f"订单 {short_order_id(p['client_order_id'])}")
        return fields
    if kind == "fill_detail":
        realized = p["realized"]
        sym = p.get("instrument_id")
        ccy = realized.get("ccy")
        amt_prec = _currency_precision(record, sym, ccy)
        fields = []
        if sym:
            fields.append(sym)
        if realized.get("amount") is not None:
            amt_txt = _fmt_decimal(realized["amount"], amt_prec)
            pnl = f"{amt_txt} {ccy or ''}".rstrip()
        else:
            pnl = _val(realized.get("status", "unknown"))
        fields.append(f"已实现盈亏 {pnl}")
        if realized.get("gross_realized_pnl") is not None:
            fields.append(f"毛盈亏 {_fmt_decimal(realized['gross_realized_pnl'], amt_prec)}")
        fee = _net_fee(realized, amt_prec)
        if fee is not None:
            fields.append(f"费用 {fee}")
        if p.get("client_order_id"):
            fields.append(f"订单 {short_order_id(p['client_order_id'])}")
        return fields
    if kind == "order_notify":
        fields = []
        if p.get("instrument_id"):
            fields.append(p["instrument_id"])
        if p.get("status") is not None:
            fields.append(f"状态 {_val(str(p['status']))}")
        if p.get("cumulative_filled_qty") is not None:
            fields.append(f"累计成交 {_clean_qty(p['cumulative_filled_qty'])}")
        if p.get("client_order_id"):
            fields.append(f"订单 {short_order_id(p['client_order_id'])}")
        return fields
    if kind == "account_snapshot":
        account = record.ext.get("account", {})
        state = p.get("state", {})
        balances = state.get("balances") if isinstance(state, dict) else None
        bal_ccy = balances[0].get("currency") if isinstance(balances, list) and balances and isinstance(balances[0], dict) else None
        acct_ccy = _ccy(account.get("currency") or state.get("base_currency")) if isinstance(state, dict) else None
        exposure = record.ext.get("gross_exposure")
        exp_ccy = exposure.get("ccy") if isinstance(exposure, dict) else None
        scalar_prec = _currency_precision(record, None, acct_ccy or bal_ccy or exp_ccy)
        fields = []
        for label, key in (("权益", "equity"), ("余额", "balance"), ("可用", "available_margin"), ("已用", "margin_used")):
            if key in account:
                value = used_margin(account, state) if key == "margin_used" else account[key]
                if value is None:
                    continue
                fields.append(f"{label} {_fmt_decimal(value, scalar_prec)}")
        if exposure:
            exp_prec = _currency_precision(record, None, exp_ccy or acct_ccy or bal_ccy)
            exp_txt = _fmt_decimal(exposure.get("value"), exp_prec)
            fields.append(f"总敞口 {exp_txt} {exp_ccy or ''}".rstrip())
        positions = p["positions"]
        fields.append(f"持仓 {len(positions['reports'])}个" + ("" if positions["complete"] else "（不完整）"))
        return fields
    if kind == "session_close":
        fields = [str(p[k]) for k in ("calendar", "trade_date") if p.get(k)]
        if "account" in p:
            ccy = _ccy(p["account"].get("ccy"))
            eq_prec = _currency_precision(record, None, ccy or None)
            eq_txt = _fmt_decimal(p["account"].get("equity"), eq_prec) or "NA"
            fields.append(f"权益 {eq_txt} {ccy}".rstrip())
        if p.get("late_sample"):
            fields.append("补采")
        return fields
    if kind == "bar":
        px_prec = _price_precision(record, p.get("i"))
        o, h, l, c = (_fmt_decimal(p[k], px_prec) for k in ("o", "h", "l", "c"))
        return [f"{p['i']} 开{o} 高{h} 低{l} 收{c} 量{p.get('v', '0')}"]
    if kind == "market_health":
        fields = [p["instrument_id"]] if p.get("instrument_id") else []
        if "session_active" in p:
            fields.append("会话有效" if p["session_active"] else "休市")
        if "subscription_expected" in p:
            fields.append("已订阅" if p["subscription_expected"] else "未订阅")
        return fields or ["正常"]
    if kind == "heartbeat":
        return [_val(p["state"])] if p.get("state") else ["存活"]
    if kind == "signal":
        p = _clean_signal_payload(record, p)
        fields = []
        sym = p.get("instrument_id")
        px_prec = _price_precision(record, sym)
        if p.get("side") is not None:
            fields.append(f"方向 {_val(p['side'])}")
        if sym is not None:
            fields.append(f"标的 {sym}")
        if p.get("target_position") is not None:
            fields.append(f"目标持仓 {p['target_position']}")
        if p.get("mid_price") is not None:
            mid_txt = _fmt_decimal(p["mid_price"], px_prec)
            ccy = f" {p['currency']}" if p.get("currency") else ""
            fields.append(f"中间价 {mid_txt}{ccy}")
        handled = {"side", "instrument_id", "target_position", "mid_price", "currency", "trace_id", "calculation_id", "client_order_id", "origin"}
        for k, v in p.items():
            if k not in handled and v is not None and not isinstance(v, (dict, list)):
                fields.append(f"{k} {v}")
        return fields
    if kind == "risk_check":
        fields = ["通过" if p.get("passed") else "不通过"]
        if p.get("reason"):
            fields.append(reason_text(str(p["reason"])))
        return fields
    if kind == "exception":
        fields = []
        if p.get("operation"):
            fields.append(str(p["operation"]))
        if p.get("exception_type"):
            fields.append(str(p["exception_type"]))
        msg = p.get("reason") or p.get("message")
        if msg:
            fields.append(f"原因 {reason_text(str(msg))}")
        if p.get("client_order_id"):
            fields.append(f"订单 {short_order_id(p['client_order_id'])}")
        return fields or [p.get("exception_id", "")]
    if kind == "lifecycle":
        phase = reason_text(_val(p.get("phase", "")))
        if p.get("state"):
            phase = f"{phase} {reason_text(_val(p['state']))}"
        fields = [phase] if phase else []
        if p.get("symbol"):
            fields.append(str(p["symbol"]))
        if p.get("reason"):
            fields.append(f"原因 {reason_text(str(p['reason']))}")
        return fields
    if kind == "rebalance_batch":
        fields = [f"批次 {_batch_label(p['batch_id'])}", _val(p["phase"])]
        if p.get("status"):
            fields.append(f"状态 {_val(p['status'])}")
        if p.get("targets_count") is not None:
            fields.append(f"目标 {p['targets_count']}")
        if p.get("reason"):
            fields.append(f"原因 {reason_text(str(p['reason']))}")
        return fields
    if kind == "instrument_status":
        fields = [p["instrument_id"], str(p["action"])]
        if "is_trading" in p:
            fields.append("可交易" if p["is_trading"] else "不可交易")
        if p.get("reason"):
            fields.append(f"原因 {reason_text(str(p['reason']))}")
        return fields
    if kind == "run_start":
        return [f"{label} {p[key]}" for label, key in (
            ("来源", "source"), ("策略", "strategy_id"), ("账户", "account_id"), ("TradeLearn", "trade_learn"),
        ) if p.get(key)]
    if kind == "calculation":
        return [f"ID {p['calculation_id']}"] + [f"{k} {_format_field_value(record, p.get('instrument_id'), k, v)}"
                                                for k, v in p.items() if k != "calculation_id" and v is not None and not isinstance(v, (dict, list))]
    if kind == "ext":
        return [p["name"]] + ([f"{k}={_format_field_value(record, p.get('instrument_id'), k, v)}"
                                for k, v in p["fields"].items() if v is not None and not isinstance(v, (dict, list))][:4]
                               if isinstance(p.get("fields"), dict) else [])
    return [f"{k} {_format_field_value(record, p.get('instrument_id'), k, v)}"
            for k, v in p.items() if v is not None and not isinstance(v, (dict, list))]


def render_record(record: Record, *, timing: dict | None = None) -> Rendered:
    stage = NAMES.get(record.kind, record.kind)
    clock = record.ts if record.ts is not None else record.obs
    date_str, time_ms, full_ts = _tokyo_parts(clock)
    body = "  ".join(part for part in _render_fields(record, timing) if part)
    text = f"{time_ms}  {_pad_stage(stage)}{body}".rstrip()
    category = record_category(record)
    return Rendered(
        text=text,
        kind=record.kind,
        stage=stage,
        hidden_by_default=not should_show(record),
        timestamp=full_ts,
        date=date_str,
        time=time_ms,
        body=body,
        category=category,
        attention=(category == "danger"),
    )


class ConsoleLogEmitter:
    """Streaming console renderer shared by live strategies: bounded TimingIndex + AccountChangeFilter."""

    def __init__(self, *, stream=None, max_orders: int = 1024, max_pending_fills: int = 64,
                 account_filter: AccountChangeFilter | None = None):
        self._stream = stream
        self._timing = TimingIndex(max_orders=max_orders)
        self._account_filter = account_filter if account_filter is not None else AccountChangeFilter()
        self._max_pending = max_pending_fills
        self._pending_fills: OrderedDict[tuple[str, str, str], Record] = OrderedDict()
        self._last_date: str | None = None

    def _out(self):
        return sys.stdout if self._stream is None else self._stream

    def _write_rendered(self, rendered: Rendered, record: Record) -> None:
        out = self._out()
        if rendered.date != self._last_date:
            p = record.payload if record.kind == "run_start" else record.identity
            out.write(format_date_banner(rendered.date, p.get("strategy_id"), p.get("account_id")) + "\n")
            self._last_date = rendered.date
        out.write(rendered.text + "\n")
        flush = getattr(out, "flush", None)
        if callable(flush):
            flush()

    def _emit_fill(self, record: Record) -> None:
        timing = self._timing.for_fill(record)
        self._write_rendered(render_record(record, timing=timing), record)

    def _flush_matching(self, run: str, cid: str, trade_ids: set[str] | None = None) -> None:
        keys = [k for k in self._pending_fills if k[0] == run and k[1] == cid and (trade_ids is None or k[2] in trade_ids)]
        for key in keys:
            self._emit_fill(self._pending_fills.pop(key))

    def _has_pending_for(self, run: str, cid: str) -> bool:
        return any(k[0] == run and k[1] == cid for k in self._pending_fills)

    def emit(self, record: Record) -> None:
        self._timing.feed(record)
        kind, p = record.kind, record.payload
        cid = p.get("client_order_id")
        if kind == "order_filled" and cid:
            trade_id = p.get("trade_id") or ""
            order = self._timing.order(record.run, cid)
            has_receipt = order is not None and any(trade_id in trades for _, trades, _ in order.receipts)
            if order is not None and order.origin == "tl_callback_entry" and not has_receipt:
                key = (record.run, cid, trade_id)
                self._pending_fills[key] = record
                self._pending_fills.move_to_end(key)
                while len(self._pending_fills) > self._max_pending:
                    _, oldest = self._pending_fills.popitem(last=False)
                    self._emit_fill(oldest)
                return
            self._emit_fill(record)
            return
        if kind == "order_notify" and cid:
            status = str(p.get("status", ""))
            trades = set(p.get("trade_ids") or ())
            if status in _TERMINAL_NOTIFY_STATUSES:
                self._flush_matching(record.run, cid)
            elif trades:
                self._flush_matching(record.run, cid, trades)
            if should_show(record, account_filter=self._account_filter):
                self._write_rendered(render_record(record), record)
            if status in _TERMINAL_NOTIFY_STATUSES and not self._has_pending_for(record.run, cid):
                self._timing.release(record.run, cid)
            return
        if kind == "fill_detail" and cid:
            trade_id = p.get("trade_id")
            if trade_id:
                self._flush_matching(record.run, cid, {trade_id})
            if should_show(record, account_filter=self._account_filter):
                self._write_rendered(render_record(record), record)
            return
        if kind in _TERMINAL_ORDER_KINDS and cid:
            self._flush_matching(record.run, cid)
            if should_show(record, account_filter=self._account_filter):
                self._write_rendered(render_record(record), record)
            self._timing.release(record.run, cid)
            return
        if should_show(record, account_filter=self._account_filter):
            self._write_rendered(render_record(record), record)

    def flush(self) -> None:
        while self._pending_fills:
            _, record = self._pending_fills.popitem(last=False)
            self._emit_fill(record)
            cid = record.payload.get("client_order_id")
            if cid and not self._has_pending_for(record.run, cid):
                self._timing.release(record.run, cid)


def _run_of_line(line: str) -> str | None:
    try:
        obj = json.loads(line)
        return obj["run"] if isinstance(obj, dict) and isinstance(obj.get("run"), str) else None
    except (TypeError, ValueError, KeyError):
        return None


def render_lines(lines, *, known=None, account: bool = False, market: bool = False, show_all: bool = False,
                 run: str | None = None, include_hidden: bool = True,
                 account_filter: AccountChangeFilter | None = None) -> list[RenderedLine]:
    """Single entry point to decode, compute timing/slippage, apply AccountChangeFilter, and render JSONL lines."""
    raw_lines = [line.rstrip("\n") for line in lines if line and line.rstrip("\n")]
    runs = {_run_of_line(line) for line in raw_lines} - {None}
    starts = dict(known or {})
    for r_id in runs:
        found = run_start_of(r_id, raw_lines)
        if found is not None:
            starts[r_id] = found
    index, decoded = TimingIndex(), []
    for line in raw_lines:
        r_id = _run_of_line(line)
        try:
            record = decode_line(line, starts.get(r_id))
        except RetiredKind:
            continue
        except (InvalidRecord, ValueError) as exc:
            decoded.append((line, r_id, None, str(exc)))
            continue
        index.feed(record)
        decoded.append((line, r_id, record, None))

    flt = account_filter if account_filter is not None else AccountChangeFilter()
    rows: list[RenderedLine] = []
    for line, r_id, record, error in decoded:
        if record is None:
            if run is not None and r_id != run:
                continue
            rows.append(RenderedLine(
                raw=line, text=f"[不合规] {error}", kind="invalid", stage="异常",
                hidden_by_default=False, timestamp="", date="",
                time="", body=f"[不合规] {error}", category="danger", attention=True,
                need=None, run=r_id, invalid=True, missing_run_start=bool(r_id and r_id not in starts),
            ))
            continue
        if run is not None and record.run != run:
            continue
        need = record_need(record, account_filter=flt)
        hidden = need is not None
        visible = show_all or need is None or (account and need == "account") or (market and need == "market")
        if not include_hidden and not visible:
            continue
        timing = index.for_fill(record) if record.kind == "order_filled" else None
        rendered = render_record(record, timing=timing)
        clock = record.ts if record.ts is not None else record.obs
        ident = record.payload if record.kind == "run_start" else record.identity
        rows.append(RenderedLine(
            raw=line, text=rendered.text, kind=rendered.kind, stage=rendered.stage,
            hidden_by_default=hidden, timestamp=rendered.timestamp,
            date=rendered.date, time=rendered.time, body=rendered.body,
            category=rendered.category, attention=rendered.attention, need=need, run=record.run,
            strategy_id=ident.get("strategy_id"), account_id=ident.get("account_id"),
            clock_ns=clock,
        ))
    return rows
