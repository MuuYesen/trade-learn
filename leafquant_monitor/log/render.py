"""The only renderer of the trading log format (console, ``tradelearn logs``, Ledger log page share it).

Presentation only: it never computes timing or economic values from raw clocks. Delay values come from the Monitor's
``log.timing`` (``timing``), words match the notifications (决策延迟 / 应答延迟 / 成交延迟); without ``timing`` (a local
view) the delay rows are not shown at all, with ``timing`` a missing value shows ``NA``. Times are Tokyo time.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from datetime import datetime, timedelta, timezone

from .decode import Record

JST = timezone(timedelta(hours=9), "JST")

STAGES = {
    "signal": "SIGNAL_START", "risk_check": "RISK_CHECK", "order_submitted": "ORDER_SEND",
    "order_accepted": "EXCHANGE_ACK", "order_filled": "ORDER_FILL", "order_canceled": "ORDER_CANCEL",
    "order_rejected": "EXCEPTION", "order_denied": "EXCEPTION", "exception": "EXCEPTION",
}
NAMES = {
    "run_start": "运行开始", "bar": "K线", "order_intent": "下单意图", "order_initialized": "订单创建",
    "order_denied": "订单拒绝(本地)", "order_submitted": "订单提交", "order_accepted": "交易所确认",
    "order_rejected": "订单被拒", "order_canceled": "订单撤销", "order_expired": "订单过期",
    "order_updated": "订单修改", "order_filled": "订单成交", "order_notify": "订单通知",
    "account_snapshot": "账户快照", "session_close": "收盘记录", "heartbeat": "心跳", "market_health": "行情健康",
    "risk_check": "风控检查", "signal": "信号", "calculation": "计算", "exception": "异常", "lifecycle": "运行状态", "rebalance_batch": "调仓批次",
    "ext": "扩展信息", "broker_daily": "券商日结", "fill_detail": "成交明细", "order_margin": "开仓保证金估计",
}
ENUMS = {"BUY": "买入", "SELL": "卖出", "MARKET": "市价", "LIMIT": "限价", "STOP_MARKET": "止损市价",
         "STOP_LIMIT": "止损限价", "TAKER": "吃单", "MAKER": "挂单", "LONG": "多", "SHORT": "空", "FLAT": "空仓"}
TRADE_KINDS = {"order_intent", "order_initialized", "order_submitted", "order_accepted", "order_filled",
               "order_canceled", "order_expired", "order_updated", "order_rejected", "order_denied", "signal",
               "risk_check", "session_close", "lifecycle", "run_start", "rebalance_batch"}
ERROR_KINDS = {"exception", "order_rejected", "order_denied"}
# Reason classes (format.json reason_class) and the broker reason codes that read as one cause; every reader (Ledger,
# Sentinel, Review) shows these words from here, none keeps its own mapping.
REASON_CLASS_ZH = {"limit_up": "涨停", "limit_down": "跌停", "suspended": "停牌", "price_band": "价格带限制", "other": "其他"}
REASON_CODE_ZH = {"MARKET_CLOSED": "市场休市"}
MT5_RETCODE_ZH = {"10018": "市场休市"}


@dataclass(frozen=True)
class Rendered:
    stage: str
    text: str
    timestamp: str


def tokyo(ns: int) -> str:
    """Tokyo wall time with nanoseconds: 2026-12-19 21:30:15.449382900 JST."""
    seconds, nanos = divmod(int(ns), 1_000_000_000)
    return datetime.fromtimestamp(seconds, JST).strftime("%Y-%m-%d %H:%M:%S") + f".{nanos:09d} JST"


def _ms(value) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return f"{value:.3f}".rstrip("0").rstrip(".") + " ms"
    if isinstance(value, str) and value.replace(".", "", 1).isdigit():
        return f"{value} ms"
    return "NA"


def _val(value) -> str:
    return ENUMS.get(value, str(value)) if isinstance(value, str) else str(value)


def reason_text(reason: str) -> str:
    """The Chinese reading of a rejection/denial/cancel reason; unknown reasons stay as the source wrote them."""
    code, sep, rest = reason.partition(":")
    if code.strip() in REASON_CODE_ZH:
        rest = rest.strip()
        return REASON_CODE_ZH[code.strip()] + (f"（{rest}）" if rest else "")
    match = re.search(r"\((\d{5})\)\s*$", reason)
    if match and match.group(1) in MT5_RETCODE_ZH:
        return f"{MT5_RETCODE_ZH[match.group(1)]}（{reason}）"
    return reason


def _take(rows, label, payload, *keys, translate=False):
    for key in keys:
        if key in payload and not isinstance(payload[key], (dict, list)):
            rows.append(f"{label}：{_val(payload[key]) if translate else payload[key]}")
            return


def should_show(record: Record, *, account=False, market=False) -> bool:
    """Console default: trades and errors only; account changes and market data are opt-in."""
    if record.kind in TRADE_KINDS | ERROR_KINDS or record.kind == "order_notify":
        return True
    return (account and record.kind == "account_snapshot") or (market and record.kind in {"bar", "market_health"})


def render_record(record: Record, *, timing: dict | None = None) -> Rendered:
    stage = STAGES.get(record.kind, "FACT")
    p, rows = record.payload, []
    kind = record.kind
    if kind.startswith("order_") and kind not in ("order_intent", "order_notify"):
        _take(rows, "标的", p, "instrument_id")
        _take(rows, "方向", p, "order_side", translate=True)
        _take(rows, "数量", p, "last_qty", "quantity")
        _take(rows, "价格", p, "last_px", "price")
        _take(rows, "类型", p, "order_type", translate=True)
        if kind == "order_filled":
            if timing is not None:  # delays are computed by log.timing; a view without ``timing`` shows no rows
                why = timing.get("why", {})
                for label, key in (("决策延迟", "decision_ms"), ("应答延迟", "response_ms"), ("成交延迟", "reported_ms")):
                    value = _ms(timing.get(key))
                    rows.append(f"{label}：{value}" + (f"（{why[key]}）" if value == "NA" and key in why else ""))
            if p.get("commission"):
                rows.append(f"费用：{p['commission']}")
            _take(rows, "流动性", p, "liquidity_side", translate=True)
        if isinstance(p.get("reason"), str):
            rows.append(f"原因：{reason_text(p['reason'])}")
        if p.get("reason_class") in REASON_CLASS_ZH:
            rows.append(f"原因类别：{REASON_CLASS_ZH[p['reason_class']]}")
        _take(rows, "订单", p, "client_order_id")
        _take(rows, "交易所订单", p, "venue_order_id")
        _take(rows, "成交", p, "trade_id")
        _take(rows, "持仓", p, "position_id")
    elif kind == "order_intent":
        _take(rows, "标的", p, "instrument_id")
        _take(rows, "方向", p, "side", translate=True)
        _take(rows, "数量", p, "quantity")
        _take(rows, "用途", p, "purpose")
        if "quote" in p:
            rows.append(f"下单参考价：{p['quote'].get('price', 'NA')} {p['quote'].get('price_currency', '')}".rstrip())
        if "pre_position" in p:
            pre = p["pre_position"]
            rows.append(f"下单前持仓：{_val(pre.get('side'))} {pre.get('quantity')}")
        _take(rows, "订单", p, "client_order_id")
    elif kind == "order_notify":
        _take(rows, "订单", p, "client_order_id")
        _take(rows, "状态", p, "status")
        _take(rows, "累计成交", p, "cumulative_filled_qty")
    elif kind == "account_snapshot":
        account = record.ext.get("account", {})
        for label, key in (("权益", "equity"), ("余额", "balance"), ("可用保证金", "available_margin"),
                           ("已用保证金", "margin_used")):
            if key in account:
                rows.append(f"{label}：{account[key]}")
        exposure = record.ext.get("gross_exposure")
        if exposure:
            rows.append(f"总敞口：{exposure.get('value')} {exposure.get('ccy', '')}".rstrip())
        positions = p["positions"]
        rows.append(f"持仓：{len(positions['reports'])} 个" + ("" if positions["complete"] else "（不完整）"))
    elif kind == "session_close":
        _take(rows, "日历", p, "calendar")
        _take(rows, "收盘日", p, "trade_date")
        if "late_sample" in p:
            rows.append("补采：是")
        if "account" in p:
            rows.append(f"权益：{p['account'].get('equity', 'NA')} {p['account'].get('ccy', '')}".rstrip())
    elif kind == "fill_detail":
        realized = p["realized"]
        _take(rows, "成交", p, "trade_id")
        _take(rows, "订单", p, "client_order_id")
        if realized.get("amount") is not None:
            rows.append(f"已实现盈亏：{realized['amount']} {realized.get('ccy', '')}".rstrip())
        else:
            rows.append(f"已实现盈亏：{realized['status']}")
        for label, key in (("毛盈亏", "gross_realized_pnl"), ("隔夜利息", "swap"), ("费用支付", "fee_gross_paid"),
                           ("费用返还", "fee_gross_rebate")):
            if key in realized:
                rows.append(f"{label}：{realized[key]}")
    elif kind == "broker_daily":
        _take(rows, "交易日", p, "trade_date")
        rows.append(f"成交 {len(p['fills'])} 笔，持仓 {len(p['positions'])} 个，资金流水 {len(record.ext.get('broker_flows', []))} 条")
        incomplete = [k for k, v in p["complete"].items() if not v]
        if incomplete:
            rows.append("不完整：" + "、".join(incomplete))
    elif kind == "bar":
        rows.append(f"{p['i']} 开{p['o']} 高{p['h']} 低{p['l']} 收{p['c']}")
    elif kind == "run_start":
        _take(rows, "来源", p, "source")
        _take(rows, "策略", p, "strategy_id")
        _take(rows, "账户", p, "account_id")
        _take(rows, "TradeLearn", p, "trade_learn")
    else:
        for key, value in p.items():
            if not isinstance(value, (dict, list)):
                rows.append(f"{key}：{value}")
    when = tokyo(record.ts if record.ts is not None else record.obs)
    head = f"【{NAMES.get(kind, kind)}】"
    return Rendered(stage=stage, timestamp=when, text="\n".join([head, when, *rows]))
