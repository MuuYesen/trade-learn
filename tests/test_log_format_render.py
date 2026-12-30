import io
import json
from pathlib import Path

from leafquant_monitor.log import (
    DEFAULT_KINDS,
    FORMAT,
    NAMES,
    ConsoleLogEmitter,
    Decoder,
    decode_line,
    render_record,
    should_show,
    tokyo,
)
from leafquant_monitor.log.decode import Record
import leafquant_monitor.log.render as render_mod
from leafquant_monitor.log.timing import TimingIndex
from tests.samples import FULL as FULL_DEMO

T0 = 1797670154344000000
MT5_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mt5_roundtrip_20261227.jsonl"


def _records():
    decoder = Decoder()
    return [decoder.feed(line) for line in FULL_DEMO.read_text().splitlines()]


def _rec(kind, payload, *, ts=T0, obs=T0, mono=None, ext=None):
    return Record(kind=kind, run="r", seq=1, obs=obs, ts=ts, mono=mono, payload=payload, ext=ext or {}, identity={})


def test_tokyo_time_and_unified_chinese_stage_names():
    assert tokyo(T0).endswith("JST") and tokyo(T0).startswith("2026-12-19 ")
    assert not hasattr(render_mod, "STAGES")
    for rec in _records():
        rendered = render_record(rec)
        assert rendered.kind == rec.kind
        assert rendered.stage == NAMES[rec.kind]
        assert rendered.hidden_by_default == (not should_show(rec))
        assert "\n" not in rendered.text
        assert NAMES[rec.kind] in rendered.text


def test_every_kind_in_format_renders_one_readable_line():
    samples = {
        "run_start": ({"source": "S", "strategy_id": "STRAT-1", "account_id": "ACC-1", "trade_learn": "0.5.9", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC"}, {}),
        "order_intent": ({"client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5", "side": "BUY", "quantity": "0.01", "decision_mono_ns": 100, "submit_mono_ns": 110, "timing_origin": "tl_callback_entry", "purpose": "trade", "quote": {"price": "49287.23", "price_currency": "USD"}, "pre_position": {"quantity": "0", "side": "FLAT"}}, {}),
        "market_quote": ({"client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5", "quote_source": "bbo", "bid_price": "49282.23", "ask_price": "49287.23", "ts_event_ns": T0}, {}),
        "order_initialized": ({"type": "OrderInitialized", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "order_side": "BUY", "order_type": "MARKET", "quantity": "0.01", "event_id": "e1", "ts_event": T0, "ts_init": T0}, {}),
        "order_submitted": ({"type": "OrderSubmitted", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e2", "ts_event": T0, "ts_init": T0}, {}),
        "order_accepted": ({"type": "OrderAccepted", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "venue_order_id": "2196279264", "event_id": "e3", "ts_event": T0, "ts_init": T0}, {}),
        "order_notify": ({"client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5", "status": "1", "cumulative_filled_qty": "-0.0"}, {}),
        "order_filled": ({"type": "OrderFilled", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "venue_order_id": "2196279264", "trade_id": "T1", "order_side": "BUY", "last_qty": "0.01", "last_px": "49286.45", "currency": "USD", "liquidity_side": "NO_LIQUIDITY_SIDE", "commission": "0.00 USD", "position_id": "2196279264", "event_id": "e4", "ts_event": T0, "ts_init": T0}, {}),
        "fill_detail": ({"trade_id": "T1", "client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5", "realized": {"status": "not_applicable", "position_effect": "OPEN", "fee_gross_paid": "0.00", "fee_gross_rebate": "0.00"}}, {}),
        "order_fill_voided": ({"type": "OrderFillVoided", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "trade_id": "T1", "order_side": "BUY", "last_qty": "0.01", "event_id": "e5", "ts_event": T0, "ts_init": T0}, {}),
        "order_rejected": ({"type": "OrderRejected", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "reason": "MARKET_CLOSED: closed", "reason_class": "other", "event_id": "e6", "ts_event": T0, "ts_init": T0}, {}),
        "order_denied": ({"type": "OrderDenied", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "reason": "limit", "reason_class": "price_band", "event_id": "e7", "ts_event": T0, "ts_init": T0}, {}),
        "order_canceled": ({"type": "OrderCanceled", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "reason": "user", "event_id": "e8", "ts_event": T0, "ts_init": T0}, {}),
        "order_expired": ({"type": "OrderExpired", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e9", "ts_event": T0, "ts_init": T0}, {}),
        "order_updated": ({"type": "OrderUpdated", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "quantity": "0.02", "price": "49300", "event_id": "e10", "ts_event": T0, "ts_init": T0}, {}),
        "order_pending_update": ({"type": "OrderPendingUpdate", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e11", "ts_event": T0, "ts_init": T0}, {}),
        "order_pending_cancel": ({"type": "OrderPendingCancel", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e12", "ts_event": T0, "ts_init": T0}, {}),
        "order_modify_rejected": ({"type": "OrderModifyRejected", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "reason": "too late", "event_id": "e13", "ts_event": T0, "ts_init": T0}, {}),
        "order_cancel_rejected": ({"type": "OrderCancelRejected", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "reason": "filled", "event_id": "e14", "ts_event": T0, "ts_init": T0}, {}),
        "order_triggered": ({"type": "OrderTriggered", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e15", "ts_event": T0, "ts_init": T0}, {}),
        "order_emulated": ({"type": "OrderEmulated", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e16", "ts_event": T0, "ts_init": T0}, {}),
        "order_released": ({"type": "OrderReleased", "instrument_id": "BTCUSD.MT5", "client_order_id": "M1798303454002096164819", "event_id": "e17", "ts_event": T0, "ts_init": T0}, {}),
        "account_snapshot": ({"state": {"balances": [{"currency": "USD"}], "ts_event": T0}, "positions": {"complete": True, "reports": []}, "open_orders": {"complete": True, "reports": []}}, {"account": {"equity": "1000.00", "balance": "1000.00"}, "gross_exposure": {"value": "0", "ccy": "USD"}}),
        "session_close": ({"calendar": "XNYS", "trade_date": "2026-12-26", "account": {"equity": "1000.00", "ccy": "USD"}, "late_sample": True}, {}),
        "bar": ({"i": "BTCUSD.MT5", "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "10"}, {}),
        "heartbeat": ({"state": "ok"}, {}),
        "market_health": ({"instrument_id": "BTCUSD.MT5", "session_active": True, "subscription_expected": True}, {}),
        "risk_check": ({"risk_check_id": "rc1", "passed": True, "reason": "policy"}, {}),
        "signal": ({"trace_id": "t1", "side": "BUY", "instrument_id": "BTCUSD.MT5", "logic": "sma", "mid_price": "100"}, {}),
        "calculation": ({"calculation_id": "calc1", "status": "ok"}, {}),
        "exception": ({"exception_id": "ex1", "operation": "submit_order", "exception_type": "RuntimeError", "reason": "timeout", "client_order_id": "M1798303454002096164819"}, {}),
        "lifecycle": ({"phase": "startup_flatten", "state": "engaged", "reason": "owned"}, {}),
        "rebalance_batch": ({"batch_id": "B1", "phase": "completed", "status": "succeeded", "targets_count": 5}, {}),
        "instrument_status": ({"instrument_id": "BTCUSD.MT5", "action": "TRADING", "ts_event": T0, "is_trading": True}, {}),
        "ext": ({"name": "mt5_deal", "fields": {"ticket": 1}}, {}),
    }
    assert set(samples) == set(FORMAT["kinds"]) == set(NAMES)
    assert render_mod.STAGE_NAMES is NAMES
    for kind, (payload, ext) in samples.items():
        r = render_record(_rec(kind, payload, ext=ext))
        assert "\n" not in r.text
        assert r.stage == NAMES[kind]
        assert NAMES[kind] in r.text
        assert len(r.date) == 10 and r.text[:12].count(":") == 2 and "." in r.text[:12]


def test_render_lines_single_entry_point():
    from leafquant_monitor.log import STAGE_NAMES, render_lines
    assert STAGE_NAMES is NAMES
    ident = {
        "source": "IC-MT5-DEMO", "strategy_id": "MT5ICSECOND-001", "account_id": "MT5-53177800",
        "trade_learn": "0.5.9", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC",
    }
    rows = render_lines(MT5_GOLDEN.read_text().splitlines(), known={"eca1f9b0d200dcde3a8e6d64bd70089d": ident})
    assert len(rows) == 20
    fills = [r for r in rows if r.kind == "order_filled"]
    assert len(fills) == 2
    assert "滑点 0.158 bps / 决策 0.9 / 应答 457.5 / 成交 464.7 ms" in fills[0].text
    assert all(r.stage == STAGE_NAMES[r.kind] for r in rows)
    assert any(r.hidden_by_default for r in rows if r.kind == "order_notify")
    assert all(not r.hidden_by_default for r in rows if r.kind == "order_filled")


def test_translations_and_fill_timing_formatting():
    # Status codes 1..8 per backtrader + -0.0 normalization
    expected_statuses = {
        "1": "已提交", "2": "已受理", "3": "部分成交", "4": "已完成",
        "5": "已撤销", "6": "已过期", "7": "保证金不足", "8": "已拒绝",
    }
    for code, zh in expected_statuses.items():
        rendered = render_record(_rec("order_notify", {
            "client_order_id": "M1798303454002096164819",
            "instrument_id": "BTCUSD.MT5",
            "status": code,
            "cumulative_filled_qty": "-0.0",
        }))
        assert f"状态 {zh}" in rendered.text
        assert "累计成交 0.0" in rendered.text and "-0.0" not in rendered.text

    assert render_mod.ENUMS["NO_LIQUIDITY_SIDE"] == "未知"
    intent_trade = render_record(_rec("order_intent", {
        "client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5", "side": "BUY",
        "quantity": "0.01", "purpose": "trade", "quote": {"price": "49287.23", "price_currency": "USD"},
        "pre_position": {"quantity": "0", "side": "FLAT"},
    })).text
    assert "用途 交易" in intent_trade and "下单前 空仓" in intent_trade and "订单 M…4819" in intent_trade
    intent_rebal = render_record(_rec("order_intent", {
        "client_order_id": "C1798303454002096164819", "instrument_id": "AAPL.SMART", "side": "SELL",
        "quantity": "10", "purpose": "rebalance",
    })).text
    assert "用途 调仓" in intent_rebal and "订单 C…4819" in intent_rebal

    detail_open = render_record(_rec("fill_detail", {
        "trade_id": "1767212063", "client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5",
        "realized": {"status": "not_applicable", "position_effect": "OPEN", "fee_gross_paid": "0.00", "fee_gross_rebate": "0.00"},
    })).text
    assert "已实现盈亏 —（开仓）" in detail_open and "not_applicable" not in detail_open

    fill = next(r for r in _records() if r.kind == "order_filled")
    plain = render_record(fill).text
    assert "订单成交" in plain and ("买入" in plain or "卖出" in plain) and "决策" not in plain and "滑点" not in plain
    assert "NO_LIQUIDITY_SIDE" not in plain and "持仓" not in plain and (fill.payload.get("trade_id") or "T1") not in plain
    unknown = render_record(fill, timing={}).text
    assert "滑点/延迟 NA" in unknown
    same_reason_na = render_record(fill, timing={
        "slippage_bps": None, "decision_ms": None, "response_ms": None, "reported_ms": None,
        "why": {k: "无下单意图" for k in ("slippage_bps", "decision_ms", "response_ms", "reported_ms")},
    }).text
    assert same_reason_na.endswith("滑点/延迟 NA（无下单意图）")
    delays_na = render_record(fill, timing={
        "slippage_bps": "-0.1582", "decision_ms": None, "response_ms": None, "reported_ms": None,
        "why": {k: "无单调时钟" for k in ("decision_ms", "response_ms", "reported_ms")},
    }).text
    assert delays_na.endswith("滑点 0.158 bps / 延迟 NA（无单调时钟）")
    partial_na = render_record(fill, timing={
        "slippage_bps": None, "decision_ms": None, "response_ms": 30, "reported_ms": None,
        "why": {"slippage_bps": "无参考价", "decision_ms": "无行情入口时钟", "reported_ms": "无该成交"},
    }).text
    assert "滑点 NA（无参考价） / 决策 NA（无行情入口时钟） / 应答 30.0 / 成交 NA（无该成交） ms" in partial_na
    timed = render_record(fill, timing={"slippage_bps": "-0.1582", "decision_ms": "1.2", "response_ms": "30", "reported_ms": 41, "why": {}}).text
    assert "滑点 0.158 bps / 决策 1.2 / 应答 30.0 / 成交 41.0 ms" in timed


def test_default_filter_rules():
    from leafquant_monitor.log import ATTENTION_KINDS
    assert ATTENTION_KINDS == frozenset({
        "order_rejected", "order_denied", "order_modify_rejected", "order_cancel_rejected",
        "order_expired", "exception",
    })
    assert "order_canceled" not in ATTENTION_KINDS and "lifecycle" not in ATTENTION_KINDS
    assert render_mod.ATTENTION_KINDS is ATTENTION_KINDS and ATTENTION_KINDS <= DEFAULT_KINDS
    for kind in ("run_start", "order_intent", "market_quote", "order_filled", "fill_detail", "order_rejected",
                 "order_denied", "order_canceled", "order_expired", "exception", "lifecycle",
                 "signal", "risk_check", "session_close", "rebalance_batch"):
        assert kind in DEFAULT_KINDS
    for hidden in ("order_initialized", "order_submitted", "order_accepted", "order_notify", "bar", "market_health"):
        assert hidden not in DEFAULT_KINDS
    records = _records()
    shown = {r.kind for r in records if should_show(r)}
    assert "bar" not in shown and "run_start" in shown and "order_filled" in shown
    assert should_show(_rec("run_start", {"source": "S", "strategy_id": "s", "account_id": "a", "trade_learn": "1", "nautilus": "2", "clock_domain": "POSIX_MONOTONIC", "segment": 2})) is False
    assert should_show(_rec("run_start", {"source": "S", "strategy_id": "s", "account_id": "a", "trade_learn": "1", "nautilus": "2", "clock_domain": "POSIX_MONOTONIC", "segment": 2}), show_all=True) is True
    assert any(should_show(r, account=True) for r in records if r.kind == "account_snapshot")
    assert any(should_show(r, market=True) for r in records if r.kind == "bar")
    assert all(should_show(r, show_all=True) for r in records)


def test_account_change_filter_and_0144_roundtrip_snapshots():
    from leafquant_monitor.log import AccountChangeFilter, render_lines
    from leafquant_monitor.log.cli import show

    ident = {
        "source": "IC-MT5-DEMO", "strategy_id": "MT5ICSECOND-001", "account_id": "MT5-53177800",
        "trade_learn": "0.5.9", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC",
    }
    def snap(seq, ns, *, equity, balance, margin_used, positions_n, exposure=None):
        reports = [{"instrument_id": "BTCUSD.MT5", "position_side": "LONG", "quantity": "0.01", "ts_init": ns}] * positions_n
        ext = {"account": {"equity": equity, "balance": balance, "margin_used": margin_used}}
        if exposure is not None:
            ext["gross_exposure"] = {"value": exposure, "ccy": "USD", "method": "open_price", "ts": ns}
        return json.dumps({
            "run": "eca1f9b0d200dcde3a8e6d64bd70089d", "seq": seq, "kind": "account_snapshot", "obs": ns,
            "p": {"state": {"account_id": "MT5-53177800", "account_type": "MARGIN",
                            "balances": [{"currency": "USD"}], "reported": True, "ts_event": ns, "ts_init": ns},
                  "positions": {"complete": True, "reports": reports},
                  "open_orders": {"complete": True, "reports": []}},
            "ext": ext,
        })

    run_start = json.dumps({"run": "eca1f9b0d200dcde3a8e6d64bd70089d", "seq": 1, "kind": "run_start",
                            "obs": 1798303450000000000, "p": ident})
    # Open snapshot at 01:44:14.480, two floating-equity snapshots during holding, close snapshot at 01:44:15.469
    t_open = 1798303454480000000
    t_float1 = 1798303454700000000
    t_float2 = 1798303455000000000
    t_close = 1798303455469000000
    raw = MT5_GOLDEN.read_text().splitlines()
    # Interleave snapshots at their timestamps
    lines = [
        run_start,
        *raw[:10],
        snap(35423, t_open, equity="1000.00", balance="1000.00", margin_used="4.93", positions_n=1, exposure="492.86"),
        snap(35425, t_float1, equity="999.92", balance="1000.00", margin_used="4.93", positions_n=1, exposure="492.86"),
        snap(35426, t_float2, equity="999.85", balance="1000.00", margin_used="4.93", positions_n=1, exposure="492.86"),
        *raw[10:],
        snap(35437, t_close, equity="999.83", balance="999.83", margin_used="0.00", positions_n=0, exposure=None),
    ]

    # Serialization roundtrip of AccountChangeFilter
    flt = AccountChangeFilter()
    rows = render_lines(lines, account_filter=flt)
    restored = AccountChangeFilter.from_dict(flt.to_dict())
    assert restored.to_dict() == flt.to_dict()
    assert restored.admit(decode_line(snap(35438, t_close + 1000, equity="999.83", balance="999.83", margin_used="0.00", positions_n=0), ident)) is False

    # Default view shows only the 2 snapshots (14.480 after open, 15.469 after close)
    default_snaps = [r for r in rows if r.kind == "account_snapshot" and not r.hidden_by_default]
    hidden_snaps = [r for r in rows if r.kind == "account_snapshot" and r.hidden_by_default]
    assert len(default_snaps) == 2 and len(hidden_snaps) == 2
    assert default_snaps[0].text.startswith("01:44:14.480") and "权益 1000.00" in default_snaps[0].text
    assert default_snaps[1].text.startswith("01:44:15.469") and "权益 999.83" in default_snaps[1].text
    assert all(r.need == "account" for r in hidden_snaps)

    # --account and --all show all 4 snapshots
    acc_out = io.StringIO()
    show(lines, account=True, out=acc_out)
    assert acc_out.getvalue().count("账户快照") == 4
    def_out = io.StringIO()
    show(lines, out=def_out)
    assert def_out.getvalue().count("账户快照") == 2


def test_market_closed_and_reason_class_in_chinese():
    from leafquant_monitor.log.render import reason_text
    rejected = _rec("order_rejected", {
        "type": "OrderRejected", "instrument_id": "BTCUSD.TESTVENUE", "client_order_id": "C1",
        "event_id": "e1", "ts_event": T0, "ts_init": T0, "reason": "MARKET_CLOSED: exchange session is closed",
    })
    text = render_record(rejected).text
    assert "原因 市场休市（exchange session is closed）" in text and "MARKET_CLOSED" not in text
    assert reason_text("MARKET_CLOSED") == "市场休市"
    assert "类别 涨停" in render_record(_rec("order_rejected", {
        "type": "OrderRejected", "instrument_id": "X", "client_order_id": "C1", "event_id": "e1",
        "ts_event": T0, "ts_init": T0, "reason": "x", "reason_class": "limit_up",
    })).text


def test_console_emitter_bounded_cache_and_cross_day():
    idx = TimingIndex(max_orders=2)
    for n in range(5):
        idx.feed(_rec("order_intent", {
            "client_order_id": f"M{n:020d}", "instrument_id": "BTCUSD.MT5", "side": "BUY",
            "decision_mono_ns": 100 + n, "submit_mono_ns": 110 + n, "timing_origin": "tl_callback_entry",
        }))
    assert len(idx._orders) == 2

    buf = io.StringIO()
    emitter = ConsoleLogEmitter(stream=buf, max_orders=4)
    day1 = 1798303454000000000  # 2026-12-27 01:44:14 JST
    day2 = day1 + 24 * 3600 * 1_000_000_000  # 2026-12-28 01:44:14 JST
    emitter.emit(_rec("lifecycle", {"phase": "started"}, ts=day1, obs=day1))
    emitter.emit(_rec("bar", {"i": "BTCUSD.MT5", "o": "1", "h": "1", "l": "1", "c": "1"}, ts=day1, obs=day1))
    emitter.emit(_rec("lifecycle", {"phase": "stopped"}, ts=day2, obs=day2))
    out = buf.getvalue().splitlines()
    assert out[0] == "── 2026-12-27（东京） ──"
    assert "运行状态" in out[1] and "K线" not in buf.getvalue()
    assert out[2] == "── 2026-12-28（东京） ──"
    assert "运行状态" in out[3]


def test_golden_mt5_roundtrip_console_equals_cli_and_matches_reference():
    from leafquant_monitor.log.cli import show

    ident = {
        "source": "IC-MT5-DEMO", "strategy_id": "MT5ICSECOND-001", "account_id": "MT5-53177800",
        "trade_learn": "0.5.9", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC",
    }
    raw_lines = MT5_GOLDEN.read_text().splitlines()
    run_start = json.dumps({
        "run": "eca1f9b0d200dcde3a8e6d64bd70089d", "seq": 1, "kind": "run_start",
        "obs": 1798303450000000000, "p": ident,
    })
    lines = [run_start, *raw_lines]

    cli_buf = io.StringIO()
    show(lines, out=cli_buf)

    console_buf = io.StringIO()
    emitter = ConsoleLogEmitter(stream=console_buf)
    for line in lines:
        emitter.emit(decode_line(line, ident if '"run_start"' not in line else None))
    emitter.flush()

    assert console_buf.getvalue() == cli_buf.getvalue()
    rendered_lines = console_buf.getvalue().splitlines()
    assert rendered_lines[0] == "── 2026-12-27（东京）  MT5ICSECOND-001 / 账户 MT5-53177800 ──"
    assert "运行开始" in rendered_lines[1] and "来源 IC-MT5-DEMO" in rendered_lines[1] and "TradeLearn 0.5.9" in rendered_lines[1]
    fill1 = next(l for l in rendered_lines if "订单成交" in l and "M…4819" in l)
    assert fill1 == "01:44:14.353  订单成交        买入 0.01 BTCUSD.MT5 @49286.45  费用 0.00 USD  订单 M…4819  滑点 0.158 bps / 决策 0.9 / 应答 457.5 / 成交 464.7 ms"
    fill2 = next(l for l in rendered_lines if "订单成交" in l and "M…0820" in l)
    assert fill2 == "01:44:15.367  订单成交        卖出 0.01 BTCUSD.MT5 @49269.02  费用 0.00 USD  订单 M…0820  滑点 -0.832 bps / 决策 1.8 / 应答 452.9 / 成交 459.4 ms"
    assert any("成交明细" in l and "—（开仓）" in l and "M…4819" in l and "1767212063" not in l for l in rendered_lines)
    assert any("成交明细" in l and "-0.17 USD" in l and "毛盈亏 -0.17" in l and "M…0820" in l and "1767212079" not in l for l in rendered_lines)
    for forbidden in (">>> [", "|-- [", "MARKET_HEALTH", "not_applicable", "NO_LIQUIDITY_SIDE", "-0.0 ", "【", "持仓 2196279264"):
        assert forbidden not in console_buf.getvalue()


def test_signal_and_risk_check_rendering_and_precision(tmp_path):
    from leafquant_monitor.logger import MonitorSettings, TradeLogger
    from tests.windows_private_directory import make_private_test_directory

    make_private_test_directory(tmp_path)

    sig_line = render_record(_rec("signal", {
        "trace_id": "t1", "side": "BUY", "instrument_id": "BTCUSD.MT5",
        "target_position": "0.01", "mid_price": "49284.73", "currency": "USD",
        "fast": "49285.51", "slow": "49284.12", "custom_score": "0.875",
    })).text
    assert "方向 买入" in sig_line
    assert "标的 BTCUSD.MT5" in sig_line
    assert "目标持仓 0.01" in sig_line
    assert "中间价 49284.73 USD" in sig_line
    assert "currency " not in sig_line
    assert "fast 49285.51" in sig_line and "slow 49284.12" in sig_line and "custom_score 0.875" in sig_line
    assert "t1" not in sig_line

    pass_line = render_record(_rec("risk_check", {"risk_check_id": "r1", "passed": True, "reason": "报价 120 ms 内、点差 1 跳"})).text
    fail_line = render_record(_rec("risk_check", {"risk_check_id": "r2", "passed": False, "reason": "点差 3 跳 > 上限 2 跳"})).text
    assert "风控检查        通过  报价 120 ms 内、点差 1 跳" in pass_line
    assert "风控检查        不通过  点差 3 跳 > 上限 2 跳" in fail_line

    class _MemRecorder:
        def __init__(self):
            self.lines = []
        def append(self, line):
            self.lines.append(line)
            return True
        def status(self):
            return json.dumps({"run_id": "run-sig-1", "accepted": len(self.lines), "durable": len(self.lines), "closed": False})
        def flush(self):
            return json.dumps({})
        def close(self):
            return json.dumps({})

    rec = _MemRecorder()
    settings = MonitorSettings(source="MT5", strategy_id="S1", account_id="A1", state_dir=str(tmp_path))
    logger = TradeLogger(settings, recorder=rec)
    logger.register_instrument({"id": "BTCUSD.MT5", "price_precision": 2, "price_increment": "0.01"})
    logger.signal({
        "side": "BUY",
        "instrument_id": "BTCUSD.MT5",
        "mid_price": 49284.7349999999,
        "fast": 49285.50899999974,
        "slow": 49284.12345,
        "target_position": "0.01",
        "custom_ratio": 0.1234567,
        "custom_note": "raw-tag",
    })
    sig_record = [json.loads(line) for line in rec.lines if json.loads(line)["kind"] == "signal"][0]
    p = sig_record["p"]
    assert p["mid_price"] == "49284.73"
    assert p["fast"] == "49285.51"
    assert p["slow"] == "49284.12"
    assert p["custom_ratio"] == "0.1234567"
    assert p["custom_note"] == "raw-tag"


def test_alignment_precision_rendered_columns_and_narrowed_attention():
    import unicodedata
    from leafquant_monitor.log import display_width, is_attention, record_category, render_lines

    # 1. Unified stage column display width (16 cols after time+2 spaces = body starts at col 30) & ambiguous width handling
    assert display_width("…") == 1 and display_width("—") == 1 and display_width("─") == 1
    for name in NAMES.values():
        assert all(unicodedata.east_asian_width(ch) != "A" for ch in name)
        r = render_record(_rec(next(k for k, v in NAMES.items() if v == name), {
            "source": "S", "strategy_id": "S1", "account_id": "A1", "trade_learn": "0.5.9",
            "instrument_id": "BTCUSD.MT5", "bid_price": "1", "ask_price": "2",
            "realized": {"status": "not_applicable"}, "positions": {"complete": True, "reports": []},
            "i": "BTCUSD.MT5", "o": "1", "h": "1", "l": "1", "c": "1",
            "batch_id": "B", "phase": "started", "calculation_id": "C", "name": "ext", "fields": {},
            "action": "TRADING",
        }))
        prefix = r.text[: len(r.text) - len(r.body)] if r.body else r.text + "  "
        if r.body:
            assert display_width(prefix) == 12 + 2 + render_mod._STAGE_COL_WIDTH + 2 == 30
        assert r.time and r.text == f"{r.time}  {render_mod._pad_stage(r.stage)}{r.body}".rstrip()

    # 2. Price & fee unified precision formatting from run_start.instruments + currency
    ident = {
        "source": "MT5", "strategy_id": "S1", "account_id": "A1",
        "instruments": [{"id": "BTCUSD.MT5", "price_precision": 2, "quote_currency": "USD"}],
    }
    def _rec_id(kind, payload, ext=None):
        return Record(kind=kind, run="r", seq=1, obs=T0, ts=T0, mono=None, payload=payload, ext=ext or {}, identity=ident)

    fill = render_record(_rec_id("order_filled", {
        "type": "OrderFilled", "instrument_id": "BTCUSD.MT5", "client_order_id": "M12345678",
        "order_side": "BUY", "last_qty": "0.01", "last_px": "49286.4", "commission": "0 USD",
    }))
    assert "@49286.40" in fill.body and "费用 0.00 USD" in fill.body
    assert fill.category == "trade" and fill.attention is False

    detail = render_record(_rec_id("fill_detail", {
        "trade_id": "T1", "client_order_id": "M12345678", "instrument_id": "BTCUSD.MT5",
        "realized": {"status": "complete", "position_effect": "CLOSE", "amount": "-0.2", "ccy": "USD",
                     "gross_realized_pnl": "-0.2", "fee_gross_paid": "0.50", "fee_gross_rebate": "0.50"},
    }))
    assert "已实现盈亏 -0.20 USD" in detail.body and "毛盈亏 -0.20" in detail.body and "费用 0.00" in detail.body

    snap = render_record(_rec_id("account_snapshot", {
        "state": {"base_currency": "USD", "balances": [{"currency": "USD"}]},
        "positions": {"complete": True, "reports": []},
    }, ext={"account": {"equity": "10", "balance": "10", "margin_used": "0"}, "gross_exposure": {"value": "0", "ccy": "USD"}}))
    assert "权益 10.00  余额 10.00  已用 0.00  总敞口 0.00 USD" in snap.body
    assert snap.category == "account" and snap.attention is False

    # 3. Narrowed ATTENTION_KINDS & abnormal lifecycle + Rendered/RenderedLine category parity
    normal_stop = _rec("lifecycle", {"phase": "stopped"})
    normal_start = _rec("lifecycle", {"phase": "started"})
    active_cancel = _rec("order_canceled", {"instrument_id": "BTCUSD.MT5", "client_order_id": "M12345678"})
    fatal = _rec("lifecycle", {"phase": "fatal_stop", "state": "engaged", "reason": "order rejected"})
    fatal_rel = _rec("lifecycle", {"phase": "fatal_stop", "state": "released"})
    reduce_only = _rec("lifecycle", {"phase": "stop", "reason": "只减仓"})
    cancel_rej = _rec("order_cancel_rejected", {"instrument_id": "BTCUSD.MT5", "client_order_id": "M12345678", "reason": "filled"})
    rc_rec = _rec("risk_check", {"risk_check_id": "r1", "passed": True, "reason": "ok"})

    assert is_attention(normal_stop) is False and record_category(normal_stop) == "other"
    assert is_attention(normal_start) is False and record_category(normal_start) == "other"
    assert is_attention(active_cancel) is False and record_category(active_cancel) == "trade"
    assert is_attention(fatal_rel) is False and record_category(fatal_rel) == "other"
    assert is_attention(fatal) is True and record_category(fatal) == "danger"
    assert is_attention(reduce_only) is True and record_category(reduce_only) == "danger"
    assert is_attention(cancel_rej) is True and record_category(cancel_rej) == "danger"
    assert record_category(rc_rec) == "signal_risk"

    rows = render_lines([
        json.dumps({"run": "r", "seq": 1, "kind": "lifecycle", "obs": T0, "p": {"phase": "fatal_stop", "state": "engaged", "reason": "order rejected"}}),
        json.dumps({"run": "r", "seq": 2, "kind": "lifecycle", "obs": T0, "p": {"phase": "stopped"}}),
        "{bad json",
    ], known={"r": ident})
    assert rows[0].category == "danger" and rows[0].attention is True and rows[0].time == "17:49:14.344" and rows[0].stage == "运行状态"
    assert rows[1].category == "other" and rows[1].attention is False
    assert rows[2].invalid is True and rows[2].category == "danger" and rows[2].attention is True


def test_render_float_noise_cleanup_and_signal_precision():
    from decimal import Decimal
    from pathlib import Path
    from leafquant_monitor.log.render import render_lines

    ident = {
        "source": "MT5", "strategy_id": "S1", "account_id": "A1",
        "instruments": [{"id": "BTCUSD.MT5", "price_precision": 2, "quote_currency": "USD"}],
    }
    rec_with_inst = Record(
        kind="signal", run="r", seq=1, obs=T0, ts=T0, mono=None, ext={}, identity=ident,
        payload={
            "side": "SELL", "instrument_id": "BTCUSD.MT5", "target_position": "0",
            "mid_price": "47111.12", "currency": "USD", "logic": "second_close_sma_cross",
            "fast": "47112.730999999985", "slow": "47113.774000000005",
            "alpha": 0.30000000000000004, "beta_float": 47112.730999999985,
            "tiny": "1e-05", "step": 42, "exact_dec": Decimal("0.12345678901234567890"),
            "exact_dec_str": "0.12345678901234567890", "short_pad": "1.00",
        },
    )
    rendered_inst = render_record(rec_with_inst)
    assert "fast 47112.73" in rendered_inst.body
    assert "slow 47113.77" in rendered_inst.body
    assert "alpha 0.3" in rendered_inst.body
    assert "beta_float 47112.731" in rendered_inst.body
    assert "tiny 0.00001" in rendered_inst.body
    assert "step 42" in rendered_inst.body
    assert "exact_dec 0.12345678901234567890" in rendered_inst.body
    assert "exact_dec_str 0.12345678901234567890" in rendered_inst.body
    assert "short_pad 1.00" in rendered_inst.body
    assert "999999" not in rendered_inst.body

    rec_no_inst = Record(
        kind="signal", run="r", seq=2, obs=T0, ts=T0, mono=None, ext={}, identity=None,
        payload={
            "side": "SELL", "instrument_id": "BTCUSD.MT5", "target_position": "0",
            "mid_price": "47111.12", "currency": "USD",
            "fast": "47112.730999999985", "slow": "47113.774000000005",
        },
    )
    rendered_plain = render_record(rec_no_inst)
    assert "fast 47112.731" in rendered_plain.body
    assert "slow 47113.774" in rendered_plain.body

    calc = render_record(Record(
        kind="calculation", run="r", seq=3, obs=T0, ts=T0, mono=None, ext={}, identity=ident,
        payload={"calculation_id": "C1", "instrument_id": "BTCUSD.MT5", "fast": 47112.730999999985, "ratio": 0.1 + 0.2},
    ))
    assert "fast 47112.73" in calc.body and "ratio 0.3" in calc.body

    ext = render_record(Record(
        kind="ext", run="r", seq=4, obs=T0, ts=T0, mono=None, ext={}, identity=None,
        payload={"name": "metric", "fields": {"score": 0.30000000000000004, "count": 7}},
    ))
    assert "score=0.3" in ext.body and "count=7" in ext.body

    sample_path = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo" / "mt5-log.jsonl"
    sample_signals = [r for r in render_lines(sample_path.read_text(encoding="utf-8").splitlines()) if r.kind == "signal"]
    assert sample_signals
    for row in sample_signals:
        assert "999999" not in row.text and "0000000" not in row.text
    assert "fast 47112.73  slow 47113.77" in sample_signals[0].body


def test_mt5_native_rejection_and_fatal_stop_agree_at_every_log_exit():
    from leafquant_monitor.log.cli import show
    from leafquant_monitor.log.render import render_lines

    # Reason strings from the real MT5 segment, with synthetic event identities.
    identity = {"source": "MT5", "strategy_id": "test", "account_id": "test",
                "trade_learn": "0.5.9", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC"}
    events = [
        ("run_start", identity),
        ("order_rejected", {
            "type": "OrderRejected", "client_order_id": "C1", "instrument_id": "BTCUSD.MT5",
            "event_id": "e1", "ts_event": T0, "ts_init": T0, "reason": "MT5 rejected the order (10019)",
        }),
        ("lifecycle", {"phase": "fatal_stop", "reason": "order rejected"}),
    ]
    lines = [json.dumps({"kind": kind, "run": "r", "seq": seq, "obs": T0, "p": payload})
             for seq, (kind, payload) in enumerate(events, 1)]
    rows = render_lines(lines)
    assert "原因 资金不足（10019）" in rows[1].text
    assert "熔断停机" in rows[2].text and "原因 订单被拒" in rows[2].text

    console = io.StringIO()
    emitter = ConsoleLogEmitter(stream=console)
    for line in lines:
        emitter.emit(decode_line(line, identity))
    emitter.flush()
    cli = io.StringIO()
    show(lines, out=cli)
    assert console.getvalue() == cli.getvalue()
    assert cli.getvalue().splitlines()[1:] == [row.text for row in rows]
    raw = io.StringIO()
    show(lines, out=raw, raw=True)
    assert raw.getvalue().splitlines() == lines


def test_broker_reason_codes_and_unknown_details():
    from leafquant_monitor.log import reason_text

    for raw, expected in (
        ("MT5 10004", "重新报价（10004）"),
        ("MT5 10030", "无效的订单成交方式（10030）"),
        ("MT5 10034", "该品种订单和持仓的总交易量已达上限（10034）"),
        ("MT5 10046", "禁止对冲持仓（10046）"),
        ("TRADING_BAD_VOLUME: below lot minimum", "无效的交易量（below lot minimum）"),
        ("NOT_ENOUGH_MONEY", "资金不足"),
        ("IBKR 201: insufficient equity", "订单被拒（201：insufficient equity）"),
        ("IBKR 110", "价格不符合最小变动单位（110）"),
        ("IB reports Inactive after a venue notice", "收到券商通知后，订单状态为未激活"),
        ("Order rejected - Reason: restricted for this account", "订单被拒（restricted for this account）"),
        ("MT5 rejected the order (10005)", "MT5 rejected the order（10005）"),
        ("IBKR 10019: broker detail", "broker detail（10019）"),
        ("NEW_VENUE_CODE: broker detail", "broker detail（NEW_VENUE_CODE）"),
        ("NEW_VENUE_CODE", "NEW_VENUE_CODE"),
        ("free-form: broker detail", "free-form: broker detail"),
    ):
        assert reason_text(raw) == expected
    rejected = _rec("order_rejected", {"reason": "110", "instrument_id": "ES.IBKR"})
    assert "原因 价格不符合最小变动单位（110）" in render_record(rejected).text
    ambiguous = _rec("order_rejected", {"reason": "110", "instrument_id": "ES.TEST"})
    assert "原因 110" in render_record(ambiguous).text


def test_lifecycle_and_local_risk_reasons_use_the_shared_translation():
    lifecycle = render_record(_rec("lifecycle", {
        "phase": "halted", "state": "reduce_only", "reason": "abnormal_exit: RuntimeError",
    })).text
    assert "已停止交易 只减仓" in lifecycle
    assert "异常退出（RuntimeError）" in lifecycle
    risk = render_record(_rec("risk_check", {
        "passed": False, "reason": "max_orders_per_day: 6 / 5",
    })).text
    assert "不通过" in risk and "每日订单数上限（6 / 5）" in risk
    assert "原因 提交订单失败（ValueError）" in render_record(_rec("exception", {
        "message": "submission failed (ValueError)",
    })).text
    assert "总回撤 0.20 / 0.10" in render_record(_rec("risk_check", {
        "passed": False, "reason": "总回撤 0.20 / 0.10",
    })).text


def test_a_normal_process_stop_is_not_attention_but_a_failed_one_is():
    from leafquant_monitor.log.render import _is_abnormal_lifecycle

    assert not _is_abnormal_lifecycle({"phase": "stopped", "reason": "process_stopping"})
    assert _is_abnormal_lifecycle({"phase": "stopped", "reason": "EXC_ValueError"})
    assert _is_abnormal_lifecycle({"phase": "fatal_stop", "reason": "order rejected"})


def test_reasons_read_in_chinese_and_a_missing_currency_is_not_printed():
    from leafquant_monitor.log.render import _ccy, reason_text

    assert reason_text("done_confirmed") == "已确认完成"
    assert reason_text("EXC_ValueError") == "程序异常（ValueError）"
    assert reason_text("realtime_quote_unavailable:api_market_data_not_subscribed") == "无实时行情（未订阅 API 行情）"
    assert _ccy("None") == _ccy(None) == "" and _ccy("USD") == "USD"


def test_only_a_32_hex_batch_id_is_shortened():
    from leafquant_monitor.log.render import _batch_label

    assert _batch_label("b87a7a2a999843a6b8b8d2b7d00d7980") == "b87a7a2a"
    assert _batch_label("2026-12-30-open") == "2026-12-30-open"
    assert _batch_label("rb-7") == "rb-7"
