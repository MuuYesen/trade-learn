from pathlib import Path

from leafquant_monitor.log import Decoder
from leafquant_monitor.log.render import render_record, should_show, tokyo

DEMO = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo" / "mt5-log.jsonl"


def _records():
    decoder = Decoder()
    return [decoder.feed(line) for line in DEMO.read_text().splitlines()]


def test_tokyo_time_and_stage_ids():
    assert tokyo(1797670154344000000).endswith("JST") and tokyo(1797670154344000000).startswith("2026-12-19 ")
    stages = {r.kind: render_record(r).stage for r in _records()}
    assert stages["order_filled"] == "ORDER_FILL" and stages["order_submitted"] == "ORDER_SEND"
    assert stages["signal"] == "SIGNAL_START" and stages["bar"] == "FACT"


def test_fill_text_uses_notification_delay_words_and_never_computes_delays():
    fill = next(r for r in _records() if r.kind == "order_filled")
    plain = render_record(fill).text
    assert "【订单成交】" in plain and "买入" in plain or "卖出" in plain
    assert "延迟" not in plain  # a local view cannot compute them: no rows, not NA noise
    unknown = render_record(fill, timing={}).text  # the service view with a missing value keeps the rows
    assert "决策延迟：NA" in unknown and "应答延迟：NA" in unknown and "成交延迟：NA" in unknown
    timed = render_record(fill, timing={"decision_ms": "1.2", "response_ms": "30", "reported_ms": 41}).text
    assert "决策延迟：1.2 ms" in timed and "成交延迟：41 ms" in timed


def test_console_default_hides_bars_and_account_changes():
    records = _records()
    shown = {r.kind for r in records if should_show(r)}
    assert "bar" not in shown and "account_snapshot" not in shown and "order_filled" in shown
    assert any(should_show(r, account=True) for r in records if r.kind == "account_snapshot")


def _rejected(**p):
    from leafquant_monitor.log.decode import Record
    body = {"type": "OrderRejected", "instrument_id": "BTCUSD.MT5", "client_order_id": "C1", "event_id": "e1",
            "ts_event": 1797670154344000000, "ts_init": 1797670154344000000, **p}
    return Record(kind="order_rejected", run="r", seq=1, obs=1797670154344000000, ts=1797670154344000000,
                  mono=None, payload=body, ext={}, identity={})


def test_market_closed_rejection_reads_in_chinese_from_one_place():
    from leafquant_monitor.log.render import reason_text
    text = render_record(_rejected(reason="MARKET_CLOSED: exchange session is closed")).text
    assert "原因：市场休市（exchange session is closed）" in text and "MARKET_CLOSED" not in text
    assert reason_text("MARKET_CLOSED") == "市场休市"
    assert reason_text("MARKET_CLOSED: MT5 rejected the order (10018)") == "市场休市（MT5 rejected the order (10018)）"
    assert reason_text("insufficient margin") == "insufficient margin"  # an unknown reason stays as written


def test_reason_class_is_shown_in_chinese():
    assert "原因类别：涨停" in render_record(_rejected(reason="x", reason_class="limit_up")).text
    assert "原因类别：停牌" in render_record(_rejected(reason_class="suspended")).text
