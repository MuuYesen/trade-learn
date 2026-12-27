import io
from pathlib import Path

from leafquant_monitor.log.cli import find_files, main, show
from tests.samples import FULL as FULL_DEMO

MT5_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mt5_roundtrip_20261227.jsonl"


def _run(**kw):
    out = io.StringIO()
    show(FULL_DEMO.read_text().splitlines(), out=out, **kw)
    return out.getvalue()


def test_default_view_shows_trades_not_hidden_events():
    text = _run()
    assert "2026-12-19（东京）" in text
    assert "运行开始" in text and "订单成交" in text
    assert text.count("账户快照") == 1  # seq 14 shown; seq 15 only floats equity so omitted by default
    assert "K线" not in text and "订单通知" not in text
    assert "订单创建" not in text and "订单提交" not in text and "交易所确认" not in text
    assert "决策" in text and "滑点" in text


def test_account_market_and_all_flags():
    assert _run(account=True).count("账户快照") == 2
    assert "K线" in _run(market=True)
    all_text = _run(show_all=True)
    assert "心跳" in all_text and "订单提交" in all_text and "订单通知" in all_text and all_text.count("账户快照") == 2


def test_raw_prints_the_jsonl_and_old_format_lines_are_reported_as_invalid():
    out = io.StringIO()
    show([
        '{"schema_version":1,"source":"TESTSRC","strategy_id":"s","account_id":"a","run_id":"r","record_id":"r:1","kind":"heartbeat","source_ts_ns":null,"observed_ts_ns":1797670100000000000,"observed_mono_ns":1,"fields":{}}'
    ], show_all=True, out=out)
    assert out.getvalue().startswith("[不合规]") and "schema_version" in out.getvalue()
    raw_lines = _run(raw=True, show_all=True).splitlines()
    assert raw_lines[0].startswith('{"run"')
    assert len(raw_lines) == len(FULL_DEMO.read_text().splitlines())
    assert _run(raw=True).splitlines()[0].startswith('{"run"')


def test_invalid_lines_are_reported_and_the_cli_reads_a_directory(tmp_path, capsys):
    (tmp_path / "a.log").write_text(FULL_DEMO.read_text() + "{not json\n")
    assert find_files([tmp_path]) == [tmp_path / "a.log"]
    assert main([str(tmp_path)]) == 0
    assert "订单成交" in capsys.readouterr().out
    assert main([str(tmp_path / "missing")]) == 1


def test_golden_mt5_cli_filtering_and_raw():
    import json
    run_start = json.dumps({
        "run": "eca1f9b0d200dcde3a8e6d64bd70089d", "seq": 1, "kind": "run_start",
        "obs": 1798303450000000000,
        "p": {"source": "IC-MT5-DEMO", "strategy_id": "MT5ICSECOND-001", "account_id": "MT5-53177800",
              "trade_learn": "0.5.9", "nautilus": "2.0.0rc7", "clock_domain": "POSIX_MONOTONIC"},
    })
    lines = [run_start, *MT5_GOLDEN.read_text().splitlines()]
    default_out = io.StringIO()
    show(lines, out=default_out)
    default_text = default_out.getvalue()
    assert "下单意图" in default_text and "提交时报价" in default_text and "订单成交" in default_text and "成交明细" in default_text
    for hidden in ("订单创建", "订单提交", "交易所确认", "订单通知"):
        assert hidden not in default_text

    all_out = io.StringIO()
    show(lines, show_all=True, out=all_out)
    all_text = all_out.getvalue()
    assert "状态 已提交" in all_text and "状态 已受理" in all_text and "状态 已完成" in all_text
    assert "累计成交 0.0" in all_text and "累计成交 -0.0 " not in all_text and not all_text.endswith("-0.0")

    raw_out = io.StringIO()
    show(lines, show_all=True, raw=True, out=raw_out)
    assert raw_out.getvalue().splitlines() == lines
