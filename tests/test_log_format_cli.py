import io
from pathlib import Path

from leafquant_monitor.log.cli import find_files, main, show

DEMO = Path(__file__).resolve().parents[1] / "leafquant_monitor" / "log" / "samples" / "demo" / "mt5-log.jsonl"


def _run(**kw):
    out = io.StringIO()
    show(DEMO.read_text().splitlines(), out=out, **kw)
    return out.getvalue()


def test_default_view_shows_trades_not_bars_or_account_changes():
    text = _run()
    assert "【订单成交】" in text and "JST" in text and "【K线】" not in text and "【账户快照】" not in text
    assert "决策延迟：" in text and "应答延迟：" in text and "成交延迟：" in text  # computed locally from the log itself


def test_account_and_market_are_opt_in_and_all_shows_everything():
    assert "【账户快照】" in _run(account=True) and "【K线】" in _run(market=True)
    assert "【心跳】" in _run(show_all=True)


def test_raw_prints_the_jsonl_and_old_format_lines_are_reported_as_invalid():
    out = io.StringIO()
    show(['{"schema_version":1,"source":"MT5","strategy_id":"s","account_id":"a","run_id":"r","record_id":"r:1","kind":"heartbeat","source_ts_ns":null,"observed_ts_ns":1797670100000000000,"observed_mono_ns":1,"fields":{}}'], show_all=True, out=out)
    assert out.getvalue().startswith("[不合规]") and "schema_version" in out.getvalue()
    assert _run(raw=True).splitlines()[0].startswith('{"run"')


def test_invalid_lines_are_reported_and_the_cli_reads_a_directory(tmp_path, capsys):
    (tmp_path / "a.log").write_text(DEMO.read_text() + "{not json\n")
    assert find_files([tmp_path]) == [tmp_path / "a.log"]
    assert main([str(tmp_path)]) == 0
    assert "【订单成交】" in capsys.readouterr().out
    assert main([str(tmp_path / "missing")]) == 1
