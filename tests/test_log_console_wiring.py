"""Console wiring tests: TradeLogger writes JSON to the recorder and single-line readable output to stdout."""
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS

from leafquant_monitor.log import Decoder
from leafquant_monitor.logger import MonitorSettings, TradeLogger
from tests.windows_private_directory import make_private_test_directory

MT5_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "mt5_roundtrip_20261227.jsonl"


class _Recorder:
    def __init__(self):
        self.lines = []

    def append(self, raw):
        self.lines.append(raw)
        return True

    def status(self):
        return json.dumps(dict(run_id="eca1f9b0d200dcde3a8e6d64bd70089d", accepted=len(self.lines),
                               durable=len(self.lines), error=None))

    flush = close = status


def test_tradelogger_writes_json_and_prints_single_line_console(tmp_path, monkeypatch):
    make_private_test_directory(tmp_path)
    fake_stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", fake_stdout)
    recorder = _Recorder()
    settings = MonitorSettings("TESTSRC", "ic-test", "123", str(tmp_path), framework_strategy_id="IC-001",
                               framework_account_id="TESTSRC-123")
    logger = TradeLogger(settings, recorder=recorder)

    t0 = 1798303454000000000
    logger.record("lifecycle", {"state": "started"}, observed_ts_ns=t0, observed_mono_ns=100)
    logger.record("bar_observation", {
        "instrument_id": "BTCUSD.MT5", "open": "49280", "high": "49290", "low": "49270", "close": "49285",
    }, source_ts_ns=t0, observed_ts_ns=t0, observed_mono_ns=110)
    logger.bind_order("M1798303454002096164819", "trace1", reference=dict(
        instrument_id="BTCUSD.MT5", side="BUY", price="49287.23", price_currency="USD", quantity_unit="BTC",
        source_ts_ns=t0, source_reference="strategy_consumed_quote_at_submit",
    ))
    logger.log_order_intent(
        dict(client_order_id="M1798303454002096164819", instrument_id="BTCUSD.MT5", side="BUY",
             quantity="0.01", submit_mono_ns=200, submit_utc_ns=t0 + 6_000_000),
        dispatch=dict(nautilus_api_entry_mono_ns=205, nautilus_api_entry_utc_ns=t0 + 6_000_000),
        decision=dict(observed_mono_ns=195, observed_ts_ns=t0 + 3_000_000,
                      market_callback_entry={"observed_mono_ns": 190},
                      details={"purpose": "trade", "pre_position": 0}),
        observed_ts_ns=t0 + 6_000_000,
        observed_mono_ns=205,
    )
    logger.log_market_quote(
        client_order_id="M1798303454002096164819", instrument_id="BTCUSD.MT5",
        quote=NS(bid_price="49282.23", ask_price="49287.23", ts_event=t0),
        observed_ts_ns=t0 + 6_000_000, observed_mono_ns=205,
    )
    logger.record("order_notify", {
        "client_order_id": "M1798303454002096164819", "instrument_id": "BTCUSD.MT5",
        "status": "4", "cumulative_filled_qty": "0.01", "trade_ids": ["1767212063"],
    }, observed_ts_ns=t0 + 467_000_000, observed_mono_ns=655)
    logger.log_fill_detail(
        trade_id="1767212063", client_order_id="M1798303454002096164819", instrument_id="BTCUSD.MT5",
        realized=dict(status="not_applicable", position_effect="OPEN", fee_gross_paid="0.00", fee_gross_rebate="0.00"),
        observed_ts_ns=t0 + 469_000_000,
    )
    logger.close()

    # Recorder still receives pure JSONL
    decoder = Decoder()
    decoded = [decoder.feed(raw) for raw in recorder.lines]
    assert any(r.kind == "bar" for r in decoded)
    assert any(r.kind == "order_notify" for r in decoded)

    # Console shows only should_show records in single-line format, no legacy markers
    out = fake_stdout.getvalue()
    lines = out.splitlines()
    assert lines[0] == "── 2026-12-27（东京）  ic-test / 账户 123 ──"
    assert any("运行开始" in l and "来源 TESTSRC" in l and "TradeLearn" in l for l in lines)
    assert any("运行状态" in l and "启动" in l for l in lines)
    assert any("下单意图" in l and "M…4819" in l and "用途 交易" in l for l in lines)
    assert any("提交时报价" in l and "买一 49282.23 / 卖一 49287.23" in l for l in lines), lines
    assert any("成交明细" in l and "—（开仓）" in l for l in lines)
    for hidden in ("K线", "订单通知"):
        assert hidden not in out
    for forbidden in (">>> [", "|-- [", "RISK_CHECK", "ORDER_SEND", "MARKET_HEALTH", "【", "not_applicable"):
        assert forbidden not in out


def test_tradelogger_console_false_stays_silent(tmp_path, monkeypatch):
    make_private_test_directory(tmp_path)
    fake_stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", fake_stdout)
    logger = TradeLogger(MonitorSettings("TESTSRC", "ic-test", "123", str(tmp_path)),
                         recorder=_Recorder(), console=False)
    logger.record("lifecycle", {"state": "started"}, observed_ts_ns=1798303454000000000, observed_mono_ns=100)
    logger.close()
    assert fake_stdout.getvalue() == ""


def test_golden_mt5_roundtrip_tradelogger_console_matches_cli(tmp_path, monkeypatch):
    from leafquant_monitor.log.cli import show

    make_private_test_directory(tmp_path)
    fake_stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", fake_stdout)
    recorder = _Recorder()
    settings = MonitorSettings("IC-MT5-DEMO", "MT5ICSECOND-001", "MT5-53177800", str(tmp_path))
    logger = TradeLogger(settings, recorder=recorder)

    # Replay the exact 20 records from 2026-12-27 01:44:14~15 through LogWriter's console hook
    raw_lines = MT5_GOLDEN.read_text().splitlines()
    for raw in raw_lines:
        obj = json.loads(raw)
        logger.writer.emit(
            obj["kind"], obj["p"],
            obs=obj["obs"], ts=obj.get("ts"), mono=obj.get("mono"), ext=obj.get("ext"),
        )
    logger.close()

    cli_buf = io.StringIO()
    show(recorder.lines, out=cli_buf)
    assert fake_stdout.getvalue() == cli_buf.getvalue()


def test_diagnostic_config_defaults_console_to_warning_and_file_to_info(monkeypatch):
    import sys
    import types
    from enum import Enum
    from tradelearn_runtime.diagnostics import diagnostic_config

    class _LogLevel(str, Enum):
        DEBUG = "DEBUG"
        INFO = "INFO"
        WARNING = "WARNING"
        ERROR = "ERROR"
        OFF = "OFF"

    class _FileWriterConfig:
        def __init__(self, **kw):
            self.directory = kw.get("directory")
            self.file_name = kw.get("file_name")
            self.file_rotate = kw.get("file_rotate")

    class _LoggerConfig:
        def __init__(self, **kw):
            self.stdout_level = kw.get("stdout_level", _LogLevel.INFO)
            self.fileout_level = kw.get("fileout_level", _LogLevel.INFO)
            self.file_config = kw.get("file_config")
            for k in ("component_levels", "is_colored", "print_config", "bypass_logging",
                      "log_components_only", "clear_log_file", "fileout_sync_on_flush", "buffered_stdout"):
                setattr(self, k, kw.get(k))

    common_mod = types.ModuleType("nautilus_trader.common")
    common_mod.LoggerConfig = _LoggerConfig
    common_mod.FileWriterConfig = _FileWriterConfig
    common_mod.LogLevel = _LogLevel
    root_mod = types.ModuleType("nautilus_trader")
    root_mod.common = common_mod
    monkeypatch.setitem(sys.modules, "nautilus_trader", root_mod)
    monkeypatch.setitem(sys.modules, "nautilus_trader.common", common_mod)

    cfg = diagnostic_config(directory="/app/logs")
    assert cfg.stdout_level == _LogLevel.WARNING
    assert cfg.fileout_level == _LogLevel.INFO
    assert cfg.file_config.directory == "/app/logs"
    assert diagnostic_config(False).stdout_level == _LogLevel.WARNING
