from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.runners.benchmark_bt import _benchmark_passed
from benchmarks.runners.benchmark_target_weights import (
    run_benchmark as run_target_weights_benchmark,
)
from benchmarks.runners.benchmark_target_weight_parity import run_parity_benchmark
from benchmarks.runners.benchmark_throughput import make_data, run_benchmark, run_engine, run_lite, run_backtrader
from benchmarks.runners.benchmark_research_pipeline import (
    run_benchmark as run_research_pipeline_benchmark,
)

ROOT = Path(__file__).resolve().parents[3]


# The full benchmark takes over 10 minutes: a manual tool (docs/benchmarks.md), not a default gate.
@pytest.mark.skipif(not os.environ.get("TL_RUN_FULL_BENCHMARK"),
                    reason="full benchmark run (>10 min); set TL_RUN_FULL_BENCHMARK=1")
def test_backtrader_benchmark_runner_completes() -> None:
    result = subprocess.run(
        [sys.executable, "benchmarks/runners/benchmark_bt.py"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAILED" not in result.stdout
    assert "❌ DIFF" not in result.stdout
    assert "QuickstartSmaCross" in result.stdout
    assert "OrderExecutionStrategy" in result.stdout
    assert "vs Prev TL" in result.stdout
    assert "TL Bars/s" in result.stdout
    assert "BT Bars/s" in result.stdout


def test_backtrader_benchmark_gate_enforces_exact_and_min_speedup() -> None:
    exact_fast = {
        "SmaCross": {
            "Tradelearn": {"final_value": 100.0, "elapsed_ms": 5.0},
            "Backtrader": {"final_value": 100.0, "elapsed_ms": 10.0},
        }
    }
    exact_slow = {
        "SmaCross": {
            "Tradelearn": {"final_value": 100.0, "elapsed_ms": 9.5},
            "Backtrader": {"final_value": 100.0, "elapsed_ms": 10.0},
        }
    }
    mismatch = {
        "SmaCross": {
            "Tradelearn": {"final_value": 100.1, "elapsed_ms": 5.0},
            "Backtrader": {"final_value": 100.0, "elapsed_ms": 10.0},
        }
    }

    assert _benchmark_passed(exact_fast, min_speedup=1.2) is True
    assert _benchmark_passed(exact_slow, min_speedup=1.2) is False
    assert _benchmark_passed(mismatch, min_speedup=1.2) is False


def test_throughput_benchmark_reports_bars_per_second_without_backtesting_py() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "benchmarks/runners/benchmark_throughput.py",
            "--bars",
            "1000",
            "--no-backtrader",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Tradelearn Engine" in result.stdout
    assert "Tradelearn Lite" in result.stdout
    assert "Bars/s" in result.stdout
    assert "Fills" in result.stdout
    assert "Closed Trades" in result.stdout
    assert "| {'Trades':>6}" not in result.stdout
    assert "419,552" in result.stdout
    assert "backtesting.py" not in result.stdout


def test_throughput_benchmark_function_returns_results() -> None:
    results = run_benchmark(n_bars=1000, repeat=1, warmup=0, include_backtrader=False)

    assert [result.name for result in results] == ["Tradelearn Engine", "Tradelearn Lite"]
    assert all(result.bars_per_sec > 0 for result in results)
    assert all(result.fills >= result.closed_trades for result in results)
    engine, lite = results
    assert engine.final_value == run_backtrader(make_data(1000))[0]
    assert engine.fills == lite.fills
    assert engine.closed_trades == lite.closed_trades


def test_throughput_engine_and_lite_trade_on_close_agree_on_exact_input_grid() -> None:
    # Native/Lite retains its six-place profile; compare exact-grid economics
    # here and retain the separate Engine f64 vs BT precision tests.
    data = make_data(1000).round(4)

    engine_value, engine_fills, engine_closed = run_engine(data, trade_on_close=True)
    lite_value, lite_fills, lite_closed = run_lite(data, trade_on_close=True)

    assert engine_value == run_backtrader(data, trade_on_close=True)[0]
    assert engine_value == lite_value
    assert engine_fills == lite_fills
    assert engine_closed == lite_closed


def test_throughput_benchmark_uses_same_default_semantics_for_all_runners() -> None:
    results = run_benchmark(n_bars=1000, repeat=1, warmup=0, include_backtrader=True)
    values = [result.final_value for result in results]
    fills = {result.fills for result in results}
    closed_trades = {result.closed_trades for result in results}

    assert max(values) - min(values) < 1e-4
    assert len(fills) == 1
    assert len(closed_trades) == 1


def test_target_weights_benchmark_reports_profile_segments() -> None:
    timings, stats, profile = run_target_weights_benchmark(
        symbols=10,
        bars=45,
        holdings=3,
        rebalance_every=7,
        cash=100_000.0,
        seed=3,
    )

    timing_names = {timing.name for timing in timings}
    assert {"data_generate", "init_runner_feed", "run_loop", "stats_read", "total"} <= timing_names
    assert profile.rebalance_count > 0
    assert profile.signal_rank_seconds >= 0.0
    assert profile.target_weights_seconds >= profile.order_submit_seconds >= 0.0
    assert profile.order_count >= 3
    assert float(stats["final_value"]) > 0.0


def test_target_weight_parity_benchmark_uses_same_sell_first_semantics() -> None:
    results = run_parity_benchmark(
        symbols=20,
        bars=80,
        holdings=5,
        rebalance_every=11,
        cash=100_000.0,
        seed=11,
    )

    by_name = {result.name: result for result in results}
    engine = by_name["Tradelearn Engine"]
    lite = by_name["Tradelearn Lite"]
    backtrader = by_name["Backtrader"]

    assert engine.order_count == backtrader.order_count
    assert abs(engine.final_value - backtrader.final_value) < 1e-2
    assert lite.target_history == engine.target_history
    assert lite.order_count > 0
    assert all(result.bars_per_sec > 0 for result in results)


def test_research_pipeline_benchmark_reports_stage12_segments() -> None:
    result = run_research_pipeline_benchmark(
        symbols=6,
        bars=80,
        holdings=2,
        lookback=5,
        rebalance_every=10,
        split_ratio=0.6,
        seed=13,
        write_report=True,
    )

    assert result.total_bars == 480
    assert result.final_value > 0.0
    assert result.weight_dates > 0
    assert result.report_path is not None and result.report_path.name == "report.html"
    assert result.artifact_count >= 4
    assert result.bars_per_sec > 0.0
    assert [segment.name for segment in result.segments] == [
        "panel",
        "factor",
        "weights",
        "backtest",
        "report",
        "mlflow_artifacts",
        "total",
    ]
    assert all(segment.seconds >= 0.0 for segment in result.segments)


def test_benchmark_import_does_not_read_optional_market_data(monkeypatch) -> None:
    import importlib
    import pandas as pd
    from benchmarks.runners import benchmark_bt

    def unexpected_read(*args, **kwargs):
        raise AssertionError("import must not read market data")

    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_parquet", unexpected_read)
        importlib.reload(benchmark_bt)


def test_benchmark_loader_preserves_archived_historical_prices(tmp_path, monkeypatch) -> None:
    import pandas as pd
    from benchmarks.runners import benchmark_bt

    dates = pd.date_range("2024-01-01", periods=2, tz="UTC")
    source = pd.DataFrame(
        {"close": [101.0, 102.0]},
        index=pd.MultiIndex.from_product([dates, ["NASDAQ:AAPL"]], names=["timestamp", "symbol"]),
    )
    archive = tmp_path / "tests/golden/datasets/tv/AAPL_2020-01-01_2024-12-31_1d.parquet"
    archive.parent.mkdir(parents=True)
    source.to_parquet(archive)
    monkeypatch.setattr(benchmark_bt, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(benchmark_bt, "DATA_PATH", tmp_path / "missing-legacy.parquet")
    pd.testing.assert_frame_equal(benchmark_bt.load_benchmark_data(), pd.read_parquet(archive).droplevel("symbol"))


def test_benchmark_worker_exit_without_result_is_reported():
    import multiprocessing
    import os
    from benchmarks.runners import benchmark_bt

    context = multiprocessing.get_context("spawn")
    for exitcode in (0, 17):
        queue = context.Queue()
        worker = context.Process(target=os._exit, args=(exitcode,))
        worker.start()
        try:
            result = benchmark_bt._collect_worker_result(worker, queue, timeout=10)
            assert result["status"] == "error"
            assert f"exitcode={exitcode}" in result["error"]
            assert not worker.is_alive()
        finally:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=5)
            queue.close()


def test_benchmark_hung_worker_is_terminated():
    import multiprocessing
    import time
    from benchmarks.runners import benchmark_bt

    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    worker = context.Process(target=time.sleep, args=(60,))
    worker.start()
    try:
        result = benchmark_bt._collect_worker_result(worker, queue, timeout=.2, join_timeout=.2)
        assert result["status"] == "error"
        assert "timed out" in result["error"]
        assert not worker.is_alive()
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=5)
        queue.close()


def test_benchmark_worker_result_does_not_allow_unbounded_join():
    import multiprocessing
    from tests.unit.backtest._benchmark_worker_helpers import send_result_then_stall
    from benchmarks.runners import benchmark_bt

    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    worker = context.Process(target=send_result_then_stall, args=(queue,))
    worker.start()
    try:
        result = benchmark_bt._collect_worker_result(worker, queue, timeout=30, join_timeout=.2)
        assert result["status"] == "success", result
        assert result["final_value"] == 100.0
        assert "forced cleanup" in result["cleanup_warning"]
        assert not worker.is_alive()
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=5)
        queue.close()


def test_benchmark_controllers_preserve_valid_results_with_cleanup_warning(monkeypatch, capsys):
    import pandas as pd
    from benchmarks.runners import benchmark_bt

    class StartedWorker:
        def __init__(self, **kwargs):
            pass

        def start(self):
            pass

    collected = []

    def completed_result(process, queue):
        collected.append(process)
        return {
            "status": "success", "final_value": 100., "elapsed_ms": 1., "trades": [],
            "order_count": 1, "target_count": 1, "cleanup_warning": "forced cleanup",
        }

    monkeypatch.setattr(benchmark_bt, "Process", StartedWorker)
    monkeypatch.setattr(benchmark_bt, "Queue", object)
    monkeypatch.setattr(benchmark_bt, "_collect_worker_result", completed_result)
    monkeypatch.setattr(benchmark_bt, "load_benchmark_data", lambda: pd.DataFrame({"close": [10.]}))
    monkeypatch.setattr(benchmark_bt, "TARGET_STRATEGIES", ["01_quickstart"])
    monkeypatch.setattr(benchmark_bt, "_iter_portfolio_strategies", lambda: [("example", "Portfolio")])
    assert benchmark_bt.run_benchmark(include_portfolio=True)
    output = capsys.readouterr().out
    assert len(collected) == 4
    assert output.count("WARNING: forced cleanup") == 4
    assert "FAILED" not in output


def test_migrated_bt_workers_run_bounded_real_constructor_fixtures():
    # Functional migration budget: one process, 90 + 5*90 bars. Measured 20-30 s on a loaded machine (cold imports);
    # the timeout is 3x the measured maximum.
    # No archived full benchmark, repeats, warmups, or speed gate is run here.
    code = '''
import json
from queue import Queue
from benchmarks.runners import benchmark_bt as b
bars = b.make_portfolio_data()['SPY']
b.load_benchmark_data = lambda: bars
results = []
q = Queue()
b.run_strategy_in_process('Tradelearn', '02_sma_cross', 'SmaCross', q, 'exact')
results.append(q.get_nowait())
q = Queue()
b.run_portfolio_strategy_in_process('Tradelearn', '11_target_percent_portfolio', 'TargetPercentPortfolioStrategy', q, 'exact')
results.append(q.get_nowait())
assert all(row['status'] == 'success' for row in results), results
print(json.dumps({'workers':len(results),'ok':True}))
'''
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True,
                            text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"ok": true' in result.stdout
