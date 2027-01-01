"""TL-specific tracking analyzer retires; ordinary evaluation stays public."""

import importlib.util

import pandas as pd


def test_tracking_analyzer_is_removed_after_callers_migrate():
    from tradelearn.engine import analyzers

    assert not hasattr(analyzers, "MLflowAnalyzer")
    assert importlib.util.find_spec("tradelearn.engine.analyzers.mlflow") is None
    assert importlib.util.find_spec("tradelearn.report.mlflow") is None
    assert {"Returns", "SharpeRatio", "Drawdown"} <= set(analyzers.__all__)
