from __future__ import annotations

import math

import pandas as pd

from tradelearn.research.portfolio import (
    apply_constraints,
    equal_weight,
    select_top,
    topk_equal_weights,
)


def test_select_top_returns_highest_score_keys() -> None:
    scores = {"AAPL": 0.10, "MSFT": 0.25, "GOOG": 0.18}

    assert select_top(scores, k=2) == ["MSFT", "GOOG"]


def test_select_top_filters_nan_and_min_score() -> None:
    scores = {"AAPL": math.nan, "MSFT": -0.01, "GOOG": 0.03}

    assert select_top(scores, k=3, min_score=0.0) == ["GOOG"]


def test_select_top_can_select_lowest_when_reverse_is_false() -> None:
    scores = {"AAPL": 0.10, "MSFT": 0.25, "GOOG": 0.18}

    assert select_top(scores, k=2, reverse=False) == ["AAPL", "GOOG"]


def test_select_top_can_filter_by_max_score() -> None:
    scores = {"AAPL": 0.10, "MSFT": 0.25, "GOOG": 0.18}

    assert select_top(scores, k=3, reverse=False, max_score=0.18) == ["AAPL", "GOOG"]


def test_portfolio_functions_compose_without_pipeline_classes() -> None:
    selected = ["MSFT", "GOOG"]

    weights = equal_weight(selected, gross=0.8)
    adjusted = apply_constraints(weights, max_weight=0.5, normalize=True)

    assert adjusted.to_dict() == {"MSFT": 0.5, "GOOG": 0.5}


def test_portfolio_topk_equal_weights_records_function_params() -> None:
    index = pd.MultiIndex.from_product(
        [["2026-01-01"], ["AAPL", "MSFT", "GOOG"]],
        names=["timestamp", "symbol"],
    )
    scores = pd.Series([0.10, 0.25, 0.18], index=index)

    weights = topk_equal_weights(scores, k=2, gross=0.8, max_weight=0.5, normalize=True)

    assert weights.droplevel("timestamp").to_dict() == {"GOOG": 0.5, "MSFT": 0.5}
