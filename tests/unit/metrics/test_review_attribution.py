import numpy as np
import pandas as pd
import pytest

from tests.fixtures.smartbeta_legacy_attribution import industry_components
from tradelearn.metrics import brinson_daily, carino_coefficient, carino_link


def test_daily_brinson_and_carino_slice_reconcile_to_legacy():
    dates = pd.date_range("2024-01-01", periods=3)
    groups = [
        {"portfolio_weight": 0.7, "benchmark_weight": 0.4},
        {"portfolio_weight": 0.3, "benchmark_weight": 0.6},
    ]
    portfolio = [[0.1, 0.2], [0.2, -0.1], [0.0, 0.0]]
    benchmark = [[0.05, 0.1], [0.1, 0.04], [0.0, 0.0]]
    rp = pd.Series([0.13, 0.11, 0], index=dates)
    rb = pd.Series([0.08, 0.064, 0], index=dates)
    wp = pd.Series([0.7, 0.3], index=["industry", "other"])
    wb = pd.Series([0.4, 0.6], index=wp.index)
    effects = pd.DataFrame(
        [
            brinson_daily(
                wp,
                wb,
                pd.Series(p, index=wp.index),
                pd.Series(b, index=wp.index),
                rp.iloc[i],
                rb.iloc[i],
            )
            for i, (p, b) in enumerate(zip(portfolio, benchmark, strict=True))
        ],
        index=dates,
    )
    assert effects.sum(axis=1).tolist() == pytest.approx((rp - rb).tolist())
    full = carino_link(effects, rp, rb)
    assert full.sum() == pytest.approx((1 + rp).prod() - (1 + rb).prod())
    selected = carino_link(effects, rp, rb, start=dates[1], end=dates[2])
    np.testing.assert_allclose(selected, carino_link(effects.iloc[1:], rp.iloc[1:], rb.iloc[1:]))
    np.testing.assert_allclose(selected, effects.iloc[1])
    legacy_dates = ["2023-12-31", *dates.strftime("%Y-%m-%d")]
    legacy_inputs = [{}]
    for i, (p, b) in enumerate(zip(portfolio, benchmark, strict=True)):
        legacy_inputs.append(
            {
                "industry_attribution": {
                    "model": "brinson_fachler",
                    "period_start": legacy_dates[i],
                    "groups": [
                        dict(group, portfolio_return=pr, benchmark_return=br)
                        for group, pr, br in zip(groups, p, b, strict=True)
                    ],
                }
            }
        )
    legacy = industry_components(legacy_dates, legacy_inputs, rp.tolist(), rb.tolist())
    assert full.tolist() == pytest.approx([item["value"] for item in legacy])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((pd.Series([1.0], index=["a"]), [1.0], [0.1], [0.05], 0.1, 0.05), "indexes"),
        (([], [], [], [], 0, 0), "nonempty"),
        (([1.0], [1.0], [np.nan], [0.05], 0.1, 0.05), "finite"),
        (([0.0], [1.0], [0.1], [0.05], 0.1, 0.05), "sum to one"),
        (([1.0], [1.0], [0.1], [0.05], 0.2, 0.05), "reconcile"),
    ],
)
def test_brinson_rejects_missing_or_unreconciled_groups(args, message):
    with pytest.raises(ValueError, match=message):
        brinson_daily(*args)


def test_brinson_single_group():
    assert brinson_daily([1.0], [1.0], [0.1], [0.05], 0.1, 0.05) == pytest.approx(
        {"allocation": 0.0, "selection": 0.05, "interaction": 0.0}
    )


def test_carino_handles_equal_large_and_invalid_returns():
    assert carino_coefficient(0.02, 0.02) == pytest.approx(1 / 1.02)
    assert carino_coefficient(0.9, -0.7) == pytest.approx((np.log1p(0.9) - np.log1p(-0.7)) / 1.6)
    for p, b in [(-1, 0), (np.inf, 0), (0, np.nan)]:
        with pytest.raises(ValueError, match="greater"):
            carino_coefficient(p, b)


def test_carino_missing_inside_slice_is_invalid():
    dates = pd.date_range("2024-12-01", periods=2)
    effects = pd.DataFrame({"effect": [np.nan, 0.04]}, index=dates)
    rp = pd.Series([np.nan, 0.04], index=dates)
    rb = pd.Series([np.nan, 0], index=dates)
    with pytest.raises(ValueError, match="finite"):
        carino_link(effects, rp, rb)
    assert carino_link(effects, rp, rb, start=dates[1]).iloc[0] == pytest.approx(0.04)


def test_carino_validates_shape_and_alignment():
    rp = pd.Series([0.1, 0.2])
    frame = pd.DataFrame({"effect": [0.1, 0.2]})
    with pytest.raises(ValueError, match="unique increasing"):
        carino_link(frame.iloc[::-1], rp, rp)
    with pytest.raises(ValueError, match="effect names"):
        carino_link(pd.concat([frame, frame], axis=1), rp, rp)
    with pytest.raises(ValueError, match="identical"):
        carino_link(frame, rp.iloc[:1], rp)
    with pytest.raises(ValueError, match="nonempty"):
        carino_link(frame, rp, rp, start=2)


def test_brinson_by_group_columns_sum_to_the_daily_totals():
    from tradelearn.metrics import brinson_daily_by_group

    index = ["bank", "tech", "cash"]
    wp = pd.Series([0.5, 0.4, 0.1], index=index)
    wb = pd.Series([0.3, 0.3, 0.4], index=index)
    rp = pd.Series([0.02, -0.01, 0.0], index=index)
    rb = pd.Series([0.01, 0.0, 0.0], index=index)
    total_p, total_b = float(wp @ rp), float(wb @ rb)
    by_group = brinson_daily_by_group(wp, wb, rp, rb, total_p, total_b)
    totals = brinson_daily(wp, wb, rp, rb, total_p, total_b)
    assert list(by_group.index) == index
    for name, value in totals.items():
        assert by_group[name].sum() == pytest.approx(value)
    with pytest.raises(ValueError):
        brinson_daily_by_group(wp, wb * 2, rp, rb, total_p, total_b)
