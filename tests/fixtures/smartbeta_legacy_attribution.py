"""Application-level Brinson-Fachler with logarithmic multiperiod linking.

Formula reference: R-Finance/PortfolioAttribution R/Carino.R (upstream source).
Requires complete, reconciled group returns including cash and costs.
"""

import math
number = float
date_text = str


def coefficient(p, b):
    return (
        1 / (1 + p) if abs(p - b) < 1e-12 else (math.log1p(p) - math.log1p(b)) / (p - b)
    )


def industry_components(dates, inputs, portfolio_returns, benchmark_returns):
    totals = {"行业配置": 0.0, "选股收益": 0.0, "交互效应": 0.0}
    if not portfolio_returns or any(
        v is None for v in (*portfolio_returns, *benchmark_returns)
    ):
        return None
    cumulative_p = math.prod(1 + r for r in portfolio_returns) - 1
    cumulative_b = math.prod(1 + r for r in benchmark_returns) - 1
    overall = coefficient(cumulative_p, cumulative_b)
    for i, (p, b) in enumerate(zip(portfolio_returns, benchmark_returns), start=1):
        data = inputs[i].get("industry_attribution")
        if not data:
            return None
        if (
            data.get("model") != "brinson_fachler"
            or date_text(data["period_start"]) != dates[i - 1]
        ):
            raise ValueError("industry period/model mismatch")
        groups = data["groups"]
        if not groups:
            raise ValueError("no industry groups")
        wp = [number(g["portfolio_weight"]) for g in groups]
        wb = [number(g["benchmark_weight"]) for g in groups]
        rp = [number(g["portfolio_return"]) for g in groups]
        rb = [number(g["benchmark_return"]) for g in groups]
        if min(*wp, *wb) < 0 or abs(sum(wp) - 1) > 1e-6 or abs(sum(wb) - 1) > 1e-6:
            raise ValueError("industry weights must include cash and sum to one")
        if (
            abs(sum(w * r for w, r in zip(wp, rp)) - p) > 1e-6
            or abs(sum(w * r for w, r in zip(wb, rb)) - b) > 1e-6
        ):
            raise ValueError(
                "industry returns do not reconcile to portfolio and benchmark"
            )
        allocation = sum((pw - bw) * (br - b) for pw, bw, br in zip(wp, wb, rb))
        selection = sum(bw * (pr - br) for bw, pr, br in zip(wb, rp, rb))
        interaction = sum(
            (pw - bw) * (pr - br) for pw, bw, pr, br in zip(wp, wb, rp, rb)
        )
        scale = coefficient(p, b) / overall
        for key, value in zip(totals, (allocation, selection, interaction)):
            totals[key] += value * scale
    if abs(sum(totals.values()) - (cumulative_p - cumulative_b)) > 1e-6:
        raise ValueError("linked industry attribution fails reconciliation")
    return [dict(name=k, value=v) for k, v in totals.items()]
