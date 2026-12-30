from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from tradelearn.research.run import current_run, suspend_tracking, tracked


@runtime_checkable
class Selector(Protocol):
    """Protocol for user-defined score-to-selection components."""

    def select(self, scores: Mapping[Hashable, float] | pd.Series) -> Any:
        """Return selected symbols or a panel selection mask."""
        ...

    def get_params(self) -> dict[str, Any]:
        """Return serializable parameters for tracking."""
        ...


@runtime_checkable
class Weighter(Protocol):
    """Protocol for user-defined selection-to-weight components."""

    def allocate(self, selected: Any) -> pd.Series:
        """Return portfolio weights for selected symbols."""
        ...

    def get_params(self) -> dict[str, Any]:
        """Return serializable parameters for tracking."""
        ...


@runtime_checkable
class Constraint(Protocol):
    """Protocol for user-defined weight post-processors."""

    def apply(self, weights: Mapping[Hashable, float] | pd.Series) -> pd.Series:
        """Return constrained weights."""
        ...

    def get_params(self) -> dict[str, Any]:
        """Return serializable parameters for tracking."""
        ...


@tracked(category="portfolio")
def select_top(
    scores: Mapping[Hashable, float],
    *,
    k: int,
    reverse: bool = True,
    min_score: float | None = None,
    max_score: float | None = None,
    exclude_nan: bool = True,
) -> list[Hashable] | pd.Series:
    """Return top-k symbols, or a panel selection mask for panel scores."""
    if _is_panel_series(scores):
        return _select_top_panel(
            pd.Series(scores),
            k=k,
            reverse=reverse,
            min_score=min_score,
            max_score=max_score,
            exclude_nan=exclude_nan,
        )
    return _select_top_single(
        scores,
        k=k,
        reverse=reverse,
        min_score=min_score,
        max_score=max_score,
        exclude_nan=exclude_nan,
    )


def _select_top_single(
    scores: Mapping[Hashable, float],
    *,
    k: int,
    reverse: bool = True,
    min_score: float | None = None,
    max_score: float | None = None,
    exclude_nan: bool = True,
) -> list[Hashable]:
    if k <= 0:
        return []

    items: list[tuple[Hashable, float]] = []
    for key, value in scores.items():
        score = float(value)
        if exclude_nan and math.isnan(score):
            continue
        if min_score is not None and score < min_score:
            continue
        if max_score is not None and score > max_score:
            continue
        items.append((key, score))

    return [key for key, _ in sorted(items, key=lambda item: item[1], reverse=reverse)[:k]]


def _select_top_panel(
    scores: pd.Series,
    *,
    k: int,
    reverse: bool,
    min_score: float | None,
    max_score: float | None,
    exclude_nan: bool,
) -> pd.Series:
    if k <= 0:
        return _empty_panel_series("selected", dtype="bool")

    time_level = _time_level(scores.index)
    if not exclude_nan:
        return _select_top_panel_legacy(
            scores,
            k=k,
            reverse=reverse,
            min_score=min_score,
            max_score=max_score,
            time_level=time_level,
        )

    values = pd.Series(scores, dtype="float64")
    mask = pd.Series(True, index=values.index)
    if exclude_nan:
        mask &= values.notna()
    if min_score is not None:
        mask &= values >= float(min_score)
    if max_score is not None:
        mask &= values <= float(max_score)
    values = values[mask]
    if values.empty:
        return _empty_panel_series("selected", dtype="bool")

    ranks = values.groupby(level=time_level, sort=False).rank(
        method="first",
        ascending=not reverse,
    )
    selected = values[ranks <= int(k)]
    if selected.empty:
        return _empty_panel_series("selected", dtype="bool")
    index = pd.MultiIndex.from_arrays(
        [
            selected.index.get_level_values(time_level),
            _symbol_keys_as_strings(selected.index, time_level),
        ],
        names=["timestamp", "symbol"],
    )
    return pd.Series(True, index=index, name="selected", dtype="bool").sort_index()


def _select_top_panel_legacy(
    scores: pd.Series,
    *,
    k: int,
    reverse: bool,
    min_score: float | None,
    max_score: float | None,
    time_level: str | int,
) -> pd.Series:
    """Preserve legacy NaN ordering when callers explicitly keep NaN scores."""
    parts: list[pd.Series] = []
    for timestamp, daily_scores in scores.groupby(level=time_level):
        selected = _select_top_single(
            daily_scores.droplevel(time_level),
            k=k,
            reverse=reverse,
            min_score=min_score,
            max_score=max_score,
            exclude_nan=False,
        )
        if not selected:
            continue
        index = pd.MultiIndex.from_product(
            [[timestamp], [str(symbol) for symbol in selected]],
            names=["timestamp", "symbol"],
        )
        parts.append(pd.Series(True, index=index, name="selected", dtype="bool"))
    if not parts:
        return _empty_panel_series("selected", dtype="bool")
    return pd.concat(parts).sort_index().rename("selected")


def _symbol_keys_as_strings(index: pd.MultiIndex, time_level: str | int) -> pd.Index:
    symbols = index.droplevel(time_level)
    return pd.Index([str(symbol) for symbol in symbols], dtype="object")


@tracked(category="portfolio")
def equal_weight(
    selected: Sequence[Hashable] | pd.Series,
    *,
    gross: float = 1.0,
) -> pd.Series:
    """Return equal positive weights for selected symbols or panel selections."""
    if _is_panel_series(selected):
        return _equal_weight_panel(pd.Series(selected), gross=gross)
    if len(selected) == 0:
        return pd.Series(dtype="float64")
    weight = float(gross) / len(selected)
    return pd.Series({str(symbol): weight for symbol in selected}, dtype="float64")


def _equal_weight_panel(selected: pd.Series, *, gross: float = 1.0) -> pd.Series:
    if selected.empty:
        return _empty_panel_series("weight")

    selected = selected[selected.astype(bool)]
    if selected.empty:
        return _empty_panel_series("weight")

    time_level = _time_level(selected.index)
    counts = selected.groupby(level=time_level, sort=False).transform("size")
    weights = (float(gross) / counts).astype("float64")
    weights.index = pd.MultiIndex.from_arrays(
        [
            weights.index.get_level_values(time_level),
            _symbol_keys_as_strings(weights.index, time_level),
        ],
        names=["timestamp", "symbol"],
    )
    weights.name = "weight"
    return weights.sort_index()


@tracked(category="portfolio")
def apply_constraints(
    weights: Mapping[Hashable, float] | pd.Series,
    *,
    max_weight: float | None = None,
    min_abs_weight: float = 0.0,
    normalize: bool = False,
) -> pd.Series:
    """Apply clipping, pruning, and optional gross normalization."""
    if _is_panel_series(weights):
        return _apply_constraints_panel(
            pd.Series(weights),
            max_weight=max_weight,
            min_abs_weight=min_abs_weight,
            normalize=normalize,
        )
    return _apply_constraints_single(
        weights,
        max_weight=max_weight,
        min_abs_weight=min_abs_weight,
        normalize=normalize,
    )


def _apply_constraints_single(
    weights: Mapping[Hashable, float] | pd.Series,
    *,
    max_weight: float | None,
    min_abs_weight: float,
    normalize: bool,
) -> pd.Series:
    adjusted = pd.Series(weights, dtype="float64").copy()
    adjusted.index = adjusted.index.astype(str)
    if max_weight is not None:
        cap = float(max_weight)
        adjusted = adjusted.clip(lower=-cap, upper=cap)
    if min_abs_weight > 0:
        adjusted = adjusted[adjusted.abs() >= float(min_abs_weight)]
    if normalize and not adjusted.empty:
        gross = adjusted.abs().sum()
        if gross > 0:
            adjusted = adjusted / gross
    if max_weight is not None and (adjusted.abs() > float(max_weight) + 1e-10).any():
        raise ValueError("normalization violates max_weight; constraints are infeasible")
    return adjusted


def _apply_constraints_panel(
    weights: pd.Series,
    *,
    max_weight: float | None,
    min_abs_weight: float,
    normalize: bool,
) -> pd.Series:
    if weights.empty:
        return _empty_panel_series("weight")

    adjusted = pd.Series(weights, dtype="float64").copy()
    time_level = _time_level(weights.index)

    if max_weight is not None:
        cap = float(max_weight)
        adjusted = adjusted.clip(lower=-cap, upper=cap)
    if min_abs_weight > 0:
        adjusted = adjusted[adjusted.abs() >= float(min_abs_weight)]
    if adjusted.empty:
        return _empty_panel_series("weight")
    if normalize:
        gross = adjusted.abs().groupby(level=time_level, sort=False).transform("sum")
        adjusted = adjusted.where(gross <= 0, adjusted / gross)
    if max_weight is not None and (adjusted.abs() > float(max_weight) + 1e-10).any():
        raise ValueError("normalization violates max_weight; constraints are infeasible")
    adjusted.index = pd.MultiIndex.from_arrays(
        [
            adjusted.index.get_level_values(time_level),
            _symbol_keys_as_strings(adjusted.index, time_level),
        ],
        names=["timestamp", "symbol"],
    )
    return adjusted.sort_index().astype("float64").rename("weight")


@tracked(category="portfolio")
def topk_equal_weights(
    scores: pd.Series,
    *,
    k: int,
    gross: float = 1.0,
    max_weight: float | None = None,
    min_abs_weight: float = 0.0,
    normalize: bool = False,
) -> pd.Series:
    """Build MultiIndex(timestamp, symbol) equal weights from panel scores."""
    with suspend_tracking():
        selected = select_top(scores, k=k)
        weights = equal_weight(selected, gross=gross)
        return apply_constraints(
            weights,
            max_weight=max_weight,
            min_abs_weight=min_abs_weight,
            normalize=normalize,
        )


def _is_panel_series(value: object) -> bool:
    return (
        isinstance(value, pd.Series)
        and isinstance(value.index, pd.MultiIndex)
        and value.index.nlevels >= 2
    )


def _time_level(index: pd.MultiIndex) -> str | int:
    return index.names[0] if index.names[0] is not None else 0


def _empty_panel_series(name: str, *, dtype: str = "float64") -> pd.Series:
    return pd.Series(
        dtype=dtype,
        index=pd.MultiIndex.from_arrays([[], []], names=["timestamp", "symbol"]),
        name=name,
    )


class TopK:
    """Object interface for top-k portfolio selection."""

    def __init__(self, k: int, *, reverse: bool = True) -> None:
        self.k = int(k)
        self.reverse = bool(reverse)

    def select(self, scores: Mapping[Hashable, float] | pd.Series) -> list[Hashable] | pd.Series:
        """Return selected symbols or a panel selection mask."""
        return select_top(scores, k=self.k, reverse=self.reverse)

    def get_params(self) -> dict[str, Any]:
        """Return serializable selector parameters."""
        return {"type": type(self).__name__, "k": self.k, "reverse": self.reverse}


class EqualWeight:
    """Object interface for equal-weight allocation."""

    def __init__(self, *, gross: float = 1.0) -> None:
        self.gross = float(gross)

    def allocate(self, selected: Sequence[Hashable] | pd.Series) -> pd.Series:
        """Return equal weights for selected symbols."""
        return equal_weight(selected, gross=self.gross)

    def get_params(self) -> dict[str, Any]:
        """Return serializable allocation parameters."""
        return {"type": type(self).__name__, "gross": self.gross}


class Constraints:
    """Object interface for portfolio weight constraints."""

    def __init__(
        self,
        *,
        max_weight: float | None = None,
        min_abs_weight: float = 0.0,
        normalize: bool = False,
    ) -> None:
        self.max_weight = max_weight
        self.min_abs_weight = float(min_abs_weight)
        self.normalize = bool(normalize)

    def apply(self, weights: Mapping[Hashable, float] | pd.Series) -> pd.Series:
        """Apply clipping, pruning, and optional gross normalization."""
        result = apply_constraints(
            weights,
            max_weight=self.max_weight,
            min_abs_weight=self.min_abs_weight,
            normalize=self.normalize,
        )
        if self.max_weight is not None and (result.abs() > self.max_weight + 1e-10).any():
            raise ValueError("normalization violates max_weight; constraints are infeasible")
        return result

    def get_params(self) -> dict[str, Any]:
        """Return serializable constraint parameters."""
        return {
            "type": type(self).__name__,
            "max_weight": self.max_weight,
            "min_abs_weight": self.min_abs_weight,
            "normalize": self.normalize,
        }


class Allocator:
    """Build portfolio weights from scores with object-style components."""

    def __init__(
        self,
        *,
        select: Selector,
        weight: Weighter,
        constrain: Constraint | None = None,
    ) -> None:
        self.select = select
        self.weight = weight
        self.constrain = constrain

    def build(
        self,
        scores: Mapping[Hashable, float] | pd.Series,
        *,
        returns: pd.DataFrame | None = None,
        previous_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Build target weights from scores."""
        _record_allocator_step(self)
        with suspend_tracking():
            selected = self.select.select(scores)
            if isinstance(self.weight, MinVarianceWeight):
                weights = self.weight.allocate(
                    selected, returns=returns, previous_weights=previous_weights
                )
            else:
                if returns is not None or previous_weights is not None:
                    raise ValueError("this weighter does not consume returns/previous_weights")
                weights = self.weight.allocate(selected)
            if self.constrain is not None:
                weights = self.constrain.apply(weights)
            if (
                isinstance(self.weight, MinVarianceWeight)
                and abs(weights.abs().sum() - self.weight.gross) > 1e-8
            ):
                raise ValueError("constraints violate MinVarianceWeight target gross")
        return pd.Series(weights, dtype="float64", name="weight")

    def get_params(self) -> dict[str, Any]:
        """Return flat serializable builder parameters for tracking."""
        params: dict[str, Any] = {}
        params.update(_component_params("select", self.select))
        params.update(_component_params("weight", self.weight))
        if self.constrain is not None:
            params.update(_component_params("constrain", self.constrain))
        return params


def _component_params(prefix: str, component: Any) -> dict[str, Any]:
    raw = (
        component.get_params()
        if hasattr(component, "get_params")
        else {"type": type(component).__name__}
    )
    return {f"{prefix}.{key}": value for key, value in raw.items()}


def _record_allocator_step(builder: Allocator) -> None:
    run = current_run()
    if run is not None:
        run.record_step("Allocator", "portfolio", builder.get_params())


class MinVarianceWeight:
    """Long-only minimum-variance allocation from historical returns.

    The no-alpha, no-benchmark special case of ``tradelearn.portfolio.optimize_portfolio``
    (``tradelearn.portfolio.min_variance_weights``). Scores select assets only. Returns must be
    a strictly historical finite matrix; no expected return, transaction-cost or turnover
    model is inferred.
    """

    def __init__(self, *, gross: float = 1.0) -> None:
        if not math.isfinite(gross) or gross <= 0:
            raise ValueError("gross must be positive and finite")
        self.gross = float(gross)

    def allocate(
        self,
        selected: Any,
        *,
        returns: pd.DataFrame | None = None,
        previous_weights: pd.Series | None = None,
    ) -> pd.Series:
        if returns is None:
            raise ValueError("MinVarianceWeight requires explicit historical returns")
        if previous_weights is not None:
            raise ValueError(
                "previous_weights requires an explicit turnover/cost model; unsupported"
            )
        if isinstance(selected, pd.Series) and isinstance(selected.index, pd.MultiIndex):
            raise ValueError("MinVarianceWeight requires one decision cross section")
        symbols = [str(x) for x in selected]
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("MinVarianceWeight requires nonempty unique selected assets")
        frame = returns.loc[:, symbols].astype(float)
        if len(frame) < 2 or frame.isna().any().any() or not frame.map(math.isfinite).all().all():
            raise ValueError("returns require at least two complete finite observations")
        from tradelearn.portfolio import min_variance_weights

        result = min_variance_weights(frame)
        if (
            set(result.index) != set(symbols)
            or not result.map(math.isfinite).all()
            or (result < 0).any()
            or abs(result.sum() - 1.0) > 1e-5
        ):
            raise ValueError("optimizer returned an invalid or infeasible solution")
        return (result * self.gross).rename("weight")

    def get_params(self) -> dict[str, Any]:
        return {"type": type(self).__name__, "gross": self.gross}


__all__ = [
    "Constraint",
    "Constraints",
    "EqualWeight",
    "MinVarianceWeight",
    "Selector",
    "TopK",
    "Allocator",
    "Weighter",
    "apply_constraints",
    "equal_weight",
    "select_top",
    "topk_equal_weights",
]
