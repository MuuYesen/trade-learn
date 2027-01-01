"""Machine-readable report artifact helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from tradelearn.report.reporter import Reporter

ARTIFACT_SCHEMA_VERSION = "1.0"
ARTIFACT_KIND = "backtest"


def write_artifact_bundle(
    stats: Any,
    directory: str | Path,
    *,
    strategy: Any | None = None,
    market_data: pd.DataFrame | None = None,
    benchmark: pd.Series | None = None,
    timeframe: str | None = None,
    log_report: bool = True,
    log_plot: bool = False,
) -> list[Path]:
    """Write report artifacts and return the generated file paths.

    This helper owns artifact materialization for both HTML reports and
    MLflow logging. MLflow-specific code should only upload the returned files.
    ``timeframe`` is the bar period of the source data (minute count, 1D, 1W, or 1M);
    it is only recorded in metadata, never guessed when omitted. It is not ``periods``
    (observations per year, used for annualisation): that comes from the run's stats.
    """

    if timeframe is not None and timeframe not in {
        "1",
        "3",
        "5",
        "15",
        "30",
        "45",
        "60",
        "120",
        "240",
        "1D",
        "1W",
        "1M",
    }:
        raise ValueError("timeframe must be a supported bar period (minutes, 1D, 1W, 1M)")
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter = Reporter(stats, market_data=market_data)

    files = _write_tables(output_dir, stats, strategy, benchmark=benchmark, timeframe=timeframe)

    if log_report:
        reporter.report(output_dir / "report.html", benchmark=benchmark)
        files.extend([output_dir / "report.html", output_dir / "stats.json"])
    if log_plot:
        from bokeh.embed import file_html
        from bokeh.resources import INLINE

        chart = reporter.market_replay_chart()
        if chart is not None:
            (output_dir / "plot.html").write_text(
                file_html(chart, INLINE, "Tradelearn Market Replay")
            )
            files.append(output_dir / "plot.html")

    return sorted(path for path in files if path.is_file())


def market_data_from_strategy(strategy: Any) -> pd.DataFrame | None:
    """Return primary market data from a strategy when available."""

    data = getattr(strategy, "data", None)
    frame = getattr(data, "_frame", None)
    if frame is None:
        return None
    return pd.DataFrame(frame).copy()


def _write_core_tables(output_dir: Path, stats: Any) -> None:
    """Write the core result tables without strategy metadata."""
    _write_tables(output_dir, stats, strategy=None)


def _write_tables(
    output_dir: Path,
    stats: Any,
    strategy: Any | None,
    *,
    benchmark: pd.Series | None = None,
    timeframe: str | None = None,
) -> list[Path]:
    """Export only owned result tables, never remove unrelated files."""
    sheets = _artifact_sheets(stats, strategy, benchmark=benchmark, timeframe=timeframe)
    if not sheets:
        return []
    files = [output_dir / "artifacts.xlsx"]
    with pd.ExcelWriter(output_dir / "artifacts.xlsx") as writer:
        for name, frame in sheets.items():
            safe = _excel_safe_frame(frame)
            safe.to_excel(writer, sheet_name=name, index=False)
            csv = output_dir / f"{_csv_name(name)}.csv"
            safe.to_csv(csv, index=False)
            files.append(csv)
    return files


def _csv_name(name: str) -> str:
    """Convert a worksheet name into a safe CSV filename."""
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in name)


def _artifact_sheets(
    stats: Any,
    strategy: Any | None,
    *,
    benchmark: pd.Series | None = None,
    timeframe: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Assemble result, metadata, and optional research tables."""
    from tradelearn import __version__

    sheets: dict[str, pd.DataFrame] = {
        "metadata": pd.DataFrame(
            [
                {"key": "artifact_schema_version", "value": ARTIFACT_SCHEMA_VERSION},
                {"key": "artifact_kind", "value": ARTIFACT_KIND},
                {"key": "tradelearn_version", "value": __version__},
            ]
        )
    }
    if timeframe is not None:
        sheets["metadata"].loc[len(sheets["metadata"])] = {"key": "timeframe", "value": timeframe}
    reporter = Reporter(stats)
    # Annualization actually used by the report's metric facts, with its source.
    for key, value in (
        ("annualization_periods", reporter.periods),
        ("annualization_period_source", reporter.period_source),
    ):
        sheets["metadata"].loc[len(sheets["metadata"])] = {"key": key, "value": str(value)}
    summary = _stats_field(stats, "summary", {})
    if summary:
        sheets["summary"] = pd.DataFrame(
            [{"key": key, "value": value} for key, value in dict(summary).items()]
        )
    equity = _coerce_series(_stats_field(stats, "equity", pd.Series(dtype="float64")))
    if not equity.empty:
        sheets["equity"] = _series_frame(equity, index_name="datetime", value_name="equity")
    trades = pd.DataFrame(_stats_field(stats, "trades", pd.DataFrame()))
    sheets["trades"] = trades
    positions = pd.DataFrame(_stats_field(stats, "positions", pd.DataFrame()))
    if not positions.empty:
        sheets["positions"] = positions
    fills = pd.DataFrame(_stats_field(stats, "fills", pd.DataFrame()))
    if not fills.empty:
        sheets["fills"] = fills
    weights = _research_weights(strategy)
    if weights is not None and not weights.empty:
        sheets["weights"] = _series_frame(weights, index_name="symbol", value_name="weight")
    research = _research_payload(strategy)
    if research:
        sheets["research"] = pd.DataFrame(
            [{"key": key, "value": value} for key, value in research.items()]
        )
    if benchmark is not None:
        active_returns = reporter.active_returns(benchmark)
        sheets["active_returns"] = _series_frame(
            active_returns,
            index_name="datetime",
            value_name="active_return",
        )
        active_weights = reporter.active_weights()
        sheets["active_weights"] = active_weights.reset_index()
        sheets["performance_attr"] = reporter.performance_attribution(benchmark)
    return sheets


def _research_weights(strategy: Any | None) -> pd.Series | None:
    """Retrieve research weights from a strategy result when present."""
    result = _first_attr(
        strategy,
        ("research_result", "research_result_"),
    )
    if result is None:
        return None
    weights = getattr(result, "weights", None)
    if weights is None:
        return None
    if hasattr(weights, "raw"):
        weights = weights.raw
    return pd.Series(weights, dtype="float64", name="weight")


def _research_payload(strategy: Any | None) -> dict[str, Any]:
    """Extract serializable research metadata from a strategy."""
    result = _first_attr(strategy, ("research_result", "research_result_"))
    if result is None or not hasattr(result, "to_dict"):
        return {}
    payload = result.to_dict()
    if not isinstance(payload, dict):
        return {}
    selected = payload.get("result", {}).get("selected", [])
    research = {
        "name": payload.get("name"),
        "selected": _display_value(selected),
        "steps": ",".join(step.get("name", "") for step in payload.get("steps", [])),
    }
    artifacts = payload.get("artifacts")
    if isinstance(artifacts, dict):
        research.update(_flatten_mapping("artifacts", artifacts))
    return research


def _flatten_mapping(prefix: str, values: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested mappings into report metadata keys."""
    flattened: dict[str, Any] = {}
    for key, value in values.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            flattened.update(_flatten_mapping(name, value))
        else:
            flattened[name] = _display_value(value)
    return flattened


def _display_value(value: Any) -> Any:
    """Convert a value into a display-friendly report value."""
    if isinstance(value, list | tuple):
        return ",".join(str(item) for item in value)
    return value


def _coerce_series(values: Any) -> pd.Series:
    """Normalize a result value to a pandas Series."""
    if isinstance(values, pd.Series):
        return values.copy()
    return pd.Series(values)


def _series_frame(values: pd.Series, *, index_name: str, value_name: str) -> pd.DataFrame:
    """Convert a named series into an indexed export table."""
    frame = values.rename(value_name).to_frame()
    frame.index.name = frame.index.name or index_name
    return frame.reset_index()


def _excel_safe_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert table values into formats supported by Excel export."""
    safe = pd.DataFrame(frame).copy()
    for column in safe.columns:
        series = safe[column]
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            safe[column] = series.dt.tz_convert(None)
        elif series.dtype == "object":
            safe[column] = series.map(_excel_safe_value)
    return safe


def _excel_safe_value(value: Any) -> Any:
    """Convert one value into an Excel-compatible representation."""
    if isinstance(value, pd.Timestamp) and value.tzinfo is not None:
        return value.tz_convert(None)
    return value


def _stats_field(stats: Any, name: str, default: Any) -> Any:
    """Read a named statistics field with a supplied default."""
    if isinstance(stats, dict):
        return stats.get(name, default)
    return getattr(stats, name, default)


def _first_attr(obj: Any, names: tuple[str, ...]) -> Any:
    """Return the first available attribute from the candidate names."""
    if obj is None:
        return None
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None
