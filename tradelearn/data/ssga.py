"""Individual-use SPY daily holdings from State Street."""

from __future__ import annotations

import io
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradelearn.data._contract import DataProvider, parse_date
from tradelearn.data.cache import _write_bytes_atomically, _write_parquet_atomically

_SECTOR_FUNDS = {
    "XLE": ("10", "Energy"),
    "XLB": ("15", "Materials"),
    "XLI": ("20", "Industrials"),
    "XLY": ("25", "Consumer Discretionary"),
    "XLP": ("30", "Consumer Staples"),
    "XLV": ("35", "Health Care"),
    "XLF": ("40", "Financials"),
    "XLK": ("45", "Information Technology"),
    "XLC": ("50", "Communication Services"),
    "XLU": ("55", "Utilities"),
    "XLRE": ("60", "Real Estate"),
}
_COLUMNS = ["date", "symbol", "weight", "l1_code", "l1_name"]


class SSGASPYProvider(DataProvider):
    """Archive observed SPY equity snapshots by the workbook's holdings date."""

    label = "SSGA"
    ENDPOINT = (
        "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
        "holdings-daily-us-en-{fund}.xlsx"
    )

    def __init__(self, *, cache_root, transport=None):
        self._archive = Path(cache_root) / "ssga-spy"
        self._transport = transport or self._download

    def _download(self, fund):
        """Download the current workbook from State Street."""
        import requests

        response = requests.get(self.ENDPOINT.format(fund=fund.lower()), timeout=60)
        response.raise_for_status()
        return response.content

    def refresh(self):
        """Archive a date-matched set of SPY and all eleven sector funds.

        The twelve workbooks are also kept byte for byte under ``raw/<holdings date>/<fund>.xlsx``
        (no history is published and the parsing may change); written after the whole set validated.
        """
        payloads = {fund: self._transport(fund) for fund in ("SPY", *_SECTOR_FUNDS)}
        day, weights = self._holdings("SPY", payloads["SPY"])
        if day.date() > pd.Timestamp.now(tz="America/New_York").date():
            raise ValueError("SPY holdings date is in the future")

        sectors = {}
        for fund, sector in _SECTOR_FUNDS.items():
            sector_day, equity_weights = self._holdings(fund, payloads[fund])
            if sector_day != day:
                raise ValueError(
                    f"{fund} holdings date {sector_day.date()} differs from SPY {day.date()}"
                )
            for symbol in weights.keys() & equity_weights.keys():
                if symbol in sectors:
                    raise ValueError(f"SPY ticker {symbol} appears in multiple sector funds")
                sectors[symbol] = sector

        total = sum(weights.values())
        frame = pd.DataFrame(
            (
                (day, symbol, weights[symbol] / total, *sectors.get(symbol, (None, None)))
                for symbol in sorted(weights)
            ),
            columns=_COLUMNS,
        )
        for fund, payload in payloads.items():
            _write_bytes_atomically(payload, self._raw_path(day, fund))
        _write_parquet_atomically(frame, self._path(day))
        return day

    def _holdings(self, fund, content):
        """Read one XLSX into its effective date and equity weights."""
        from openpyxl import load_workbook

        with io.BytesIO(content) as payload:
            workbook = load_workbook(payload, read_only=True, data_only=True)
            try:
                return self._parse(fund, workbook["holdings"].values)
            finally:
                workbook.close()

    @staticmethod
    def _parse(fund, rows):
        """Validate the fund, as-of date, and weights without relying on the Sector column.

        Rows without a SEDOL (cash, futures, contingent-value lines) are not equities:
        a negative weight on such a row is skipped; on an equity row it is still rejected."""
        metadata = {}
        for row in rows:
            if row[0] == "Name" and {"Ticker", "Weight"}.issubset(row):
                ticker_col, weight_col = (row.index(name) for name in ("Ticker", "Weight"))
                sedol_col = row.index("SEDOL") if "SEDOL" in row else None
                break
            if row[0] in ("Ticker Symbol:", "Holdings:") and isinstance(row[1], str):
                metadata[row[0]] = row[1]
        else:
            raise ValueError(f"{fund} holdings workbook has no expected column header")

        if metadata.get("Ticker Symbol:") != fund:
            raise ValueError(f"SSGA workbook does not identify {fund}")
        day = pd.Timestamp(datetime.strptime(metadata.get("Holdings:", ""), "As of %d-%b-%Y"))
        weights = {}
        for row in rows:
            symbol, weight = row[ticker_col], row[weight_col]
            if symbol is None or str(symbol).strip() in ("", "-"):
                continue  # Cash, blank rows, and the footer.
            symbol = str(symbol).strip().upper().replace(" ", ".")
            weight = float(weight)
            no_sedol = sedol_col is not None and str(row[sedol_col] or "-").strip() in ("", "-")
            if weight < 0 and no_sedol:
                # Futures hedge lines (ticker like IXRH7, no SEDOL) can be short:
                # 2026-12-30 XLP carried -0.002286.
                # They are not equities, so they stay out of the equity weights
                # like cash; a negative equity still fails.
                continue
            if not math.isfinite(weight) or weight < 0 or symbol in weights:
                raise ValueError(f"Invalid {fund} equity weight or duplicate ticker")
            weights[symbol] = weight

        if not 95 <= sum(weights.values()) <= 105:
            raise ValueError(f"Invalid {fund} equity weight total")
        return day, weights

    def _raw_path(self, day, fund):
        """Original workbook of one fund by holdings date."""
        return self._archive / "raw" / parse_date(day, "as_of").date().isoformat() / f"{fund}.xlsx"

    def _path(self, day):
        """Locate a snapshot by holdings date."""
        return self._archive / f"{parse_date(day, 'as_of').date().isoformat()}.parquet"

    def snapshot(self, as_of):
        """Read the exact dated snapshot. Missing dates raise FileNotFoundError."""
        return pd.read_parquet(self._path(as_of))

    def members_on(self, as_of, **legacy):
        """Return the ticker set observed in the exact SPY snapshot."""
        self._reject_options(legacy=legacy)
        return set(self.snapshot(as_of)["symbol"])

    def index_weights(self, index, *, start, end):
        """Return only observed snapshots between the inclusive endpoints."""
        if str(index).strip().upper() != "SPY":
            raise ValueError("SSGA holdings provider supports SPY only")
        first, last = parse_date(start, "start").date(), parse_date(end, "end").date()
        if first > last:
            raise ValueError("SPY snapshot range must be ordered")
        paths = (
            path
            for path in sorted(self._archive.glob("????-??-??.parquet"))
            if first.isoformat() <= path.stem <= last.isoformat()
        )
        columns = ["date", "symbol", "weight"]
        frames = [pd.read_parquet(path, columns=columns) for path in paths]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)

    def security_industry(self, symbol, *, as_of, **legacy):
        """Return observed GICS level 1, or None when no classification is supplied."""
        self._reject_options(legacy=legacy)
        frame = self.snapshot(as_of)
        found = frame.loc[frame["symbol"].eq(str(symbol).strip().upper()), ["l1_code", "l1_name"]]
        if found.empty or pd.isna(found["l1_code"].iat[0]):
            return None
        return found.iloc[0].to_dict()
