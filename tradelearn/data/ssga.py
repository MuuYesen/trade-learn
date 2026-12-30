"""Individual-use SPY daily holdings from State Street."""

from __future__ import annotations

import io
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from tradelearn.data.cache import _write_parquet_atomically

_GICS = {
    "energy": ("10", "Energy"),
    "materials": ("15", "Materials"),
    "industrials": ("20", "Industrials"),
    "consumer discretionary": ("25", "Consumer Discretionary"),
    "consumer staples": ("30", "Consumer Staples"),
    "health care": ("35", "Health Care"),
    "financials": ("40", "Financials"),
    "information technology": ("45", "Information Technology"),
    "communication services": ("50", "Communication Services"),
    "utilities": ("55", "Utilities"),
    "real estate": ("60", "Real Estate"),
}
_COLUMNS = ["date", "symbol", "weight", "l1_code", "l1_name"]


class SSGASPYProvider:
    """Archive observed SPY equity snapshots by the workbook's holdings date."""

    ENDPOINT = (
        "https://www.ssga.com/library-content/products/fund-data/etfs/us/"
        "holdings-daily-us-en-spy.xlsx"
    )

    def __init__(self, *, cache_root, transport=None):
        self._archive = Path(cache_root) / "ssga-spy"
        self._transport = transport or self._download

    def _download(self):
        """Download the current workbook from State Street."""
        import requests

        response = requests.get(self.ENDPOINT, timeout=60)
        response.raise_for_status()
        return response.content

    def refresh(self):
        """Fetch today's published workbook, archive it and return its actual holdings date."""
        from openpyxl import load_workbook

        with io.BytesIO(self._transport()) as payload:
            workbook = load_workbook(payload, read_only=True, data_only=True)
            try:
                frame = self._parse(workbook["holdings"].values)
            finally:
                workbook.close()

        day = frame["date"].iat[0]
        if day.date() > pd.Timestamp.now(tz="America/New_York").date():
            raise ValueError("SPY holdings date is in the future")
        _write_parquet_atomically(frame, self._path(day))
        return day

    @staticmethod
    def _parse(rows):
        """Validate and normalize the SPY equity rows."""
        metadata = {}
        for row in rows:
            if row[0] == "Name" and {"Ticker", "Weight", "Sector"}.issubset(row):
                ticker_col, weight_col, sector_col = (
                    row.index(name) for name in ("Ticker", "Weight", "Sector")
                )
                break
            if row[0] in ("Ticker Symbol:", "Holdings:") and isinstance(row[1], str):
                metadata[row[0]] = row[1]
        else:
            raise ValueError("SPY holdings workbook has no expected column header")

        if metadata.get("Ticker Symbol:") != "SPY":
            raise ValueError("SSGA workbook does not identify SPY")
        day = pd.Timestamp(datetime.strptime(metadata.get("Holdings:", ""), "As of %d-%b-%Y"))
        records = []
        for row in rows:
            symbol, weight, sector = row[ticker_col], row[weight_col], row[sector_col]
            if symbol is None and weight is None:
                continue  # Blank rows and the footer.
            if symbol is None or str(symbol).strip() in ("", "-"):
                continue  # Aggregate cash or other holdings without an equity ticker.
            symbol = str(symbol).strip().upper().replace(" ", ".")
            weight = float(weight)
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Invalid SPY equity weight")
            code, name = _GICS.get(str(sector).strip().casefold(), (None, None))
            records.append((day, symbol, weight, code, name))

        frame = pd.DataFrame(records, columns=_COLUMNS)
        total = frame["weight"].sum()
        if not 95 <= total <= 105 or frame["symbol"].duplicated().any():
            raise ValueError("Invalid SPY equity weight total or duplicate ticker")
        frame["weight"] /= total
        return frame.sort_values("symbol", ignore_index=True)

    def _path(self, day):
        """Locate a snapshot by holdings date."""
        return self._archive / f"{pd.Timestamp(day).date().isoformat()}.parquet"

    def snapshot(self, as_of):
        """Read the exact dated snapshot. Missing dates raise FileNotFoundError."""
        return pd.read_parquet(self._path(as_of))

    def members_on(self, as_of):
        """Return the ticker set observed in the exact SPY snapshot."""
        return set(self.snapshot(as_of)["symbol"])

    def index_weights(self, index, start, end):
        """Return only observed snapshots between the inclusive endpoints."""
        if str(index).strip().upper() != "SPY":
            raise ValueError("SSGA holdings provider supports SPY only")
        first, last = pd.Timestamp(start).date(), pd.Timestamp(end).date()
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

    def security_industry(self, symbol, as_of):
        """Return observed GICS level 1, or None when no classification is supplied."""
        frame = self.snapshot(as_of)
        found = frame.loc[frame["symbol"].eq(str(symbol).strip().upper()), ["l1_code", "l1_name"]]
        if found.empty or pd.isna(found["l1_code"].iat[0]):
            return None
        return found.iloc[0].to_dict()
