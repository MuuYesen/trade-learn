"""``fill_detail`` from the standard Nautilus events, for every adapter (no adapter code, no strategy code).

``OrderFilled`` carries the commission; the position event that follows it (``PositionOpened/Changed/Closed``, same
``position_id``) carries the position's cumulative ``realized_pnl`` (net of commissions). The realized amount of one fill
is the change of that cumulative value. Facts the standard events do not have (swap) are not written; a fill whose
position history is unknown (started mid-position, reconciled fill) says ``unknown`` rather than guessing.
"""
from __future__ import annotations

from decimal import Decimal

_LONG_SIDE = {"LONG": "BUY", "SHORT": "SELL"}


def _text(value):
    return format(value, "f")


class FillDetailDeriver:
    """Pure bookkeeping on plain values (``(Decimal, currency)`` pairs); the strategy adapts the native events."""

    def __init__(self):
        self._pending = {}    # position_id -> the latest fill waiting for its position event
        self._realized = {}   # position_id -> (cumulative realized pnl, currency) after the last position event
        self._early = {}      # position_id -> a position event that arrived before its fill (either order works)

    def on_fill(self, *, trade_id, client_order_id, instrument_id, position_id, side, commission, reconciliation):
        """Remember a fill; returns the ``fill_detail`` of an earlier fill of the same position that never got its
        position event (status unknown), or ``None``."""
        if position_id is None:
            return None
        fill = dict(trade_id=trade_id, client_order_id=client_order_id, instrument_id=instrument_id,
                    side=side, commission=commission, reconciliation=bool(reconciliation))
        early = self._early.pop(position_id, None)
        if early is not None:
            return self._detail(fill, *early(fill))
        lost = self._pending.get(position_id)
        self._pending[position_id] = fill
        return None if lost is None else self._detail(lost, None, None)

    def on_position(self, kind, *, position_id, position_side, realized):
        """``kind`` is ``opened``/``changed``/``closed``; ``realized`` the cumulative ``(Decimal, ccy)``. Returns the
        ``fill_detail`` keyword arguments of the fill that caused the event, or ``None``."""
        fill = self._pending.pop(position_id, None)
        before = self._realized.get(position_id)
        if kind == "closed":
            self._realized.pop(position_id, None)
        else:
            self._realized[position_id] = realized

        def resolve(fill):
            if kind == "opened":
                return "OPEN", ((realized, (Decimal(0), realized[1])))
            effect = "CLOSE" if kind == "closed" else (
                "OPEN" if _LONG_SIDE.get(position_side) == fill["side"] else "CLOSE")
            return effect, None if before is None else (realized, before)
        if fill is None:
            self._early[position_id] = resolve
            return None
        return self._detail(fill, *resolve(fill))

    @staticmethod
    def _detail(fill, effect, realized_pair):
        commission = fill["commission"]
        realized = {"status": "unknown", "position_effect": effect or "CLOSE"}
        if effect == "OPEN":
            realized["status"] = "not_applicable"
        elif effect == "CLOSE" and realized_pair is not None and not fill["reconciliation"]:
            (now, ccy), (previous, _) = realized_pair
            amount = now - previous
            realized.update(status="complete", amount=_text(amount), ccy=ccy)
            if commission is not None and commission[1] == ccy:
                realized["gross_realized_pnl"] = _text(amount + commission[0])
        if commission is not None:
            paid, rebate = max(commission[0], Decimal(0)), max(-commission[0], Decimal(0))
            realized.update(fee_gross_paid=_text(paid), fee_gross_rebate=_text(rebate))
        return dict(trade_id=fill["trade_id"], client_order_id=fill["client_order_id"],
                    instrument_id=fill["instrument_id"], realized=realized)
