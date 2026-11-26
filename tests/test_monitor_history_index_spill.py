"""Monitor hot indexes spill to record_id pointers; facts remain in durable segments."""
import json
import tempfile

import pytest

from leafquant_monitor.history_index import (
    BoundedPackedHistory,
    fill_event_from_fact,
    load_fact_by_record_id,
    order_reference_from_fact,
)
from leafquant_monitor.logger import MonitorSettings, TradeLogger


def settings(directory, *, hot=4, batch=2):
    return MonitorSettings(
        "CTRADER", "ic-test", "123", directory, history_hot_limit=hot, history_spill_batch=batch
    )


def segment_writer(state_dir):
    from pathlib import Path

    root = Path(state_dir)

    def append(fact):
        from leafquant_monitor.codec import _encode_fact_and_json

        _, raw = _encode_fact_and_json(fact)
        path = root / "segments" / "000001.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as stream:
            stream.write(raw.encode("utf-8"))
            if not raw.endswith("\n"):
                stream.write(b"\n")

    return append


def test_spill_bounds_hot_rows_and_cold_lookup_matches_segment():
    pytest.importorskip("tradelearn._rust")
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=3, batch=1)
        logger = TradeLogger(state)
        reference = dict(
            instrument_id="BTCUSD.CTRADER",
            side="BUY",
            price="60000.01",
            price_currency="USD",
            quantity_unit="BTC",
            source_ts_ns=1_795_000_000_000_000_000,
            source_reference="bid",
        )
        for n in range(6):
            logger.bind_order(f"C{n}", f"trace-{n}", reference=reference)
        assert len(logger._order_references._hot) <= 3
        assert len(logger._order_references) == 6
        assert "C0" not in logger._order_references._hot
        assert logger._order_references["C0"]["price"] == reference["price"]
        logger.close()


def test_fill_event_replay_reads_spilled_identity_from_segment():
    pytest.importorskip("tradelearn._rust")
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=2, batch=1)
        logger = TradeLogger(state)
        event = SimpleNamespace(
            strategy_id=state.strategy_id,
            account_id=state.account_id,
            client_order_id="C1",
            instrument_id="BTCUSD.CTRADER",
            order_side="BUY",
            last_qty="0.01",
            last_px="60000.00",
            trade_id="T1",
            id="E1",
            commission=SimpleNamespace(currency="USD"),
            realized_pnl=SimpleNamespace(currency="USD"),
            ts_event=1_795_000_000_000_000_000,
        )
        logger.bind_order(
            "C1",
            "trace-1",
            reference=dict(
                instrument_id="BTCUSD.CTRADER",
                side="BUY",
                price="60000.00",
                price_currency="USD",
                quantity_unit="BTC",
                source_ts_ns=1_795_000_000_000_000_000,
                source_reference="bid",
            ),
        )
        for n in range(4):
            payload = vars(event).copy()
            payload.update(id=f"E{n}", trade_id=f"T{n}")
            logger.record_event("order_filled", SimpleNamespace(**payload))
        event_id = "E0"
        assert event_id not in logger._fill_events._hot
        replay = logger._fill_events.get(event_id)
        assert replay is not None and replay["trade_id"] == "T0"
        payload = vars(event).copy()
        payload.update(id=event_id, trade_id="T0", last_px="60000.00")
        ev = SimpleNamespace(**payload)
        fact = logger.record_event("order_filled", ev)
        assert fact["kind"] == "order_filled"
        logger.close()


def test_bounded_history_unit_acknowledgement_precedes_eviction():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=2, batch=1)
        append = segment_writer(__import__("pathlib").Path(state.state_dir))
        history = BoundedPackedHistory(
            state,
            namespace="fill_event",
            hot_limit=2,
            batch=1,
            max_bytes=state.history_index_max_bytes,
            unpack_fact=fill_event_from_fact,
        )
        facts = []
        for n in range(4):
            fact = dict(
                schema_version=1,
                source=state.source,
                strategy_id=state.strategy_id,
                account_id=state.account_id,
                run_id=f"run{n}",
                record_id=f"run{n}:1",
                kind="order_filled",
                fields=dict(event_id=f"E{n}", trade_id=f"T{n}", quantity="1"),
            )
            append(fact)
            history[f"E{n}"] = dict(fact["fields"])
            history.acknowledge(f"E{n}", fact["record_id"])
            facts.append(fact)
        assert len(history._hot) <= 2 and len(history) == 4
        assert history.get("E0") == facts[0]["fields"]
        assert load_fact_by_record_id(state.state_dir, facts[0]["record_id"])["record_id"] == facts[0]["record_id"]


def test_spill_budget_exhausted_keeps_hot_rows():
    with tempfile.TemporaryDirectory() as directory:
        state = settings(directory, hot=1, batch=1)
        state = MonitorSettings(
            state.source,
            state.strategy_id,
            state.account_id,
            state.state_dir,
            history_hot_limit=1,
            history_spill_batch=1,
            history_index_max_bytes=512,
        )
        append = segment_writer(__import__("pathlib").Path(state.state_dir))
        history = BoundedPackedHistory(
            state,
            namespace="order_reference",
            hot_limit=1,
            batch=1,
            max_bytes=128,
            unpack_fact=order_reference_from_fact,
        )
        for n in range(8):
            fact = dict(
                schema_version=1,
                source=state.source,
                strategy_id=state.strategy_id,
                account_id=state.account_id,
                run_id="run",
                record_id=f"run:{n}",
                kind="order_context",
                fields=dict(
                    context_type="submit_reference",
                    client_order_id=f"C{n}",
                    reference_id=f"r{n}",
                    reference_revision=0,
                    origin_run_id="run",
                    reference=dict(
                        instrument_id="X",
                        side="BUY",
                        price="1",
                        price_currency="USD",
                        quantity_unit="BTC",
                        source_ts_ns=1,
                        source_reference="bid",
                    ),
                ),
            )
            append(fact)
            cid = f"C{n}"
            bound = order_reference_from_fact(fact)
            history[cid] = bound
            history.acknowledge(cid, fact["record_id"])
        assert history.error is not None
        assert len(history._hot) >= 1