import pytest

from leafquant_monitor.tradelearn import _intent_details
from tests.unit.backtest.test_strategy_shared_order_helpers import _strategy
from tradelearn.core.strategy_events import add_observer
from tradelearn.strategy_logging import order_replacement


def intents(strategy):
    events = []
    add_observer(
        strategy,
        lambda event: (
            events.append(_intent_details(event.details)) if event.phase == "after" else None
        ),
        events={"intent.submit_order"},
    )
    return events


def test_target_nested_close_and_context_reset():
    from tradelearn.backtest.models import Position

    strategy = _strategy()
    strategy.broker.getposition = lambda data: Position(size=-2, price=10)
    events = intents(strategy)
    strategy.order_target_size(target=0)
    strategy.buy(size=1)
    assert events[0]["purpose"] == "rebalance"
    assert events[0]["target"] == {"type": "size", "value": 0}
    assert events[0]["pre_position"] == -2
    assert events[0]["target_position"] == 0
    assert events[1]["purpose"] == "trade"
    assert events[1]["target"] is None


def test_bracket_and_cancel_replace_inherit_order_purpose():
    strategy = _strategy()
    events = intents(strategy)
    main = strategy.order_target_size(target=3, transmit=False)
    child = strategy.sell(size=3, parent=main, transmit=False)
    strategy.cancel(child)
    with order_replacement(strategy, child):
        strategy.sell(size=3)
    assert [event["purpose"] for event in events] == ["rebalance"] * 3
    assert events[2]["target"] == {"type": "size", "value": 3}
    assert events[2]["replaces"] == {"ref": child.ref}


@pytest.mark.parametrize(("target", "expected"), [(0.036, 3), (-0.036, -3)])
def test_percent_rounds_signed_delta_shares(target, expected):
    strategy = _strategy()
    events = intents(strategy)
    order = strategy.order_target_percent(target=target)
    assert order.size == expected
    assert events[0]["target"] == {"type": "percent", "value": target}
    assert events[0]["target_position"] == expected


def test_client_oid_replacement_and_ordinary_bracket():
    strategy = _strategy()
    broker = strategy.broker
    original_submit = broker._submit

    def submit(*args, **controls):
        order = original_submit(*args, **controls)
        if "client_oid" in controls:
            order.info["client_oid"] = controls["client_oid"]
        return order

    broker._submit = submit
    broker.lookup_order = lambda oid: next(
        (order for order in broker.orders if order.info.get("client_oid") == oid), None
    )
    events = intents(strategy)
    original = strategy.order_target_value(target=50, client_oid="original")
    strategy.cancel(original)
    with order_replacement(strategy, "original"):
        strategy.buy(size=5, client_oid="replacement")
    strategy.buy_bracket(size=2, stopprice=9, limitprice=11)
    assert events[1]["purpose"] == "rebalance"
    assert events[1]["replaces"] == {"ref": original.ref, "client_oid": "original"}
    assert events[1]["order"]["client_oid"] == "replacement"
    assert all(event["purpose"] == "trade" for event in events[2:])
    assert events[3]["parent_order"] == {"ref": events[2]["order"]["ref"]}


def test_failed_target_does_not_leak_to_next_order():
    strategy = _strategy()
    events = intents(strategy)
    original_submit = strategy.broker._submit

    def reject(*args, **kwargs):
        raise ValueError("rejected")

    strategy.broker._submit = reject
    with pytest.raises(ValueError, match="rejected"):
        strategy.order_target_value(target=40)
    strategy.broker._submit = original_submit
    strategy.sell(size=1)
    assert events[0]["purpose"] == "trade"


def test_portfolio_target_weights_inherit_each_target_and_keep_sell_first():
    from tests.unit.backtest.test_strategy_shared_order_helpers import DummyData
    from tradelearn.backtest.models import Position
    from tradelearn.backtest.targets import TargetOrderConstraints, target_weights

    strategy = _strategy()
    incoming = DummyData()
    incoming._name = "incoming"
    strategy.datas.append(incoming)
    strategy.broker.getposition = lambda data: Position(
        size=12 if data is strategy.data else 0, price=10
    )
    events = intents(strategy)
    orders = target_weights(
        strategy, {"incoming": 0.125}, constraints=TargetOrderConstraints(buy_lot_size=5)
    )
    assert [order.size for order in orders] == [-12, 10]
    assert [event["purpose"] for event in events] == ["rebalance", "rebalance"]
    assert [event["target"] for event in events] == [
        {"type": "weight", "value": 0.0},
        {"type": "weight", "value": 0.125},
    ]
    assert [(event["pre_position"], event["target_position"]) for event in events] == [
        (12, 0),
        (0, 10),
    ]


def test_backtest_base_percent_uses_outer_target_and_pending_delta():
    from tradelearn.backtest.strategy import Strategy

    fixture = _strategy()
    strategy = Strategy()
    strategy.data, strategy.datas, strategy.broker = fixture.data, fixture.datas, fixture.broker
    events = intents(strategy)
    strategy.order_target_size(target=1)
    order = strategy.order_target_percent(target=0.036)
    assert order.size == 2
    assert events[1]["target"] == {"type": "percent", "value": 0.036}
    assert events[1]["target_position"] == 2


def test_position_snapshot_unavailable_does_not_change_order_admission():
    strategy = _strategy()
    events = intents(strategy)

    def unavailable(*args, **kwargs):
        raise RuntimeError("position unavailable")

    strategy.broker.getposition = unavailable
    strategy.buy(size=2)
    assert events[0]["pre_position"] is None
    assert events[0]["purpose"] == "trade"
