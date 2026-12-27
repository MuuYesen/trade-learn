"""Contract tests for Engine order sizing."""
from types import SimpleNamespace

import pytest

from tradelearn import engine as bt
from tradelearn.backtest.models import Position


def _bind(sizer, *, cash=1000, close=30, position=0, primary_position=0):
    data = SimpleNamespace(close=[close])
    broker = SimpleNamespace(
        getcash=lambda: cash,
        getcommissioninfo=lambda data: None,
        getposition=lambda data: Position(position),
    )
    strategy = SimpleNamespace(
        getposition=broker.getposition,
        position=Position(primary_position),
    )
    sizer.set(strategy, broker)
    return data


@pytest.mark.parametrize(
    ("name", "flat", "long", "short"),
    [
        ("PercentSizer", 6.666666666666668, 2.75, -2.75),
        ("AllInSizer", 33.333333333333336, 2.75, -2.75),
        ("PercentSizerInt", 6, 2, -2),
        ("AllInSizerInt", 33, 2, -2),
    ],
)
def test_percent_family_matches_backtrader_wheel(name, flat, long, short):
    """Exercise both sides at the three holdings checked against BT 1.9.78.123."""
    sizer = getattr(bt.sizers, name)()
    for position, expected in [(0, flat), (2.75, long), (-2.75, short)]:
        data = _bind(sizer, position=position)
        assert sizer.getsizing(data, isbuy=True) == expected
        assert sizer.getsizing(data, isbuy=False) == expected


def test_percent_integer_truncates_after_backtrader_arithmetic():
    sizer = bt.sizers.PercentSizer(percents=29, retint=True)
    data = _bind(sizer, cash=100 / 29, close=1)
    assert sizer.getsizing(data, isbuy=True) == 0


def test_all_in_integer_parameters_remain_overridable():
    sizer = bt.sizers.AllInSizerInt(percents=25, retint=False)
    data = _bind(sizer, cash=90, close=10)
    assert sizer.getsizing(data, isbuy=False) == 2.25


@pytest.mark.parametrize(("position", "expected"), [(0, 3), (7, 6), (-7, 6)])
def test_fixed_reverser_uses_target_feed_position(position, expected):
    sizer = bt.sizers.FixedReverser(stake=3)
    data = _bind(sizer, position=position, primary_position=9)
    assert sizer.getsizing(data, isbuy=True) == expected
    assert sizer.getsizing(data, isbuy=False) == expected


def test_fixed_size_target_uses_signed_position_on_primary_feed():
    sizer = bt.sizers.FixedSizeTarget(stake=11, tranches=3)
    data = _bind(sizer, position=3, primary_position=-5)
    assert sizer.getsizing(data, isbuy=True) == -2
    sizer.setsizing(100)
    assert sizer.p.stake == -2
    one_tranche = bt.sizers.FixedSizeTarget()
    data = _bind(one_tranche, position=3, primary_position=-5)
    one_tranche.setsizing(10)
    assert one_tranche.getsizing(data, isbuy=False) == 10


class _RiskData:
    _name = "TEST"
    close = [100.0]


def _bind_risk(sizer, *, equity=10_000, account=None, **terms):
    data = _RiskData()
    broker = SimpleNamespace(
        getaccount=lambda: {"equity": equity, "currency": "USD", **(account or {})},
        getinstrument=lambda data: {
            "size_increment": "0.3",
            "min_quantity": "0.3",
            "max_quantity": None,
            "settlement_currency": "USD",
            "multiplier": 10,
            **terms,
        },
    )
    sizer.set(SimpleNamespace(), broker)
    return data


@pytest.mark.parametrize(("stop", "isbuy"), [(96, True), (104, False)])
def test_risk_sizes_price_loss_and_floors_to_the_trading_increment(stop, isbuy):
    sizer = bt.sizers.RiskSizer(risk_per_trade=0.01, stop=stop)
    data = _bind_risk(sizer)
    assert sizer.getsizing(data, isbuy) == 2.4


def test_risk_respects_the_size_bounds_before_submitting(caplog):
    sizer = bt.sizers.RiskSizer(stop=96)
    data = _bind_risk(sizer, max_quantity="1.1")
    assert sizer.getsizing(data, True) == 0.9
    data = _bind_risk(sizer, min_quantity=3)
    assert sizer.getsizing(data, True) == 0
    assert "below_minimum_quantity" in caplog.text
    data = _bind_risk(sizer, equity=0)
    assert sizer.getsizing(data, True) == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"stop": 104}, "below"),
        ({"stop": 100}, "below"),
        ({"stop": float("inf")}, "finite"),
        ({"risk_per_trade": 0, "stop": 96}, "risk_per_trade"),
        ({}, "stop"),
    ],
)
def test_risk_reports_invalid_definitions(options, message):
    with pytest.raises((TypeError, ValueError), match=message):
        sizer = bt.sizers.RiskSizer(**options)
        sizer.getsizing(_bind_risk(sizer), True)


@pytest.mark.parametrize(
    ("account", "terms", "message"),
    [
        ({"stale": True}, {}, "stale"),
        ({"equity": None}, {}, "equity"),
        ({"currency": None}, {}, "currency"),
        ({}, {"size_increment": None}, "size_increment"),
        ({}, {"settlement_currency": "EUR"}, "settlement"),
        ({}, {"is_inverse": True}, "linear"),
    ],
)
def test_risk_rejects_unqualified_account_or_instrument(account, terms, message):
    sizer = bt.sizers.RiskSizer(stop=lambda strategy, data, isbuy: data.close[0] - 4)
    with pytest.raises(ValueError, match=message):
        sizer.getsizing(_bind_risk(sizer, account=account, **terms), True)


def _strategy_with_risk_sizer(stop):
    from tradelearn.backtest.models import Order

    strategy = bt.Strategy()
    sizer = bt.sizers.RiskSizer(stop=stop)
    strategy.data = _bind_risk(sizer)
    strategy.datas = [strategy.data]
    strategy.broker = sizer.broker
    strategy.broker.orders = []

    def submit(owner, data, side, size, price, exectype, **controls):
        orders = strategy.broker.orders
        order = Order(
            ref=len(orders) + 1, data=data, ordtype=side, size=size,
            price=price, exectype=exectype, parent=controls.get("parent"),
            oco=controls.get("oco"), transmit=controls.get("transmit", True),
        )
        orders.append(order)
        return order

    strategy.broker._submit = submit
    strategy.setsizer(sizer)
    return strategy


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ({}, 2.4),
        ({"exectype": bt.Order.Limit, "price": 98}, 4.8),
        ({"exectype": bt.Order.Stop, "price": 101}, 1.8),
        ({"exectype": bt.Order.StopLimit, "price": 101, "plimit": 102}, 1.5),
    ],
)
def test_implicit_risk_order_uses_the_reference_price_for_its_type(order, expected):
    strategy = _strategy_with_risk_sizer(96)
    assert strategy.buy(**order).size == expected


def test_bracket_uses_one_risk_decision_and_shares_parent_size():
    calls = []

    def stop(strategy, data, isbuy):
        calls.append(isbuy)
        return 96

    strategy = _strategy_with_risk_sizer(stop)
    main, protective, profit = strategy.buy_bracket(
        price=100, stopprice=96, limitprice=120, oargs={"price": 98},
    )
    assert calls == [True]
    assert [abs(order.size) for order in (main, protective, profit)] == [4.8] * 3
    assert protective.parent is main
    assert profit.parent is main and profit.oco is protective


def test_bracket_risk_mismatch_is_rejected_before_any_submission():
    strategy = _strategy_with_risk_sizer(96)
    with pytest.raises(ValueError, match="bracket Stop"):
        strategy.buy_bracket(price=100, stopprice=95, limitprice=120)
    assert strategy.broker.orders == []


def test_zero_risk_bracket_submits_no_legs_and_explicit_size_bypasses_risk():
    strategy = _strategy_with_risk_sizer(96)
    strategy.broker.getaccount = lambda: {"equity": 0, "currency": "USD"}
    assert strategy.buy_bracket(price=100, stopprice=96, limitprice=120) == [None] * 3
    assert strategy.broker.orders == []
    assert abs(strategy.sell(size=2).size) == 2
