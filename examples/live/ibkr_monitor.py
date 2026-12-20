"""IBKR paper example (official NautilusTrader Interactive Brokers adapter). Install: pip install "trade-learn[nautilus]".

Versions are whatever `pip show trade-learn` reports; nothing is pinned here. Needs IB Gateway or TWS running with
the API enabled; the host, port, client id and account below are placeholders. The adapter writes no log of its own:
TradeLearn records the orders, fills, account and session close from Nautilus' standard events. `monitor=True` writes
the local strategy log only; read it with `tradelearn logs` (see docs/guides/strategy-logs.md).
"""
from nautilus_trader.adapters.interactive_brokers import (
    InteractiveBrokersDataClientConfig, InteractiveBrokersDataClientFactory,
    InteractiveBrokersExecutionClientConfig, InteractiveBrokersExecutionClientFactory,
    InteractiveBrokersInstrumentProviderConfig)
from nautilus_trader.live import LiveNodeConfig
from nautilus_trader.model import InstrumentId

from tradelearn import engine as bt


class MyStrategy(bt.Strategy):
    def next(self):
        ...


if __name__ == "__main__":
    instrument = InstrumentId.from_str("AAPL.NASDAQ")
    connection = dict(host="127.0.0.1", port=4002, client_id=101,
                      instrument_provider=InteractiveBrokersInstrumentProviderConfig(load_ids={instrument}))
    # Factory keys and client-config keys must match (docs/guides/live.md). Field names follow the pinned
    # nautilus_trader==2.0.0rc7; this outline is not verified against a real account.
    store = bt.stores.NautilusStore(
        config=LiveNodeConfig(
            trader_id="DEMO-001",  # fill in the remaining reconciliation settings you need
            data_clients={"IB": InteractiveBrokersDataClientConfig(**connection)},
            exec_clients={"IB": InteractiveBrokersExecutionClientConfig(**connection, account_id="DU1234567")},
        ),
        data_factories={"IB": InteractiveBrokersDataClientFactory()},
        exec_factories={"IB": InteractiveBrokersExecutionClientFactory()},
    )
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.setbroker(store.getbroker())
    cerebro.adddata(store.getdata("AAPL.NASDAQ-1-MINUTE-LAST-EXTERNAL"))
    cerebro.addstrategy(MyStrategy)
    cerebro.run(monitor=True)  # local log; pass monitor={...} (as in ctrader_monitor.py) to send it as well
