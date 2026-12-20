"""MT5 Demo example (tl-store). Install: pip install "trade-learn[nautilus,tl-store]" "tl-store[mt5]".

Versions are whatever `pip show trade-learn tl-store` reports; nothing is pinned here. MT5 needs the private
read-only and execution gateways of tl-store (two listeners, two tokens, Demo account only) - see the tl-store MT5
documentation for how they are provided. The values below are placeholders. `monitor=True` writes the local strategy
log only; read it with `tradelearn logs` (see docs/guides/strategy-logs.md).
"""
from pathlib import Path

from nautilus_trader.live import LiveNodeConfig

from tl_store.mt5 import GatewayProfile, MT5DataConfig, MT5StoreConfig
from tl_store.mt5.execution import MT5ExecutionConfig
from tradelearn import engine as bt


class MyStrategy(bt.Strategy):
    def next(self):
        ...


if __name__ == "__main__":
    symbol = "BTCUSD"
    market = GatewayProfile(endpoint="ws://127.0.0.1:18765", login=12345678, server="YourBroker-Demo",
                            demo=True, symbols=(symbol,))
    execution = GatewayProfile(endpoint="ws://127.0.0.1:18766", login=12345678, server="YourBroker-Demo",
                               demo=True, symbols=(symbol,))
    store = bt.stores.NautilusStore(config=MT5StoreConfig(
        market_data=MT5DataConfig(profile=market, token="YOUR_READ_ONLY_GATEWAY_TOKEN"),
        execution=MT5ExecutionConfig(
            profile=execution, token="YOUR_EXECUTION_GATEWAY_TOKEN", margin_mode=2, magic=531778001,
            currency="USD", intent_path=Path("/var/lib/tradelearn/mt5-intents.sqlite")),
        node_config=LiveNodeConfig(),  # fill in your trader id and reconciliation settings
        state_dir=Path("/var/lib/tradelearn/mt5"),
        allow_demo_read=True, allow_demo_execution=True,
    ))
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.setbroker(store.getbroker())
    cerebro.adddata(store.getdata(dataname=symbol, timeframe=bt.TimeFrame.Seconds, compression=1, price="mid"))
    cerebro.addstrategy(MyStrategy)
    cerebro.run(monitor=True)  # local log; pass monitor={...} (as in ctrader_monitor.py) to send it as well
