"""MT5 Demo 示例（tl-store）。

安装：pip install "trade-learn[nautilus,tl-store]" "tl-store[mt5]"；实际版本以 `pip show trade-learn tl-store` 为准，示例不写死版本号。
MT5 需要 tl-store 的私有只读网关与执行网关（两个监听端口、两个令牌，只限 Demo 账户），部署方式见 tl-store 的 MT5 文档。
下面的值都是占位符。实盘默认只写本机策略日志，用 `tradelearn logs` 查看，`monitor=False` 关闭；要发送到监控服务，传 `monitor={...}`（见 ctrader_monitor.py）。
"""
from pathlib import Path

from nautilus_trader.common import Environment
from nautilus_trader.config import DataClientConfig, ExecutionClientConfig
from nautilus_trader.live import LiveExecutionEngineConfig, LiveNodeConfig, SubmissionRecoveryPolicy
from nautilus_trader.model import TraderId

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
            profile=execution, token="YOUR_EXECUTION_GATEWAY_TOKEN", margin_mode=2, magic=990000011,
            currency="USD", intent_path=Path("/var/lib/tradelearn/mt5/broker-intents.sqlite")),
        # tl-store 要求：SANDBOX 节点、开启对账、未决下单保留
        node_config=LiveNodeConfig(
            trader_id=TraderId("DEMO-001"), environment=Environment.SANDBOX,
            exec_engine=LiveExecutionEngineConfig(
                reconciliation=True, submission_recovery_policy=SubmissionRecoveryPolicy.RETAIN_UNRESOLVED),
            data_clients={"MT5": DataClientConfig()}, exec_clients={"MT5": ExecutionClientConfig()},
        ),
        state_dir=Path("/var/lib/tradelearn/mt5"),
        allow_demo_read=True, allow_demo_execution=True,
    ), adapter="mt5")
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.setbroker(store.getbroker())
    cerebro.adddata(store.getdata(dataname=symbol, timeframe=bt.TimeFrame.Seconds, compression=1, price="mid"))
    cerebro.addstrategy(MyStrategy)
    # 默认只写本机日志。发送到监控服务改成下面这样，关闭用 monitor=False：
    # cerebro.run(monitor={
    #     # "display_name": "我的策略",    # 页面上显示的名称，可选
    #     "credentials": {"access_key_id": "...", "secret_access_key": "..."},
    # })
    cerebro.run()
