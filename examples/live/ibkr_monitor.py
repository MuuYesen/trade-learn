"""IBKR 纸盘示例（NautilusTrader 官方 Interactive Brokers 适配器）。

安装：pip install "trade-learn[nautilus]"；实际版本以 `pip show trade-learn` 为准，示例不写死版本号。
需要运行并开启 API 的 IB Gateway 或 TWS；下面的主机、端口、client id、账户都是占位符。
适配器自己不写日志：订单、成交、账户、收盘由 TradeLearn 从 Nautilus 标准事件记录。
实盘默认只写本机策略日志，用 `tradelearn logs` 查看，`monitor=False` 关闭；要发送到监控服务，传 `monitor={...}`（见 ctrader_monitor.py）。
字段名按固定的 nautilus_trader==2.0.0rc7 写成；这只是接线示意，没有在真实账户上验证过。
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
    # factory 的键与 client config 的键必须一致（见 docs/guides/live.md）
    store = bt.stores.NautilusStore(
        config=LiveNodeConfig(
            # 按需补上对账设置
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
    # 默认只写本机日志。发送到监控服务改成下面这样，关闭用 monitor=False：
    # cerebro.run(monitor={
    #     "display_name": "我的策略",      # 页面上显示的名称，可用中文
    #     "timezone": "America/New_York",  # 必填：按哪个时区切日
    #     "calendar": "XNYS",              # 股票、期货必填：缺了不发收盘记录，收盘估值和基准超额出不来
    #     "credentials": {"access_key_id": "...", "secret_access_key": "..."},
    # })
    cerebro.run()
