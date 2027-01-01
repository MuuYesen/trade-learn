"""Sentinel 公开示例：通过 tl-store 接入 cTrader。

安装：pip install "trade-learn[nautilus,tl-store]"；实际版本以 `pip show trade-learn tl-store` 为准，示例不写死版本号。
把下面的个人账户、cTrader 应用/OAuth 与受限发送凭据换成你自己的。本文件不会改动任何 IAM 权限。
实盘默认就写本机日志（不发送），用 `tradelearn logs` 查看，`monitor=False` 关闭；`cerebro.run(monitor={...})` 在写本机日志的同时发送到监控服务。
"""
from tradelearn import engine as bt


class MyStrategy(bt.Strategy):
    params = (("period", 20),)

    def __init__(self):
        self.ma = bt.talib.SMA(self.data.close, timeperiod=self.p.period)

    def next(self):
        ...


if __name__ == "__main__":
    store = bt.stores.NautilusStore(
        adapter="ctrader",
        account=12345678,  # 换成你自己的 cTrader 数字账户号
        client_id="YOUR_CTRADER_APPLICATION_CLIENT_ID",
        client_secret="YOUR_CTRADER_APPLICATION_CLIENT_SECRET",
        access_token="YOUR_CTRADER_ACCESS_TOKEN",
        refresh_token="YOUR_CTRADER_REFRESH_TOKEN",
        practice=True,
    )
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.setbroker(store.getbroker())
    cerebro.adddata(store.getdata(
        dataname="BTCUSD", timeframe=bt.TimeFrame.Seconds, compression=1, price="mid",
    ))
    cerebro.addstrategy(MyStrategy)
    cerebro.run(monitor={
        "display_name": "我的策略",      # 页面上显示的名称，可用中文
        "timezone": "Asia/Tokyo",        # 必填：按哪个时区切日
        # 股票、期货要写交易所日历，如 "calendar": "XNYS"：缺了不发收盘记录，收盘估值和基准超额出不来。
        # BTCUSD 这类 7×24 品种不写。
        "credentials": {
            "access_key_id": "YOUR_RESTRICTED_SENDER_ACCESS_KEY_ID",
            "secret_access_key": "YOUR_RESTRICTED_SENDER_SECRET_ACCESS_KEY",
        },
    })
