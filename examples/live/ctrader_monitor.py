from tradelearn import engine as bt


class MyStrategy(bt.Strategy):
    params = (("period", 20),)

    def __init__(self):
        self.ma = bt.talib.SMA(self.data.close, timeperiod=self.p.period)

    def next(self):
        ...


SYMBOL = "BTCUSD"
store = bt.stores.NautilusStore(
    adapter="ctrader", account="12345678", demo=True,
    credentials={"client_id": "...", "client_secret": "...",
                 "access_token": "...", "refresh_token": "..."})

cerebro = bt.Cerebro(stdstats=False)
cerebro.setbroker(store.getbroker())
cerebro.adddata(store.getdata(
    dataname=SYMBOL, timeframe=bt.TimeFrame.Minutes, compression=1, price="mid"))
cerebro.addstrategy(MyStrategy)
# cerebro.run(monitor={"credentials": {"access_key_id": "...", "secret_access_key": "..."}})
cerebro.run()
