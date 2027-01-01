# Lite

当前源码候选，未代表已发行或生产切换。Lite保留`Backtest.run`、`init`、类属性参数、`equity/record/window/target_weights/close_all`，使用与Engine相同的Runtime、Lines、Indicator和下单事实。

```python
from tradelearn import lite as tl
from tradelearn.indicators import talib

class Cross(tl.Strategy):
    period = 20
    def init(self):
        self.average = talib.SMA(self.data.close, timeperiod=self.period)
    def next(self):
        if not self.position() and self.data.close[0] > self.average[0]:
            self.buy(size=1, tag="entry")
        self.record(signal=self.average[0])

result = tl.Backtest(bars, Cross, cash=100_000).run(period=20)
```

`tl.Indicator is tradelearn.engine.Indicator`。简单表达式在init定义后随事件推进；复杂状态可以继承同一个Indicator。旧`I`任意向量/预计算包装及Lite独立IndicatorProxy已退出，现成来源指标直接调用；普通Pandas研究仍在Research层显式执行。init没有未来Bar；运行时只读已交付前缀。Lite Strategy的`addminperiod(n)`显式增加便利暖机，旧start_on_bar(n)迁为addminperiod(n+1)。Engine按固定BT的数据/指标最小周期决定资格；直接Strategy.addminperiod仅作用自有线，不作为全局暖机开关。共同Indicator自身的addminperiod语义保持。

`self.window(size=n)`返回当前feed时间索引OHLCV快照，attrs保symbol；`data=self.datas`返回(timestamp,symbol)面板。`ago=-1`排除当前Bar，拒绝正ago、非法size和未来数据。历史不足返回已有行；快照修改不影响feed，不补Bar/填值/联网。实现唯一委托[共同窗口](research.md)。

持仓`position(ticker=None).size/is_long/is_short/pl/pl_pct`只表示成交事实；未成交意图在共同订单状态中。`orders`为当前策略活动订单的tuple，含提交中、部分成交、撤单处理中与未知提交，终态才移除；历史用运行结果`result.orders`。没有自动重复订单锁；`target_weights`考虑在途量，重复同Bar相同目标不重复提交。`notify_order/notify_trade`可选，用户覆盖不妨碍独立观察链。

`buy/sell`的size为正有限数量，limit+stop表示StopLimit；sl/tp使用共同括号订单组，缺省的保护侧不会另造一单。`close(ticker=...,size=...)`和`close_all()`只提交本策略已成交持仓的平仓意图，不保证成交。`position().close(portion)`的portion必须在(0,1]。实时能力还须通过NA及具体venue校验，未知提交不得自动重发。

`target_equal`迁为Allocator等权后`target_weights`；`target_percent`使用`order_target_percent`；空实现prepare_data退出；history_panel迁window。storage仅运行内自定义状态，不默认承诺跨运行恢复。研究组件通过显式参数或bundle接入，不依赖基类research_result自动注入。

`Backtest` 当前仅支持默认 `hedging=False/exclusive_orders=False/holding=None/trade_start_date=None/lot_size=1/fail_fast=True`；非默认值在构造时明确拒绝，不能接受后忽略。`spread`（默认 `0.0`）与 `margin`（默认 `1.0`）按 `backtesting.py` 官方语义开放并直接映射到底层第 2 批 `RustBroker` 实现（不写第二份撮合或保证金计算）：`spread >= 0` 为相对价格的买卖价差**比例**（不是价格绝对值；Engine 的 `setspread(points=)` 才是价格绝对值，见 [Engine](engine.md#成本真实化点差保证金爆仓swap多空)），逐 bar 折算为 `close * spread` 经 `configure_spreads` 按买 `close + spread/2`、卖 `close - spread/2` 撮合（若输入数据已带 `spread` 列且 `spread=0.0` 则读取该列；非零 `spread` 与全列覆盖同配报错）；`margin` 满足 `0 < margin <= 1`，`margin < 1.0` 时映射到 `setcommission(margin_init=margin, margin_maint=margin, mult=1.0, leverage=1.0)`（初始与维持保证金率相等，无杠杆分档）。其余高级回测控制（成交量限制 `set_filler`、爆仓强平 `setstopout`、隔夜 `swap`/借券费 `interest`、自定义 `Sizer`、TWAP 执行算法 `setexecution`/`execution=` 与本地风控 `setrisk`）在 Lite 保持明确 `NotImplementedError`，需通过 Engine 使用。`trade_on_close`、`cash`、`commission`、`match_mode` 和 `stats_mode` 实际传入共同运行时。

`optimize(**parameter_grid)` 在本进程顺序执行有限网格，每个 trial 使用新 Backtest、同一执行配置和独立空 storage，按 `return_pct` 返回最佳 LiteStats；不序列化原生运行时，不启动进程池。非空 storage 与空网格明确拒绝。普通 `run()` 的显式 storage 用法保留。

源码验收入口：`tests/unit/lite/test_engine_lite_replay.py`、`test_shared_runtime_contract.py`、`test_integration_backtest_contract.py`与`tests/test_lite_native_projection.py`。最后一项是投影fixture；官方NA真实离线回放另列，不把fixture当券商连接。


`examples/lite`的七个策略已迁到共同逐Bar Indicator，未恢复`.df`/`I`全历史预计算。示例EMA保留原pandas `adjust=False`从首值递推的初值；MACD仍由该EMA构造，TR仍为简单滚动均值，不以TA-Lib同名默认口径替换。SMA/布林带采用有限窗口（标准差ddof=0）。网格策略等到prepare_days根实际到达后才冻结初始化区间；未来变动不影响已交付前缀。旧脚本不再传未实现的exclusive_orders=True；在途单需按Lite显式orders状态管理，不承诺自动撤单/互斥。

Lite 不提供执行算法（TWAP）：`buy/sell` 没有 `execution=` 参数（传入会报 `TypeError`），`broker.setexecution(...)` 明确报 `NotImplementedError`，需要拆单请用 Engine。
