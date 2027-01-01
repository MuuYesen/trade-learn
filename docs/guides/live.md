> 版本以 `pip show trade-learn tl-store` 和 [CHANGELOG](../../CHANGELOG.md) 为准；官方 NA 固定 2.0.0rc7（Python 3.13/3.14）。安装用 `pip install "trade-learn[nautilus]"`，cTrader/MT5 另加 `tl-store` extra。本页只写当前行为。

# 实盘协议



`tradelearn.backtest.event_runtime.StrategyRuntime` 协调默认研究、事件回放和外部驱动 paper/live 的策略生命周期。接入方负责事件调度、行情、权威订单/账户事实和执行保护；Runtime 不启动后台循环。完整调用与限制见 [Runtime](../concepts/runtime.md#正式增量策略runtime)。

## NautilusStore：唯一执行装配入口

通过 TL 使用 cTrader/MT5 的命令为 `pip install "trade-learn[nautilus,tl-store]"`（MT5 另装 `tl-store[mt5]`）；`tl-store` extra 固定一个已发行版本（见 `pyproject.toml`），内置 cTrader/MT5，不要求用户另装 adapter。IBKR 等官方适配器只需 `trade-learn[nautilus]`。当前组合验证平台：CPython 3.13 的 Mac arm64、Linux x86_64/aarch64、Windows AMD64。

公开 Store 类是 `tradelearn.engine.stores.NautilusStore`（`bt.stores.NautilusStore` 同一入口）。客户写法只有 `NautilusStore(adapter=..., account=..., demo=..., credentials=...)`，随后 `getdata` / `addstrategy` / `run` 各家相同。`demo` 必填：`True` 模拟，`False` 实盘。股票、期货发送监控时另写 `cerebro.addcalendar("XNYS")`，日历不推断。构造/getdata/getbroker 不连接、不读取凭据、不创建持久状态。

三个平台只换下面两处（IBKR 多一行日历）：

```python
from tradelearn import engine as bt

class MyStrategy(bt.Strategy):
    def next(self):
        ...

SYMBOL = "BTCUSD"
store = bt.stores.NautilusStore(adapter="mt5", account="12345678", demo=True,
    credentials={"data_token": "YOUR_READ_ONLY_TOKEN", "trade_token": "YOUR_EXECUTION_TOKEN"})
# cTrader：SYMBOL = "BTCUSD"
# store = bt.stores.NautilusStore(adapter="ctrader", account="12345678", demo=True,
#     credentials={"client_id": "...", "client_secret": "...", "access_token": "...", "refresh_token": "..."})
# IBKR：SYMBOL = "AAPL.NASDAQ"
# store = bt.stores.NautilusStore(adapter="ibkr", account="DU1234567", demo=True)
# IBKR 另在 cerebro.setbroker(...) 之后写：cerebro.addcalendar("XNYS")

cerebro = bt.Cerebro(stdstats=False)
cerebro.setbroker(store.getbroker())
cerebro.adddata(store.getdata(dataname=SYMBOL, timeframe=bt.TimeFrame.Minutes, compression=1, price="mid"))
cerebro.addstrategy(MyStrategy)
cerebro.run()
```

完整可运行文件见 [examples/live](../../examples/live/)。整段官方配置见下方进阶。

同一品种要同时用两个周期时，用 `cerebro.resampledata` 从小周期合成大周期；不能对同一品种 `getdata` 两次（会报错：`one bar subscription per instrument supported by the current bridge`）。

```python
data = store.getdata(dataname=SYMBOL, timeframe=bt.TimeFrame.Minutes, compression=1, price="mid")
cerebro.adddata(data)
cerebro.resampledata(data, timeframe=bt.TimeFrame.Minutes, compression=5)
```


独立适配器由已安装的 `tradelearn.store_adapters` entrypoint按名称发现，或通过 `NautilusStore.register_adapter(name, factory)` 显式注册可信工厂。注册表只保存工厂，不保存账户实例；未安装、重名、未知/冲突配置明确拒绝。选择独立adapter不能同时另传官方factories、账户或策略组装参数；这些参数由adapter config唯一拥有。官方路径继续核对固定NA版本清单及实际官方factory类型身份，不接受未显式选择的第三方factory。

当前装配契约为API2：工厂接收config，返回 `api_version=2` 的装配映射，而非另一个Store实例。通用NA装配字段为 `config`（官方LiveNodeConfig）、`data_factories`、`exec_factories`、`account_id`（从adapter配置派生）、可选 `strategy_config/state_dir/account_provider/validate_feed`。所有键、NA类型、单账户、factory与client路由键、冲突身份及feed语义在启动前校验。独立factory必须实现官方NA Python factory接口；官方内置Rust factory按其实际公开类型验证，不冒称它继承Python factory基类。API1和未知字段明确拒绝。

已有私有原生profile可通过同一API2装配映射交付其既有driver，以及明确的trader/account/strategy/state身份。driver使用现有NautilusBroker，提供getdata/validate/run/runtime，远程监控时另提供monitor_settings；唯一Store统一管理Cerebro驱动选择、单次运行、通知、stop和Sender退出。driver仍自行执行既有原生准入、账户路由、Node/Runtime drain与dispose，不再包一层Store。此扩展不是新Store类或旧API兼容别名；自营profile与部署不进入公开TL-Store。

官方/独立路径共同禁止外部polling Runtime叠加、混合Store或外来feed。实例、broker、会话和持久身份隔离，失败保留主异常并完成退出。具体账户与订单能力按来源验收，工厂存在不等于实盘资格。

### 进阶：整段官方配置

安装 `pip install "trade-learn[nautilus]"`（Python 3.13/3.14）；官方依赖固定 `nautilus_trader==2.0.0rc7`，平台须有相应 wheel。

Store 仅组装配置、订阅、现有 ExecutionHost 与 NautilusBroker。`engine.run()` 在进入原有 live 轮询前选择 NA 驱动；由 NA 回调线程创建唯一 StrategyRuntime，订单仍直接进入现有执行桥。创建 Store、`getbroker()`、`getdata()` 均不连接、不创建 Node/Recorder/意图文件，也不交易。

下面采用官方 Binance Testnet 适配器。配置对象、factory、`BarType` 和字段已在官方 rc7 wheel 上离线核对；真实连接与交易没有验收。运行前由用户准备自己的 Testnet 配置，代码中的环境变量属于官方适配器连接参数。

```python
import os
from tradelearn import engine as bt
from nautilus_trader.common import Environment
from nautilus_trader.live import LiveNodeConfig
from nautilus_trader.model import AccountId
from nautilus_trader.adapters.binance import (
    BinanceDataClientConfig, BinanceDataClientFactory, BinanceEnvironment,
    BinanceExecutionClientConfig, BinanceExecutionClientFactory,
    BinanceInstrumentProviderConfig, BinanceSpotMarketDataMode,
)

class MyStrategy(bt.Strategy):
    params = (("period", 20),)

    def __init__(self):
        self.average = bt.talib.SMA(self.data.close, timeperiod=self.p.period)

    def next(self):
        ...

provider = BinanceInstrumentProviderConfig(
    load_all=False, load_ids=["BTCUSDT.BINANCE"],
)
connection = dict(
    environment=BinanceEnvironment.TESTNET,
    instrument_provider=provider,
    api_key=os.environ["BINANCE_TESTNET_API_KEY"],
    api_secret=os.environ["BINANCE_TESTNET_API_SECRET"],
)
config = LiveNodeConfig(
    environment=Environment.SANDBOX,
    data_clients={"BINANCE": BinanceDataClientConfig(
        **connection, spot_market_data_mode=BinanceSpotMarketDataMode.Json,
    )},
    exec_clients={"BINANCE": BinanceExecutionClientConfig(
        **connection, account_id=AccountId("BINANCE-001"),
    )},
)
engine = bt.Cerebro()
store = bt.stores.NautilusStore(
    config,
    data_factories={"BINANCE": BinanceDataClientFactory()},
    exec_factories={"BINANCE": BinanceExecutionClientFactory()},
)
engine.setbroker(store.getbroker())
engine.adddata(store.getdata("BTCUSDT.BINANCE-1-MINUTE-LAST-EXTERNAL"))
engine.addstrategy(MyStrategy)
engine.run()
```

普通 `bt.Strategy` 不需要日志基类。上例未传 monitor，默认不创建SDK结构化记录器或Sender；原生运行诊断日志独立配置，见下节。可选日志接线见下节，用户无需手工创建 Runtime、Node 或 Sender。最终简洁 cTrader 用户例的唯一源码为 [ctrader_monitor.py](../../examples/live/ctrader_monitor.py)；其客户端已接固定受信服务契约；真实服务部署和最终安装资格仍待，不能称已可用于生产远程发送。

<a id="native-diagnostics"></a>

### 通用运行诊断日志

诊断日志是 Nautilus 自己的运行日志，与交易日志（见[策略日志](strategy-logs.md)）相互独立。

所有使用NautilusStore的官方NA适配器和独立适配器共用原生LoggerConfig；
默认INFO控制台及状态目录下`<state_dir>/<实例哈希>/diagnostics`文件（不依赖工作目录；与本机交易日志`logs`同级），每文件10MiB、5份备份加当前文件，
总量约60MiB（以完整日志行为边界）。目录由NA启动装配时创建，构造Store不写盘，
不添加Python全局handler。IC部署通过同一配置入口提供`/app/logs`默认目录。

```python
store = bt.stores.NautilusStore(config, data_factories=data_factories, exec_factories=exec_factories,
    logging={"stdout_level": "INFO", "fileout_level": "DEBUG", "directory": "logs/debug",
             "max_bytes": 10 * 1024 * 1024, "backup_count": 5})
```

`logging=None`使用上述默认；`logging=False`仅关闭TL默认诊断文件，保留INFO控制台。
字典还可指定`file_name`（默认`strategy.log`，NA加UTC轮转时间戳）及`is_colored`；
级别接受官方LogLevel或级别名称，大小须正整数、备份份数须非负整数（0不保备份）。
直接传官方`LoggerConfig`完全按原对象配置，包括显式关闭控制台或全部原生日志。
未传Store日志选项时，非默认`LiveNodeConfig.logging`原样保留；NA不保留构造时是否
显式传入默认LoggerConfig的标记，因此该对象与省略不可区分。若要求完全保留NA默认，
使用`NautilusStore(..., logging=LoggerConfig())`。显式Store配置优先于Node配置，
不改原LiveNodeConfig的其他设置。NA进程级logger的多Node限制仍按上游能力处理。

这些文件只用于运行与调试，可滚动删除。SDK结构化交易原件、远程monitor和可靠发送
保持独立；`logging=False`不关闭monitor，`monitor`也不控制诊断文件。SDK源段达到
额度后不能照此覆盖：须核验完整回执并保存恢复索引后回收。记录器storage错误保持，
已接收未持久化的差额须保留为故障证据，不能清空error伪造恢复。

### 参数归属与限制

| 入口 | 已实现参数与行为 |
|---|---|
| `NautilusStore(config=None, *, adapter=None, data_factories=None, exec_factories=None, strategy_config=None, state_dir=None, account_provider=None)` | `config` 为官方 `LiveNodeConfig`；factory 的键与对应 client config 的键完全匹配，并官方直接配置路径限定于固定NA版本清单及实际factory类型；独立适配器须显式选择已安装/注册的adapter，并校验API2、NA接口、配置及路由。此检查不是二进制来源认证。官方路径每Store恰好一个暴露account_id的exec config；独立路径由已选择的adapter从其权威配置派生，冲突时拒绝。连接、重连、路由、provider 等参数由官方配置拥有，不在 Store 重复定义。 |
| `strategy_config` | 官方 `StrategyConfig`，省略时框架内的策略名取 `<策略类名>-001`（启动时按类名确定，无固定常量）；平台上按类名区分策略，见[策略日志](strategy-logs.md)。NA 执行身份/OMS 等放这里，业务参数仍放 `addstrategy(MyStrategy, *args, **parameters)`，沿用 TL `params` 与构造参数机制。 |
| `getdata(bar_type=None, *, name=None, **parameters)` | 接收原生 `BarType` 或其字符串；标的、周期、价格类型、聚合来源由其唯一表达。默认 feed 名为 instrument ID。接收BT已有的 `tz/sessionstart/sessionend/calendar` 视图元数据；它们不重解释原生UTC输入。每标的仍只有一个原始Bar订阅；标准resample/replay可注册同源派生视图，不新增Tick回调、隐式补空秒或历史回填。要更长周期用 `cerebro.resampledata`。实盘合成线在下列任一条件先到时收盘：边界时刻的源线到达并已并入；更晚的源线到达；过了边界再等 1 秒（源周期不足 1 秒时等一个源周期）仍无新线，由时钟收盘。这段等待只覆盖网络迟到，与源周期长短无关。收盘后才到、且时间不晚于已发出标签的源线，按 `takelate` 处理（默认并入下一根，`False` 则丢弃），不改已发出的那根，也不再发相同标签；每次记一条诊断日志，`late_source_bars` 可查条数。 |
| `getbroker()` | 返回该实例唯一的 `NautilusBroker`；启动时直接绑定 ExecutionHost，无 Store 逐笔转发。启动前读取现金/持仓显式失败。 |
| `account_provider(cache, portfolio)` | 可选，沿用执行桥已有权威账户投影；涉及现金/权益读取时需要提供合格投影，缺失即拒绝，不推测余额等于权益。使用资格由具体来源验收。 |
| `state_dir` | 本地状态根目录；按 trader/account/strategy 身份摘要隔离意图与日志。意图复用现有 `IntentJournal` 的独占锁与恢复检查，不是第二订单账本。重启须保留状态并完成原生订单核对，不能清空目录解除未知订单阻断。 |
| `NautilusStore(..., routed_execution=(name, client_config, routing))` | 当官方执行适配器的品种 venue 与账户 venue 不同时，由调用方提供官方 `RoutingConfig`。此时 `LiveNodeConfig.exec_clients` 留空，`exec_factories` 提供同名工厂。Store 将执行客户端和路由一次注册到原生 builder，账户绑定仍取同一客户端配置。 |
| `NautilusStore(..., buffer_capacity=512, logging=None)` | 传递已有 Runtime 滚动容量；策略参数和 `addsizer()` 沿用原入口。 |
| `stop()` / `engine.runstop()` | 请求 NA handle 停止；`run()` 负责等待退出、停止同一 Runtime、drain 持久化任务、dispose Node 并关闭本地日志。异常清理保留主异常。 |
| `get_notifications()` | 消费本实例状态队列，返回 `(message, args, kwargs)`：`STARTING`、Runtime 成功启动后的 `RUNNING`、`STOPPED` 或 `FAILED`。这是 Store 生命周期状态，不是券商连接/重连成功证明。 |

`Cerebro.addstore(store)` 可显式登记；正常 `setbroker`/`adddata` 已自动发现所属 Store，不必额外调用。此前的 `stores` 列表和 `addstore()` 仅保存对象，没有连接能力；旧回测与 polling 入口继续沿原路径运行。

每 Store 单次运行，每账户各用独立 Store/Cerebro。重复运行应新建实例，保留同一持久身份；不使用全局 singleton。混合其他 Store、普通 feed、live poller、paper 驱动、多策略或优化均在创建 Node 前拒绝。流式analyzer、显式observer与SignalStrategy已接入现有Runtime；已有普通原生timer、会话/calendar/DST和历史cheat timer已在源码接通同一Runtime；public Store LiveNode不提供pre-venue-match bar-open阶段，不能据官方BacktestEngine的SimulationModule可用就称该实盘阶段可用。依赖回测Stats的后分析器继续区分运行后统计。未实现的addwriter生命周期明确拒绝，非BT writer查询便捷入口已退出。`run()` 须在没有运行中 asyncio loop 的线程调用；没有另造后台事件循环或异步 facade。NA 路径不生成回测 Stats，不将原生执行当作模拟撮合。

未知 Store、feed、native run 参数显式报错；官方适配器自己校验其字段。不支持的订单类型/控制、缺失账户/标的与恢复冲突继续由现有桥拒绝。特定 venue、账户经济数据及订单能力须逐项验收，不能由 factory 存在推定可交易。

### 交易状态与收盘前平仓（0.4.3）

适配器把品种的交易状态按 Nautilus `InstrumentStatus` 推给框架，框架做三件事，用户代码不改也生效：

1. **`notify_data(data, status, *args, **kwargs)`**（backtrader 原签名）。`status` 沿用 backtrader 的数据状态常量（`data.LIVE`、`data.DELAYED` 等），新增四个，与 `MarketStatusAction` 的对应如下（显式 `is_trading`/`is_quoting` 优先，与 Monitor 同一张表）：

   | 常量 | MarketStatusAction | 含义 |
   |---|---|---|
   | `MARKETOPEN` | TRADING | 可交易 |
   | `PREOPEN` | PRE_OPEN、PRE_CROSS、QUOTING | 只报价不成交 |
   | `MARKETHALT` | HALT、PAUSE、SUSPEND | 中断 |
   | `MARKETCLOSED` | CLOSE、POST_CLOSE、NOT_AVAILABLE_FOR_TRADING | 已收盘/不可交易 |

   NONE、CROSS、ROTATION、NEW_PRICE_INDICATION、PRE_CLOSE、SHORT_SELL_RESTRICTION_CHANGE 不决定能否成交，状态保持、不调用 `notify_data`。回调 kwargs：`action`、`ts_event_ns`、`next_open`（naive UTC，适配器知道才有）、`reason`。`data.marketstatus`、`data.nextopen`、`data.market_open` 随时可读；适配器没报过状态时 `market_open` 为 True。
2. **`add_timer(SESSION_START/SESSION_END, offset=...)`** 在 feed 的日历是 `bt.SessionTable`（或任何声明 `authoritative_sessions = True` 的 provider）时，按适配器给出的**当日真实**会话起止触发（一天多段也各自触发）；不声明时保持 backtrader 原行为（feed 的 `sessionstart/sessionend`）。适配器会话模式不支持 `repeat/weekdays/monthdays`。
3. **每次状态变化写日志** `instrument_status`（字段同 Nautilus `InstrumentStatus`，可选 `next_open_ns`），由 `TradeLogStrategy` 写入，与策略代码无关；Monitor 契约见主仓 `docs/事件与通知契约.md`。`next_open_ns` 不在原生对象上，适配器通过 binding 的 `status_fields(instrument_id) -> dict|None` 提供（tl-store 的 `InstrumentStatusFeed.fields`）。

适配器不支持状态订阅时订阅失败被忽略，策略照常运行。

**收盘前平仓模板**：继承 `bt.SessionGuardStrategy`，默认关闭（`close_before_end_minutes = 0`），配置开启：

```python
class Ma(bt.SessionGuardStrategy):
    params = (('close_before_end_minutes', 5),)
    def next(self):
        if not self.position and self.entries_allowed():
            self.buy()
```

收盘前 N 分钟取消该品种全部挂单并平仓；之后到 `SESSION_START` 或 MARKETOPEN 前，会增加敞口的 `buy/sell` 返回 `None`（减仓单放行）。适配器报告休市/中断/开盘前时，即使不开收盘平仓也同样拒绝开新仓。在途订单：平仓信号后才成交的开仓单会在下一次 `next/notify_order` 再平；尚未在原生侧可撤的订单不撤，成交后再平；平仓被拒最多重试 `close_retry_limit`（默认 5）次。覆写 `next/notify_order` 无需调用 `super()`。

### 可选 SQS 监控

**入口**：用 `bt.stores.NautilusStore` 组装 `getdata/getbroker`。普通 `bt.Strategy` 与 `bt.talib.SMA` 不接收私有运行对象或 SDK 基类；只调用 `cerebro.run()`。实盘默认写本机日志，`monitor=False` 关闭；仅回测且没有实时数据时传入 `monitor` 会被忽略；有实时数据却没有 Store 时仍报错。

监控的连接配置只有 `credentials` 一项（股票、期货另加 `cerebro.addcalendar("XNYS")`，见[策略日志](strategy-logs.md)）：access_key_id/secret_access_key 是平台按客户发给你的受限长期 IAM 发送钥对（一个客户一把，可用于该客户的全部策略）。队列地址不再由用户填写：启动时用本策略的类名向平台握手，由平台返回；平台拒绝该策略（类名重名、非本客户、凭据无效）时启动即报错。示例字符串明确表示本人参数，不是可用生产凭据：

```python
cerebro.run(monitor={
    # "display_name": "我的策略",    # 页面上显示的名称，可选
    "credentials": {
        "access_key_id": "YOUR_RESTRICTED_SENDER_ACCESS_KEY_ID",
        "secret_access_key": "YOUR_RESTRICTED_SENDER_SECRET_ACCESS_KEY",
    },
})
```

用户不手填 receipt_origin/archive_binding_id，不传 session_token 或平台 token；内部已有 STS 兼容并未全局删除。归档绑定必须沿本人 IAM 和精确队列对应的受信服务注册核验，不能猜 URL 或相信未认证响应。**当前源码已接受信发现客户端**：固定 Sentinel TLS 服务的 monitor audience/精确队列挑战及签名证明，校验服务注册返回后启 Sender。同最终目标 wheel 的 Sender/归档原件证明 roundtrip 仍待。未取得可信绑定会明确提示 `TRUSTED_MONITOR_BINDING_UNAVAILABLE`，同一宿主仅保留本地日志，远程发送关闭。本机时间与平台相差超过 5 分钟时，提示“本机时间与平台相差 N 秒，请校准系统时间”。平台响应没有 Date 时，提示“平台响应没有时间，无法核对本机时间”。不能将本地保护通过冒充二字段远程可用。

内部既有源段/outbox、归档回执和完整原件校验继续保留。仅 SQS ACK 不允许删除原件；缺归档证明保留日志，不改变策略交易逻辑。凭据只留内存，停止时关闭记录器、等待发送器退出，再释放客户端；不记录凭据正文。当前定向验收覆盖普通策略、唯一 logger、真实官方 NA 离线回放、sender 退出和无可信绑定的本地保留；实际服务绑定/真实发送和统一最终 wheel 仍另验。

### 对标与本地验收

参考 [Backtrader IB Store 文档](https://www.backtrader.com/docu/live/ib/ib/) 的连接配置、feed/broker 组装与周期参数分工，以及 [Store 接口源码](https://raw.githubusercontent.com/mementum/backtrader/master/backtrader/store.py) 的生命周期/通知入口。这里独立实现实例隔离，不复制 GPL 实现或 singleton，不替换 TL 参数机制。直接创建第二套 live Runtime、Store 逐笔转发两种方案会重复所有权或增加热路径，均未采用。

实现入口：`tradelearn_runtime/`、`tradelearn_runtime/store.py`、`leafquant_monitor/bootstrap.py`；回归入口：`tests/unit/engine/test_nautilus_adapter_driver.py`、`test_nautilus_store.py` 及 `tests/test_monitor_bootstrap.py`。验收覆盖惰性构造、配置冲突、账户隔离、无 super 的参数/日志装配、官方 NA 离线 Bar 回放、唯一 Runtime/Broker、runstop 及各阶段失败清理。此次只验证本地源码及离线行为，不代表新版 wheel 已发行、真实券商已接通或远程监控已可用。

## 回测 broker 与实盘 broker 的区别

| 项目 | Rust 回测 broker | paper / live broker |
|---|---|---|
| 职责 | 本地撮合、订单推进、portfolio 记账 | 连接外部交易系统，回传订单状态和成交 |
| 状态来源 | Rust 内核内部状态 | 外部 broker / 交易柜台 |
| 成交语义 | 按 bar 和撮合模式确定 | 由真实市场和 broker 回报决定 |
| 策略假设 | `next()` 内发单，后续事件更新状态 | 同样发单，但不能假设立即成交 |
| 接口边界 | 内部 Rust 回测 broker | 私有适配器实现 broker-neutral 协议 |

因此，为了加快回测而优化 RustBroker，不会自动改变实盘 broker；但策略层必须只依赖共同的“意图 + 事件”语义。

trade-learn 不公开 `tradelearn.live` 包。具体券商适配器由独立扩展或部署项目提供。增量策略使用 `tradelearn.engine` 的公开 API；Lite 仍用于批量研究，不能因共享生命周期就推定 `Lite.I` 已支持完整实盘。

## 中性订单协议

实盘适配器应该接收中性订单请求，返回委托确认，并通过事件回流成交、撤单、拒单和状态。这里描述的是框架内部协议，不是用户策略应直接导入的公开 API；具体字段定义见 `docs/internals/contracts.md`。

| 类型 | 关键字段 | 用途 |
|---|---|---|
| `OrderRequest` | `symbol`, `side`, `qty`, `order_type`, `limit_price`, `stop_price`, `tif`, `client_oid` | 策略发出的 broker-neutral 下单请求 |
| `OrderAck` | `client_oid`, `broker_oid`, `accepted_ts` | broker 接受请求后的确认 |
| `Fill` | `broker_oid`, `symbol`, `qty`, `price`, `commission`, `ts` | 成交事件 |
| `PositionSnapshot` | `symbol`, `qty`, `avg_price`, `ts` | 持仓快照 |
| `AccountSnapshot` | `cash`, `equity`, `ts` | 账户快照 |
| `OrderStatusUpdate` | `broker_oid`, `status_str`, `ts`, `replay` | 订单状态更新 |

这些类型只描述跨运行时共同语义，不携带 Backtrader bracket 字段，也不携带某个券商私有状态机。

实盘适配器应同时支持单笔 `order_status(...)` 和批量 `order_statuses(...)`。执行器需要等待委托反馈时，优先批量查询，减少来源查询或 REST proxy 的请求次数。

## BrokerEventPump

内部事件泵用来把外部 broker 的轮询结果标准化成框架事件。普通用户不需要直接使用它；私有适配器作者如需对接 broker 事件，应参考内部契约文档，而不是在策略代码里导入 `tradelearn.core`。

## 策略侧约束

为了让同一套策略可以从回测迁移到 paper / live，建议遵守：

1. 在 `next()` 里表达交易意图：`buy`、`sell`、`close`、`order_target_percent`、`target_weights`。
2. 不假设立即成交，也不要假设发单后持仓立即变化。
3. 通过 `notify_order`、`notify_trade`、Stats 或 broker 事件观察成交结果。
4. 多资产目标权重策略应表达“目标组合”，不要在策略里手写 broker 状态同步。

## 外部适配器与 Nautilus 依赖

券商与执行宿主适配器应作为独立扩展实现：

- 输入：`OrderRequest` / 策略意图。
- 输出：`Fill` / `OrderStatusUpdate` / `PositionSnapshot` / `AccountSnapshot`。
- 框架内：只依赖 `tradelearn.core` 契约和事件泵。

这样可以保持 `tradelearn.backtest` 的 Rust 性能优化和实盘 broker 的连接逻辑互不污染。

[NautilusTrader](https://github.com/nautechsystems/nautilus_trader) 是公开的外部交易引擎。选择它作为执行宿主时，集成层必须安装并导入 `nautilus_trader` 及所需适配器；业务策略可以继续使用 TL API。公共 TL 本身不强制依赖 Nautilus。

桥接随同一发行包提供；安装 `trade-learn[nautilus]` 才装配固定官方框架，基础包不导入 Nautilus，未装依赖或 Python 版本不支持时，实际桥接入口明确拒绝。本地自研适配器不随公共包交付，须独立核对其目标上游版本。接入方应声明并验证支持的版本、平台、订单能力、恢复语义和报告顺序。

## 账户本地风控

在运行前用同一个 broker 配置账户风控。推荐一账户一策略。同一账户下多个策略交易同一品种不受支持，TradeLearn 不做跨策略协调。

```python
cerebro.broker.setrisk(
    max_position=2,
    max_weight=0.20,
    max_gross_exposure=1.5,
    max_daily_loss=100,
    max_drawdown=0.10,
    max_orders_per_day=20,
    quote_max_age_ms=250,
    max_spread_ticks=30,
    max_order_rate="5/s",
    max_notional_per_order=5000,
)
```

各项可单独配置。项目的 `.tradelearn/config.yaml` 中，`risk:` 下用相同字段设默认值。代码给出的字段优先，显式 `None` 清除同名默认值。未配置的字段不增加 TradeLearn 限制。

| 字段 | 口径 |
| --- | --- |
| `max_position` | 一个统一数值，按每个品种的交易数量单位限制绝对持仓及未成交订单可能带来的敞口 |
| `max_weight` | 单个品种的持仓市值／账户权益，`0.20` 代表 20% |
| `max_gross_exposure` | 各品种绝对市值之和／账户权益，`1.5` 代表 150% |
| `max_daily_loss` | 账户币种金额。以东京当日首个合格权益观测为基准。触线后仅放行可确认的减仓，次日东京零点后的首次观测恢复交易资格 |
| `max_drawdown` | 总回撤比例（`(0, 1)`，如 `0.10` 代表 10%）。以与 `max_daily_loss` 相同的权益观测计算自历史高点起的回撤，缺少合格权益时非减仓单拒绝。回测从当次运行起始记录高点；实盘跨重启持久化保存高点与熔断状态。触线后仅放行可确认的减仓，**不会自动解除**，需修改配置并重启或显式调用 `broker.reset_drawdown()`（写 `lifecycle` 并把高点重置为当前权益）。回测出入金按金额同步调整高点；实盘 Nautilus 不提供外部出入金事件，出入金后须由用户人工调用 `broker.reset_drawdown()` 重置高点 |
| `max_orders_per_day` | 东京自然日内已通过 TradeLearn 风控的下单笔数 |
| `quote_max_age_ms`、`max_spread_ticks` | 已可见双边报价的最大年龄（毫秒）及最大点差（跳）。缺少所需报价资料时拒单 |
| `max_order_rate`、`max_notional_per_order` | 原生提交速率和单笔名义金额。TradeLearn 把速率转换为 Nautilus 参数，金额按交易品种展开，单位是品种报价币种 |

风控在运行本机执行并写交易日志。启用风控时，保持本地日志开启，远端发送可以独立关闭。若回测只有 OHLCV，按报价年龄或点差设限会因缺少双边价格或精度而拒单。需验证原生执行细节时使用官方 Nautilus 离线回放。

启用实盘日志时，启动校验要求执行网关实现风控读取、准入及拒单清理接口，并要求策略已绑定 `monitor_logger`。配置 `setrisk` 时必须启用本地日志，缺少所需接口会在策略启动时列出。

## 执行算法：TWAP

按时间等分拆单，沿用 Backtrader 的下单写法，参数名与 Nautilus 原生 TWAP 一致。

```python
cerebro.broker.setexecution("twap", horizon_secs=300, interval_secs=30)   # 默认，作用于独立 Market 单
self.buy(size=100)                                                         # 继承默认
self.buy(size=100, execution="twap", horizon_secs=120)                     # 显式 TWAP，未给的参数取默认
self.buy(size=100, execution="twap", horizon_secs=120, interval_secs=20)
self.buy(size=100, execution=None)                                         # 此笔不拆
cerebro.broker.setexecution(None)                                          # 清除默认
```

规则取自 Nautilus 2.0.0rc7 原生 `TwapAlgorithm`：

- 片数 `n = floor(horizon_secs / interval_secs)`，每片 `总量 / n` 按品种数量小数位向零取整，余量作为额外一片放在 `n × interval_secs` 时刻，首片立即释放，最后一片是父单本体。
- 每片经 Nautilus 风控；子单被拒绝、撤销或过期时，若父单尚未交出，其未成交量回补到父单。
- 撤销父单只停止尚未释放的片，已经发出的子单各自成交或终止。
- 每片数量小于最小数量或数量增量时整笔直接提交，不拆。

只支持独立 Market 单。限价、止损、括号、OCO 和延迟发送的订单传 `execution="twap"` 会报错；Broker 默认只作用于独立 Market 单，其它订单类型不受影响。参数缺失、`horizon_secs < interval_secs`、非有限或非正数、与原生 `exec_algorithm_id` 同时给出，下单前报错，不会静默忽略。

实盘由 `NautilusStore` 在启动 Node 时向官方节点注册 Python 版 `TWAP` 算法（`tradelearn_runtime.exec_algorithms`）。拆单计划只有一份实现（`tradelearn.core.execution_algo.plan_twap`），回测和实盘共用。下单时若算法尚未进入运行状态，TradeLearn 在送出前报错，因为 Nautilus 对尚未运行的算法会静默丢弃指令。同一个父单只在 `TradeLearn` 日志里记一次策略信号与风控检查，每个子单发送前写一条 `order_intent`，其 `details` 带父单 ID、序号和计划偏移，并继承父单的 `trace_id`。`setrisk` 的仓位、敞口和每日笔数按父单检查一次；`max_order_rate`、`max_notional_per_order` 由 Nautilus 对每个实际发出的子单检查。

回测：同一份计划（`plan_twap`）在 `RustBroker` 里变成一组内部 Market 切片，策略只看到一个父单。首片按普通 Market 规则在下一根 bar 成交；之后每片的到点时刻是父单创建时刻加 `序号 × interval_secs`，**到点那根 bar 不可成交，严格晚于到点的下一根 bar 才可成交**（`trade_on_close` 下改为到点当根或其后第一根 bar 的收盘）。到点值按数据所处的时钟域换算：BT 日期用同一个 `bt_date_upper_tick` 换算（回放/重采样的投递视图用 IEEE 序数），无 BT 日期的订单直接用数据时钟单位（秒或纳秒）。切片成交累加到父单：父单在累计成交达到目标量前保持 `Partial`，全部成交后只有一次 `Completed`。撤销父单会撤掉尚未成交的切片，已成交部分保留。某个中间切片被终止（如保证金拒绝）时，若最后一片尚未被释放，未成交量并入最后一片（与原生一致）；最后一片已释放则不回补，父单以该终止原因结束并保留已成交部分。

回测拆单需要数据帧 `attrs["instrument_metadata"]` 里的 `size_precision` 和 `size_increment`（可选 `min_quantity`），缺少时直接报错，不猜默认值。`horizon_secs` 短于数据的 K 线周期时退化为整单成交，父单 `order.info["execution_note"]` 写明「时长短于 K 线周期，未体现拆单」。


## 停机与不下单原因

任何异常结束（节点起不来、恢复失败、取钥或连接失败、自检失败、重试上限退出）都会在你自己的交易日志里留下一条 `exception` 记录，随后一条 `lifecycle` `stopped`：`operation` 说明在做什么，`category`（network / auth / credential_missing / server / config_mismatch / recovery / unknown）、`reason_code` 和中英文 `reason` 说明为什么，`attempts`、`elapsed_s`、`batch_id` 等给出关键参数；凭据与响应内容不会写入。`tradelearn logs` 与 Sentinel 日志页按“异常 / 运行状态”显示。运行之外的步骤可调用 `leafquant_monitor.run_events.record_run_event(settings, operation, error, **facts)` 写同一种记录。
