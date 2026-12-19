# Strategy observers

本页描述共同策略观察API。正式0.3.1已完成公共PyPI发行与Linux/Mac公网定向组合资格；0.3.0保留历史已发布字节，生产切换仍由消费者单独验收。（`OBSERVER_API_VERSION = 1`）。它是Python domain API，不是日志wire协议，不提供商业SDK、持久化、发送器或账户金融计算。发布与外部SDK联合验收是独立步骤。

## 唯一运行协调

内部`tradelearn.backtest.event_runtime.StrategyRuntime`负责策略构造、setup/init/start、数据与指标推进、warmup、业务通知和stop。默认Cerebro/Backtest/Lite研究路径与增量事件路径均委托同一协调器；Rust撮合与预载存储是后端，不是另一套生命周期。初始化建立共享持久指标依赖，公共视图只见已交付prefix；不保留Lite.I任意批量包装。Lite与Engine可接共同Runtime，真实broker能力仍需逐来源验收。

匹配后端及事件源决定实际输入次序。默认模拟可能在当前bar推进后同步交付匹配报告，外部执行器则独立交付异步报告。观察器记录真实发生顺序，不缓存/延迟/重排业务回调。比较两种运行的trace时，必须同时固定行情/时钟及执行报告输入和撮合假设；相同OHLCV不保证现实成交顺序或收益相同。

## 装配与过滤

```python
from tradelearn.engine import Strategy
from tradelearn.core.strategy_events import ObserverSpec, OBSERVER_API_VERSION

assert OBSERVER_API_VERSION == 1

def create_observer(strategy):
    # This callable is supplied by an external application/SDK.
    return ObserverSpec(
        observer=application_observer,
        events=frozenset({'lifecycle.start', 'business.next',
                          'intent.submit_order', 'business.notify_order'}),
        phases=('after', 'error'),
        context=validated_run_context,
        error_handler=application_error_handler,
    )

class ExternalBase(Strategy):
    strategy_observer_factories = (create_observer,)

class UserStrategy(ExternalBase):
    def __init__(self):
        self.sent = False  # Does not have to call the external base __init__.
    def next(self):
        if not self.sent:
            self.sent = True
            self.buy(size=1)
```

这是接缝示意，`application_observer`、context校验与持久实现由外部提供，不是某个SDK薄基类的实现。Runtime在构造并绑定策略后、初始化前按MRO从基类到派生类收集`strategy_observer_factories`，同一个factory仅装配一次；用户覆盖`__init__`或`notify_order`且不调用super，不会漏装，也不会让薄基类重跑业务callback。factory只返回callable或`ObserverSpec`，不负责推进数据/指标或调用生命周期。无效factory/配置在启动前显式抛错，不自动降级。

运行前/运行间隙可调用内部`strategy._add_observer(callback, events=None, phases=('after','error'), context=None, error_handler=None)`，返回不透明订阅句柄；`_remove_observer(handle)`移除。高级Runtime保留add_observer/remove_observer转接，Engine不扩展BT策略公开方法。events是精确domain名称集合，None订阅全部；phases可选before/after/error。不得在观察回调内新增/移除订阅或重入框架。无观察器或没有匹配过滤器时，不生成快照/完整日志。

## 事件与来源

不可变`StrategyEvent`包含`name/phase/details/context/error_type/error_message`。

- `lifecycle.setup/init/start/stop`：TL生命周期；`lifecycle.closed`表示清理结束（即使业务stop失败也仅一次）。
- `business.pre_next/prenext/next/notify_order/notify_trade/notify_cashvalue`：TL业务调用。notify中的状态只是业务收到的镜像，不是第二份权威成交。
- `intent.submit_order/cancel_order`：TL下单/撤单意图，before在执行接口调用前、after在返回后。after提交包含返回order快照以关联执行端已分配的标识；同步broker可能在intent.after之前发业务notify，观察器保留该原次序。

`details.args/kwargs`是只读值快照，可能含已有`runtime_context`。Order.info中的原client_oid等关联字段保留，不生成新ID。`runtime_context`的symbol、源时间、原事件快照来自实际已交付输入；sequence只用于本次进程调用顺序，重启会重置，绝不能用作持久event_id、历史revision或成交去重键。它不是hook观测墙钟时间。

run/environment/业务身份由外部显式context绑定；缺失保持缺失，不推测live、不重置已有source/strategy/account/framework身份。库不产生wire event_id/revision，不把本地订阅句柄当业务ID。实盘submitted/accepted/rejected/canceled/filled权威事实由执行适配器产生，外部SDK应按其既有身份/修订/去重契约接续；本API不自动保证商业端到端重放去重。

快照不暴露可写Strategy、Order、原生行情对象。内置提取现有字段及slots/扩展类型的受控只读属性，保留原raw/precision等源值，不猜单位、不换汇、不补零。对象可实现同步`__strategy_snapshot__() -> Mapping`显式提供domain字段，结果仍被递归冻结；不能返回可写原对象。无法完整快照或超过嵌套预算会形成可见诊断，不以半份隐式记录冒充完整证据。外部SDK负责最终wire映射、字段资格与缺失NA语义。

<a id="benchmark-declaration"></a>
## 基准声明

Engine 策略可声明 `params = (("benchmark", "000300.SH"),)`，调用方可通过 `cerebro.addstrategy(MyStrategy, benchmark="buy_hold")` 覆盖。Lite 策略使用类属性，例如 `benchmark = "000300.SH"`。指数代码最多 32 个字符，可以 `^` 开头，随后以大写字母或数字开始，其余字符可使用大写字母、数字和 `._^-`。也可填写 `buy_hold`，表示买入持有。缺失或格式无效时省略该字段。

Runtime 在调用 `start()` 前捕获已绑定值，观察器从 `lifecycle.start` 的 `details.run_context.benchmark` 读取只读快照。启用 `leafquant_monitor` 时，成功启动事件沿既有 `lifecycle` 记录的 `fields.run_context.benchmark` 持久化。该字段仅声明基准，收益计算仍需合格的价格证据。

## 只读与错误策略

观察器及error handler必须同步；async函数注册拒绝，返回awaitable也记为错误，不创建事件loop或等待网络。SDK可以同步完成其本地durable接收，再由自己的发送器异步传输；通用observer层不实现这条链；包内可选日志组件负责自己的持久接收与异步发送。

观察期间Runtime步进、策略业务方法（包括用户override的next/start/stop/notify）、买卖撤单、指标写入/重算及其他框架变更入口受guard约束。类声明期的幂等guard只检查观察上下文，不再派一次业务，不改正常方法签名或订单行为。观察器仅拿冻结事件；trusted Python扩展仍可持有外部引用，本API不宣称能沙箱化任意反射或恶意属性赋值。

业务callback执行一次。callback失败时发error观察并重新抛原异常；观察器/快照/error handler失败不替换主异常、不回滚已执行订单、不阻止真实execution fact持久化。错误可通过内部`strategy._observation_failures()`读取：累计total、omitted计数和最近64条诊断；首次失败有RuntimeWarning，error handler可接外部告警政策。诊断环形保留不是源事件durable存储，累计/截断明确可见；真正本地持久失败处理、补传、告警和停止政策属于外部SDK/宿主，不应把本接口当可靠发送队列。

## 市场批次与异常结束

默认批量研究在同一timestamp把全部active bars合步后推进指标和一次next；逐事件Runtime在每次调用后推进，不能把相同OHLCV视为相同调度输入。两个feed都已暖机时，逐A/B交付会真实看见A3/B2，再看见A3/B3；观察器必须如实记录。调用方可显式使用`runtime.step_market_batch([('A', bar_a), ('B', bar_b)])`声明同时间戳原子批次；完整验证先于任何feed推进，批次只触发一次共同业务调度。Runtime不隐式等待别的feed，标准live映射继续消费原到达顺序。严格对照还必须给相同执行回报顺序及匹配假设，不重排回报来使trace相同。

初始化完成/部分启动后由Runtime负责清理，stop和closed恰一次；构造失败尚未取得策略实例时不强行调用stop。业务/启动失败A与清理失败B同时发生时保留A对象和原traceback，B仅作为受保护附加诊断；正常结束时stop失败仍向调用方抛出。清理中禁止新业务订单，但必要撤单及已到达权威执行事实不因此丢弃。observer及error handler失败不替换上述主异常。

本页只定义通用观察接口。包内TL日志薄类 `leafquant_monitor.tradelearn.TradeLogStrategy` 使用此接口装配，Nautilus日志薄类观察框架事实；记录器/传输与执行生命周期分开，见[运行与日志](../concepts/runtime.md#nautilus-logging)。

## 版本识别

实际distribution为 `trade-learn`、import为 `tradelearn`。已发行0.2.9/0.3.0/0.3.1的 `OBSERVER_API_VERSION == 1`；Python包、native版本、目标ABI与平台必须一致，文件摘要取实际发行来源，不按同名版本猜测。旧候选与日期化安装证据保留在[发布记录](../reviews/2026-11-03-runtime-release.md)。

Engine批量订单通知按下一Broker周期交付快照，订单ref公开稳定，内部native ID单独映射；观察器不改写该实际顺序。多Feed批量时钟为真实时间并集，各指标只随所属Feed的新Bar推进；nextstart边界以固定BT逐Feed最小周期实测为准，不外推为全局恰一次。自定义nextstart现归入business.next；默认nextstart直接委托next，避免双层dispatch。默认/自定义回调及共同观察回归已验证不双计。

提交计时沿共同单调域，在实际提交外观入口、数据解析及sizing之前捕获；Engine与基础路径保留同一原始点到CID组装及观察事件，观察日志不新增订单事实。测试spy必须使用`tradelearn.core.observation_clock.monotonic_ns`，不能将不同平台的`time.monotonic_ns`数值混作同域。源码修复不代表现役通知已迁移或生产延迟已重测。

<a id="order-purpose"></a>

## 订单用途与目标

Engine、Lite 及组合权重提交共用原有 `intent.submit_order`。日志策略将该事件写入 `order_context`，其中 `context_type="tradelearn_intent"`，字段在 `fields.details`。

| 字段 | 口径 |
|---|---|
| `purpose` | `rebalance` 表示目标仓位或组合目标权重，`trade` 表示常规交易。括号单的子单沿用主单用途 |
| `target` | 调仓目标为 `{"type": "size" | "value" | "percent" | "weight", "value": 数值}`，常规交易为 `null`。比例以 1 表示 100% |
| `pre_position` | 下单前券商投影提供的有符号实际持仓。不可得时为 `null` |
| `target_position` | 调仓委托的有效目标数量，即 `pre_position` 加有符号委托数量。反映取整和数量限制，持仓不可得时为 `null` |
| `decision_timing` | 可选的决策与提交时钟，见下文 |
| `order` | 成功提交后的标识，包括可用的 `ref`、`client_oid`、`order_id` |
| `parent_order`、`replaces` | 存在对应关联时记录原单可用的 `ref`、`client_oid` |

`decision_timing` 随 `intent.submit_order/after` 写入已有订单意图。它记录同一次同步 `next` 或 `prenext` 的入口 `decision_mono_ns`、TradeLearn 提交入口 `submit_mono_ns`、该提交的 UTC Unix 纳秒 `submit_ts_ns` 和 `clock_domain`。下游可用两个同域单调时点之差计算策略回调内的提交前耗时。没有活动的策略回调时省略该字段。行情入口、原生执行回报和回调后的异步工作各有自己的观测边界。

`order_target_percent` 保留原有按账户权益计算目标价值的路径。普通股票按价值差额计算委托数量并向零取整，市值乘数及 Engine 佣金模型按原接口生效。外层百分比留在日志中。组合调仓的 `weight` 为标的请求权重，委托数量沿用既有卖出优先、在途与整手限制。

撤单重下时，原单有保留的意图即可沿用。可用原订单对象或 `client_oid` 显式建立新旧委托关系。

```python
from tradelearn.strategy_logging import order_replacement

# 调用方已按券商规则确认原单可替换。
with order_replacement(strategy, original_order_or_client_oid):
    strategy.buy(size=3, client_oid="replacement-1")
```

实盘重下使用新 `client_oid`。日志关联只提供提交意图，成交仍以原生回报为准。具备滚动底仓和成交证据的下游可按 `pre_position` 与 `target_position` 计算混合单。`TradeLearn` 不维护第二份成交账本。
