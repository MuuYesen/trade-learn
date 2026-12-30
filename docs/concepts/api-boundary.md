# API 边界

<a id="pending-unification-20261111"></a>
> **统一改造状态（2026-11-13）**：Engine提供Backtrader外观，Lite保留init、类属性参数和便利方法，两者共享计算/执行语义。Lite window、共享有状态Indicator、旧I退出与活动订单查询已经实现；StrategyRuntime/RuntimeContext已退出Engine根导出，Runtime位于内部`tradelearn.backtest.event_runtime`；独立Reporter已经接通。既有公共Engine接口的逐调用BT兼容与NA能力承接仍在实施，不以同名/签名或拒绝计完成。职责、迁移及验收唯一见[Lite与Engine外观规范](../../../../../docs/系统规范/交易/TradeLearn框架规范.md#engine-lite-facade-20261112)。

Tradelearn 的用户 API 通过 facade 模块暴露；实现层和基础设施层不作为用户入口。

Python接口不限定底层必须是Python。后续原生化保持用户策略语法，旧路线图中的`Engine(runtime="rust")`不是现行入口；不据原生化新增实盘执行框架。当前/目标及旧稿处理见[原生运行时说明](rust-live-runtime-roadmap.md)。

报告统一目标是各领域分析器产出结果、Reporter统一展示；既有各类report()方法保便捷入口，组合/扩展不另造DSL。源码已接通共同Reporter，实际能力和限制见[报告指南](../guides/report.md)，实施资格唯一见[报告规范](../../../../../docs/系统规范/交易/TradeLearn框架规范.md#unified-reporter-20261111)。

## 公开入口

用户代码应优先从这些模块导入：

| 模块 | 角色 |
|---|---|
| `tradelearn.engine` | Backtrader 风格策略、回测、成本模型；StrategyRuntime不从根导出 |
| `tradelearn.lite` | 轻量策略与快速回测 |
| `tradelearn.data` | 数据源、缓存、数据探索 |
| `tradelearn.factor` | 因子评价；公开KunQuant实际导出Alpha101 82项/Alpha158 158项 |
| `tradelearn.metrics` | 收益、风险、交易、因子指标 |
| `tradelearn.research` | 投研流水线、特征、实验结果 |
| `tradelearn.report` | 报告导出 |

示例：

```python
import tradelearn.engine as bt

commission = bt.CNAStockCommission()
```

## 运行元数据

| 公开入口 | 契约 |
|---|---|
| `tradelearn.engine.Strategy.params`、`tradelearn.lite.Strategy` 类属性 `benchmark` | [可选基准声明与启动事件](../guides/strategy-observers.md#benchmark-declaration) |

## 参考数据、归因与订单意图

| 公开入口 | 契约 |
|---|---|
| `tradelearn.data` 的 `ReferenceDataProvider`、`reference_data_provider`、`market_data_provider`、`UnsupportedReferenceMarketError` | [市场参考数据](../guides/data.md#market-reference-data) |
| `tradelearn.metrics` 的 `brinson_daily`、`brinson_daily_by_group`、`carino_coefficient`、`carino_link` | [单日与区间归因](../guides/factor.md#daily-attribution) |
| `tradelearn.factor` 的 `estimate_market_model`、`InsufficientObservations`、`estimate_style_exposures`、`estimate_style_factor_returns`、`estimate_style_model` | [市场及风格估计](../guides/factor.md#style-estimation) |
| `tradelearn.strategy_logging.order_replacement` | [已有订单的意图关联上下文](../guides/strategy-observers.md#order-purpose) |

## 标量资金流计算

`from tradelearn.metrics import cash_flow_return` 与
`from tradelearn.metrics.cash_flows import cash_flow_return` 使用同一公开函数；
此标量入口仅依赖标准库。`metrics` 延迟加载未使用的向量指标，访问这些指标时仍须满足其 NumPy/pandas 依赖；不提供缺依赖时的替代公式。

```python
cash_flow_return(begin, finish, *, net_flow=None, events=(), start=None, end=None,
                 method="end_of_day", allow_insolvency=False)
```

调用方核验账户、币种和流水覆盖，再选择 `end_of_day` 或 `modified_dietz`；函数不会依据额外估值字段自动换方法。普通投资收益默认拒绝低于 −100% 的结果。已明确用于杠杆账户风险观测时，可显式传 `allow_insolvency=True` 保留有限的亏穿结果；此项不放宽正投入资本分母或有限数检查。后续窗口的投入资本不再为正时仍拒绝，不能把它解释成恢复或另起基线。来源完整性、告警阈值和事故状态由消费项目维护，不进入通用公式。

## 内部实现

这些模块不作为用户 API：

| 模块 | 说明 |
|---|---|
| `tradelearn.backtest` | 回测 runtime、broker、撮合 glue |
| `tradelearn.core` | 内部契约、事件、错误、配置、日志、成本模型 |
| `tradelearn.report.charts` | 报告内部图表构造器 |
| `tradelearn.report.templates` | 报告模板 |
| `tradelearn.engine.*` | engine facade 的实现细节 |
| `tradelearn.utils` | 内部工具 |
| `tradelearn.integrations` | 可选外部宿主集成（如 `nautilus` / `tradelearn_runtime` 桥接） |
| `tradelearn.cli` | new/lab/doctor命令行实现；TL自建MCP已退役 |

## 实盘适配器边界

实盘 broker / data 适配器不作为稳定用户 facade。QMT、IB、CTP 等适配器建议放在私有扩展或 `deploy` 项目里维护，只通过 `tradelearn.engine` / `tradelearn.lite` 的策略意图和内部 broker-neutral 契约对接。

增量 paper/live 策略使用 `tradelearn.engine`；Lite 保留批量研究定位。Nautilus 等公开外部宿主的依赖由集成层声明；0.2.9包内提供通用 `tradelearn_runtime` 桥，可选 `[nautilus]` 固定官方rc7；日志可选且不承担执行保护。具体venue与私有扩展仍需单独验收。具体范围见[接入指南](../guides/live.md)。

用户策略仍应只调用公开策略 API，例如 `buy`、`sell`、`order_target_percent`、`target_weights`。具体账户、行情、成交回报、批量状态查询由部署侧适配器负责。

不要在用户策略里写：

```python
from tradelearn.core.costs import CNAStockCommission
from tradelearn.backtest.models import Order
```

应改为：

```python
import tradelearn.engine as bt

commission = bt.CNAStockCommission()
side = bt.Order.Sell
```

## 维护规则

### 文档与实现核对（2026-10-18）

本次只更正文档，不改变公开 API 或交易规则。四项已核对差异如下：

| 项目 | 现行实现依据 | 文档归属 |
|---|---|---|
| `callback_batch` | `Cerebro` 保存参数，`backtest/engine.py` 逐 bar 调用；没有每 N-bar 才回调的路径 | [事件循环](../internals/event-loop.md) |
| `valid` | `backtest/broker.py` 归一化 UTC 截止时刻，原生与 fallback 撮合前检查过期；`tests/unit/backtest/test_order_lifecycle.py` 与独立 oracle 覆盖 | [撮合与成交](../internals/matching.md#订单生命周期) |
| 资金不足终态 | `backtest/broker.py` 映射 `margin` 为 `Order.Margin`；`test_audit_margin_contracts.py` / `test_deferred_order_lifecycle.py` 约束 | [资金与保证金](../internals/matching.md#现金--保证金不足) |
| 返回值 | `Cerebro.run()` 默认返回策略列表，`_format_run_results` 可返回 OptReturn；Stats 在策略结果或 Lite API 获取 | [Stats](stats.md) |

**生成文档待同步项：**`scripts/generate_api_reference.py` 的 `valid` 生成元数据仍写“仅元数据”。本轮只允许 Markdown 修改，因此不改生成器，也不将它作为有效期行为依据；生成 [Engine API 签名](../guides/engine-api.md) 前须另行同步元数据并检查此项，避免重新引入旧说明。签名与业务语义分别验证，生成成功不等于描述正确。

- 新的用户能力放到公开 facade 或由公开 facade 转发。
- `backtest` 和 `core` 可以被框架内部子模块导入，但不通过包顶层导出。
- 示例和文档中的用户代码不得从 `tradelearn.backtest` 或 `tradelearn.core` 导入。
- 内部测试需要访问契约对象时，应从具体子模块导入，例如 `tradelearn.core.broker_contracts`。
