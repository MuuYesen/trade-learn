# 撮合与成交

本页定义 trade-learn Rust 撮合核在 bar 边界上的成交规则——每种订单类型如何触发、用什么价格成交、滑点和手续费如何处理。

> 撮合规则是回测**可复现性**的来源。理解它，你就能解释每一笔成交的价格、能预知 `next()` 中下的单何时被吃掉，也能在和外部引擎对照时定位差异。

## 订单类型与触发条件

trade-learn 0.2.6 支持以下订单类型（表内价格为应用滑点前的 raw price）：

| 类型 | 何时触发 | 成交价 |
|---|---|---|
| **Market（市价）** | 立即（下一根 bar 的执行时点） | 配置的执行时点价（默认 next open）+ 滑点 |
| **Close（收盘价市价）** | 下单后的下一根有效 bar，不受 `trade_on_close` 影响（下单所在 bar 上不成交） | 该 bar 的 close + 滑点；与 backtrader `Order.Close` 一致 |
| **Limit（限价）** | 下一根 bar 的 high/low 触达 limit 时 | 买：`min(limit, next_open)`<br>卖：`max(limit, next_open)` |
| **Stop（止损）** | high/low 触达 stop 时 | 默认 next-open 模式：买入跳空高开取 open、盘中触达取 stop，即 `max(open, stop)`；卖出反向，即 `min(open, stop)` |
| **Stop-Limit（止损限价）** | stop 触发后再按 limit 规则撮合 | Python 门面：`price` 表示 stop 触发价、`pricelimit` 表示 limit 成交价 |
| **StopTrail（跟踪止损）** | 触达上一根有效 bar 保存的跟踪线 | 按 Stop 的跳空 / 触达规则成交 |
| **StopTrailLimit（跟踪止损限价）** | 跟踪线触发后成为持续有效的限价单 | 仅在触发之后满足 `pricelimit` 时成交 |

Close 单仅在 Engine（backtrader 兼容）入口通过 `exectype=Order.Close` 提供，Lite 入口只暴露市价/限价/止损，不提供 Close。下一根 bar 无效（无成交量或价格非有限）时，Close 与 Market 一样不成交并以 Rejected/Margin 终态作废。`Historical` 等未实现的订单类型在下单时抛出 `NotImplementedError`，不再静默按市价处理。

## 默认成交时点

- 市价单**默认在下一根 bar 的 open 成交**——`next()` 中下的单进入下一次撮合机会
- `trade_on_close=True` 时，当前 `next()` 创建的市价单允许在**当前 bar close** 成交

详见 [设计笔记 → 事件循环](event-loop.md)。

## bar 内 stop + limit 同时触达

普通 `StopLimit` 在 exact 模式下按固定版本 backtrader 的 OHLC 规则处理：

1. 开盘越过或触及止损价时，同一根 bar 直接按普通限价单计算成交。
2. 买单在盘中触及止损价时，若限价不低于止损价，则按止损价成交。若限价低于止损价，须同时满足收盘低于开盘且收盘不高于限价，才能按限价成交。
3. 卖单在盘中触及止损价时，若限价不高于止损价，则按止损价成交。若限价高于止损价，须同时满足收盘不低于开盘且收盘不低于限价，才能按限价成交。

普通 `StopLimit` 触发后跨 bar 保持激活，后续只按限价撮合。smart 模式不允许使用触发前的价格倒推成交。

smart 模式采用确定性路径：阳线 / 平线为 `open → low → high → close`，阴线为 `open → high → low → close`。这是一项可复现的撮合约定，不代表真实 tick 路径。

`StopTrailLimit` 在 exact 与 smart 模式都使用上述路径，且只检查触发点之后的限价机会；触发之前触达限价不能倒推成交。跳空越过跟踪线但未满足限价时，订单保留已触发状态，之后的 bar 只按限价撮合。

Engine 回测的 Limit、Stop、StopLimit 省略 `price` 时，以提交时目标数据的收盘价作为默认参考价，默认括号单的主单也遵循该规则。StopLimit 只传 `plimit` 时，以它作为参考价。普通 StopLimit 省略 `plimit` 时，以参考价作为限价。其他订单的撮合忽略 `plimit`，StopTrailLimit 的跟踪限价规则见下一节。

## 跟踪水位

`trailamount` 指定绝对回撤，`trailpercent` 指定比例回撤（例如 `0.05`）；同时指定时优先使用 `trailamount`。`price` 是初始参考水位，Python 门面省略时以当前 `close` 初始化。卖出水位只升不降，买入水位只降不升，初始参考价也参与比较。

正式0.3.0仍以本bar极值推进下一水位；该实现与BT按completed close更新有差异，不能称BT行为完全一致。下一版本源码已改为先按旧水位撮合、未触发订单再按本bar close单向推进，并通过共同Rust核两个定向反例；新wheel安装态尚待验收，不能据源码覆盖既有发行字节。无成交量bar不推进；跟踪限价单一旦触发便冻结水位。

BT `StopTrailLimit`使用原始`price - pricelimit`作为固定价差，初始trailadjust及后续追踪都使执行限价等于新触发价减该差，不是恒定执行限价。下一版本源码已同步初始Order投影/原生载荷和共同Rust核价差移动；正式0.3.0仍有该差异。逐调用BT配对向量和源码级测试不替代新版本实际安装/回放资格。

## 订单生命周期

订单沿用现有 Python broker 与 Rust matcher 的职责划分：broker 创建、通知并保存订单元数据，Rust 在撮合前处理有效期，并在成交时原子撤销显式 OCO 同组订单。终态回传 broker，由 `notify_order()` 通知策略并清理待成交数量。

```text
Created → Submitted → Accepted → Completed
                            ↘ Canceled / Expired / Margin / Rejected
```

- `valid=None` 表示无截止时间；`date` / `datetime` 表示绝对截止时刻（日期按当天零点），Engine timedelta按BT目标Feed当前日期换算，数字为BT日期序数（0为DAY）；内部/Lite相对秒按自身契约。
- 无时区值按 UTC 解释，有时区值换算为 UTC。仅当当前时间严格晚于截止时刻才过期，截止时刻本身仍可成交。
- single-data Rust runner、multi-data Rust runner 和 Python fallback 均在撮合前执行过期检查；过期订单不会先成交再被标记失效。
- 显式 `oco=other_order` 在 exact 与 smart 模式都互斥；一笔成交即撤销仍存活的同组订单。smart 原有隐式保护性退出互斥规则为兼容性保留。
- `transmit=False` 的订单保持 `Created`，同一组的 `transmit=True` 子单提交时才按创建顺序发送。
- 手动撤单、OCO 撤单和过期均同步原生待撮合队列与 Python 状态。括号订单的子单在父单成交后激活，父单终止时撤销尚未激活的子单。已激活的子单过期时，Rust 在同一撮合周期撤销仍存活的对侧订单。
- 未发布Engine候选的`Order`数值常量按固定BT 1.9.78.123对齐（Market=0、Close=1等），旧产物/历史记录不批量重写；`tag` 和 `info` 元数据可随订单 / 交易统计保留。

## 2.0 不支持 Partial Fill

当前撮合采用整单成交，不根据 bar 的 `volume` 拆分成交量；零成交量 bar 不成交。

> 这是有意为之：partial fill 会污染 Analyzer 的盈亏统计与 trade 闭环判定。后续版本若要支持，需先扩展订单状态、fill 聚合和 `notify_trade` 语义。

## 现金 / 保证金不足

成交前按整笔成交后的状态检查资金，不足时订单进入 `Margin` 终态，不产生成交。

`cash` 保持账面现金含义：卖出增加现金，买入和手续费扣减现金。新增敞口使用的可用资金另行计算：

```text
N = 所有未平空头的 |size| × 开仓均价 × mult 之和
冻结资金 = 空头卖出所得 N + 1:1 自有保证金 N
available = cash - 2N
```

- **新增多头 / 空头**：包含手续费后的成交后 `cash` 和 `available` 均不得为负。连续开空不能用前一笔空头卖出所得重复提供保证金，买入其他标的也不能花掉冻结资金。
- **部分 / 全部平空**：按被平数量释放原始卖出所得及等额保证金；实际回补价格和手续费仍从账面现金扣除。
- **反转持仓**：先按同一成交价关闭旧方向，再检查新方向的资金与保证金；检查失败时整笔不成交。
- **纯减仓例外**：不反转、不新增敞口的平仓，只要成交后账面现金不为负即可执行。亏损平空可能令 `available` 为负，此时禁止新增敞口，但允许继续满足现金条件的减仓。

保证金以开仓成本计算，不随行情逐日追加；当前不执行强制平仓。trade-learn 2.0 **不允许负现金、不做 partial fill**。`mult` 同时计入成交金额和空头保证金。

## 反转持仓的 trade 拆分

单笔 fill 反转持仓（如持多 100 股，下卖出 200 股）时：

- 订单和 fill **仍记录为一笔成交**
- Position ledger 在同一成交价上**先关闭旧方向再打开剩余新方向**
- `trade artifacts` 与 `notify_trade()` 显式拆成两段：
  1. **close leg**：`size=0`、`isclosed=True`、记录旧仓位的已实现 PnL
  2. **open leg**：`size=反转后的新仓位`、`isopen=True`、`pnl=0`
- 若该 fill 有 commission，按 close / open 的绝对成交数量比例分摊到两段 trade
- 原始 order / fill 记录**保留整笔 commission**

## 精度规则（已冻结为 6 位小数）

| 量 | 规则 |
|---|---|
| 订单 size | 不做 lot-size 转换，进入 fill 事件前统一四舍五入到 6 位小数 |
| 成交价 | 先按订单类型得到 raw price → 按方向应用滑点 → 四舍五入到 6 位小数 |
| 百分比手续费 | 按精度处理后的成交价与 size 计算，再四舍五入到 6 位小数 |
| 固定手续费 | 进入同一现金精度（6 位小数） |
| `FillEvent.slippage` | 精度处理后的成交价与 raw price 之差，四舍五入到 6 位小数 |

> 2.0 **不**做 A 股 100 股手数自动取整。需要的话用户在策略层显式 round。

## 与 backtrader 的语义对齐

trade-learn 撮合规则的设计目标：

- 用户 API（`buy` / `sell` / `close` / `notify_order` / `notify_trade`）保持 backtrader 风格
- 撮合层语义（成交时点、limit / stop 触发条件、partial fill 不支持）走 trade-learn 自己的 spec
- `tests/golden/` 用 backtrader 作为 oracle，对兼容策略要求 **trades 0 差异**、equity `rtol=1e-6`、summary `rtol=1e-4`

详见 [与 backtrader 的语义一致性](consistency.md)。

## 相关阅读

- [事件循环](event-loop.md)：撮合在每根 bar 中的位置
- [Portfolio 模型](portfolio.md)：fill 进入 portfolio 后如何变成持仓与现金
- [契约与边界](contracts.md)：Order / Fill / OrderStatus 的字段定义

本轮Engine通知为下一Broker周期的独立快照，公开ref在Rust准入后保持不变，原生ID单独映射；get_orders_open(safe=True)复制执行信息。末根订单保Submitted历史，不因无后续Bar抹去意图。默认多Feed批量调度使用时间并集，各Feed仅按真实Bar更新，原生matcher不重复撮合同一symbol时间戳。官方NA实时过期边界未合格，GTD新准入明确拒绝，不用回测秒级规则冒充venue能力。
