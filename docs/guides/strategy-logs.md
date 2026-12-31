# 策略日志

实盘（`NautilusStore`）运行时，TradeLearn 把交易事实写成一行一条的 JSON（JSONL）本地日志。**普通 `bt.Strategy` 不需要继承任何特殊类**，也不需要写日志代码；订单、成交、账户、收盘等事实由 TradeLearn 从 Nautilus 的标准事件和接口生成，对任何 Nautilus 适配器（官方 IB、tl-store 的 cTrader / MT5 等）都一样。

## 开启

```python
cerebro.run()                        # 默认：写本机日志，不发送（monitor=True 与此相同）
cerebro.run(monitor={...})           # 写本机日志，并按给定的受限凭据发送到监控服务
cerebro.run(monitor=False)           # 明确关闭：不写、不发
```

实盘默认写本机日志，不需要任何设置；回测与 Lite 不受影响（只对 Nautilus 实盘节点生效）。日志目录**第一次创建时**，控制台会提示一次：目录位置、用 `tradelearn logs` 查看、用 `monitor=False` 关闭，之后不再重复。`monitor` 的发送字段见 `examples/live/` 里的示例。日志只含运行事实，不含策略源码、券商密码或令牌。

## 本机文件

| 项 | 规则 |
|---|---|
| 目录 | 默认 `./.tradelearn/nautilus/<身份摘要>/logs/segments/`（相对启动时的工作目录）；用 `NautilusStore(state_dir=...)` 改根目录。`<身份摘要>` 是 trader / 账户 / 策略身份的 SHA-256，每个账户策略一个目录 |
| 文件名 | `<运行ID 32 位十六进制>-<20 位序号>.log`，例如 `ef5fadf4…-00000000000000000003.log`；一次进程启动是一个运行 |
| 滚动 | 一个文件写满约 8 MiB、累计 192 批写入或跨 UTC 日就封口并开新文件（`MonitorSettings.segment_bytes` 可调） |
| 保留 | 开启发送时，文件在服务端确认收到后删除；未确认的段不会被删，目录接近上限只在日志里告警一次。只写本机时，目录用量超过预算（默认 1 GiB）的 85% 就按最旧的已封口段滚动删除，直到降到 70%，同样只告警一次，**日志写入不会因为目录满而影响交易** |
| 权限 | 目录须是当前用户私有（Windows 只允许当前用户、SYSTEM、Administrators）；权限不合格时在写任何文件前就拒绝启动 |

## 一行一条记录

每行是一个 JSON 对象，没有版本字段，不重复身份（策略、账户、来源只在每个运行的 `run_start` 里写一次，并每小时重写）：

```json
{"run":"ef5fadf4…","seq":28,"kind":"order_filled","obs":1797670136426690272,"ts":1797670136327000000,"mono":1460717319258100,"p":{"type":"OrderFilled","instrument_id":"BTCUSD.MT5","client_order_id":"M1797670136003707769118","trade_id":"9100000055","order_side":"SELL","last_qty":"0.01","last_px":"47098.99","currency":"USD","commission":"0.00 USD",…}}
```

- `run`/`seq`：运行 ID 与运行内递增序号；`kind`：记录类型；`obs`：本进程观测时间（UTC 纳秒）；`ts`：事件自身时间；`mono`：单调时钟（只用于计算延迟）。
- 订单事件、账户状态、持仓和挂单报告的正文就是 Nautilus 官方序列化（`to_dict`，去掉空值）。
- TradeLearn 自有记录：`run_start`（运行身份与版本）、`order_intent`（下单意图，先于订单写）、`fill_detail`（成交明细：基于标准事件 `OrderFilled.commission` 与 `PositionOpened/Changed/Closed.realized_pnl` 增量写出 `fee_gross_paid`、`fee_gross_rebate`、`amount`、`ccy`、`gross_realized_pnl`）、`account_snapshot`（账户快照，变化才写、60 秒心跳）、`session_close`（收盘记录）、`bar` 等。机读定义是包内的 `leafquant_monitor/log/format.json`。
- 账户快照 `ext.account.accrued_interest`：已计未入账利息（账户币种），仅当适配器描述 `account_info.accrued_interest` 指明的 `AccountState.info` 键（IBKR `AccruedCash`）有数值时写。`ext.account.cash_balance`：券商原样给出的现金余额（账户币种），同一方式（`account_info.cash_balance`，IBKR `TotalCashValue`）。账户结余或持仓出现一种以上币种时两项都不写（`info` 每个键只留一个币种的值），记诊断 `account_info_multi_currency`。两项只作记录，不参与任何计算。`session_close.account` 带同名两项，规则相同，取自该收盘记录所基于的同一条 AccountState。
  - **已知标准路径缺口**：NautilusTrader `v2.0.0rc7` 标准事件（`OrderFilled`、`PositionOpened/Changed/Closed`、`AccountState`、`FillReport`、`PositionStatusReport`）均不含隔夜利息 `swap` 字段，也不单独携带券商 `deal.profit`（`Position.realized_pnl` 为框架按成交价与 `OrderFilled.commission` 所算净额）。按「只走 Nautilus 标准路径、不加私有扩展」约定，`fill_detail.realized.swap` 不在通用路径写出，复盘据此标为融资未取得（`net_excludes_financing=true`、`financing.obtained=false`）。
- Nautilus 框架自己的日志不在这里：控制台只显示 WARNING 及以上，完整内容写 Nautilus 自己的日志文件。

## 控制台与 `tradelearn logs`

`tradelearn logs` 读本机日志，用同一个渲染器显示（东京时间、中文事件名）：

```bash
tradelearn logs                      # 默认：交易与错误（下单意图、订单事件、成交、风控、收盘…）
tradelearn logs --account            # 同时显示账户快照
tradelearn logs --market             # 同时显示行情 bar 与行情健康
tradelearn logs --all                # 全部记录
tradelearn logs --raw                # 原样输出 JSONL
tradelearn logs --run <运行ID>       # 只看某次运行
tradelearn logs -f                   # 持续读取新写入的行
tradelearn logs path/to/dir_or.log   # 指定文件或目录（默认 ./.tradelearn/nautilus）
```

控制台、`tradelearn logs` 和 Ledger 共用同一份原因映射。已知的券商拒单、生命周期和本地风控原因显示中文，例如 MT5 的 `10019` 显示为「资金不足（10019）」。未知代码带有原文时显示「原文（代码）」，只有代码时保留代码。`--raw` 可查看原始 JSONL。

上面那条成交渲染后：

```
【订单成交】
2026-12-19 17:48:56.327000000 JST
标的：BTCUSD.MT5
方向：卖出
数量：0.01
价格：47098.99
决策延迟：8.832 ms
应答延迟：360.53 ms
成交延迟：417.127 ms
费用：0.00 USD
订单：M1797670136003707769118
交易所订单：9000000153
成交：9100000055
持仓：9000000137
```

“决策/应答/成交延迟”由 `leafquant_monitor.log.timing` 按《指标与计算口径》的三项延迟（共用提交起点）直接从日志里的 `order_intent` 与订单事件时钟算出，本机和监控服务用的是同一份实现；时钟域未声明（转换自旧格式的数据）、缺应答事件、终点早于起点时显示 `NA（原因）`，不猜。旧格式（2026-12 之前）的行显示为 `[旧格式]`，不合规的行显示 `[不合规]` 和原因，不会被静默跳过。

## 示例

`examples/live/` 下有 cTrader、MT5（tl-store）、IBKR（官方 IB 适配器）三个示例。示例不写死版本号：安装用 `pip install "trade-learn[nautilus,tl-store]"`，实际版本以 `pip show trade-learn tl-store` 为准。

## 通过 Store 声明身份、收盘日历与基准

`Cerebro.run(monitor={...})` 除连接参数外接受登记声明，不需要子类属性：

| 键 | 含义 |
|---|---|
| `source` / `strategy_id` / `account_id` | 登记身份（以 Sentinel 登记为准）；缺省时策略 ID 取**策略类名**（确定性、可读；改类名即新策略），账户取 Store 账户。同一台机器上同一个类名同时启动第二份会在启动时报错“同类多实例请设置策略 ID”，请为每个实例写 `strategy_id`；平台登记同样拒绝同一客户下重名的策略 ID。`run_start.source` 用它，不再取 venue/client 键 |
| `calendar` | 交易所日历（如 `XNYS`），用于收盘观察与 `session_close` |
| `benchmark` | 基准品种 ID，收盘时经标准日线请求取得 |
| `display_name` / `timezone` / `market` / `trading_calendar` | 登记声明，写入 `run_start`，Sentinel 据此自动登记：显示名、IANA 时区（如 `America/New_York`；缺时区即不登记）、市场（`CN`/`US`/`JP`/`CRYPTO`）、交易日历类型（`trading_days`/`24x7`；与 `calendar` 的交易所日历 ID 不同）。写错即在 `run()` 时报错，不写不猜 |
| `decision_interval_ns` | 决策时钟粒度（正整数 ns），写入 `run_start`，供复盘与回测 K 线粒度比较；不声明不写 |
| `expected_order_interval_seconds` | 订单最长预期间隔（正整数秒），写入 `run_start`，订单停滞告警用；不声明不写 |

只写声明、不写 `credentials` 时仅在本地记录。

## 策略类属性声明（`TradeLogStrategy`）

继承 `TradeLogStrategy` 的策略可用类属性声明同样的登记事实，效果与 `run(monitor={...})` 的同名键相同（二选一即可）。未声明就不写、不猜：

| 类属性 | 含义 |
|---|---|
| `monitor_display_name` / `monitor_timezone` / `monitor_market` / `monitor_trading_calendar` | 同上表的 `display_name` / `timezone` / `market` / `trading_calendar` |
| `monitor_log_lead_seconds` / `monitor_log_tail_seconds` | 有交易所日历(`calendar`)时日志应到的时间:开盘前多少秒起(负数=开盘后宽限)、收盘后多少秒止;不声明就没有应日志义务 |
| `monitor_calendar` / `monitor_benchmark_instrument` | 同上表的 `calendar` / `benchmark`（收盘观察；两者都为 `None` 则不写 `session_close`） |
| `monitor_decision_interval_ns` | 正整数纳秒，策略显式声明的决策时钟粒度，只表粒度；缺失读方不得用 K 线粒度猜 |
| `monitor_expected_order_interval_seconds` | 正整数秒，订单最长预期间隔，订单停滞告警用；缺失即未声明 |
| `monitor_timing_cutover_ns` | 执行时钟起算的原生时间（纳秒），写入 `run_start.timing_profile` |
| `monitor_clock_domain` | 单调时钟域，框架设定，不要改 |

## 环境变量

| 变量 | 含义 |
|---|---|
| `LEAFQUANT_MONITOR_CONFIG` | 不经 Store 直接实例化 `TradeLogStrategy` 时，指向 `MonitorSettings` 文件的路径；经 `cerebro.run(...)` 运行时不需要 |
| `LEAFQUANT_MONITOR_SEND_INTERVAL_SECONDS` | 发送间隔（秒，0.1–60）：调大只把更多完整日志行合并进同一批，不改变分块上限、顺序与送达保证；越界直接报错 |

## 账户读取与报价（任何适配器通用）

- `NautilusStore(..., account_provider='native')`：用适配器发布的 Nautilus `AccountState` 作标准投影。币种取账户 `base_currency`（多币种且无基础币种时报错，不猜）；`equity`=该币种 `total`，`cash`=`free`，`margin_init`/`margin_maint`=已报告保证金之和；不从持仓或报价推算。
- `broker.account_clock`：最近一次 `AccountState` 的 `{ts_event, ts_init}`（无则 `None`），用于判断“卖出成交后账户是否已更新”；`broker.getaccount()` 返回完整快照副本。
- `store.subscribe_quotes(instrument_id)` + `broker.getquote(data或品种)`：订阅买卖盘报价并读取最近一笔 `{bid, ask, mid, ts_event, ts_init}`（首笔前为 `None`）。只提供数据，定价口径仍由策略决定。

## 调仓批次 `rebalance_batch`

调仓类策略在批次的每个阶段调用 `self.log_rebalance(batch_id, phase, ...)`（回测与未开监控时为空操作）：

| `phase` | 含义 | 附带字段 |
|---|---|---|
| `started` | 批次开始 | `targets_count`、`reason`、`targets`（可选：标的 → 计划权重，取自当次计划原值、不重算；复盘据此给出真实的目标权重，没有它只知道目标股数） |
| `selling` / `buying` | 卖出 / 买入阶段 | `orders`（该阶段发出的 client_order_id） |
| `completed` / `aborted` | 终态 | **必须**带 `outcome_id` 与 `status`（`succeeded`/`partial`/`failed`）；`aborted` 的原因写 `reason` |

`aborted` 就是失败终态（不写 `status=succeeded`）。终态之后同一 `batch_id` 不再写阶段，一致性检查会标出。读方映射：`started`→调仓开始，`selling`→`sell`、`buying`→`buy` 阶段，`completed`/`aborted`→终态（`outcome_id`、`status`）。

### 自动信号与逐单风控

TradeLearn 对实际送出的订单自动写 `signal`，包括方向、标的、目标持仓和已知的双边报价中间价。目标方法达到现有目标时不发单，也不产生信号。原文用 `trace_id` 和订单 ID 关联随后的下单意图与执行事实，同一计算回调可以产生多个信号。

每笔有效订单请求有一条本地 `risk_check`。通过时记录所检查各项的实际值和阈值；拦截时记录规则、实际值和阈值，并停在风控检查，无下单意图。Nautilus 原生拒单显示「订单拒绝(本地)」和原生原因。日内亏损及总回撤触线、恢复及 `broker.reset_drawdown()` 人工重置写 `lifecycle`（`phase=risk_state`）。控制台信号与风控行省略关联 ID，原文保留以供核对。

信号落盘时，`target_position` 按品种的 `size_precision` 量化，`mid_price` 按 `price_precision` 量化。实盘精度来自 Nautilus 品种元数据。回测可通过输入 DataFrame 的 `attrs["instrument_metadata"]` 提供精度，例如 `{"price_precision": 2, "size_precision": 3}`。缺少品种精度时保留字段原值。只有可证实的双边报价才写入中间价。

### TWAP 执行算法子单意图

实盘启用 `execution="twap"` 时，父单按上述规则记一次 `signal`、`risk_check` 与 `order_intent`。定时器或首片释放的中间子单在进入 Nautilus 风控前经 `child_intent_sink` 各自写一条 `order_intent`：通过 `bind_order` 继承父单 `trace_id`，以当次提交时刻为时钟起点（不猜测决策入口与市场报价），并在 `details` 写入 `exec_spawn_id`（父单 `client_order_id`）、`exec_algorithm_id`（`"TWAP"`）、`spawn_seq`（切片序号）和 `planned_offset_ns`（相对父单的计划偏移纳秒）。最后一片复用父单本体，不重复写入 `order_intent`。
