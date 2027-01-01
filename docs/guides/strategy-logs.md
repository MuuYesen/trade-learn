# 策略日志

实盘（`NautilusStore`）运行时，TradeLearn 把交易事实写成一行一条的 JSON（JSONL）本地日志。**普通 `bt.Strategy` 不需要继承任何特殊类**，也不需要写日志代码；订单、成交、账户、收盘等事实由 TradeLearn 从 Nautilus 的标准事件和接口生成，对任何 Nautilus 适配器（官方 IB、tl-store 的 cTrader / MT5 等）都一样。

## 开启

```python
cerebro.run()                        # 默认：写本机日志，不发送
cerebro.run(monitor={...})           # 写本机日志，并按给定的受限凭据发送到监控服务
cerebro.run(monitor=False)           # 明确关闭：不写、不发
```

实盘默认写本机日志，不需要任何设置；回测与 Lite 不受影响（只对 Nautilus 实盘节点生效；仅回测且没有实时数据时传入 `monitor` 会被忽略，同一份脚本既能回测也能实盘；有实时数据却没有 Store 时仍报错）。日志目录**第一次创建时**，控制台会提示一次：目录位置、用 `tradelearn logs` 查看、用 `monitor=False` 关闭，之后不再重复。`monitor` 的发送字段见 `examples/live/` 里的示例。日志只含运行事实，不含策略源码、券商密码或令牌。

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
- 账户快照和收盘使用适配器登记的 `account_total`。钱包模式按结算币种分组，`ext.account_by_currency` 中各币种保留钱包余额和该币种已定价的合约浮盈亏。权益为这两项之和，现货库存已经在钱包余额里。缺价只影响其结算币种。有合约持仓时，主组取兼为持仓结算币的原报基准币种、唯一持仓结算币，或多个持仓结算币中的 USDT。没有持仓结算币依据的保证金账户有多个非零钱包时只保留币种分组。现金账户若报多条余额，只在原报基准币种有余额行、其他行均为零时发布主权益。即使报价币余额已用完，账户分母也不会改用另一资产的数量。单一余额行沿用原有币种识别。主币种组写入 `ext.account` 并带 `currency`，收盘账户沿用 `ccy`。未知适配器启动时告警，日志省略来源不明的权益，策略端维持旧版将 `total` 用作权益的行为。IBKR、MT5、cTrader 与 Kabu 保留此前的账户快照和收盘口径。
- **0.6.1 升级顺序**。先把平台日志解码器及消费者钉到支持 `account_by_currency` 的版本，再让策略使用 0.6.1。旧解码器会拒收带新扩展键的账户快照。三家交易所的验收步骤见[钱包权益测试网验收](wallet-equity-testnet.md)。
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

## 通过 Store 声明身份与登记信息

股票、期货策略只需写交易所日历和发送凭据，其余自动得出：

```python
cerebro.addcalendar("XNYS")                       # 股票、期货；7×24 与外汇品种不写
cerebro.run(monitor={
    # "display_name": "我的策略",                  # 页面上显示的名称，可选，可用中文
    "credentials": {"access_key_id": "...", "secret_access_key": "..."},
})
```

| 事实 | 怎么得出 |
|---|---|
| 策略 | 以策略类名区分（改类名即新策略）；类名含中文等非 ASCII 字符时，平台自动生成固定的内部代号，原类名作 `display_name` 显示。同一台机器、同一账户的同名类启动第二份会报错，请改类名；不同账户不受限 |
| 账户、来源 `source` | Store 账户与所用适配器 |
| 交易所日历 | `cerebro.addcalendar()` 或数据源的 `calendar`（两处不一致启动即报错）。股票、期货、期权发送监控时缺日历会启动报错 |
| 时区 | 日历自带时区；没有日历为 `UTC`；`monitor={"timezone": ...}` 可覆盖 |
| 市场、交易日类型 | 有日历：时区所属国家、`trading_days`；加密资产且无日历：`CRYPTO`、`24x7`；得不出就不写 |

可选声明（写在 `cerebro.run(monitor={...})`，不进入门示例）：

| 键 | 含义 |
|---|---|
| `display_name` / `timezone` | 显示名；IANA 时区（覆盖自动值） |
| `benchmark` | 基准品种 ID，收盘时经标准日线请求取得（需要日历） |
| `log_lead_seconds` / `log_tail_seconds` | 有日历时日志应到的时间：开盘前多少秒起（负数=开盘后宽限）、收盘后多少秒止；默认 `-300` / `0`（开盘后 5 分钟起到收盘）。**只在盘中某一段运行的策略要自己写这两项**，否则其余时段没有日志会被当作停跑。程序自己调用 `store.stop()` 正常结束会记为“跑完”（`lifecycle` `stopped` `finished`），平台当天不再催日志；因故障要停又希望告警时，让异常抛出，不要用 `store.stop()` 收尾 |
| `decision_interval_ns` | 决策时钟粒度（正整数 ns）；不声明不写 |
| `expected_order_interval_seconds` | 订单最长预期间隔（正整数秒），订单停滞告警用；不声明不写 |

直接组装 Nautilus `TradeLogStrategy`（不经 Store）时，同一套键写在 `MonitorSettings(declarations={...})`。策略类里不再有 `monitor_*` 设置，写了会在定义类时报错并提示新写法。不带 `credentials` 时仅在本地记录。停止运行（正常退出或收到停止信号）时，已封存的最后一段会先发完再退出。停机发送用单独的短超时客户端（连接、读取各不超过 3 秒，关闭 SDK 自动重试）。停止请求发出时一次性记下 15 秒绝对截止时间，普通在途请求可以返回，但不重开这段预算。每段发出前看剩余时间，预算用尽后不再开始新请求，已经发出的那一次最多再等到该请求自己的超时。普通发送的单次读取超时不超过 10 秒；停止后不再开始新的普通请求，已发出的那一次等它自己的超时返回。本进程已经发出、结果仍不确定的项留在本地，本次停机不再重投。尚未真正调用 SQS 的项不算未知，预检取消后本次排空仍可发送。未确认的段下次启动续发，接收端按 record/hash 去重。SQS 发送和收据 GET 都在真正发出网络请求前检查停止和截止时间。

维护者注：两个早于自动 ID 的现役策略（IBKR 标普 500、IC MT5）由各自的受信绑定文件给出原平台 ID（内部接口，不对外），以保持平台 ID、框架 ID、状态目录与订单去重键不变；这两个策略退役时删除该接口。

## 环境变量

| 变量 | 含义 |
|---|---|

## 账户读取与报价（任何适配器通用）

- `NautilusStore(..., account_provider='native')` 使用适配器发布的 `AccountState`。钱包权益与账户日志共用币种分组和估值。策略端短暂缺价时用该合约上次实际观测到的有效价格重估，返回 `equity_price_stale=true`。日志和实时权益风控只采用当前有价格证据的权益。某合约从未取得有效价格时权益缺失。`cash` 仍是主币种原报的 `free`，`margin_init` 与 `margin_maint` 是该币种已报告的保证金之和。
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
