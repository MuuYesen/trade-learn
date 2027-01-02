# 更新日志 (Changelog)

本项目的所有重大变更都将记录在此文件中。

格式基于 [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)，
并且本项目遵循 [语义化版本 (Semantic Versioning)](https://semver.org/spec/v2.0.0.html)。

## [Unreleased]

- IBKR 仅在券商报告的单一币种 `NetLiquidation` 与原生总额一致时采用该权益。缺少或矛盾的证据时不发布新权益或收盘权益，也不把上一次权益的时钟当作新下单依据。

- 发布流水线在 Linux 轮子和门禁通过后先上 PyPI；Windows 与 macOS 轮子各自完成后补传。补传到 PyPI 只等首发成功和本平台门禁，不因 GitHub Release 失败而跳过。轮子构建下载失败会重试，发布流水线的 Linux 构建容器会带上同样的 pip 重试设置。改 tl-store 钉后必须重生成 `examples/live/guide-manifest.json`，CI 快速检查会执行 `scripts/export_guide_examples.py --check`。

## [0.7.1] - 2027-01-01

### Fixed
- 停止运行时先封存末段，再用短超时客户端按顺序发送未确认的段：连接和读取各不超过 3 秒，关闭 boto 自动重试。停止请求发出时一次性记下 15 秒绝对截止时间，普通在途请求返回后不重开这段预算；最多再超出一次请求的超时。正式 Monitor 连接按普通/排空阶段分别建客户端。正在发送的普通批次在停止后不再开始新请求，已发出的那一次等到它自己的超时返回；普通客户端读取超时不超过 10 秒。一次请求只调用一次。本进程已尝试但结果不确定的项留在本地，本次停机不重投；尚未真正调用 SQS 的项不算未知，预检取消后本次排空仍可发送。未确认的段下次启动续发。SQS 发送和收据 GET 都在真正发出网络请求前检查停止和截止时间。启动即停、SIGTERM 与正常结束走同一条收尾路径。
- 监控登记用 Sentinel 响应的 Date 校正本机时间后再检查 60 秒有效期并签名。本机慢几秒或快几十秒仍能登记；本机与平台相差超过 5 分钟时，提示“本机时间与平台相差 N 秒，请校准系统时间”；响应没有 Date 时，提示“平台响应没有时间，无法核对本机时间”。过期登记仍拒绝。
- 默认 CI 矩阵不装 nautilus 时，停机收尾用例改为直接读 Store 源码，不再导入 `tradelearn_runtime.store`。发送闭包补上 `sender.py` 及其导入的 `source_retry.py`、`recovery.py`、`publications.py`，读侧镜像能带上 `deadline_value` 等发送辅助函数。

## [0.7.0] - 2027-01-01

### 修复

- 实盘 `resampledata` 合成更高周期时，过了边界再等 1 秒（源周期不足 1 秒时等一个源周期）仍无新线才由时钟收盘；这段等待只覆盖网络迟到，所有源周期都适用。收盘后才到的源线按 backtrader `takelate` 处理，不改已发出的那根，同一时间标签不会触发两次 `next`；迟到条数记在诊断日志。迟到并入不会把已接受的源时间往回拨，重复的后续源线仍拒绝。实盘显式时区走配置合成路径时同样拒绝重复源线；历史配置合成仍按 backtrader 收下重复时间戳。clone 在等待原始主数据发出已收盘线时，迟到源线仍按 `takelate` 交给合成器，不会直接丢弃。历史回测合成结果不变。

### 升级必读(改名与行为对照,不留别名)

| 旧写法 | 新写法 |
|---|---|
| Lite `self.start_on_day(n)`(n 其实是 bar 序号) | `self.start_on_bar(n)`;按日期用 `Backtest(trade_start_date=...)`。调用旧名直接报错并提示新名 |
| 回测里 `cerebro.run(monitor=...)` 报 `remote monitor requires a Store-owned native driver` | 仅回测且没有实时数据源时忽略 `monitor`(`True`/`False`/`{...}` 都行),同一份脚本既能回测也能实盘;有 `is_live` 数据却没有 Store 时仍报原错 |
| 示例 `examples/research/index_enhance_lite_live.py`、`index_enhance_engine_live.py`(只转发,不做实盘) | 删除;用 `index_enhance_lite.py`、`index_enhance_engine.py` |
| 文档里 `from tradelearn.engine.stores import NautilusStore` | 文档与示例统一 `bt.stores.NautilusStore`(两个路径仍是同一个类,代码未删) |

### 改动

- 默认日志目录 `.tradelearn/nautilus` 收成一个常量 `leafquant_monitor.log.root.DEFAULT_STATE_DIR`,`NautilusStore` 与 `tradelearn logs` 共用。
- 文档:默认写本机日志以 `strategy-logs.md` 为准,删掉“普通策略默认不记录”与 `monitor=True` 的旧说法;点差在 Lite(比例)与 Engine(价格绝对值)的单位并排写清;`periods`(每年观测数)与 `timeframe`(bar 周期)用词区分。

### 接入

- 实盘接入只保留一种写法：`NautilusStore(adapter=..., account=..., demo=..., credentials=...)`。`demo` 必填。旧名（如 `practice`、cTrader 平铺的 `client_id`）启动即报错并写出新写法，不留别名。整段官方 `LiveNodeConfig` / `MT5StoreConfig` 仍可用，见[执行接入](docs/guides/live.md)进阶。
- 三个公开示例（MT5 / cTrader / IBKR）同一套代码，只换 `SYMBOL` 与 Store；IBKR 多一行 `cerebro.addcalendar("XNYS")`。示例不再带文件头说明。
- 自建适配器工厂写在脚本里时，发送监控必须写 `monitor={"source": ...}`，不再把来源记成 `__MAIN__`。
- [执行接入](docs/guides/live.md)写明：同一品种两个周期用 `resampledata` 从小周期合成，不能对同一品种 `getdata` 两次。
- `[tl-store]` extra 钉已发行的 `tl-store==0.2.10`。

### 数据层（破坏性）

- Sharadar `members_on` 先校验 `as_of` 再请求 SP500 表；非法日期不再先联网。
- 入口改为 `data_provider("<数据源名>")`；`market_data_provider` / `reference_data_provider` / `security_daily` / `resolve_symbol` / `search_symbols` / `stocksearch` 删除，调用即报错并写出新名。
- 各源 `history_ohlc` 等同签名；`adjust` 取值 `none/split/dividend/pre/post`，默认 `none`。Sharadar 必须显式 `adjust="split"` 或 `"dividend"`（分别等于 0.6.x 的 `none`/`post`，数值不变）。
- TradingView `history_window` / `resolve` 的默认复权由 0.6.x 的 `splits` 改为 `none`：不传 `adjust` 得到未复权价，不再静默拆股复权。需要拆股复权时显式写 `adjust="split"`。
- 经 `client_factory` 注入旧 tvDatafeed 客户端时，`history_ohlc(..., adjust="split"|"dividend")` 直接报错，不再丢掉复权请求并把结果标成 `none`。
- `normalize_bars` 是底层函数，默认仍为 `adjust="pre"`，与各 Provider 默认 `"none"` 不同。
- Sentinel：`files(day)` 与 `RestrictedQuery` 接受 `YYYYMMDD`、`YYYY-MM-DD`、`date`；签名客户端连接过期自动重连一次，委托连接不重连。
- `docs/guides/data.md`：改为 `data_provider`、支持矩阵、构造参数表与新 `adjust` 词表；Sharadar 示例必须显式写 `adjust`。

### 文档

- README（中/英/日/zh）与 quickstart 不再写死版本号与 `tl-store` 版本（徽章改为 PyPI 动态徽章，安装命令不加 `==`）；新增测试 `tests/test_docs_versions.py` 防再过期。
- `docs/guides/query-api.md`：单次上限 3 秒、超时 HTTP 504 `QUERY_TIMEOUT`；`describe()["metrics"]["bindings"]` 的新形状（`name`/`strategy_id`/`metric_strategy`）与 `metrics()` 完整示例（`strategy` 标签 = `metric_strategy`，原生 ID 在 `business_strategy_id`）；`logs()` 行；SQL 示例补 `generation`；`records` 的关键字参数；`views()` 返回键；导航标签。
- `docs/guides/data.md`：复权取值词表（各家 `none` 的实际含义）与频率写法说明。

## [0.6.1] - 2027-01-01

### 修复:币安/Bybit/OKX 合约账户权益漏计浮动盈亏

- 加密合约账户的账户快照与收盘权益,此前只取钱包余额,**少算了持仓的浮动盈亏**。现在权益 = 钱包余额 + 该币种已定价的合约浮盈亏(现货库存已在钱包余额里,不重复加)。
- 钱包模式按**结算币种分组**:账户快照新增扩展键 `ext.account_by_currency`,每个币种保留钱包余额、该币种合约浮盈亏和权益;缺价只影响其结算币种,不再拖垮整份快照。
- 有合约持仓时,主组取既是报价基准币种又是持仓结算币种的币种;多资产现金钱包无法确定唯一计价币种时**不写主权益**(宁缺不错),并保持现金钱包的下单基数币种不变。
- 适配器描述(`official/bybit.json` 等)登记钱包分组所需的字段;描述符 schema 相应扩充。

### 升级顺序(**必读**)

- **先升级平台一侧**:日志解码器及消费者(Monitor、Batcher 等)必须先升到能解码 `account_by_currency` 的版本,**再**让策略使用 0.6.1。旧解码器会拒收带新扩展键的账户快照。
- 本地只写日志(`tradelearn logs`)不受影响。

### 验证说明

- 单元与日志格式用例已覆盖多币种分组、缺价、多资产钱包等情形。
- **尚未在真实交易所验证**:币安 USD-M 测试网、Bybit 测试网、OKX 模拟盘的实盘对账需要账户持有人的测试密钥,验收步骤见 `docs/guides/wallet-equity-testnet.md`。在完成该对账前,请在正式资金账户上先以观察方式核对权益。


## [0.6.0] - 2027-01-01

### 升级必读(删除了接口,有破坏性改动)

| 旧写法 | 新写法 |
|---|---|
| `tradelearn.query` | `tradelearn.sentinel`(不留别名) |
| `tradelearn.strategy_logging.{tradelearn,nautilustrader}.TradeLogStrategy` | `leafquant_monitor.tradelearn` / `leafquant_monitor.strategy` |
| `tradelearn.integrations.search.grid_search` | `cerebro.optstrategy` / `Backtest.optimize` / `tradelearn.optimize` |
| `from tradelearn.data import <某个 Provider 类>` | `market_data_provider("ssga"\|"tdx"\|"tradingview")` / `reference_data_provider("US"\|"CN")`;需要构造参数时从子模块导入 |
| `SharadarProvider(api_key=...)` | `SharadarProvider(token=...)` |
| 策略类上的 `monitor_*` 属性 | `cerebro.run(monitor={...})`(直连 Nautilus 用 `MonitorSettings(declarations=...)`);类上仍写会报错 |
| `monitor={calendar, strategy_id, market, trading_calendar}` | 日历取 `cerebro.addcalendar()`/数据源;时区、市场、交易日类型自动得出;策略 ID 取类名 |
| `LEAFQUANT_MONITOR_CONFIG`、`LEAFQUANT_MONITOR_SEND_INTERVAL_SECONDS` | 删除 |

升级前请核对:

- 股票、期货、期权策略发送监控但没写日历:**启动即报错**,加 `cerebro.addcalendar("XNYS")` 之类。只写本机日志不受影响。
- 用 `monitor={"strategy_id": ...}` 手写 ID 的:启动即报错(不会静默换 ID)。
- 只在 `StrategyConfig` 里写了 `strategy_id` 的:框架 ID 和状态目录不变,但**平台上的策略 ID 变成类名,会被当成新策略**。
- 日志的 `source` 改按适配器客户端模块识别(IBKR 等官方适配器结果不变);自建适配器请写 `monitor={"source": ...}`,否则取包名大写。

#### 接入参数精简(**接口变更**)
- 监控设置只有 `cerebro.run(monitor={...})` 一处(直连 Nautilus 用 `MonitorSettings(declarations=...)`)。删除:策略类 `monitor_*` 属性(写了定义类时报错)、`monitor={calendar|strategy_id|market|trading_calendar}`、`LEAFQUANT_MONITOR_CONFIG`、`LEAFQUANT_MONITOR_SEND_INTERVAL_SECONDS`。
- 日历取 `cerebro.addcalendar()`/数据源;时区、市场、交易日类型自动得出;来源按适配器识别;策略 ID 自动取类名。
- 升级注意:只在 `StrategyConfig` 写了 `strategy_id`(没写 `monitor={"strategy_id": ...}`)的策略,框架 ID 与状态目录不变,但平台 ID 从该值变为类名,平台上按新策略处理。自建适配器请写 `monitor={"source": ...}`,否则来源取包名大写。

#### 接入
- 非 ASCII 类名(如中文)不再启动崩溃:默认策略 ID 自动取 `S-<类名短哈希>`,原类名作 `display_name`;英文类名的 ID 不变。
- 策略 ID 一律自动取类名,公开示例与指南不再写 `strategy_id`/`trader_id`;同类重名限制改为按账户(提示改类名)。只带 `oms_type` 等设置、没有 ID 的 `StrategyConfig` 同样按类名生成 ID。
- 有交易所日历的策略,`run_start` 默认写 `log_lead_seconds=-300`、`log_tail_seconds=0`(开盘后 5 分钟起到收盘应有日志,平台据此对停跑告警;原来没写这两项的策略没有任何告警)。只在盘中某一段运行的策略要自己写这两项。
- 程序自己结束运行(调用 `store.stop()` 正常返回)时,日志写一条 `lifecycle` `phase=stopped reason=finished`;收到 SIGINT/SIGTERM、异常退出、被杀都不写。平台据此区分“按计划跑完”与“意外停了”。
- 示例与指南:股票/期货用 `cerebro.addcalendar(...)` 写日历,`monitor={...}` 只写凭据(`display_name` 可选),不再教类属性写法。无日历时 `timezone` 为 UTC,可在 `monitor={...}` 覆盖。


- 监控账户快照：声明了交易日历的策略，午休按非交易时段处理（持仓标记价取最新成交价而非中间价），与 Monitor 读侧一致。无午休的市场（美股、24x7）不变。

#### 单一接口

- **One way to do one thing** (breaking; old form -> new form):
  - `tradelearn.query` -> `tradelearn.sentinel` (the platform query client; no alias is kept).
  - `tradelearn.strategy_logging.{tradelearn,nautilustrader}.TradeLogStrategy` -> `leafquant_monitor.tradelearn` / `leafquant_monitor.strategy` (`strategy_logging.order_replacement` stays).
  - `tradelearn.integrations.search.grid_search` removed: use `cerebro.optstrategy`, `Backtest.optimize` or `tradelearn.optimize`.
  - Provider classes are no longer exported by `tradelearn.data`: use `market_data_provider("ssga"|"tdx"|"tradingview")` / `reference_data_provider("US"|"CN")`.
  - `SharadarProvider(api_key=...)` -> `token=...`, the same name as Tushare.
  - Spread units (unchanged): Engine `broker.setspread(points=)` is in price units; Lite `Backtest(spread=)` is a fraction of price.

#### Fixed
- Log viewer 已用: records that carry the broker facts show the initial margin (`used_margin`, shared with the Monitor); older records are unchanged.
- 日志发送登记(monitor binding)与 `tradelearn.query` 连接不再受本机时钟偏差影响(原来偏差超过 60 秒时平台 403,发送登记会当成永久拒绝、策略起不来):有效期与 STS 签名时间都取平台时间(响应 `Date` 头),虚拟机时钟漂移不会再让登记被本机拒绝;本机校验拒绝时单独提示是哪一项(含时钟偏差秒数)并最长 30 秒重试一次,不再一律报 `binding_unavailable`。

#### Changed
- `annual_risk`：日收益样本不足 `MIN_ANNUAL_SAMPLES`（20）时，年化波动与夏普/索提诺/卡玛一律不给值（原因码 `insufficient_annualization_samples`）。

#### Removed
- **接口变更（破坏性）**：`qualified_return_day` 删除 `daily_observation` 参数——进入累计链的已收盘日一律是年化指标与日统计的样本。

#### Changed
- **接口变更**：市场与交易时段由策略声明,不再由适配器决定。官方适配器描述删除 `calendar` 与 `run_state_policy.calendar/open_grace_s/close_grace_s`(只留 `mode`、`timeout_s`);`run_start.market` 放开为任意大写短代码。

#### Added
- `run_start` 新增 `log_lead_seconds`、`log_tail_seconds`(`run(monitor={...})` 声明,与交易所日历一起决定何时应有日志);`instruments[]` 不带每手数:Nautilus 2.0.0rc7 的 IB 适配器对所有股票报 `lot_size=100`,是假值。
- 收盘记录 `session_close.account` 带 `accrued_interest`、`cash_balance`（与账户快照同键同规则；此前收盘记录没有这两项，收盘日的现金与利息停在盘中最后一条快照）。
- 账户快照 `ext.account.accrued_interest`：已计未入账利息（账户币种）。取适配器描述 `account_info.accrued_interest` 指明的 `AccountState.info` 键（IBKR `AccruedCash`），缺该键或非数值时不写。
- 账户快照 `ext.account.cash_balance`：券商原样现金余额（`account_info.cash_balance`，IBKR `TotalCashValue`），只记录不参与计算。结余或持仓出现一种以上币种时 `accrued_interest`/`cash_balance` 都不写（原来会取到最后一个币种的值），记诊断 `account_info_multi_currency`。
- `tradelearn.metrics` 账户与区间指标（仅标准库，Decimal/float 同进同出，分母无效为 `None`）：`rate_bps`、`gross_leverage`、`traded_notional_ratio`、`one_way_turnover`、`drawdown_episodes`、`monthly_returns`、`concentration`，供平台与报告共用。
- 账户快照每个持仓带 `ext.positions[*].unrealized_pnl`：与同条 `mark_price` 同一标记价算出（`Position.unrealized_pnl`），无标记价或币种与估值不同则不写；与其他行情推算字段一样不单独触发写快照。
- `log_rebalance(..., targets=)`：`rebalance_batch` 的 `started` 可带 `targets`（标的 → 计划权重，取自当次计划原值、不重算），读方据此得到真实的目标权重（此前只有目标股数，复盘只能由股数反算，目标必然等于实际）。可选字段，旧日志不受影响。

#### Removed
- **接口变更（破坏性）**：删除策略类属性 `monitor_long_only_targets` 与 `run_start.long_only_targets`（0.5.7 引入，平台已不读取），写入侧不留别名（策略里设置了该属性的删掉即可）。读取侧把它列为已退役字段（`format.json: retired_fields`）：旧版 TradeLearn 写出的带该键日志照常完整解码，该键忽略。

#### Changed
- 订单记录按时间清理,不按条数:订单参考价、成交身份、恢复索引在订单最后一条记录 3 天后丢弃(`MonitorSettings.history_retention_seconds`,原 30 天),未了结订单不丢。删除 `max_event_history` 及所有「超条数报错/拒启」(**接口变更**);持仓账本另存(`books.json`),旧成交清掉后重启仍准确。
- 升级说明:监控配置文件里的 `max_event_history` 必须删掉(带着会拒绝启动并说明);**回滚到旧版本只在空仓、无挂单时做**(旧版读不到 `books.json`,会从剩余记录重建持仓账本);已了结订单的 `cancel` 照常忽略;已记过账的成交在记录清掉后又被上报时只记警告、不再记账(每笔已入账成交的身份长期留在 `trade-marks.sqlite`;3 天后才来的作废也能从账本扣回)。
- 实盘 broker 的订单历史同一条规则:了结满 3 天的订单从内存清掉(`get_orders_history` 实盘只含近 3 天;未了结、父子/OCO 组内仍有未了结、开出或最后改动仍持有仓位的订单保留;回测保留全部),broker 落盘历史保留期由 30 天改 3 天。
- 同一 `client_oid` 永久不可重复下单(查下单意图库,重启后仍有效);已清订单的迟到事件记告警后忽略。开仓单保留到该仓位报告平仓为止(只保开仓单,不含之后加减仓的单);`replacement_order` 传已清掉的旧订单号会报「requires retained intent」,请传订单对象或在 3 天内替换。
- `NautilusStore` 默认打开 Nautilus 缓存清理:每 15 分钟清掉了结满 60 分钟的订单、持仓和账户事件;节点配置里显式给的值优先。
- 报告的回撤表与月度表改由 `drawdown_episodes`、`monthly_returns` 生成（数值不变），删除 `report.analytics` 的 `top_drawdowns`、`monthly_returns_matrix`；换手图改名「Daily Traded Notional / Equity」（数值不变，它是双边成交额/权益，不是单边换手率）。

#### Fixed
- Sharadar 复权日线（`adjust="post"`）改为各价格 = `closeadj × (价格/close)`：此前 `high×比值` 与 `close=closeadj` 末位舍入不一致时 `close>high`，整个标的报 `Bars OHLC invariant failed`。
- 账户快照的指纹不再含由行情推算的字段（`ext.account.balance`、`ext.account.unrealized_pnl`、`ext.positions[*].mark_price`）：行情微动不再让静止账户每个监控 tick 写一条快照；真实账户（AccountState）、持仓数量、挂单、开仓价估值变化仍立即写，60 秒心跳照旧（写最新的标记价）。
- 收盘记录缺基准时，日线基准请求按 30/60/120/300/600 秒早期重试（此前下一次在 30 分钟后，进程在此之前停掉就整天没有基准）；重启恢复未完成的收盘修订时立即请求，不再等 30 分钟。
- 交易时段外（按声明的交易所日历）持仓标记价与未实现盈亏优先取最新成交价，不再用盘后很宽的买卖中间价。
- 重启后首次卖出的已实现盈亏不再是 unknown：节点启动时用缓存里每个已开仓位的累计 `realized_pnl` 作 fill_detail 基线（`FillDetailDeriver.seed`，实时仓位事件优先于种子）。
- 认领对账持仓（`external_order_instrument_ids`）后，对账补造或重放的成交不再写成新成交：`TradeLogger.keeps_reconciled_fill`——已记录过的执行（品种+客户单号+trade_id）与本次运行从未见过的订单所补造的对账成交不写成交记录、也不写 fill_detail；停机期间漏掉的、属于本策略自己订单的真实成交照常记录。
- `risk_check` 记录带 `instrument_id`（多标的下可区分是哪一单的检查）；`rebalance_batch` 记录带信封时间戳 `ts`。

#### Fixed
- `account_snapshot` 不再因部分成交的未平订单丢失：`OrderStatusReport.to_dict` 在订单带 `avg_px` 时返回 Decimal，JSON 序列化失败使该时刻整条快照被丢弃（IBKR 首单日成交期间 8 次）；订单/持仓报告现经 `public_value`（Decimal 写成文本，与同报告其它价格一致）。监控 tick 的失败日志补上操作名（`account_snapshot`、`query_account`、`cancel_monitor_timer`），不再是 `operation=None`。


#### Removed
- **接口变更（破坏性）**：删除 Riskfolio-Lib 依赖及 `tradelearn.research.RiskfolioWeight`、`RiskfolioOptimizer`（含 `tradelearn.research.portfolio` 同名入口），不留别名。迁移：`research.RiskfolioWeight(gross=g)` → `research.MinVarianceWeight(gross=g)`（`Allocator.build(scores, returns=…)` 用法不变，仍是只做多、历史协方差的最小方差，拒绝 `previous_weights`）；直接调用优化器 → `tradelearn.portfolio.min_variance_weights(returns)`，需要 alpha/基准/约束时用 `tradelearn.portfolio.optimize_portfolio`（最小方差即其 `alpha=None, benchmark=None` 的特例）。`RiskfolioOptimizer(model=..., rm=...)` 的其他风险度量/目标（Sharpe、CVaR 等）不再提供。
- `research`/`ci` extra 去掉 `Riskfolio-Lib`，改为直接依赖 `cvxpy>=1.6`、`clarabel>=0.10`；`tradelearn doctor` 组件检查同步。

#### Added
- `tradelearn.portfolio.optimize_portfolio`（均值-方差指数增强优化器，约束含跟踪误差、个股/行业/风格带、持股数上限）与 `alpha_from_scores`；`tradelearn.factor.add_statistical_factors`（残差 PCA 统计因子）、`add_alpha_factor`（alpha 分数作附加风险因子）。见 `docs/guides/factor.md#portfolio-optimizer`。
- 停机/不下单原因由 TradeLearn 统一写入交易日志（只用现有记录类型，格式不变）：`NautilusStore.run` 任何未捕获异常（节点起不来、恢复失败、取钥/连接失败等）写一条 `exception`（`operation`、`category`、`reason_code`、人话 `reason`、`detail`/`attempts`/`elapsed_s` 等关键参数，不含凭据）并写 `lifecycle` `stopped`（reason=reason_code）；run 开始前就失败时用同一本地日志目录补写。`NautilusStore.stop(reason=…)` 写 `lifecycle` `stop`。运行之外（取钥、自检、重试上限退出）用 `leafquant_monitor.run_events.record_run_event(settings, operation, error, **facts)`；`record_stop(logger, error)` 供运行内使用。均不抛出，不改变原异常。`cerebro.run` 开始前的配置类异常（含重复身份、被拒绝的监控选项）同入口写入；`monitor=False` 不写。

#### Added
- `account_snapshot` 的每个持仓带 `ext.positions[*].mark_price`（节点缓存的最新 mid，无则 last；无价则不写，不新增请求，格式里本就有该键）。
- 下单时框架自动绑定提交触及价作订单参考价（买取卖一、卖取买一，取节点缓存最新报价，source_ts_ns 用报价自身 ts_event，source_reference=strategy_consumed_quote_at_submit）：多标的/调仓执行路径不再因没人绑定而滑点恒为空；策略已显式绑定的不覆盖；缓存无报价或品种事实不全则不写。

## [0.5.9] - 2026-12-25

`[tl-store]` extra 钉到 `tl-store==0.2.8`（描述符删除 `own_business_days`/`detail_views`/`equity_returns`）。以下为本版内容：


#### Removed
- 7.3 删除无人读取的登记声明 `run_start.daily_report_at`（类属性 `monitor_daily_report_at`，格式与解码校验一并删）。（`monitor_timing_*` 与 `run_start.timing_profile` 另由 tl-strategy-id 分支删除。）
- 7.4 删除 `run_start.default_purpose`（类属性 `monitor_default_purpose`，格式、枚举与解码校验一并删）：框架按下单接口给每笔订单标用途（`order_intent.purpose`），不再需要登记兜底。

#### Added
- 7.1 `cerebro.run(monitor={...})` 增加 `display_name`、`timezone`、`market`、`trading_calendar` 4 个登记声明键（语义同 `TradeLogStrategy` 的 `monitor_*` 类属性，运行前即校验）：按公开示例写的 `bt.Strategy` 现在也能被自动登记。

#### Documentation
- 7.7 用户文档按现状补全：`docs/guides/strategy-logs.md` 补 `TradeLogStrategy` 类属性表与两个环境变量（`LEAFQUANT_MONITOR_CONFIG`、`LEAFQUANT_MONITOR_SEND_INTERVAL_SECONDS`）；`docs/guides/live.md` 去掉 0.3.2 头部、“待实现”与各候选/未发行段落；接入指南字段说明改由 `examples/live/examples.json` 的 `notes` 经 `guide-manifest.json` 提供（Sentinel 不再写死）。

#### Changed
- 7.2 日志来源默认值取 Store 所用适配器描述符的 `source`（新增 `leafquant_monitor.adapters.find_by_account_id`，按 `account_id_template` 字面前缀匹配）：IBKR 账户 `IB-…` 现得到 `IBKR`，不再是 `IB`；没有描述符的账户必须在 `cerebro.run(monitor={'source': ...})` 里声明来源，不再由账户号文本猜测。

#### Changed
- 未配置策略 ID 时默认取策略类名（删除常量 `TL-001`）；框架策略 ID 为 `<类名>-001`。同一机器同类名第二份未写 ID 的实例启动即报错“同类多实例请设置策略 ID”。显式配置优先；改类名等于新策略。
- `cerebro.run(monitor={...})` 增加 `decision_interval_ns`、`expected_order_interval_seconds`（后者写入 `run_start` 顶层，也可用类属性 `monitor_expected_order_interval_seconds`）。`market` 本就不必填，保持。

- 发送凭据按客户发：`cerebro.run(monitor={...})` 只接受 `credentials`，**删除 `endpoint`（队列地址）配置项**，传入即报错。握手 scope 改为 `{audience, strategy_id}`（strategy_id=本次解析出的平台策略 ID，含类名默认），队列地址、receipt_origin、archive_binding_id 由平台在握手中返回。平台以 HTTP 403 拒绝（重名/非本客户/凭据无效/同客户另一新策略未确认）时启动即抛 `MonitorBindingRefused`，提示“同类多实例请设置策略 ID”；503/超时仍保留本地日志并后台重试。
- SQS `SendMessage` 被拒（`AccessDenied`）时：只记一条清楚错误“发送被拒：凭据无效或已停用，请到 Sentinel 接入指南重新获取”（状态变化才记，不刷屏），健康状态 `send_denied`，重试降频（60s 起翻倍至 10min），本地日志与策略不受影响；与握手 403（`MonitorBindingRefused`，启动即抛）分开。


#### Removed
- 适配器描述 `review_capabilities` 删除 `own_business_days`、`detail_views`、`equity_returns` 三项（Batcher 已不读；保留 `fill_realized`）。
- `run_start.timing_profile`、类属性 `monitor_timing_origin` / `monitor_timing_cutover_ns`、`declared_timing_profile`（无读取方；`order_intent.timing_origin` 保留）。

### [0.5.8] - 2026-12-24

#### Fixed
- tl-store 适配器描述的入口点值改为合法对象引用 `tl_store.descriptors:<name>`（读取时按 `tl_store/descriptors/<name>.json` 定位，仍不导入适配器包）：旧值是文件路径，装有 importlib_metadata ≥ 8（如 mlflow 依赖）的环境里构造 EntryPoint 即抛 `ValueError: Invalid object reference`，使整个进程的 `entry_points()` 调用失败。配套 tl-store 0.2.6，extra 依赖钉 `tl-store==0.2.6`。

#### Changed
- 适配器描述新增必填 `display_name`（cTrader / MT5 / IBKR / Bybit / QMT），缺则描述校验报错，供看板与通知读取显示名。
- 适配器描述 `credential_schema[].delivery` 增加取值 `env`（按 key 名注入环境变量）；bybit 的 key 改为 `BYBIT_API_KEY` / `BYBIT_API_SECRET`，`file_key` 保持 null。
- qmt 描述 `preserved_history` 增加 `currency`（`CNY`），schema 同步。


#### Removed
- 删除遗留的 `leafquant_monitor/codec.py`（`leafquant_account_info_encoding_v1`）：v0.3.x 起无导入、无生产使用；`source_inventory` 与测试同步。

### [0.5.7] - 2026-12-23

- 适配器能力描述（券商通用化的唯一源头）：`leafquant_monitor.adapters`（`registry()`、`describe(name)`、`find_by_source`、`find_by_venue`、`validate`、`export`，命令行 `python -m leafquant_monitor.adapters`），schema 为 `descriptor.schema.json`；官方适配器描述在 `adapters/official/*.json`，tl-store 适配器经入口点组 `tradelearn.adapter_descriptors` 暴露；可选 `infra.terminal_build_label`。描述数据随 wheel 发布，并由安装后的 wheel 冒烟检查。
- 描述的发现方式：tl-store 适配器的描述是数据文件（`tl_store/descriptors/*.json`，入口点值=`tl_store.descriptors:<name>` 引用，文件按引用定位），读取时不导入适配器包；读侧镜像不装适配器时，用 `python -m leafquant_monitor.adapters --export-extra <目录>` 把已装的非官方描述导出到包内 `adapters/extra/`，闭包（`source_inventory`）随之带上；闭包测试静态检查所有相对导入（含惰性导入）都在闭包内，并在只含闭包文件的包里解码一条 run_start、读适配器注册表。
- 适配器之上不再出现券商名：`source_file_contract` 的来源格式由描述注册表生成，native-time anchor 的 `source_schema` 由 `ctrader-market-tape-opened.v1` 改名为 `market-tape-opened.v1`（无别名），脚本改读 `examples/live/examples.json`，测试与文案改用中性名；MT5 休市拒单的中文文案改由适配器归一化的 `MARKET_CLOSED` 原因类渲染（删除 `MT5_RETCODE_ZH`）。
- `format.json` 增 `retired_kinds`（`order_margin` 至 2027-01-31）：解码器遇到退役种类的行时跳过并计入 `Decoder.retired`，不报错、不返回记录。
- 账户轮询由适配器描述决定：描述新增必填 `account_updates`（`push` 官方适配器自己推送、从不查询；`poll` 要每个账户查询周期问一次，MT5、cTrader），`MonitorSettings.account_poll` 显式设置仍优先；删除“启动 60 秒宽限内见过账户状态就判为推送型、之后永不再查”的自动检测器（它把 MT5 误判，安静期 `ts_event` 停住）及 `account_push_grace_seconds`。
- `tradelearn.metrics.daily_win_rate(daily_returns)`：日收益序列的日胜率，上涨日/(上涨日+下跌日)，零收益日与缺失不进分母，全无变动返回 `None`；与回转胜率 `win_rate_from_counts` 并存。
- `instruments.quantity_unit`：基础币等于报价币时不写（IC MT5 的 BTCUSD CFD 终端给 USD/USD，0.5.6 误写成 USD）；MT5 的数量是基础资产量（手数×合约量），XAUUSD 为 XAU、EURUSD 为 EUR。
- 新记录 `market_quote`：策略提交订单时，若 Nautilus cache 里有该品种最新 QuoteTick，就写一条（`client_order_id`、`instrument_id`、`quote_source=strategy_consumed_bbo_at_submit`、`bid_price`、`ask_price`、`ts_event_ns`，约 230 字节），三家适配器同一路径；cache 里没有报价则不写不猜。
- `run_start` 增可选 `long_only_targets`（布尔，策略类属性 `monitor_long_only_targets` 声明，缺失不写）。
- 删除已无调用的 v1 `framework_snapshot`/`native_info_value`；`leafquant_monitor/codec.py` 暂留（lq-trading 仍引用）。
- `[tl-store]` extra 精确钉 `tl-store==0.2.5`（描述入口点、MT5 `infra` 标签；cTrader 账户值改读标准余额，`AccountState.info` 不再放适配器私有载荷）。

### [0.5.6] - 2026-12-23

- `leafquant_monitor.backtest_summary.read_summary(content: bytes)`：回测摘要的唯一整文件校验（`Decoder` 逐行解码；1 个 `run_start`（`run_type=backtest`）+ 区间内日历的每个交易日各一条 `session_close`（收盘时间等于日历的 `session_close`）+ `lifecycle` closed/completed；最多 366 日/368 条/256 KiB），返回 `source`/`strategy_id`/`account_id` 供平台与受信绑定比对；`write()` 写前用同一函数自检，缺交易日或收盘时间不对的文件不会写出。
- `run_start.instruments` 增 `quantity_unit`：取自 Nautilus 品种标准字段（股票 `shares`、期货/期权 `contracts`、有 `base_currency` 的外汇/加密/CFD 为币种代码，如 BTCUSD CFD 为 `BTC`），推不出则不写。
- `[tl-store]` extra 精确钉 `tl-store==0.2.4`（0.2.3：去掉 `daily_settlement` 扩展，MT5 只发标准 `AccountState`；0.2.4：MT5 history 模式改为适配器启动参数 `history_mode`，休市拒单原因归一化为 `MARKET_CLOSED`）。

### [0.5.5] - 2026-12-23

- 日志：所有适配器（官方 IB、tl-store MT5/cTrader）走同一条标准路径，不再有适配器私有来源：
  - `fill_detail` 由 TL 从 Nautilus 标准事件通用写（`OrderFilled.commission` + 持仓事件累计 `realized_pnl` 的增量；开仓 `not_applicable`，平仓 `complete`，反手/对账补入/无基线为 `unknown`；标准事件没有的 swap 不写）。
  - `account_snapshot`/`session_close`：持仓、估值与曝险取节点缓存（`数量×avg_px_open×乘数`，`method=open_price`），`ext.account` 取标准余额；`unrealized_pnl` 与现金 `balance` 由缓存标记价推导，无标记价则不写。适配器私有的 `account_facts` 路径与 `AccountState.info`（cTrader 资金/执行证据等）不再进入日志。
  - 删除未写入过的 `broker_daily` 与无标准来源的 `order_margin` 两个 kind，以及 MT5 专有的 deal-coverage 样例；券商侧出入金/隔夜利息在 rc7 标准接口下不可达，记为已知缺口。
- `run_start` 登记字段：`display_name`/`timezone`/`market`/`default_purpose`/`trading_calendar`/`daily_report_at`/`decision_interval_ns`（策略类属性声明），`instruments` 的 `multiplier`/`is_inverse` 在首单之前写入。
- 回测摘要：`leafquant_monitor.backtest_summary.write` 一个 run 一份封口文件（anchor `backtest-summary.v1`，全部 chunk `archive_only`，≤256KiB，最多 366 日），`run_start` 增 `run_type`/`history_start`/`history_end`/`bar_interval_ns`。
- `NautilusBroker.close_history_spill()`：关停时刷新并关闭终态订单历史。
- 对齐 backtrader 1.9.78.123 的六项回测行为：修正 exact 模式下 StopLimit 盘中触发的成交价，暂存 `transmit=False` 订单，括号子单到期时撤销同组订单，恢复 `stdstats=True` 的三类默认观察器，为省略 `price` 的条件单使用下单时的参考价，并修复普通订单收到 `plimit` 时的异常。
- 新增 backtrader 兼容性清单测试（`tests/unit/engine/test_bt_compat_matrix.py`，清单在 `bt_compat_matrix.py`）：对官方 backtrader 的 `Order.ExecTypes`、有效期常量、`Cerebro` 参数、`Strategy` 下单/目标/括号单参数、`BackBroker` 公开方法逐项自省，每项必须是「对照测试 / 调用即报错 / 不适用」之一，官方多出的项会使测试失败；`docs/guides/engine.md` 的「BT 兼容性清单」由同一份清单生成。
- `engine.Cerebro().broker` 上未实现的 BackBroker 方法（`set_slippage_*`、`set_filler`、`set_coo`、`set_shortcash`、`set_checksubmit`、`set_eosbar`、`set_int2pnl`、`set_fund_history`、`add_order_history`、`get_leverage`、`get_value_lever`）改为抛 `NotImplementedError` 并说明替代做法，不再是裸 `AttributeError`。
- StopTrail/StopTrailLimit 缺 `trailamount`/`trailpercent` 时下单即抛 `ValueError`；此前订单被接受后永远不会成交。
- `buy/sell/close` 的未知附加关键字保存到 `order.info`（与 backtrader 一致），broker 接受的原生下单控制项继续用于提交。
- `buy_bracket/sell_bracket` 的 `oargs` 里再给 `valid`/`trailamount`/`trailpercent` 时覆盖同名参数（与 backtrader 一致），此前抛 `TypeError`。
- PR 的 CI 测试矩阵精简为 Ubuntu Python 3.11–3.14、macOS 和 Windows Python 3.13（6 个组合）；push 到 master、publish/**、release/** 仍跑全部 12 个组合，手动运行 CI 时可用 `full: true` 跑全部 12 个组合。
- 仅修改 `docs/**` 或 Markdown 文件的 PR 跳过矩阵测试、一致性测试、oracle-readiness 和 official NA 边界检查。仓库根目录的 `README*.md` 和 `CHANGELOG.md` 仍触发普通 PR 的 6 格检查。

### [0.5.4] - 2026-12-23

- `[tl-store]` extra 精确钉 `tl-store==0.2.2`。
- 修复：`SegmentSender.send_once` 遇到一个有问题的封口段不再整体抛错、挡住后面所有段；坏段原地保留、每轮重试、逐段记一次日志并以 `segment_capture_failed` 进入发送器健康状态。
- 修复：v2 重启恢复重新核对 `framework_strategy_id`/`framework_account_id`，换了底层账户/策略映射不会把旧成交修订接到新账户。
- 渲染：休市拒单等原因由渲染层统一显示中文（`MARKET_CLOSED`、MT5 返回码 10018 → “市场休市”，`reason_class` → 涨停/跌停/停牌/价格带限制/其他），Ledger/Sentinel/Review 共用。
- `run_start.timing_profile`（`origin`、`cutover_ns`）：策略类属性 `monitor_timing_origin`/`monitor_timing_cutover_ns` 声明执行时钟，平台由日志派生计时配置。
- 发布流程简化：tag 流水线自己跑门禁（Linux CPython 3.13 完整测试、构建 wheel 后安装冒烟、official NA 边界），不再要求 master push CI 全绿；CI 测试并行（`pytest -n auto`）。
- 测试：被强杀/秒退的 run、被占用状态目录的第二个写入者的回归测试；日志测试迁移。

### [0.5.3] - 2026-12-22

- 新增 Close 订单类型（`exectype=Order.Close`）：提交后在下一根有效 K 线的收盘价成交，与 backtrader 一致，不受 `trade_on_close` 影响。此前 Close 被静默当作市价单在下一根开盘成交。
- 未实现的订单类型（如 `Historical`）改为下单时抛出 `NotImplementedError`，不再静默降级为市价单。
- 修复：收盘基准请求的窗口结束时间不再晚于当前时间（收盘日为今天或昨天时 Nautilus 抛出 `end was > now`，且异常发生在 `session_close` 写出之前，声明了基准的策略一条 `session_close` 都不写）。
- `order_intent` 记录写入 `purpose`、`target`、`pre_position`（`{quantity, side}`）及 `details.target_position`/`parent_order`/`replaces`；此前新日志格式迁移后这些用途字段丢失。
- 直接实例化 `ExecutionHost` 并传入 `monitor` 时给出明确的 `TypeError`（需通过 `cerebro.run(monitor=...)` 启用日志），不再是原生 `Strategy.__init__` 的不透明错误。
- 日志管线降级计数与静默异常 lint（`scripts/check_silent_exceptions.py`）。
- `scripts/finalize_wheel.py` 增加 `extend` 钩子，tl-store 复用同一份实现。
- 发布流程简化：tag 流水线自己跑门禁（Linux CPython 3.13 的完整测试、构建 wheel 后的安装冒烟、official NA 边界），不再要求该提交在 master 上的 push CI 全绿；完整平台矩阵留在 PR 与每晚；测试并行（`pytest -n auto`）。
- 测试：TradingView 硬截止用例不再用 0.2 秒墙钟上限（CI 抖动导致偶发失败）。

### [0.5.2] - 2026-12-20

- 新交易日志格式：以 Nautilus 事件为准的 JSONL（无版本字段），新增 `tradelearn logs`、一致性检查、`rebalance_batch` 记录与 `log_rebalance`/`log_lifecycle`；实盘默认写本机日志（`monitor=False` 关闭，`monitor={...}` 发送）。
- 监控注册握手失败改为后台退避重试，成功后从本地断点补发；重试期间本地日志有 95% 硬上限并记录诊断。
- `NautilusStore(account_provider='native')` 用 AccountState 做通用账户投影；账户查询判定推送型/轮询型；新增 `broker.now_ns`/`quote_executable`/`getpositions`/`getquote`/`account_clock`。
- 可复现构建：`scripts/finalize_wheel.py` 支持 `SOURCE_DATE_EPOCH`（固定成员时间和 SBOM 序列号/时间）。

- 新增 `tradelearn.query.QueryClient`：用查询密钥按 `leafquant.sts.v1` 签名连接 LeafQuant 查询接口（`connect` / `describe` / `sql` / `records` / `files` / `download` / `metrics`），只读；签名复用 `leafquant_monitor` 既有的 STS 证明实现，无新依赖。文档见 `docs/guides/query-api.md`。
- 新增 `tradelearn.core.costs.MeasuredCosts`：把实盘实测成本（单边滑点与手续费，基点）作为带版本号的回测成本参数，`configure(broker)` 一步写入滑点与手续费；同一版本号可回放历史成本，不改变引擎撮合语义。

### [0.5.1] 源码候选

- 策略可声明复盘基准。运行时将基准写入启动事件的只读运行上下文，启用策略日志时记录为 `fields.run_context.benchmark`。

### [0.5.0] 源码候选

- 共用策略核心为目标订单、组合调仓、括号子单和可关联重下单记录用途、目标及提交前持仓。原有 Engine、Lite 目标仓位与组合约束语义继续适用。
- 现有 Tushare Provider 增加指数日收盘、成分权重、历史申万行业、标的日线与每日估值。美国和日本返回可识别的不支持异常。
- 增加单日 Brinson–Fachler、任意子区间 Carino、点时市场模型及六项风格暴露。风格模型输出可交给现有 `PerformanceAttribution` 计算逐日贡献。

## [0.4.7] - 2026-12-16

### Fixed
- 本地状态库改为滑动窗口并回收空页：`DurableHistory` 增加写入时间与 `expire`/`reclaim`；`monitor-index-*.sqlite` 与券商历史 `history.sqlite` 按 `history_retention_seconds`（默认 30 天，等于原始日志保留期）清理过期身份，不动仍待恢复的订单；`recovery.sqlite` 在每次清理后归还空页，字节预算 384MiB→640MiB；发送端 `outbox.sqlite` 在回执已验证、原文已回收、超过 7 天后遗忘该分段的全部登记（每段约 30KiB 回执清单）。空页由一次 `VACUUM` 转为 `auto_vacuum=INCREMENTAL` 后增量归还。此前这些库只增不减（MT5 演示约每天 36MB），且 `max_event_history` 一到即硬报错。
- 实时宿主的原生持仓事件去重表 `_position_events` 改为只存签名摘要并以 5 万条为上限（此前每个事件保留完整签名元组，约 1.8 KiB/事件、无上限）。

## [0.4.4] - 2026-12-12

### Fixed
- 策略恢复索引（`recovery.sqlite`）改为 30 天滑动窗口：窗口外的事实在每次保存前清理，字节预算由 64MiB 提高到 384MiB、身份数上限为 `max_event_history` 的 3 倍。此前索引只增不减，约 5.4 万条事实（日均约 3 千单、约 8 天）后永久抛 `BufferError`，原始日志因此无法回收、回执被拒。

### Fixed
- `cash_flow_return` 按实际（UTC）时刻比较并加权外部资金流：跨夏令时切换日和重复钟点的区间不再按墙上时钟误算。

## [0.4.3] - 2026-12-12

### Added
- 实时运行把适配器推送的 `InstrumentStatus` 映射为 backtrader `notify_data`（新增 `MARKETOPEN/PREOPEN/MARKETHALT/MARKETCLOSED`，`data.market_open/marketstatus/nextopen`），并自动写 `instrument_status` 日志事件。
- `bt.SessionTable`、`bt.SessionWindowCalendar`（包装适配器的 `session_window()`）：适配器声明的真实交易时段，`add_timer(SESSION_START/SESSION_END)` 按当日真实起止触发。
- `bt.SessionGuardStrategy`：收盘前 N 分钟平仓、休市到开盘前不开新仓（默认关闭）。

## [0.4.0] - 2026-11-27

### Changed
- **Python 3.11+**：`requires-python` 提升为 `>=3.11`，不再提供 CP310 wheel。

### Fixed
- **Recorder 配额恢复**：磁盘配额在写入前拒绝时，保留已接收的编码批次；释放已封存记录后可按原顺序重试。
- **年化口径**：报告按收益序列的实际采样频率推断年化期数（`_infer_periods`），不再把每根 bar 当作一天；30 分钟等日内周期的夏普、波动率不再失真。
- **`final_unrealized_pnl`**：普通与惰性统计均按每个品种在回测期间最后一笔有效收盘价、乘合约乘数对未平仓头寸估值并汇总；此前读逐笔成交持仓快照的最后一行，期末持仓会给出 0 或缺字段。逐笔成交快照保留原口径。
- SDK 观测协议仍为 API v1，显式增加 0.3.7rc1 和 0.4.0 版本准入；未知版本/API 继续拒绝。

### Added
- 研究流程 Skill（`.agents/skills/tradelearn-research/`，中文）：综合多个公开量化研究 Skill 与相关文献（出处见 `references/sources.md`），规定事先立题、样本外只用一次、参数曲面与稳定区域、紧缩夏普与 PBO、成本压力测试、三级结论与实盘停用条件，另附中文市场规则（A 股、港股、加密货币）与报告格式；并吸收社区方法补充统一的默认阈值与判定顺序、数据审计、实验与数据使用记录、流程自检、因子与机器学习检验，以及实盘先核账、分层排查与改动验证。由用户在 Muse、Codex、Claude、WorkBuddy 等 AI 助手里自行安装；更新 Skill 不需要等版本发布。
- README 开头新增「给 AI 助手」一节，说明如何安装 Skill 与 TradeLearn。

### Fixed
- Broker 配置的固定和百分比滑点现在进入原生撮合。限价继续约束成交价，手续费基于实际成交价。不支持的滑点模型或旧原生扩展会明确报错。
- 研究流程 Skill 在轻量和完整回测中按候选与区间核对零成交，并对报告所用的夏普标准误执行已知答案测试和独立复算。

- 统一回测摘要、Reporter、搜索记录与 MLflow 的年化口径。连续日内序列的数值可能与旧摘要不同。日频全天候市场可显式传 `periods=365`。
- 研究 Skill 按读取与复现、回测、比较、搜索、因子与模型、组合与执行、只读复盘选择证据要求。正收益与相对优势分别判定。运行默认本地留证，MLflow 用显式目标。

### Changed
- 研究 Skill 接入已有行情查询、指标预热与订单诊断、因子／模型、组合归因及统一报告。支持读回原研究后在同数据和入口上修改单个已记录设置，生成新的对照产物与复现记录。
- 研究接口复用已有回测和试验记录，提供成本场景、走步验证、参数稳定区域、配对夏普区间及产物读回。统计接口保留显式年化期数、算法假设及缺失证据。

### Removed
- **Jupyter AI Lite**：从 `[research]` 移除，连带去掉其十余个传递依赖；`tradelearn lab` 只启动 JupyterLab。用户自带的 AI 助手更强，且能直接执行代码。
- **接口说明型 Skill**：原先按版本号生成的接口用法 Skill 被研究流程 Skill 取代。
- **`tradelearn skills` 命令**，以及 `tradelearn new` 写入 `.agents`、`_agents`、`.claude` 技能目录和软链接的逻辑。`tradelearn new` 现在只创建示例策略、说明和三个起步笔记本。

## [0.3.6] - 2026-11-15

正式源码固定`6f50f6f68a50aaa21460efa2166bb29d2bc69ca0`（`v0.3.6`）；精确CI 20/20与原四平台/native-indicators/OIDC发行成功，PyPI/GitHub全部17文件SHA一致。公网Mac CP313独立安装与诊断/原记录器smoke通过。此为发布后状态同步，不移动tag或重写已发字节。

- NautilusStore为官方及独立适配器提供共同原生诊断默认：INFO控制台和有界文件；可配DEBUG、路径、大小、备份数，显式关闭默认文件不影响monitor。
- 尊重官方LoggerConfig及Node已有非默认配置；cTrader私有运行层复用公共入口，保持部署路径和轮转。普通回测不导入NA或创建日志。
- SDK仅增加0.3.6 observer API v1显式准入；原生记录器、可靠发送、原件回收与磁盘额度不变。未声称现役部署或全平台发行已完成。

## [0.3.5] - 2026-11-14

- 四搜索入口共用已有单次历史回测试验执行与完整记录；保 Engine 的 BT 嵌套返回、Lite 最优 Stats、网格结果和 Optuna 原生 Study。隔离每轮数据、broker、费用／滑点及运行状态，保默认值与有效配置；失败／取消保持原异常，未执行的有限候选明确取消。
- 试验记录复用 ResearchRun 与显式 MLflow，Optuna SQLite 恢复保旧记录；没有强制 Optuna 依赖、新搜索服务、进程池或实时搜索。Lite 单次运行与搜索均使用实际 broker 现金和费率。
- 本地可信 bundle 共用字段／dtype／Bars／当前时点评分校验，推理只 transform/predict，不 fit／取数／回退旧评分；保本地产物与 Registry 的来源边界。
- 复用 UTC 查询边界；Dataset／缓存／Provider／Feed 各守原职责。DuckDB 完整 OHLCV 校验在字段投影前，保 Provider 整日 end 和本地精确端点差异，不自动联网或修数据。
- 官方 NA、TL-Store a8 与订单／资金原生实现不改；SDK观测协议仍为APIv1，仅显式增加0.3.5版本准入，未知版本／API继续拒绝，不要求现役消费者随研究接口升级。原 0.3.4 产物、标签与资格保留。

## [0.3.4] - 2026-11-14

发行源码固定为 `5af840c97d9feffb34cdf65c7e8ce465046be725`（`v0.3.4`）。本节是冻结标签之后的文档更正；不移动标签、不重建或替换已冻结发行字节。标签内旧更新日志所写 Store a5、内置 Observer 尚未实现等状态已经过期，以下按实际实现和资格说明。正式OIDC/PyPI/GitHub发行成功，17公开文件摘要一致，Linux公网全新组合491通过且零失败/跳过；真实云端归档仍分开验收。

- **唯一公开实时入口**：`from tradelearn import engine as bt`，惰性 `bt.stores.NautilusStore`（或 `from tradelearn.engine.stores import NautilusStore`）、普通 `bt.Strategy`/`bt.talib.SMA`，标准 `setbroker/adddata/addstrategy` 后只调用 `cerebro.run()`。移除公开 `Store.run`；不要求用户导入内部 `tradelearn_runtime`、继承日志SDK基类或构造私有 execution/settings。
- **二字段监控装配**：`cerebro.run(monitor={endpoint, credentials: {access_key_id, secret_access_key}})` 经固定受信服务的 IAM/队列绑定发现；无手填归档绑定/回执URL或临时凭据示例。缺少可信响应保本地原件并禁 Sender。真实绑定服务已验；Sender/SQS/archive完整真实回执仍是独立未验项，不以安装、HTTP成功或ACK替代归档证明。
- **订单、成交与恢复**：Engine普通/COC保留BT输入浮点价格、数量与费用，微小正数量不再被六位截断为零；对齐公开BT日期量化下的Market准入、ordered-feed有效期、批次通知顺序。修复StopLimit回调费用读取、原生pending/拒改原因投影与cache借用时序。Trade费用/分批平仓/翻仓、官方spawn与emulation释放恢复、部分撤销成交及原意图SQLite重开均有定向证据；不改官方NA或重建现金/订单循环。
- **数据、时钟与指标**：修复时区边界、重复名Data身份、稀疏与跨日resample/replay锚点及可交付时点、配置calendar压缩、迟到/重复修订与idle检查。source UTC/ns、逻辑bar修订与公开BT日期分开保留。已有`runonce=False`正确驱动held次源的命令式Indicator，按注册顺序回调；共享EMA在同一逻辑bar修订时不重复累积。默认批量模式整体副作用预计算顺序与BT不同仍为既有限制，未称全面兼容。
- **Observer、资金与分析器**：补齐集合访问/重复Observer注册、声明生命周期、静态及研究cashflow/setcash/fund查询；六个内置Observer和适用Returns/Sharpe/DrawDown有实际对照。默认cTrader账户观察复用正式Store a8的只读QueryAccount刷新，普通BT策略无需SDK基类，SDK/查询/Observer共用同次权威观察。单币无杠杆CASH查询及单资产MARGIN原始有符号视图已验；多资产保证金归属、自然基金NAV/份额、FX/hedged不凭空推算。
- **原生所有权**：停止、drain和dispose后在原owner线程释放actor/关闭SDK持有链；账户刷新器清理自有timer/handle并释放cache/clock/loop。真实Node关闭与错误路径保留unraisable为失败，不屏蔽GC错误。
- **正式依赖与平台**：`[tl-store]`固定公开 `tl-store==0.2.1a8`，`[nautilus]`固定官方 `2.0.0rc7`；NA组合限CP313/314。本轮统一锁与全部必需CI通过，TL真实wheel覆盖Mac arm64/Windows AMD64/Linux x64 CP310–314、Linux ARM64 CP313；Linux CP313全新组合安装与Mac实际候选/独立验收已通过。Store平台与自然venue、KQ后端资格不外推为同一件事。 当前cTrader a8执行只接plain Market IOC/typed close，通用NA条件单/订单组等资格不外推到该适配器。
- **精确保留限制**：固定NA GTD模拟器缺陷、public LiveNode缺少pre-venue bar-open cheat阶段、无界订阅没有有限源EOF、tvkit完整Provider替换、KQ Windows桥/LinuxARM资格及上述财务权威来源仍分列。旧031/032、Store旧版本和033未发行标签历史均保留；一次发行不代表移植全部BT/NA能力。

## [0.3.3] - 2026-11-13 (held; never published to PyPI)

- Tag v0.3.3/e14 was held after actual installed-wheel native owner-GC failure; Release43336847550 was cancelled before publishing. Existing031/032/a5 bytes stay immutable.
- Ordinary BT Strategy logging uses Store-owned observer assembly; local-only logging is `store.run(engine, monitor=True)`, remote uses the existing SQS mapping. No SDK superclass or private strategy constructor arguments are required on the common native host. Private application driver migration remains separate.
- Match fixed BT Engine `Line.get()` array return, multi-data warmup/strategy count, bounded strategy datetime reads, and data datetime lag/arithmetic in ordinal-day units; source/event clocks stay unchanged.
- Returns/Sharpe calendar sampling follows Strategy datetime, including late secondary sources, without changing the observed-value compatibility profile or public cashflow metrics.
- Pin standalone Store0.2.1a5 and qualify the SDK finite version/API1 boundary. Existing032/a4 and standalone Storea5 artifacts remain immutable. GTD pinned-NA defects, complete BT Line/Observer/fund semantics and venue limits remain explicit incomplete capabilities.

## [0.3.2] - 2026-11-13

本节记录本版实现与兼容边界；正式发行及平台安装资格以对应版本产物和收据为准。0.3.1与Store0.2.1a4既有正式字节及旧SDK冻结保持。

- Analyzer/Observer继承参数与构造前owner/data绑定；Analyzer的name参数保留给用户，集合名称使用_name，重复实例加序号，集合索引/迭代走共同实现。
- Returns按真实日历时间桶常量计数，输出BT观测权益对数收益字段；Sharpe按当前桶和在线矩状态处理固定BT的周期/无风险利率/样本方差选项，不借Stats历史重算，不改变公共TWR金融口径。legacyannual、完整fund/时区/会话等仍未全部支持。
- 共同Runtime在用户next前采样观察账户值，对齐DrawDown/Sharpe原始BT通知阶段；未新增运行循环。
- 固定NA的BarType周期声明传到惰性订阅及Runtime feed，不猜采样频率；非时间Bar保未知。Engine日期读视图在预载/增量路径共用，内部Unix/ns不变，缺OI保NaN；预载可选Line受prefix限制。
- 既有broker kwargs新增严格布尔post_only，对NA限价族映射，恢复保存和核对不可变标志；固定NA模拟器正反例通过，OHLCV后端不模拟该venue准入策略。cTrader支持范围不外推。
- SDK有限白名单增加0.3.2/API1，其余17文件不变，未知版本/API继续拒绝。完整BT/NA行为、GTD与其他已列缺口仍继续，不以这版候选称整轮完成。

## [0.3.1] - 2026-11-13

正式公共PyPI已发行；Linux/Mac最终公网定向组合及Mac/Linux KQ native23零skip通过，其他功能/平台仍按精确资格范围。

- Engine自定义/百分比Sizer绑定原Strategy和唯一NABroker；新增BT风格委托估算佣金策略，实际成交费用仍以NA事实为准。
- StopTrailLimit保留BT初始price-plimit差值，触发价与限价同步移动；回测核在完成bar的close更新水位。NA桥接金额及零原始价差百分比形式；非零固定价差百分比仍受固定NA单一offset单位限制。
- DrawDown Analyzer在线增量输出BT百分比/货币/嵌套max字段，公共Stats/Reporter金融口径不变；实时Observer采样历史按既有feed容量有界。
- 平仓notify_trade.price保留开仓成本价，成交退出价仍由原订单/Fill事实提供；无新订单账本。
- 补齐ind/indicators模块别名、Position空仓价格及直接len行为；完整BT接口对账仍在继续，Returns/Sharpe与GTD缺口不算已完成。

## [0.3.0] - 2026-11-12

本节记录0.3.0的实现与兼容边界。正式发行与平台资格以版本产物和发行收据为准；已发布0.2.9保留原字节，部署另行验收。

- Engine与Lite共用事件/时钟、持久Indicator、订单和账户事实。Engine保持已核Backtrader外观；明确拒绝未实现参数，不承诺完整BT移植。Lite退出向量化I/未来初始化，七个示例采用有界状态，保原EMA初值与简单TR口径。
- 指标公开来源收敛到固定资格集合TA-Lib/TV/TDX；PTA与重复ta入口退出。KunQuant提供82个Alpha101和158特征的显式TS/STREAM产物；编译、数值、恢复与平台资格分别记录，不用图生成代替数值合格。
- 研究保留Pandas/Dataset/DuckDB、成熟标签与purge、显式组件调用、全部候选/trial、模型manifest和可信冷恢复；Riskfolio仅已核历史协方差、long-only最小方差，换手/成本等未支持参数拒绝。
- gplearn按真实上游边界选择Python3.10的0.4.2与Python3.11+的0.4.3；旧版与现代sklearn仅在自有estimator实例上复用公开验证器，保全部输入检查/候选与可pickle状态，不改第三方类或公式。
- 共同Reporter消费已有事实；修复Pandas3重采样精度、混合时间事实的Excel导出和窄屏报告可读性。运行后MLflow记录及显式模型产物保留，默认本地SQLite，不隐式重算或训练。
- CLI仅new/lab/doctor和help/version；new生成策略、Notebook与_agents/skills；lab只启动并清理自有Jupyter。TL自建MCP、tradelearn mlflow及lab附带服务参数/编排退出，MLflow原生命令仍可显式使用。
- 安装组为default/research/nautilus/tl-store，原lab并入research；默认无研究/UI/云发送依赖，doctor自动识别已装组件。官方NA2rc7保持原包和唯一执行底座。
- TL-Store独立命名统一到tl_store.ctrader及tl_store.ctrader._native，不保永久旧别名；新Store0.2.1a3与TL0.3.0的本机组合和外部发行资格分列。观察SDK明确只接TL0.2.9/0.3.0及observer API1，未知版本/API拒绝。
- tvkit0.18.1有限研究候选已实作验证，none复权、完整历史/Charting契约仍不等价；当前Provider不静默替换，旧通信依赖按实际消费者保留，不新增实盘数据循环。
- Linux wheel最终打包移除ZIP目录条目并重建仅文件RECORD，保持Python/native/许可文件原字节，兼容严格的安装闭包验收。
- 移除公开AutoML薄包装，探索比较迁至examples/exploration/classifier_comparison.py；保各实例训练/预测诊断和连续分数ROC AUC。固定Oracle、metrics覆盖和exact-tag/exact-commit发行门继续保留。

## [0.2.9] - 2026-11-03

### 新增与调整
- 修复 CI 所需依赖及公开数据导入，保留冻结 Oracle 与指标覆盖率门槛；修复行情周期、重复 Bar、TA-Lib 暖机和示例训练输入的已验失败。
- 公开券商无关的 `engine.StrategyRuntime`：统一默认 Cerebro/Backtest（含 Lite 批量 profile）、事件回放和外部驱动 paper/live 的策略构造、生命周期、指标推进与业务通知。Rust 撮合和批量预计算保留；Lite 增量 profile 仍明确拒绝。
- 提供通用只读 strategy observer capability 1，以及显式同时间戳市场批次与异常清理契约；观察接口本身不承担日志投递；包内日志组件按需装配，生产适配器与账户配置独立。
- 默认纳入通用TL↔Nautilus桥、可选策略日志与native Recorder；`[nautilus]` 精确依赖官方2.0.0rc7，这条执行路径标为实验，不等于所有内置venue均通过交易验收。基础导入不要求Na，日志/远程发送显式启用。
- 账户/路由/持仓归属与持久未知提交保护独立于监控装配；固定官方19项内置清单从发行物生成，不包含私有cTrader。
- 修复已知证书/HTTP/IDNA与PyO3依赖漏洞，保全原生依赖原始许可材料；新增精确tag/版本/同commit CI发布守卫。
- 同步多语言首页及公共安装、执行/日志接入说明。API见[Runtime](docs/concepts/runtime.md)、[接入指南](docs/guides/live.md)及[observers](docs/guides/strategy-observers.md)；具体发行产物与日期验收见[记录](docs/reviews/2026-11-03-runtime-release.md)。

## [0.2.7] - 2026-10-09

### 新增
- 通用 `PositionSnapshot` 增加可选 `market_value` 和 `mark_price`，保留原有四参数构造方式；发布 wheel 增加接口验收。

### 修复
- **文档契约审计**：稀疏行情按主时钟到期；普通止损限价只使用触发后价格并跨 bar 保持激活；卖空与后续买入统一检查保证金占用。
- **数据与统计**：修复秒/毫秒/微秒重采样、TDX 分钟/月线歧义、重复行情漏检；缺失价格不再自动补成收益，NaN 传播与年化输入校验按契约执行。
- **研究示例**：ML 使用独立时间留出与标签边界清理；修复 Alpha002/003 未定义相关系数及 Alpha066 除零结果，统一 Alpha101/191 加权归约与非有限窗口规则，历史输出可能因正确性修正改变。
- **验证**：恢复 Rust 测试与 CI、冻结离线 oracle 校验、隔离导入副作用，并修复基准工具退出检测和合成数据。
- **订单历史**：记录真实委托创建时间和成交时间，附带委托价格与 parent/OCO 引用，保留 tag/info；异步数据源按各自游标记录成交，避免引用未来日期。
- **括号订单**：`buy_bracket` / `sell_bracket` 支持以 `stopexec=None` 或 `limitexec=None` 关闭对应侧，返回值保留 `None` 占位，不生成额外市场订单。
- 保持 `exact` 默认撮合模式和已验证的 Rust 订单生命周期。PR #6 中重复的平行实现未替换现有内核。

## [0.2.6] - 2026-09-23

### 新增
- **订单能力**：接入跟踪止损 / 跟踪止损限价、显式 OCO、有效期、括号订单及订单 `tag` / `info` 统计元数据，沿用现有 broker、runner 与 Rust 撮合架构。

### 修复
- **跟踪撮合**：水位按先撮合后更新的顺序单向推进；跟踪限价单遵守触发后的限价约束，跨 bar 保留触发状态，避免引用触发前的限价机会。
- **订单生命周期**：exact 与 smart 均原子处理显式 OCO；各 runner 在撮合前检查 UTC 有效期，并同步撤单、过期和关联子单的终态通知。保留 smart 原有隐式保护性退出行为。
- **兼容性**：保持原有 `Order` 数值常量，同步 Python 与 Rust 包版本为 `0.2.6`。

## [0.2.5] - 2026-07-20

### 优化
- **Alpha101 因子计算**: 为部分滚动计算路径增加 numba 加速，降低沪深300指数增强实盘权重生成的原始因子计算耗时。
- **实盘 API 边界**: 收敛 `engine` / `lite` 公开接口边界，减少策略代码对内部 `backtest` 模块的直接依赖。

### 修复
- **版本一致性**: 同步 Python 包版本、Rust 扩展版本与 wheel 构建测试断言，避免安装后 `tradelearn.__version__` 与发布版本不一致。

## [0.2.4] - 2026-05-05

### 修复
- **输出冗余**: 移除了 `Backtest.run()` 内部硬编码的统计摘要打印，由用户决定显示逻辑，解决了 Jupyter 下输出重复的问题。
- **环境容错**: 优化了 `smart_tqdm` 在 Jupyter 下的加载逻辑，当 `ipywidgets` 不可用时自动降级到文本模式，解决了 `model not found` 的报错。
- **流同步**: 统一了 Jupyter 环境下的标准输出流，彻底解决了输出背景变粉的问题。

## [0.2.3] - 2026-05-05

### 修复
- **进程生命周期管理**: 修复了 `tradelearn lab` 在按下 `Ctrl+C` 后无法彻底关闭 JupyterLab 和 MCP 服务子进程的问题，增加了强制清理逻辑防止端口冲突。
- **Jupyter 审美优化**: 修复了 Jupyter 环境下进度条显示粉色背景和重复渲染的问题，自动切换至 `tqdm.notebook` 蓝色原生进度条。

## [0.2.2] - 2026-05-05

### 新增
- **智能控制台反馈系统**:
    - 实现了 `SmartPbar` (tqdm 子类) 和 `ConsoleState` 来管理终端美学。
    - 添加了“智能间距”逻辑，自动确保执行阶段（数据获取 -> 因果推断 -> 回测运行 -> 报表生成）之间恰好有一个空行。
    - 集成了 `smart_print`，将手动输出与控制台状态跟踪器同步，防止多余或缺失的换行。
- **增强型回测指标**:
    - 引入了 **SQN (System Quality Number)**，用于评估系统的稳健性。
    - 添加了 **凯利准则 (Kelly Criterion)**，提供最优仓位规模建议。
    - 集成了 **市场暴露率 (Exposure Time %)**，追踪资金占用效率。
    - 扩展了回撤追踪，新增 **最大/平均回撤持续时间 (Drawdown Duration)**。
    - 标准化控制台输出为高密度单列排版，确保专业级的投研报告展示。

### 变更
- **终端 UI 精细化**:
    - 将所有旧有的 `print` 和 `logging` 进度指示器替换为同步的 `smart_tqdm` 进度条。
    - 屏蔽了 `tvDatafeed` 的冗余第三方警告，营造更纯净的研究环境。
    - 重构了 `Backtest.run` (Rust 内核)，支持毫秒级执行下的进度条可见性。
- **报告流水线**:
    - 优化了 `Reporter` 序列化逻辑，确保 JSON 输出能够优雅处理 `pandas.Timestamp` 和 `pandas.Timedelta` 对象。
    - 标准化了 `CausalSelector` 报告通过 `to_section()` 的嵌入方式。

### 修复
- 解决了由于流交织导致的进度条 0% 和 100% 状态出现在不同行的问题。
- 修复了 HTML 报告生成中，由于策略包含复杂时间指标导致的 JSON 序列化错误。
- 修正了交易持续时间计算，确保在所有回测引擎中正确捕捉 `dtopen` 和 `dtclose`。

## [0.2.0] - 2026-05-04

### 新增
- **Trade-Learn 2.0 正式发布**。
- 采用 Rust 编写的高性能回测内核。
- 集成用于因子筛选的因果推断套件。
- 使用 Bokeh 构建的现代 HTML 交互式 Tear Sheet。
- 支持多资产截面回测。
