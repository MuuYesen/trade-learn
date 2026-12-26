# 交易日志格式一致性：每种组合的期望项（发版门槛）

工具：`python -m leafquant_monitor.log.conformance <本机日志目录或文件…> --source <来源> [--account-id X] [--require-fill-detail] [--expect-session-close]`（返回非 0 即不合格；代码 `leafquant_monitor/log/conformance.py`）。目录默认 `./.tradelearn/nautilus/<身份摘要>/logs/segments/`。真实节点跑完后把该目录交给它；失败项原样贴回。

## 通用（三种组合都要满足，工具已自动断言）
1. 每一行都能被唯一解码器解码；没有旧格式行；没有旧记录种类（`order_context`、`submit_request`、`position_*`）。
2. 首条是 `run_start`，`source`/`account_id` 与登记一致，`clock_domain` 已声明（不是 `legacy_unspecified`）；跑满一小时后出现重写的 `run_start`（身份不变）。
3. 每个订单：`order_intent` 先于它的第一条订单事件（同 `run`，`seq` 更小），含 `timing_origin`；订单事件正文是 Nautilus 官方 `to_dict`（`type` 为事件类名）。
4. 有成交的订单必须有首个 `order_accepted`/`order_rejected` 应答事件，所有订单事件带单调时钟 `mono`。
5. 三项延迟（决策/应答/成交）至少有一笔成交能算出数值（`tradelearn logs` 里显示数值，不是 NA）。
6. 至少一条 `account_snapshot` 的 `positions.complete` 与 `open_orders.complete` 都为 true；快照只在变化时写，之间最长 60 秒心跳（间隔不超过约 75 秒）。
7. 重启场景：停进程、再起，新运行有新的 `run_start`；若启动清仓，`lifecycle startup_flatten`（`engaged`→`released`）之间的清仓单与普通订单一样有 `order_intent`、订单事件、（有券商明细时）`fill_detail`，可按 `client_order_id` 追溯。
8. 本机目录写满不报错：把 `max_disk_bytes` 设很小，策略不被打断，最旧已封口段被滚动删除（日志里仅一条 WARNING）。

## TL + tl-store MT5（Demo；负责人 fcad1522）
- `--source MT5 --account-id <登录号> --require-fill-detail`。
- 每笔成交都有 `fill_detail`（`realized.status`：开仓 `not_applicable`，平仓 `complete` 且有 `amount`/`ccy`/`gross_realized_pnl`），按 `trade_id` 与 `order_filled` 对得上；`fee_gross_paid−fee_gross_rebate` 与 `order_filled.commission` 同一笔费用的两种口径，不相加。
- 已知缺口（Nautilus `v2.0.0rc7` 标准路径）：`OrderFilled`、`PositionOpened/Changed/Closed`、`AccountState`、`FillReport`、`PositionStatusReport` 均无 `swap` 或独立券商 `deal.profit` 字段（`tl-store` MT5 适配器仅将 `-(deal.commission + deal.fee)` 写入 `OrderFilled.commission` / `FillReport.commission`），故标准路径 `fill_detail.realized` 不含 `swap`（不补 0）。
- 没有 `mt5_deal`、`mt5_deal_coverage`、`account_flow_coverage`、`fill_fact`、`clock_calibration`、`order_event` 记录。
- 首个应答是 Nautilus `OrderAccepted`（其 `mono` 是应答接收时钟）；失败下单是 `OrderRejected`/`OrderDenied`，各带 `reason`。
- 账户快照的 `ext.account` 有 `equity`/`available_margin`/`margin_used`，`ext.gross_exposure.method=open_price`；`ext.positions` 每个持仓有 `market_value`、`valuation`、`avg_price`。

## TL + 官方 IB 适配器（纸盘；负责人 39e3f4d4）
- `--source IBKR --account-id <DU…> --expect-session-close`（跨过一个美股收盘时）。
- 休市期间不下单也要满足：`run_start`、`account_snapshot`（心跳）、`lifecycle`；收盘后 15 分钟内有一条 `session_close`（`calendar=XNYS`、`trade_date`、`account{…ccy}`；迟到补采带 `late_sample=true` 且无 `pnl`），重启后只补最近一个未记录的会话。
- 基准收盘（若声明了基准）经标准日线请求取得，`session_close.benchmark` 有 `close`；取不到时迟到样本省略 `benchmark`，在窗口内不封口。
- 纸盘有成交时：成交费用在 `order_filled.commission`；卖出 `fill_detail.realized.status` 为 `unknown`（IB 执行回调不带盈亏），买入 `not_applicable`。
- 适配器不写任何自拼记录（没有 `account_observation`、`fill_fact`、`order_event`、`mt5_*`）；IBKR 策略目录里的自建运行时（`generic_records`/`fill_tap`/`native_runtime`/`nautilus_ibkr_evidence`）已删除，策略是普通 TL 策略。

## TL + tl-store cTrader（暂缓，已停用策略；不阻塞切换）
- 恢复时再按通用项 + `fill_detail`（`closePositionDetail` 的毛盈亏/隔夜利息/费用）+ `margin_interval` 验证。
