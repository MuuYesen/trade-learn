# 策略日志

实盘（`NautilusStore`）运行时，TradeLearn 把交易事实写成一行一条的 JSON（JSONL）本地日志。**普通 `bt.Strategy` 不需要继承任何特殊类**，也不需要写日志代码；订单、成交、账户、收盘等事实由 TradeLearn 从 Nautilus 的标准事件和接口生成，对任何 Nautilus 适配器（官方 IB、tl-store 的 cTrader / MT5 等）都一样。

## 开启

```python
cerebro.run(monitor=True)            # 只写本机日志，不发送
cerebro.run(monitor={...})           # 写本机日志，并按给定的受限凭据发送到监控服务
```

`monitor` 的发送字段见 `examples/live/` 里的示例；不给 `monitor` 时不写日志。日志只含运行事实，不含策略源码、券商密码或令牌。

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
- TradeLearn 自有记录：`run_start`（运行身份与版本）、`order_intent`（下单意图，先于订单写）、`fill_detail`（券商成交明细，如已实现盈亏）、`account_snapshot`（账户快照，变化才写、60 秒心跳）、`session_close`（收盘记录）、`bar` 等。机读定义是包内的 `leafquant_monitor/log/format.json`。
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
