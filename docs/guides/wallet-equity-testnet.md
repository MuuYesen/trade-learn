# 钱包权益测试网验收

在专用测试账户手工开一笔仓并核对 TradeLearn 与交易所页面。凭据由账户持有人后续通过既有本地安全配置提供。测试记录只保留环境、合约、币种、时间差、精度和对账结论。

## 环境与页面核对字段

两端使用同一个测试账户、同一种产品和同一保证金模式。Nautilus 客户端使用对应的测试环境配置。禁止交易或提现的只读凭据足以供 TradeLearn 观测，开仓和平仓在模拟页面手工操作。

| 环境 | 测试仓位 | 页面和只读 API 对账字段 |
| --- | --- | --- |
| Binance USD-M Futures Testnet | BTCUSDT 永续, USDT 结算 | 对比 USDT 余额、未实现盈亏和保证金余额。只读账户接口的 USDT 资产行可核对 `walletBalance`、`unrealizedProfit` 与 `marginBalance`。当前官方 USD-M 测试 REST 入口为 `demo-fapi.binance.com`。[环境说明](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/general-info#testnet-api-information) |
| Bybit Testnet | 统一交易账户 BTCUSDT 线性永续, USDT 结算 | 在统一账户资产明细选择 USDT，与钱包接口 `coin[]` 的 USDT 行 `walletBalance`、`spotBorrow`、`unrealisedPnl`、`equity` 对账。全账户 USD 折算权益单独记录供解释。[测试网入口](https://bybit-exchange.github.io/docs/v5/guide#authentication) · [钱包字段](https://bybit-exchange.github.io/docs/v5/account/wallet-balance) |
| OKX Demo Trading | BTC-USDT-SWAP, USDT 结算 | 在模拟交易资产明细选择 USDT，与账户余额的 `details[]` USDT 行 `cashBal`、`upl`、`eq` 对账。Demo HTTP 需 `x-simulated-trading: 1`，WebSocket 用模拟服务。[Demo Trading](https://www.okx.com/docs-v5/en/#overview-demo-trading) · [账户余额](https://www.okx.com/docs-v5/en/#trading-account-rest-api-get-balance) |

## 步骤

1. 固定候选 TradeLearn 的完整提交 SHA 与 Nautilus 版本。在本地以测试环境启动现有 Store 的只读账户观测，使用独立状态目录。确认测试账户空仓，用第一份账户快照核对各币种。空仓时每个钱包组的浮盈亏应为零，组权益应等于钱包余额。若同时有多种非零资产，空仓快照只应有币种分组。
2. 在模拟网页手工开一笔最小合规数量的永续仓，等待成交和仓位同步。等到浮盈亏明显非零。记同一时刻的合约标记价、数量、持仓均价、交易所页面的币种余额、浮盈亏及权益，尽量抓取同一秒的 TradeLearn 快照。
3. 在快照中核对 `ext.account.currency`、`ext.account_by_currency`。对比同币种的 `balance`、`unrealized_pnl` 和 `equity`。使用相同标记价时，允许的差额以交易所页面显示的末位精度和已记录的同步误差为限。若页面只显示折算总值，另用该币种的只读 API 明细完成对账。
4. 可用时在独立测试钱包保留少量 BNB 或 BTC，重复对账。检查 USDT 仍作为合约结算币种输出权益，另一个资产有自己的余额及权益组。记录非 USDT 币种缺价或账户中没有可用抵押币种时对应组的实际表现。
5. 在模拟网页平仓，确认仓位归零。下一次账户快照应显示浮盈亏回到零，各组权益等于同币种最新钱包余额。钱包恢复为可识别的单一账户计价币种后，主组权益恢复为该钱包余额。现金账户有多条余额行时，以交易所明确提供的基准币种为准。已实现盈亏及费用以交易所钱包更新为准。
