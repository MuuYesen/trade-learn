# 数据指南

> **tvkit实际候选资格（2026-11-12，完整迁移未通过）**：固定官方0.18.1已实际安装/导入，内部有限调用适配`data._tvkit`已验证同步/Notebook显式async、UTC/日期端点、超时/取消释放及每实例凭据隔离，不读取浏览器或TVKIT环境凭据。实际API仅支持splits/dividends，不能保现有`adjust="none"`；标的信息/搜索/锚点回放亦缺对等公开API，上游缺volume默认0也不能证明原始量完整。故当前默认Provider仍保原Transport，旧Charting消费者和websocket-client未退休；这不是迁移完成或新实盘数据循环。该限制不等于TL整体缺少对应平台支持；当前公开Provider契约仍以下文为准。

trade-learn 策略层统一面对 OHLCV DataFrame 或 `MultiIndex(timestamp, symbol)` panel。数据层的目标是：provider 取到的数据可以直接进入 Lite / Engine，不需要用户手工拆成多份 DataFrame。

## 标准 Bars 形态

| 形态 | 索引 | 列 |
|---|---|---|
| 单标的 | `DatetimeIndex` 或可转换为时间索引 | `open`, `high`, `low`, `close`, `volume` |
| 多标的 | `MultiIndex(timestamp, symbol)` | `open`, `high`, `low`, `close`, `volume` |

列名会 normalize 成小写；额外列也会保留为小写 line。

```python
self.data.factor[0]
data.get_array("factor")
```

不推荐在策略里使用 `self.data.FACTOR`。

## 单标的读取

```python
from tradelearn.data import market_data_provider

provider = market_data_provider("tradingview")
bars = provider.history_ohlc("NASDAQ:AAPL", start="2023-01-01", end="2024-01-01")
```

Engine:

```python
import tradelearn.engine as bt

cerebro = bt.Cerebro()
cerebro.adddata(bt.feeds.PandasData(dataname=bars.xs("NASDAQ:AAPL", level="symbol")), name="NASDAQ:AAPL")
```

Lite:

```python
import tradelearn.lite as tl

stats = tl.Backtest(bars, Strategy).run()
```

## 多标的读取

```python
symbols = ["NASDAQ:AAPL", "NASDAQ:MSFT", "NASDAQ:GOOG"]
bars = provider.history_ohlc(symbols, start="2023-01-01", end="2024-01-01")
```

多标的返回值是一个 panel：

```text
index: timestamp, symbol
columns: open, high, low, close, volume
```

Engine使用原生Feed对象，按身份显式装配：

```python
cerebro = bt.Cerebro()
for symbol in bars.index.get_level_values("symbol").unique():
    cerebro.adddata(bt.feeds.PandasData(dataname=bars.xs(symbol, level="symbol")), name=symbol)
```

Lite 也可以直接接收 panel：

```python
stats = tl.Backtest(bars, PortfolioStrategy).run()
```

策略里可以按 ticker 访问：

```python
class PortfolioStrategy(tl.Strategy):
    def next(self):
        aapl = self.datas["NASDAQ:AAPL"]
        msft = self.datas["NASDAQ:MSFT"]
        if aapl.close[0] > msft.close[0]:
            self.target_weights({"NASDAQ:AAPL": 0.8, "cash": 0.2})
```

## Symbol 对应规则

### TradingView

TradingView 数据建议使用 `EXCHANGE:SYMBOL`：

```python
provider.history_ohlc("NASDAQ:AAPL", start="2024-01-01")
provider.history_ohlc(["NASDAQ:AAPL", "NASDAQ:MSFT"], start="2024-01-01")
```

输出的 `symbol` 层保持 TradingView 形式，例如 `NASDAQ:AAPL`。

如果调用时传入裸 symbol，需要同时提供 `exchange`：

```python
provider.history_ohlc("AAPL", exchange="NASDAQ", start="2024-01-01")
```

### TDX

Provider 的频率区分大小写：`1m` 表示一分钟，`1M` 表示月线。
TDX 与 TradingView 均接受月线别名 `M` / `monthly`，返回的 `attrs["freq"]` 统一为 `1M`。
旧版 TDX 将 `1m` 错误映射为月线；依赖该行为的调用应改用 `1M`。

TDX 输出会归一为 canonical symbol：

```python
provider.history_ohlc("SZ:000001", start="2024-01-01")
provider.history_ohlc("SH:600000", start="2024-01-01")
```

裸 6 位代码会按规则推断交易所；如果无法确定，框架会要求用户显式写 `SH:` 或 `SZ:`，避免把同一个股票映射到错误市场。

```python
# 推荐
"SZ:000001"
"SH:600000"

# 不推荐: 如果存在歧义会抛错
"000001"
```

## 共同有界窗口

Lite通过`self.window(size=20, data=self.datas, ago=0)`取多源面板，默认不传data取单源时间索引OHLCV；Engine通过独立`tradelearn.backtest.history.window(self, size=20, data=self.datas)`接研究组件。共享实现按每源已交付cursor和策略共同决策时点截断后，再应用ago和size，按旧到新返回。

`ago=-1`排除当前可见Bar，未来偏移、非正/非整数size、字段缺失、重复时间索引明确拒绝；历史不足返回现有行，不填值/补Bar/联网。源时区保持，跨naive/aware时钟拒绝。单源`attrs['symbol']`为真实feed名，FeatureSet转换研究标准面板时保留身份并转UTC。修改快照不影响feed。直接传feed集合时共同截止取首feed当前已交付时间，策略调用应传self以使用真实决策时钟。未启动首源返回空窗口。

旧`build_history_panel(datas, lookback=None, *, fields=..., size=None, ago=0)`仅作兼容转换，也使用共同提取；不在Engine新增history_panel/window策略方法。研究不提供DataFrame访问器或公开FeatureDataset。

## DuckDB文件查询

```python
from tradelearn.data import open_dataset
with open_dataset("/authorized/bars/**/*.parquet") as dataset:
    bars = dataset.read(symbols=["NASDAQ:AAPL"], start="2026-01-01", end="2026-06-01")
    close = dataset.read(columns=["close"])
    explorer = dataset.profile(symbols=["NASDAQ:AAPL"])
    explorer.report("/tmp/data.xlsx")
```

Dataset直接查询同schema的本地CSV或Parquet文件，不复制为第二数据库。文件必须有timestamp、symbol和OHLCV；timestamp须带显式时区，返回UTC有序唯一面板，边界start/end均包含。筛选在SQL源端执行，OHLCV验证后投影字段；无匹配行保标准空索引。重复键、缺列、空身份或时区不明拒绝，不自动修复。可用glob或显式路径列表，不支持混合CSV/Parquet；跨文件schema差异拒绝。attrs记录源文件路径、大小/mtime和查询条件，mtime不是内容密码学摘要。`dataset.iter_batches(batch_size=65536, ...)`按相同有序查询输出有界批次，跨批重复键也拒绝；完整消费或关闭迭代器后再复用同一连接。Dataset每次读取源文件，不暗用旧缓存；close/context manager释放连接。

`BarsCache.read(..., symbols=..., start=..., end=..., columns=...)`复用同一DuckDB文件查询，仅读取缓存已覆盖范围，不联网补数；无筛选保持原Parquet读取。BarsCache仍负责已获取Bars的可恢复Parquet与TTL元数据，DuckDBBarsBackend负责显式数据库表。三个职责不合并成隐式副本或自动补数。Provider继续同步返回Bars；tvkit版本、平台及数据许可未合格前保持候选，不默认读取浏览器Cookie。

## 数据源扩展

自定义 provider 只需要返回标准 Bars：

```python
class MyProvider:
    def history_ohlc(self, symbol, *, start=None, end=None, freq="1d"):
        ...
        return bars
```

只要返回的是单标的 OHLCV DataFrame 或多标的 `MultiIndex(timestamp, symbol)` panel，就可以直接接入 Engine / Lite。


DataExplorer 的报告表格快照按数据/索引/列类型/来源属性与内部计算版本自动失效；修改返回表不会污染缓存，重复 HTML/Excel 不重做统计。Tushare 默认 HTTP 客户端仅在显式请求时导入 requests；数据 facade 和自定义 transport 不因此要求 requests。缺依赖给出 research 安装提示，凭据及自定义 transport 错误继续脱敏。

固定宽度Rust重采样从真实秒标签重建索引时显式使用纳秒dtype，避免Pandas 2/3默认表示差异；输入s/ms/us/ns按声明单位转换，真实标签和时区不变，不因此声称原数据有纳秒测量精度。

## 0.3.5共同查询边界

Dataset与DuckDB复用时间、标的和字段筛选；BarsCache的筛选读取复用Dataset。Provider获取、缓存TTL/恢复、本地Dataset查询与策略Feed仍分层，不自动联网补数或修原数据。时间筛选共用UTC转换；Provider保原整日end包含全天，本地查询end为精确包含端点，Feed保自己的BT日期与时区语义。DuckDB先校验完整OHLCV再投影，单选close不能掩盖非法high/low；未知字段与空symbol列表明确拒绝。完整训练/推理链路见[研究指南](research.md)。

### 复权与频率词表（各数据源实际取值）

不同数据源对“复权”用的参数名与取值不同，`none` 的含义也不同。**不要跨数据源直接比较价格水平。**

| 数据源（入口） | 参数 | 取值 | `none` 的实际含义 |
|---|---|---|---|
| TDX `history_ohlc` | 无（固定 `none`） | — | 不复权（`attrs["adjust"] == "none"`） |
| TradingView `history_ohlc` | 无（固定 `none`） | — | 不复权 |
| TradingView `history_window` / `resolve_symbol` | `adjustment=`（默认 `"splits"`） | `none` / `splits` / `dividends` | 不复权；**默认是拆股复权，与 `history_ohlc` 不同** |
| Tushare `history_ohlc` / `security_daily` | `adjust=`（默认 `"none"`） | `none` / `pre` / `post` | 原始不复权价；`pre` 锚定到请求结束日（可用 `anchor=` 改），`post` 按复权因子 |
| Sharadar `security_daily` | `adjust=`（默认 `"none"`） | `none` / `post`（无 `pre`，传入报错） | **拆股已复权价，不是原始价**；`post` = `closeadj`（含分红再投资）缩放 OHLC |
| 标准 Bars `normalize_bars` | `adjust=`（默认 `"pre"`） | `pre` / `post` / `none` | 各 Provider 显式传入自己的值，`attrs["adjust"]` 记录 |

频率写法也区分大小写：`1m` = 一分钟，`1M` = 月；`M` / `monthly` 只有 TDX 与 TradingView 接受（归一为 `1M`），Tushare 只接受 `1d` / `1w` / `1M`，Sharadar 只有日线。TradingView 的分辨率写法（`60`、`1D`、`1W`）只出现在 `history_window` 与报告 `timeframe`，与 `freq` 不是同一套。

<a id="market-reference-data"></a>

## 市场参考数据

`from tradelearn.data import reference_data_provider` 使用现有 Tushare Provider 提供中国市场参考数据。`reference_data_provider("CN")` 从调用方的 `token=` 参数或 `TUSHARE_TOKEN` 环境变量获得凭据。默认 HTTP 传输使用 `[research]`，也可显式传入测试或自定义 `transport`。`reference_data_provider("US", token=<api_key>)` 使用 `SharadarProvider`（Sharadar Prices 订阅）：`index_daily_close` 为基金（如 SPY）`closeadj`（含分红再投资）；`security_daily` 的 `adjust="none"` 为 Sharadar 拆股调整价，`"post"` 为按 `closeadj/close` 缩放 OHLC；`security_industry` 为 Sharadar `sector`（当前快照，非逐日历史）。`index_weights` 为每月最后一个有行情的交易日的 S&P 500 当日成员 × Sharadar `daily.marketcap` 市值加权（非自由流通调整，是指数权重的近似）；`daily_basic` 给 `pb`、`total_mv`（美元）与 `turnover_rate`（%，股本=marketcap÷收盘价）。`JP` 返回 `UnsupportedReferenceMarketError`，包含 `market` 属性。

| 方法 | 返回值 |
|---|---|
| `index_daily_close(index, start, end)` | 价格指数收盘序列，索引为无时区的交易日 |
| `index_weights(index, start, end)` | 实际公布的月度快照，列为 `date`、`symbol`、`weight`。权重为小数 |
| `security_industry(symbol, as_of)` | 申万三级行业代码及名称字典（`l1_code`、`l1_name` 等）。按纳入日含、移出日不含选取，缺失返回 `None`，历史冲突抛出 `ValueError` |
| `security_daily(symbol, start, end, adjust="none")` | 标准 Bars，索引为 `(timestamp, symbol)`。选择 `pre` 时复权锚定到请求结束日 |
| `daily_basic(symbol, start, end)` | 按交易日索引的估值和流动性表，含 `close`、`turnover_rate`、`pe`、`pe_ttm`、`pb`、`dv_ttm`、`total_mv`、`circ_mv`。换手率和股息率用百分数，市值用万元 |

范围端点均包含。指数须有来源后缀，例如 `000300.SH`。标的日线可用 `reference_data_provider("CN", cache=BarsCache(...))` 复用 Parquet 缓存，缓存键涵盖日期范围和复权方式。其余参考快照按请求读取。消费端核验月度快照覆盖后，可用合格价格将上一快照权重漂移到下一快照之前的日期。没有参考数据的历史区间按缺失处理。

[Tushare 指数权重](https://tushare.pro/document/2?doc_id=96) · [申万历史成分](https://tushare.pro/document/2?doc_id=335) · [每日指标](https://tushare.pro/document/2?doc_id=32)

`SharadarProvider.fetch_all(years=5, benchmark="SPY")` 返回研究所需的原始 SEP、SFP、TICKERS、SP500 和 ACTIONS 表。批量导出按 SP500 历史成员裁剪，SFP 仅保留基准。
`fetch_daily(day, window_start=..., years=5, benchmark="SPY")` 返回当日 SP500、成员 TICKERS、基准 SFP 及整窗 SEP。整窗重新读取会纳入供应商对 `closeadj` 的回溯修订。未发布日返回空的成员表。

### SPY 与行业基金持仓

安装 `trade-learn[research]`。通过 `market_data_provider` 获取，构造时可指定私有缓存目录。日线与复权价格由 `SharadarProvider` 提供，本节不涉及。

- `market_data_provider("ssga", cache_root=...)` 的 `refresh()` 下载 SPY 和 11 只 Select Sector SPDR 的官网工作簿，核对 12 个持仓日期一致后归档：解析结果存为当日 parquet，12 个原始 xlsx 原样存到 `raw/<持仓日期>/<基金>.xlsx`（官网无历史，解析口径以后可能改）。本地 parquet 丢失或解析口径变化时，把某日 `raw/<日期>/` 的 12 个文件经 `transport=lambda fund: Path(...).read_bytes()` 交给同一个提供者再 `refresh()` 即可重建。`snapshot(date)` 和 `members_on(date)` 读取当日归档，缺档时抛出 `FileNotFoundError`。`index_weights("SPY", start, end)` 返回区间内已归档的观测，权益权重按合计归一为 1。每只 SPY 成分的 GICS 一级行业取自同日所属的行业 ETF。行业 ETF 独有的持仓不纳入 SPY 权重，重复归类会报错。未匹配的成分查询 `security_industry` 时返回 `None`，可用 `snapshot(date)` 核验成分和权重覆盖。官网入口提供最新文件，历史日期依靠逐日归档。持仓日期与文件发布时间可能不同，做事前决策时以实际取数时间为准。工作簿及持仓缓存限个人自用。

[State Street SPY](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy)
