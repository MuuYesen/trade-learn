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
from tradelearn.data import data_provider

provider = data_provider("tradingview")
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
    def history_ohlc(self, symbol, *, start=None, end=None, freq="1d", adjust="none"):
        ...
        return bars
```

只要返回的是单标的 OHLCV DataFrame 或多标的 `MultiIndex(timestamp, symbol)` panel，就可以直接接入 Engine / Lite。


DataExplorer 的报告表格快照按数据/索引/列类型/来源属性与内部计算版本自动失效；修改返回表不会污染缓存，重复 HTML/Excel 不重做统计。Tushare 默认 HTTP 客户端仅在显式请求时导入 requests；数据 facade 和自定义 transport 不因此要求 requests。缺依赖给出 research 安装提示，凭据及自定义 transport 错误继续脱敏。

固定宽度Rust重采样从真实秒标签重建索引时显式使用纳秒dtype，避免Pandas 2/3默认表示差异；输入s/ms/us/ns按声明单位转换，真实标签和时区不变，不因此声称原数据有纳秒测量精度。

## 0.3.5共同查询边界

Dataset与DuckDB复用时间、标的和字段筛选；BarsCache的筛选读取复用Dataset。Provider获取、缓存TTL/恢复、本地Dataset查询与策略Feed仍分层，不自动联网补数或修原数据。时间筛选共用UTC转换；Provider保原整日end包含全天，本地查询end为精确包含端点，Feed保自己的BT日期与时区语义。DuckDB先校验完整OHLCV再投影，单选close不能掩盖非法high/low；未知字段与空symbol列表明确拒绝。完整训练/推理链路见[研究指南](research.md)。

## 入口：`data_provider`

按**数据源名**取 Provider，不按国家：

```python
from tradelearn.data import data_provider

p = data_provider("tushare", token="...", cache=...)  # tdx | tradingview | tushare | sharadar | ssga
p.history_ohlc("600000.SH", start="2024-01-01", end="2024-06-30", freq="1d", adjust="pre")
```

旧入口 `market_data_provider` / `reference_data_provider` 已删除，调用即 `ImportError` 并写出 `data_provider`。某个源没有的方法抛 `UnsupportedCapabilityError`（中文，并列出该源可用方法），不再是 `AttributeError`。

### 构造参数

| 源 | 关键字 | 说明 |
|---|---|---|
| `tdx` | `host`, `port`, `timeout`, `count`, `client_factory` | `client_factory` 注入通达信客户端 |
| `tradingview` | `username`, `password`, `n_bars`, `client_factory` | `client_factory` 注入 TradingView 客户端。经旧 tvDatafeed 注入时只接受 `adjust="none"`；`split` / `dividend` 报错。只有默认的 `TradingViewTransport` 才保证复权取值生效，且 `none` = 原始价 |
| `tushare` | `token`, `transport`, `cache` | `cache` 是 `BarsCache` 对象。`transport(api, params, fields)` |
| `sharadar` | `token`, `transport`, `cache`, `http` | `transport(route, params)`。`cache` 目前只保存、读取路径未使用（历史遗留）。`http` 是可选 HTTP 客户端 |
| `ssga` | `cache_root`, `transport` | `cache_root` 是 SSGA 存档目录，与上面的 `cache=`（`BarsCache`）不是同一个东西。`transport(fund) -> bytes` |

`tdx` / `tradingview` 目前没有 `cache=`。

### 方法（各源同名同签名；标的/指数可位置传入，其余一律关键字）

| 方法 | 签名 |
|---|---|
| `history_ohlc` | `(symbol, *, start=None, end=None, freq="1d", adjust="none")`；TradingView 另有 `exchange=`，Tushare 另有 `anchor=` |
| `history_window` | 仅 TradingView：`(symbol, resolution, *, count=300, to=None, forward=False, adjust="none")` |
| `search` / `resolve` | `(query)` / `(symbol)` |
| `index_daily_close` / `index_weights` / `daily_basic` | `(index 或 symbol, *, start, end)` |
| `security_industry` | `(symbol, *, as_of)` |
| `members_on` | `(as_of)` |

日期参数 `start` / `end` / `as_of` / `to` / `day` 接受 `'YYYY-MM-DD'`、`'YYYYMMDD'`、`date` / `datetime`。旧方法名 `security_daily`、`resolve_symbol`、`search_symbols`、`stocksearch` 调用即报错并写出新名。

### 支持矩阵

| 方法 | tdx | tradingview | tushare | sharadar | ssga |
|---|---|---|---|---|---|
| `history_ohlc` | ✓ | ✓ | ✓ | ✓（仅 `1d`） | ✗ |
| `history_window` | ✗ | ✓ | ✗ | ✗ | ✗ |
| `search` | ✗ | ✓ | ✓ | ✗ | ✗ |
| `resolve` | ✓ | ✓ | ✓ | ✗ | ✗ |
| `index_daily_close` | ✗ | ✗ | ✓ | ✓ | ✗ |
| `index_weights` | ✗ | ✗ | ✓ | ✗ | ✓（仅 SPY） |
| `security_industry` | ✗ | ✗ | ✓ | ✓（当前快照） | ✓ |
| `daily_basic` | ✗ | ✗ | ✓ | ✗ | ✗ |
| `members_on` | ✗ | ✗ | ✗ | ✓ | ✓ |

Sharadar **没有** `index_weights` 与 `daily_basic`。

### 复权与频率词表

各 Provider 的 `adjust` 默认一律 `"none"`。取值：`none` / `split` / `dividend` / `pre` / `post`。不支持的取值抛中文错误并写出该源可选值。**不要跨数据源直接比较价格水平。**

| 数据源 | `adjust` 取值 | 说明 |
|---|---|---|
| TDX | 仅 `none` | 不复权 |
| TradingView `history_ohlc` / `history_window` / `resolve` | `none` / `split` / `dividend` | 默认 `none` = 原始价。`history_window` / `resolve` 在 0.6.x 传输层默认是 `splits`，0.7.0 起不传 `adjust` 不再拆股复权。旧值 `splits` / `dividends`、旧参数 `adjustment=` 报错并写出新名 |
| Tushare | `none` / `pre` / `post` | `pre` 锚定请求结束日（可用 `anchor=` 改）；`post` 按复权因子 |
| Sharadar | **必须显式** `split` 或 `dividend` | 没有未复权价。不传或传 `none` 报错，并给出可照抄的 `adjust="split"`。`split` = 0.6.x 的 `none`（拆股已复权，数值不变）；`dividend` = 0.6.x 的 `post`（`closeadj` 缩放 OHLC）。旧值 `post` 报错并写出 `dividend` |

```python
sharadar = data_provider("sharadar", token="...")
bars = sharadar.history_ohlc("AAPL", start="2024-01-01", end="2024-01-31", adjust="split")
```

`normalize_bars` 是底层函数，默认仍是 `adjust="pre"`，与各 Provider 的默认 `"none"` 不同；各 Provider 会显式传入自己的规范值，`attrs["adjust"]` 记录该值。

频率：`1m` = 一分钟，`1M` = 月。`history_window` 的 `resolution`（如 `"60"`、`"1D"`）与 `freq` **不是同一套**。`exchange=` 仅 TradingView，`anchor=` 仅 Tushare；传给别家报中文错误。

<a id="market-reference-data"></a>

## 市场参考数据

```python
cn = data_provider("tushare", token="...")           # 或环境变量 TUSHARE_TOKEN
us = data_provider("sharadar", token="...")
spy = data_provider("ssga", cache_root="...")
```

| 方法 | 返回值 |
|---|---|
| `index_daily_close(index, *, start, end)` | 收盘序列。Tushare 为指数收盘；Sharadar 为基金（如 SPY）`closeadj` |
| `index_weights(index, *, start, end)` | Tushare 为月度快照；SSGA 为已归档的 SPY 观测。列为 `date`、`symbol`、`weight` |
| `security_industry(symbol, *, as_of)` | Tushare 为申万历史行业；Sharadar 为当前 `sector` 快照；SSGA 为当日 GICS |
| `history_ohlc(symbol, *, start, end, freq="1d", adjust=...)` | 标准 Bars。Sharadar 必须显式写 `adjust="split"` 或 `"dividend"` |
| `daily_basic(symbol, *, start, end)` | 仅 Tushare |
| `members_on(as_of)` | Sharadar 为当日 S&P 500 成员；SSGA 为当日 SPY 快照 |

范围端点均包含。指数须有来源后缀，例如 `000300.SH`。Tushare 日线可用 `cache=BarsCache(...)`。

[Tushare 指数权重](https://tushare.pro/document/2?doc_id=96) · [申万历史成分](https://tushare.pro/document/2?doc_id=335) · [每日指标](https://tushare.pro/document/2?doc_id=32)

`SharadarProvider.fetch_all(years=5, benchmark="SPY")` 返回研究所需的原始 SEP、SFP、TICKERS、SP500 和 ACTIONS 表。批量导出按 SP500 历史成员裁剪，SFP 仅保留基准。
`fetch_daily(day, window_start=..., years=5, benchmark="SPY")` 返回当日 SP500、成员 TICKERS、基准 SFP 及整窗 SEP。整窗重新读取会纳入供应商对 `closeadj` 的回溯修订。未发布日返回空的成员表。

### SPY 与行业基金持仓

安装 `trade-learn[research]`。通过 `data_provider("ssga", cache_root=...)` 获取。日线与复权价格由 Sharadar 提供，本节不涉及。

- `refresh()` 下载 SPY 和 11 只 Select Sector SPDR 的官网工作簿，核对 12 个持仓日期一致后归档：解析结果存为当日 parquet，12 个原始 xlsx 原样存到 `raw/<持仓日期>/<基金>.xlsx`（官网无历史，解析口径以后可能改）。本地 parquet 丢失或解析口径变化时，把某日 `raw/<日期>/` 的 12 个文件经 `transport=lambda fund: Path(...).read_bytes()` 交给同一个提供者再 `refresh()` 即可重建。`snapshot(as_of)` 和 `members_on(as_of)` 读取当日归档，缺档时抛出 `FileNotFoundError`。`index_weights("SPY", start=..., end=...)` 返回区间内已归档的观测，权益权重按合计归一为 1。每只 SPY 成分的 GICS 一级行业取自同日所属的行业 ETF。行业 ETF 独有的持仓不纳入 SPY 权重，重复归类会报错。未匹配的成分查询 `security_industry` 时返回 `None`，可用 `snapshot(as_of)` 核验成分和权重覆盖。官网入口提供最新文件，历史日期依靠逐日归档。持仓日期与文件发布时间可能不同，做事前决策时以实际取数时间为准。工作簿及持仓缓存限个人自用。

[State Street SPY](https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy)
