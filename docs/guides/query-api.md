# 程序化读取：`tradelearn.sentinel`

用查询密钥只读取自己的复盘结果、指标和原始日志。`tradelearn.sentinel` 是平台的只读查询客户端（`lq-query`，`leafquant.sts.v1` 签名连接）。

## 取得查询凭据

登录 Sentinel 首页 → 打开右上角「接入指南」→ 第 5 节「用程序读取数据」→ 点击「生成查询密钥」（已有密钥时为「轮换查询密钥」）。密钥只显示一次，请立即保存为 JSON（`{"access_key_id": "...", "secret_access_key": "..."}`）。该密钥只用于程序化只读查询，不能用于日志发送，也不能写入代码仓库。

## 写脚本：SQL

人写代码时用 SQL：自己写语句，按 `day` 取数、翻页，灵活但要遵守下面的准入规则。


```python
from tradelearn.sentinel import QueryClient

client = QueryClient({"access_key_id": "AKIA...", "secret_access_key": "..."})
client.connect()                       # 签名连接，有效期约 60 秒。过期后签名客户端会自动 connect() 一次再重试；委托连接不重连
info = client.describe()               # 开放的接口、可查的指标族、策略绑定（binding_id/generation）及视图
binding_id = info["bindings"][0]["binding_id"]

generation = info["bindings"][0]["generation"]        # 字符串，原样传回；不带 generation 会把该绑定的多个代次混在一起

rows = client.sql(
    "select day, binding_id, pnl_total, daily_return "
    "from leafquant_batch.review_daily_v where binding_id = $1 and generation = $2 and day = $3",
    [binding_id, generation, "20261218"],
)
files = client.files(binding_id, "20261218")
```

- **先 `describe()` 再查询**：`describe()` 返回开放接口 `apis`、绑定列表 `bindings`（含 `binding_id`、`generation`、`visible_rows`）、可查询表/视图及列 `sources`、指标范围 `metrics`、限额 `limits` 与 `day_format`（`YYYYMMDD`）。
- **`sql` 的写法（线上实测）**：必须写明列名，`select *` 会被拒绝（`SQL_NOT_PERMITTED`）；视图名必须带 `leafquant_batch.` 前缀，不带前缀同样被拒绝；`count(*)` 可用；参数按 `$1…$n` 顺序传入。已登记关系包括元数据表 `results` 以及 6 个有界视图（`review_fills_v`、`review_roundtrips_v`、`review_exec_fills_v`、`review_cost_hist_v`、`review_daily_v`、`review_attribution_v`），具体列集合以 `describe()["sources"]` 为准。
- **按口径解释数字**：`describe()["sources"][i]["definitions"]` 给出每个视图、每个字段的口径（单位、符号、归日规则、缺值含义），与 Sentinel 复盘页同一来源；`undefined_columns` 列出尚无口径的字段，只描述、不推断。
- **固定地址，不拼路径**：地址默认为 `https://sentinel.leafquant.com`，不需要也不能带路径或自行拼接 `/api/query/v1/...`。
- **凭据安全**：密钥不要写进代码仓库，也不要交给他人或智能体；通过环境变量或本地只读文件在运行时加载。

## 调用

| 调用 | 说明 |
|---|---|
| `connect()` | 取挑战、本地签名、换连接令牌；密钥不会发送 |
| `describe()` | 列出开放的接口、指标族、策略绑定，以及可查询的视图与列（`sources`）|
| `sql(statement, parameters=())` | 复盘结果与实测成本视图（见 `describe()["sources"]`），只读，必须按 `day` 取数；单次默认最多 3 秒、500 行（`describe()["limits"]` 给出当前值）；超时返回 HTTP 504 `QUERY_TIMEOUT`（「查询超时，请缩小日期范围」），抛 `QueryError`（`status == 504`、`code == "QUERY_TIMEOUT"`），缩小 `day` 范围或少取列即可 |
| `records(binding_id, file_key, *, offset=0, kinds=None, max_bytes=...)` | 按记录类型取完整日志记录；按 `next_offset` 翻页直到 `complete` |
| `files(binding_id, day)` | 列出该日的日志文件（`file_key`）；`day` 接受 `YYYYMMDD`、`YYYY-MM-DD` 或 `date`，与 `RestrictedQuery` 共用同一个解析函数，发给服务端的仍是 `YYYYMMDD` |
| `download(binding_id, file_key)` | 下载完整原文；传输中断会抛错 |
| `metrics(endpoint, **params)` | 查询已登记指标族（受 `describe()["metrics"]` 范围与 `max_range_seconds` 限制）；`endpoint` 取 `query / query_range / series / labels / label_values`，时间参数是 Unix 秒的**字符串**，见下节示例 |
| `logs(binding_id=..., start=..., end=..., kind=None, contains=None, limit=100)` | 按绑定取原始日志行；`start`/`end` 为 RFC3339 UTC 秒（`2026-11-27T00:00:00Z`），范围至多 30 天，`limit` 1–1000；只接受这些参数 |

请求失败抛 `QueryError`（含 `status` 与 `code`）。只能读取自己的策略，没有任何写入能力。

## 指标：`metrics()` 完整示例

`describe()["metrics"]` 给出指标族 `families`、允许的 `endpoints`、`max_range_seconds`（7 天）和**每个可查绑定**的标签对应关系：

```python
info = client.describe()
m = info["metrics"]
# m["bindings"] == [{"binding_id": "...", "name": "显示名或 None", "strategy_id": "原生策略 ID", "metric_strategy": "k-…"}, ...]
b = m["bindings"][0]
family = m["families"][0]            # 例如 "strategy_trade_window"
now = 1798790000                      # Unix 秒（示例值）；参数一律是字符串

# 指标序列上的 `strategy` 标签 = metric_strategy（新登记的绑定是生成的 k-…，不等于原生策略 ID）；
# 原生策略 ID 在标签 business_strategy_id 上。按哪个过滤都行，但 strategy="<原生 ID>" 会得到空集。
client.metrics("query", query=f'last_over_time({family}{{strategy="{b["metric_strategy"]}"}}[6h])', time=str(now))
client.metrics("query", query=f'last_over_time({family}{{business_strategy_id="{b["strategy_id"]}"}}[6h])', time=str(now))
client.metrics("label_values", label="strategy", start=str(now - 3600), end=str(now))
client.metrics("series", **{"match[]": [family], "start": str(now - 3600), "end": str(now), "limit": "50"})
client.metrics("query_range", query=f'{family}{{strategy="{b["metric_strategy"]}"}}',
               start=str(now - 3600), end=str(now), step="60")     # step 为整数秒字符串，点数不超过上限
```

- `name` 是 Sentinel 里的显示名；中央登记没有时为 `None`。`tradelearn.sentinel` 只原样转发 `metrics()` 的参数，不会替你把策略名换成标签，所以先 `describe()` 再取值。
- 同一份日志的原始行：`client.logs(binding_id=b["binding_id"], start="2026-11-27T00:00:00Z", end="2026-11-28T00:00:00Z", kind="chunk", limit=100)`。

## 给智能体：结构化查询

智能体或工具调用用结构化查询（`RestrictedQuery`）：不接受自由 SQL，范围锁死——只能查已登记的有界视图，绑定、代次与日期区间由构造参数强制追加。绑定、代次和日期区间由构造参数强制追加，不能在查询里改写；`binding_id`、`generation`、`tenant_id` 不可选、不可筛；只允许 `= <> < > <= >=` 条件（AND 连接）与 `count/sum/avg/min/max` 聚合；每次最多 200 行、30000 字符，超出截断并标记 `truncated`。

```python
from tradelearn.sentinel import QueryClient, RestrictedQuery

client = QueryClient(credentials)
client.connect()
info = client.describe()
binding = info["bindings"][0]
query = RestrictedQuery(client, binding["binding_id"], binding["generation"], "20261201", "20261207")
query.views()   # {视图: {"schema", "all_columns", "columns", "definitions", "undefined_columns"}}；可选的是 columns（已去掉 tenant_id/binding_id/generation），all_columns 只是该视图的完整列清单
out = query.run({"view": "review_fills_v", "select": ["symbol", "sum(quantity)"],
                 "where": [["side", "=", "buy"]], "group_by": ["symbol"], "order_by": ["sum(quantity) desc"], "limit": 20})
out["columns"], out["rows"], out["truncated"]
```

被拒绝的参数抛 `QueryRejected`（消息可直接给用户或模型看）。服务端的 SQL 准入仍会再审一次。

## 服务端会话委托连接

复盘页这类服务以「当前登录客户」身份取数时，不持有程序密钥：Sentinel 为该登录会话签发一条约 60 秒的会话委托连接，服务用它构造客户端。授权版本变更或应用授权撤销后立即失效，过期需向 Sentinel 重新取得；`connect()` 对它不可用。

```python
client = QueryClient.delegated(connection_id, "http://lq-query:8010", internal=True)  # internal：运行时网络内的服务间地址
RestrictedQuery(client, binding_id, generation, start, end).run({...})
```

`internal=True` 只给服务间地址放开明文 http；客户程序的 `QueryClient(credentials, ...)` 仍只接受 `https://sentinel.leafquant.com`（或回环地址测试）。
