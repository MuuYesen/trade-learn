# 程序化读取：`tradelearn.query`

用查询密钥只读取自己的复盘结果、指标和原始日志。查询密钥在 Sentinel 的接入页生成（只显示一次，可随时轮换），只能查询，不能用于日志发送。

## 最小示例

```python
from tradelearn.query import QueryClient

client = QueryClient({"access_key_id": "AKIA...", "secret_access_key": "..."})
client.connect()                       # 签名连接，有效期约 60 秒，过期后重新 connect()
info = client.describe()               # 开放的接口、可查的指标族、你的策略绑定（binding_id）
binding_id = info["bindings"][0]["binding_id"]

rows = client.sql(
    "select day, binding_id, pnl_total, daily_return from leafquant_batch.review_daily_v where day = $1",
    ["20261218"],
)
files = client.files(binding_id, "20261218")
```

- `sql` 的写法（线上实测）：必须写明列名，`select *` 会被拒绝（`SQL_NOT_PERMITTED`）；视图名必须带 `leafquant_batch.` 前缀，不带前缀同样被拒绝；`count(*)` 可用。可用的视图与列见 `describe()["sources"]`。
- 地址默认为 `https://sentinel.leafquant.com`，不需要也不能带路径。
- 密钥不要写进代码仓库，用环境变量或本地文件读取。

## 调用

| 调用 | 说明 |
|---|---|
| `connect()` | 取挑战、本地签名、换连接令牌；密钥不会发送 |
| `describe()` | 列出开放的接口、指标族、策略绑定，以及可查询的视图与列（`sources`）|
| `sql(statement, parameters=())` | 复盘结果视图（成交、回合、执行成交、成本分布、日结、归因），只读，必须按 `day` 取数；单次最多 1 秒、500 行 |
| `records(binding_id, file_key, offset=0, kinds=None, max_bytes=...)` | 按记录类型取完整日志记录；按 `next_offset` 翻页直到 `complete` |
| `files(binding_id, day)` | 列出该日的日志文件（`file_key`） |
| `download(binding_id, file_key)` | 下载完整原文；传输中断会抛错 |
| `metrics(endpoint, **params)` | 查询指标 |

请求失败抛 `QueryError`（含 `status` 与 `code`）。只能读取自己的策略，没有任何写入能力。
