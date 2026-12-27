# 程序化读取：`tradelearn.sentinel` / `tradelearn.query`

用查询密钥只读取自己的复盘结果、指标和原始日志。`tradelearn.sentinel` 与 `tradelearn.query` 指向同一只读客户端实现（`lq-query`，`leafquant.sts.v1` 签名连接）。

## 取得查询凭据

登录 Sentinel 首页 → 打开右上角「接入指南」→ 第 5 节「用程序读取数据」→ 点击「生成查询密钥」（已有密钥时为「轮换查询密钥」）。密钥只显示一次，请立即保存为 JSON（`{"access_key_id": "...", "secret_access_key": "..."}`）。该密钥只用于程序化只读查询，不能用于日志发送，也不能写入代码仓库。

## 最小示例

```python
from tradelearn.sentinel import QueryClient

client = QueryClient({"access_key_id": "AKIA...", "secret_access_key": "..."})
client.connect()                       # 签名连接，有效期约 60 秒，过期后重新 connect()
info = client.describe()               # 开放的接口、可查的指标族、策略绑定（binding_id/generation）及视图
binding_id = info["bindings"][0]["binding_id"]

rows = client.sql(
    "select day, binding_id, pnl_total, daily_return "
    "from leafquant_batch.review_daily_v where binding_id = $1 and day = $2",
    [binding_id, "20261218"],
)
files = client.files(binding_id, "20261218")
```

- **先 `describe()` 再查询**：`describe()` 返回开放接口 `apis`、绑定列表 `bindings`（含 `binding_id`、`generation`、`visible_rows`）、可查询表/视图及列 `sources`、指标范围 `metrics`、限额 `limits` 与 `day_format`（`YYYYMMDD`）。
- **`sql` 的写法（线上实测）**：必须写明列名，`select *` 会被拒绝（`SQL_NOT_PERMITTED`）；视图名必须带 `leafquant_batch.` 前缀，不带前缀同样被拒绝；`count(*)` 可用；参数按 `$1…$n` 顺序传入。已登记关系包括元数据表 `results` 以及 7 个有界视图（`review_fills_v`、`review_roundtrips_v`、`review_exec_fills_v`、`review_cost_hist_v`、`review_daily_v`、`review_attribution_v`、`measured_cost_params_v`），具体列集合以 `describe()["sources"]` 为准。
- **固定地址，不拼路径**：地址默认为 `https://sentinel.leafquant.com`，不需要也不能带路径或自行拼接 `/api/query/v1/...`。
- **凭据安全**：密钥不要写进代码仓库，也不要交给他人或智能体；通过环境变量或本地只读文件在运行时加载。

## 调用

| 调用 | 说明 |
|---|---|
| `connect()` | 取挑战、本地签名、换连接令牌；密钥不会发送 |
| `describe()` | 列出开放的接口、指标族、策略绑定，以及可查询的视图与列（`sources`）|
| `sql(statement, parameters=())` | 复盘结果与实测成本视图（见 `describe()["sources"]`），只读，必须按 `day` 取数；单次最多 1 秒、500 行 |
| `records(binding_id, file_key, offset=0, kinds=None, max_bytes=...)` | 按记录类型取完整日志记录；按 `next_offset` 翻页直到 `complete` |
| `files(binding_id, day)` | 列出该日（`YYYYMMDD`）的日志文件（`file_key`） |
| `download(binding_id, file_key)` | 下载完整原文；传输中断会抛错 |
| `metrics(endpoint, **params)` | 查询已登记指标族（受 `describe()["metrics"]` 范围与 `max_range_seconds` 限制） |

请求失败抛 `QueryError`（含 `status` 与 `code`）。只能读取自己的策略，没有任何写入能力。
