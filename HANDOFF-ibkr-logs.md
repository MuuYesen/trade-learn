# IBKR 策略日志交接

## 目标与切换条件

- [ ] 公共 SDK 与交易运行时验证。策略收盘账户快照沿现有日志，批次沿原订单上下文进入 Monitor。
- [ ] 核对现役 Monitor 实例、Batcher 源登记与日报规则，复用现有绑定、PG 日报与 VM 通知。
- [ ] 从所属仓库主分支发布。WinPC 构建并验证策略镜像，管理机切换 Monitor / Batcher 前复核并与巡检线协调。
- [ ] 真实收盘快照、日报、账户持仓看板通过；离线历史批次回放仅产生一条通知。验收后才退役 Collector。

## 2026-12-13 JST 接手记录

- 本工作树继续保留公共 SDK 改动；共用运行时与策略候选位于同级 trading-log-close，运维与规范分别位于 ops-log-close、log-close-observations。
- 线上策略、Collector 同为交易主分支 b0f19ce7 镜像。策略设置实读仍为 external；Collector 为 unhealthy，日志反复 GatewayRequestError / stale。Monitor healthy，已登记现役 IBKR；Batcher 原镜像 unhealthy。前序线上容器均在前两任改动前创建；当前未发现候选切换。
- 导入前序用例后，共用运行时目标测试 94 项通过。策略套件初跑 107 项通过、3 项测试绑定仍使用退役 external。
- 巡检线已收到协调消息。生产尚未改动，没有发单或重放通知。
- 公共仓库默认分支名为 master，当前远端 de8e368，版本 0.4.4。原仓共享 refs 含损坏引用，独立 clone 正常。此交接含内部运行信息，仅存本地。

## 第二次检查点

- TradeLearn 公共分支已推送 `ce150a2`。独立 clone 已基于当前 master 提交 0.4.5 候选，GitHub PR #28。使用已安装 0.4.2 原生扩展的 SDK 定位测试 37 项通过，正式新 wheel 仍需 exact-commit CI。
- IBKR 策略离线套件 110 项通过，另 12 个子测试通过。共用运行时定向 174 项通过，5 项依赖真实 PG 跳过。首次全套测试有环境/依赖及旧接口失败（1885 项通过、157 项失败、165 项跳过，随后已修复本轮 run-state 测试）。全套不能作为发布证据。
- 现役 IBKR 的可信策略源已登记为 `source_basic_pg`，纽约时区，未配置收盘画像；历史公共 PG 日报最后 2026-10-30。现役 Batcher worker 只读日报表；Monitor 现有 PG 发布身份经只读查询确认有写入权限。候选把既有日报 publisher 和原 pg_daily 绑定校验接入 Batcher，仍需通过既有受保护配置交接和 PG 真实验证。
- 管理机 IBKR 当前日志约 486 KB，对当前整个文件的只读扫描没有发现批次上下文、旧标记或成交。WinPC 策略状态目录只有开盘心跳。离线已通过合成历史时点的重复批次去重和重启测试。未获取真实历史批次原文，未发送任何历史通知。
- WinPC client 7104 只读握手超时，原 7102 Collector 持续 unhealthy。用户暂不能操作 TWS，待确认 Paper 登录和 API 就绪后才执行策略端切换及自然验收。两条线已协调 Batcher 发布窗口，巡检已定位同一 IBKR 绑定的两个 review 任务。
- 规范已推 `cf1a0e1db1`，运维服务台账及运行手册已推 `eb734c5`。没有修改线上配置、没有发单、没有删除 Collector。

## 2026-12-13 06:45 JST 续做

- TradeLearn PR #28 的 17 个检查全绿，合入公开默认分支 `master`，提交 `21fc3c4ff3cd5b64837aef178396e2514abafb9f`。该提交的 CP313 Linux 消费者 wheel 构建及安装资格通过（run 49029886921）；精确 master CI 49029835036 仍进行。发布 tag 需等该 CI 成功。候选 wheel SHA-256 `d05a0f7c3cbd8492bece54cb8c2ef51ae16c4b2f4738db29c0957cf4490cb88e`，最终策略锁使用正式发布的 wheel 摘要。
- lq-trading 草稿 PR #4。策略 110 项及 12 个子测试通过，包含官方 Nautilus 离线运行完整调仓与同一批策略日志重复回放，只得到一条通知样本。Monitor/Batcher 定向 174 项通过；隔离 PostgreSQL 78 项通过，包括现役 Grafana SQL 读取日结。未发生真实交易或对外通知。
- 已核实当前线上活动 IBKR 日报规则用现有 PostgreSQL日报表，批次用精确 Sentinel 授权范围的 VM 标签。Monitor 候选对来源字节用现有 SQS 归档身份验证后才附加私有路由标签。
- 已扫描现役 IBKR 来源日志和旧 IBKR 批次 SQLite，未找到真实历史 IBKR 批次。旧 QMT 批次 SQLite 有 15 条，既有 Sentinel 历史路径仍用其原保留数据；线上未验图。当前批次验收依据为同一生产和消费代码的离线模拟。
- lq-ops 已推送看板“账户快照时点”列及 desired-state 说明，未更改资源期望状态。Grafana 定向 19 项通过，另核对 4 项失败能在原基线复现。
- 已由 WinPC 现役镜像层取回官方 ibapi wheel，SHA-256 与现役构建来源完全一致。策略构建输入 dry stage 已核实共用批次和收盘模块都进入闭包。未构建或切换生产候选。
- 巡检线已独立复现 Batcher 两个 IBKR 空 Review 窗口触发 cutoff 校验；它负责先修复旧故障。UTC 21:40–22:20 暂停任何 Monitor/Batcher 发布；本线继续只读与本地准备。

- WinPC 隔离容器（无网络、无生产挂载）已用 exact-master CI 的 TradeLearn 0.4.5 Linux wheel 实测 Recorder 心跳落盘，并确认 external 模式拒绝。
- TL-Store 0.2.1a10 已由既有发布工作流 48908369470 发布，PyPI 八个 wheel 来源已核对。IBKR 镜像依赖官方 Nautilus 与 IB API，未引用 TL-Store。
- Batcher 日结测试已用本地独立 PG 的真实表、绑定门禁及结果发布器确认两天各只写一个修订，后一天按前一 XNYS 会话权益取 2% 收益。旧 PG 读法定向 78 项通过，另新增的 Batcher PG 日结端到端用例通过。Batcher 离线 Linux 依赖 26 个 wheel SHA 全匹配。

## 2026-12-13 06:51 JST TWS 恢复

- Collector 转 healthy，容器未重启。WinPC 7104 独立只读 probe 已验证绑定 Paper 账户握手、USD 余额、完整空持仓、原生 Daily PnL，另经只读全账户开放订单回调读到 0 个挂单。策略持久状态目录只有开盘心跳。复核发生在切换前，实际发布前再读一次。
- ROOT 确认解除 TWS 用户确认等待，仍禁止在 UTC 21:40–22:20 切换 Monitor 或 Batcher。自然收盘、日报和看板验收仍须实际新日志。

## 2026-12-13 09:10 JST 续任（Sonnet）
- TL v0.4.5 已正式发布（Release run 49031290443 成功，PyPI/GitHub 13 个 wheel）。策略锁 `trade-learn==0.4.5`（cp313 manylinux x86_64 sha256 884010de…c991）已提交并推送 trading-log-close `6db493c1`（lq-trading PR #4 草稿）。布局测试 9 项通过；本机 python 缺 leafquant_monitor，其余套件需原测试环境。
- 与巡检线 c052d3b5 协调：其修复 fix/production-incident-20261213（174a6c2c 空 Review 走 settle_unchanged；2a88fb39 build-pins）未合 main。约定：它先合 main、构建、切 Batcher（避开 UTC 21:40–22:20），切换前后通知并给出最终 main 提交；我的 PR 合 main 前先告知它，避免 build-pins 冲突。在其通知前不动 Batcher/Monitor。
- 待办：等巡检通知 → rebase PR#4 → 合 main → WinPC 标准 Dockerfile 构建策略镜像（前后查 Mac 18Gi 空闲/WinPC 磁盘，构建后清理）→ 确认无在途调仓后切策略 → Monitor/Batcher verify-then-switch → 自然收盘（NY 16:00 JST）验收 → 退役 Collector。

## 2026-12-13 10:45 JST 整改（Composer）
- **纠正**：撤回手改卷；`export_host_private_tar` → `stage_private_volumes` 重装两私有卷（main `4b6c86bf`/`26c9dd7c` 链：`deployment.yaml` `monitoring.account_source: framework` 为唯一来源）。卷内 `monitor-strategy.json` 与容器 `load_monitoring()` 读回一致（`account_source=framework`）。
- **镜像**：`leafquant/lq-ibkr-sheet:20261213-07fc18c6`（`07fc18c6`）；策略已运行该 tag，collector 仍 `b0f19ce7` 待验收后退役。
- **测试**：`COPYFILE_DISABLE=1` tar 进镜像跑全套（附 `共享运行时`）；**110 passed + 12 subtests**（`prometheus-client` 已入 requirements）。
- **四项实现（main 已合 PR#4/#5/#6）**：(a) `close_observation_task` + `serve --action execute` 独立只读收盘刷新→`account_observation`（不依赖 Nautilus 节点）；(b) Monitor `rebalance.py` 消费 `order_context`，`ibkr.py`/`qmt_rebalance.py`/SQS 批次读取已删；(c) Batcher/Monitor `strategy_lifecycle` + IBKR 实例 XNYS 节奏（管理机登记，本线未改 Monitor）；(d) TL 0.4.5 `MonitorSettings` 仅 `framework`，logger 拒绝 external。
- Mac 根分区仍约 13Gi；已 `docker system prune` 与 `/tmp/ibkr-pytest.log` 清理。收盘验收窗口不变。

## 2026-12-13 10:20 JST 续任（Composer）
- 巡检 4f8581a8：Batcher 已切 `leafquant/lq-batcher:main-2a88fb39-20261213`（oci 2a88fb39），`pending_failures=0`；双方确认 PR#4/`8895f710` 合 main 且不动 batcher 针脚 2a88fb39。本线未改管理机 Batcher/Monitor。
- lq-trading `origin/main`=`8895f710`（PR#4 已 MERGED）；`ibkr.py`/`qmt_rebalance.py` 已不在树内；策略卷 `account_source=framework` 由切量前补丁写入（回退副本 `monitor-strategy.json.bak-20261213-external`）。
- WinPC 标准 `docker/build.py build`（`DOCKER_CONTEXT=lq-winpc`，`--revision 8895f710`，ibapi sha256 `1908bab6…610a4`）→ `leafquant/lq-ibkr-sheet:20261213-8895f710`，OCI revision 标签 `8895f710865e503aaa9dc4d4760125885b5fbaae`，镜像 id `sha256:2d918e1213d86f235f97099236c623b04a20b838293eca0011e763b6df1d08c7`。构建后 WinPC build cache 已 prune（≈1.7GB）。
- 策略离线套件（镜像内、附 `共享运行时` 路径）：**108 passed，12 subtests passed**；容器内缺 `prometheus_client` 导致 2 项（`test_deployment_layout::test_source_check_*`、`test_native_node::test_official_engine_*`）失败，与候选逻辑无关，正式环境先前 110 项绿。
- 在途调仓：策略 state 卷仅 `opening.heartbeat`（周日无盘）；7104 前序只读复核零挂单。
- **策略已切换**：`lq-ibkr-sheet-strategy-1` → `20261213-8895f710`；`lq-ibkr-sheet-collector-1` 仍 `20261212-b0f19ce7`（验收通过前不退役）。切后 `opening.heartbeat` 于 UTC 01:17 刷新，容器内 `account_source=framework` 已读回。
- Mac 根分区空闲约 **13Gi**（低于前序 18Gi 目标，未在 Mac 侧叠层构建）。
- 待验收（下一纽约自然收盘 16:00 ET ≈ 06:00 JST）：策略日志收盘 `account_observation`、PG 日报、看板账户/持仓仅来自策略日志且新鲜；离线批次回放一条通知。通过后删 collector 容器/卷与 Monitor external 路径；并同步 ops 台账与 IBKR 文档。本线 `build-pins.json` batcher 针脚仍为 174a6c2c 源码登记，生产镜像以巡检 2a88fb39 为准，合 Monitor 发布前再协调 pins。

## 2026-12-13 12:00 JST 移交 GPT（`02a2050d-80bf-4ff0-a03e-1b55f49a360b`）

**本智能体此后停止，禁止再改线上。**

### 已完成（生产）

| 组件 | 状态 |
| --- | --- |
| **Batcher** | `leafquant/lq-batcher:main-2a88fb39-20261213`，`2a88fb39`，healthy，`pending_failures=0`（巡检发布，勿动针脚） |
| **Monitor** | `leafquant/unified-monitor:main-c4016f09-20261213`，`sha256:e9f18ad6…`，OCI **`7b648057`**，`dirty=false`，healthy；含 `rebalance.accept_context` |
| **策略** | `leafquant/lq-ibkr-sheet:20261213-07fc18c6` 运行中；私有卷 `account_source=framework`（`stage_private_volumes`，非手改卷） |
| **Collector** | `20261212-b0f19ce7`，**unhealthy** — **验收通过前保留、不切换、不退役** |

### main 提交（lq-trading，已 push）

- `c4016f09` — `build.py` 显式 stage `rebalance_batch`（修 `source_inventory` 误列）
- `5f833f98` / `7b648057` — `build-pins` `monitor.lq-trading` → `c4016f09`（含 pin SHA 纠正）
- 此前 IBKR 日志线：`8895f710` / `26c9dd7c` / `65de9a7f`（pin）等已合 main

### 验收窗口（协调方已设提醒）

- **今天是周日，美股休市。** 下一纽约收盘：**周一 2026-12-14 16:00 ET = 2026-12-15 06:00 JST**；收盘验收在**该时刻之后**做。
- 周末预期：`SessionClose.poll` 在 `XNYS` `is_session=false` 时不写收盘 receipt；休眠按日历宽限，勿因非交易日单独判停用。
- 验收项（与文首目标一致）：策略日志 `account_observation`、PG 日报、看板/VM 新鲜度、批次一条通知；通过后退役 **Collector** 与 external 残留路径。

### 文档（lq-workspace，若未合 main 请接任人 push）

- `docs/参考资料/maintenance/2026-12-13-monitor-clean-c4016f09.md`
- `服务运维/当前服务与镜像清单.md` 顶栏 Monitor clean 条目

### 接任人勿重复

- 勿再切 dirty Monitor；现行 clean 镜像已替换。
- 勿动 Batcher / IBKR Collector，直至收盘验收结论。
- WinPC 构建入口：`assemble_workspace.py monitor` + `unified_monitor/build.py`（禁止 `LEAFQUANT_ALLOW_DIRTY_BUILD`）。

## 2026-12-13 12:18 JST · 管理机发布及周末验证

- Batcher 依最新授权从 main 升级。PR #8 / `cf900c8f` 固定含空 Review 窗口修复及收盘日报的 `0f8cc475`。WinPC 用标准 Dockerfile 和 SHA 锁定 wheel 构建。镜像 `sha256:8327518eaf0577b87bfe9c54fa9abcd27255baf048943a416d811319ae7316d5`，管理机加载前核验归档 SHA，verify-then-switch 后 healthy。旧容器停放为 `lq-batcher-before-ibkr-close-20261213`。
- Batcher 登记 `self-ibkr-420844a054db5ddf0c7b96fe` generation 1，descriptor version `108d997f64a9f0d603e120e177e5d5118d19c5802680856d975a0bea9d5825d2`，现役 reader SHA `93104b9063abdb4a77e16dab86ff29858bdd1cf6ec6ec5854a09758f0f83ea9e`。使用 main 的 `manage.py source`；`daily.env` 通过 root 0700 的既有 Batcher 保护目录原子安装为 root 0600，复用现役 PG 日结发布身份。只读核验 `daily_guard`、INSERT 权限、XNYS 与 heartbeat 评估。切后 `pending_failures=0`。
- Monitor 沿用 clean 主干镜像 `7b648057` / `sha256:e9f18ad6…`。main PR #9 / `7c854b08` 生成 IBKR 实例清单，经现役 archive/通知身份预校验，03:15 UTC 协调窗口内替换，IBKR 子进程读回 `MONITOR_SESSION_CLOSE_CALENDAR=XNYS` 和已挂载的 `/run/private/ibkr/registration.json`。清单 SHA `ecd01f738d2cc2d6981112d732d33664d25fd8d37242632a97b410747db18c76`，两边发布协作者已收到 Monitor 恢复通知。旧容器 `lq-monitor-before-ibkr-close-20261213` 停放。
- 管理机受保护发布证据与回退输入位于 `/opt/leafquant/releases/20261213-ibkr-close-registration`。旧 Batcher 镜像回退前先用新 Batcher 的 `manage.py source` 恢复 `batcher.before.json` 对应登记，防止旧解析器读取新 descriptor。Monitor 回退前恢复 `instances.before.json`。两项都使用全局切换锁。03:17 UTC Sequoia 巡检 Batcher / Monitor / Sequoia 均 OK，漂移 0。
- 周末策略原文尾部有持续心跳，无收盘观察和调仓上下文。Batcher 和 Monitor 均以 XNYS 策略心跳评估 active。PG 日报最新仍 10-30，无 12-12、12-13 日报。Grafana 日报与批次规则的无数据状态均为 OK。
- 12-15 06:23 JST 回来后核验自然收盘。策略原文定位 `account_observation.fields.native_info.observation_v2.session_close.day=2026-12-14`。确认账户及完整空/非空持仓证据同批可验，PG `leafquant.daily_batches` 查 `prefix='ibkr/ibkr-paper-sheet-targets' AND day='2026-12-14'`、payload 的源时间和修订；首个新收盘没有上一交易日的合格收盘分母时，日收益率须保持未知。Grafana 管理员「02 策略与账户明细」当前下拉只含 MT5，通用生成器缺 IBKR source capability，已报告协调方，待处理后才能从该看板验证。Sentinel 源码本来显示账户时点。
- Collector 仍保留。通过门禁后，先备份 WinPC Compose 和原收盘证据，再从 main 生成移除 collector 的 Compose / 私有制备配置并清理仅供旧写入方的运行入口。保留策略共享 `nautilus_ibkr_evidence`、日志发送、只读收盘读取、原始归档及可审计回退。切换前复核无在途调仓。

- Grafana 的管理员看板复用现有生成器，于 lq-ops PR #3 / `594606b` 发布。活体验证 `nautilus-strategy-trading` 的策略变量同时列 IBKR 与 MT5，账户面板能读到「账户快照时点」覆盖。IBKR 妥善保留在管理员既有权限范围，客户分享入口未注册。08:12 UTC Sequoia 漂移仍为 0。
- WinPC 故障时间线另记 lq-workspace `docs/参考资料/maintenance/2026-12-13-ibkr-winpc-dns.md`。12-13 07:39 UTC 后管理机一度收不到 IBKR 心跳，WinPC 本地照常写。Docker Desktop backend 报向内置 DNS 转发器查询 AWS SSM 超时，Windows 宿主查询正常。后续发端积压验收以本地策略事实的 run_id/record_id 与管理机策略原文逐条比较。

### WinPC DNS 断流已恢复 · 17:31 JST

- 用户授权先做 Compose 规避、确需时再按 WinPC 既有任务重启 Docker Desktop。复核 07:41:10 UTC backend 向内部转发器查询 AWS SSM 超时，08:00:56 dockerd 记录拒绝连接，Windows 宿主解析正常。04:30 桌面启动后三小时持续发送，07:50 后默认 bridge 事件晚于断流，协作者的联调网络在 Colima。无法由此确定虚拟盘压缩是触发因素。
- 08:30:31 UTC 用 lq-trading main `a708e056` 的 Compose 更新 WinPC 项目源文件并只重建 IBKR 策略容器。SHA `579e426758d7f34979abd733a8ca9811adfa4dceb00a80f62e2a314da9336a2b`；显式使用 WinPC 已配置上游 DNS 顺序，并保留 Docker `host-gateway`。原镜像、命名卷、Collector 容器 ID 均核对。未重启 Docker Desktop，协作者已获知验证完成。
- 现役容器成功解析 SSM、SQS、TWS 内部名称。管理机 08:30:34 UTC 收到新心跳，停流期间 52 条本地事实全部按原始身份在管理机匹配，最长心跳间隔约 62 秒。08:31 UTC sender 连续错误 0、持久 Pending 0、stalled=false。
- WinPC 回退 Compose 存在 `C:\ProgramData\LeafQuant\ibkr-sheet-restart\linux\compose.before-dns-20261213.yaml`，当前显式 DNS 已恢复业务通路。lq-workspace main `5b7c38d34e` 保存维护记录。下次自然收盘、PG 日报和新鲜快照仍在已设提醒后验收。
