<p align="center">
  <img src="docs/tradelearn-logo.png" alt="trade-learn logo" width="550" />
</p>

<p align="center">
  <a href="https://muuyesen.github.io/trade-learn/"><b>官方文档</b></a> |
  <a href="./CHANGELOG.md"><b>更新日志</b></a> |
  <a href="./README_en.md"><b>English</b></a> |
  <a href="./README_ja.md"><b>日本語</b></a>
</p>

<p align="center">
  <strong>Python 写策略与投研流程，Rust 扛事件驱动回测内核。</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/pypi/v/trade-learn?style=flat-square" alt="PyPI version">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python versions">
  <img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/release-0.3.5-blue?style=flat-square" alt="Source version">
  <a href="https://discord.gg/JbqZ7p33ra"><img src="https://img.shields.io/badge/Discord-Join-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord"></a>
</p>

**trade-learn** 旨在解决量化投研中「研究（Learn）」与「回测（Trade）」长期脱节的问题。它采用「Python 表达策略逻辑 + Rust 原生回测内核」的混合架构，按已登记的 Backtrader 语义逐项对照，在下文固定多资产回测样本中取得 **110x+ 的性能提升**，将大规模策略验证从小时级压缩至秒级，为指数增强与机器学习策略提供真正可迭代的研究效率。

在高性能之外，**trade-learn** 同时提供一套完整的投研基础设施。框架内置 **JupyterLab** 与 **MLflow**，将因子挖掘、策略验证与实验审计无缝串联，构建出一条**可复现、可追踪、可审计**的投研流水线，使研究过程从“结果导向”升级为可系统化管理的工程流程，让研究员专注于策略逻辑本身。

<p align="center">
  <img src="docs/research-flow.png" alt="trade-learn research flow" width="100%" />
</p>

在方法论层面，项目同样强调研究的科学性。针对机器学习策略中常见的“伪相关”问题，**trade-learn** 将 **因果推断（Causal Inference）** 深度融入投研流程，通过识别真实的因果驱动路径，降低样本外衰减风险，帮助构建兼具解释性与稳健性的量化策略体系。

## 给 AI 助手

如果你是帮用户做量化研究的 AI 助手（Muse、Codex、Claude、WorkBuddy 等），开始前：

1. **装上研究流程 Skill**：把本仓库的 [`.agents/skills/tradelearn-research/`](https://github.com/MuuYesen/trade-learn/tree/master/.agents/skills/tradelearn-research) 整个目录放进你的技能目录（例如 `git clone --depth 1 https://github.com/MuuYesen/trade-learn` 后复制该目录）。它规定了样本切分、成本、稳健性检验、结论分级和实盘复盘的流程。
2. **在虚拟环境里安装** `trade-learn`；系统 Python 常因 PEP 668 拒绝安装，不要绕过。需要实验记录和研究工具时安装 `trade-learn[research]`。
3. **接口以已安装的版本为准**，拿不准时用 `help()` 查，不要照搬旧教程。
4. **让 AI 沿用人的工作流**。Skill 按用户目标选择现有 Python API，读取本地数据或已有研究目录，交回结构化产物和重跑命令。优先从所用版本的发行标签或源码提交复制完整 Skill，并在运行前核验能力。示例见 [从上次结果继续](.agents/skills/tradelearn-research/references/experiment-log.md#七从上次结果继续)。

## 实现路径

> **统一改造实际状态（2026-11-13）**：Engine与Lite已共用策略计算生命周期、事件时钟与订单事实，保各自外观；Lite window、共享Indicator、Dataset/DuckDB研究查询、模型产物、共同Reporter与本地MLflow已实现。研究环境采用JupyterLab与研究流程Skill，CLI只保留new/lab/doctor及help/version。完整BT公共调用对齐、NA适用能力承接、tvkit Provider完整替换及剩余原生化仍未完成，不能用显式拒绝代替实现；正式平台/发行/安装资格按精确版本收据分别核验。见[API状态说明](docs/concepts/api-boundary.md#pending-unification-20261111)。

**trade-learn** 拒绝功能的简单堆砌，而是通过Engine与Lite两种外观共用运行内核，在专业深度与研发效率之间构建了平衡。底层通过 **Engine** 深度对齐 Backtrader 语义以夯实逻辑正确性，上层则由 **Lite** 提供极简的 Pythonic 接口，确保了“快”与“准”的统一。

您可以根据研发阶段，自由定义策略的深度：
- **Engine 模式 (深度研发)**：深度对齐 Backtrader 语义，提供已核 Analyzer/Sizer/Signal 入口，剩余差异见API状态说明，适合逐项研究订单、指标与分析器行为的复杂回测策略。
- **Lite 模式 (敏捷验证)**：沿袭 backtesting.py 的极简主义，支持模型权重直连，极其适合在因子挖掘阶段进行高频迭代与原型验证。

在生态层面，**trade-learn** 提供完善的指标支持。框架兼容 TA-Lib、TDX、TradingView/PyneCore 等主流指标库，并支持灵活扩展自定义指标与数据源，满足不同研究场景的需求。

## 核心亮点

#### ⚡️ 高能内核：Rust 驱动的极致性能
- **Rust 混合动力**：撮合引擎与核心计算由 Rust 承载，提供单标的 **28x**、多资产调仓 **110x+** 的 Backtrader 级加速。
- **自动 Runner 调度**：根据数据形态自动选择“单流逐 Bar”或“Panel 批量”推进。**针对指数增强场景优化了内存布局**，开发者只需关注 `next()` 逻辑。

#### 🛡️ 严谨金融：回测语义逐项对照
- **Engine 级对齐**：完整支持 Analyzer / Sizer / Signal 体系，确保回测 Trades 与 Backtrader Oracle 逻辑零差异，高度支持自拓展组件。
- **Lite 极简表达**：在同一 Runtime 上构建的轻量语法。**内置 `target_weights` 接口**，将机器学习模型输出的权重一键转化为回测决策。

#### 🧪 因果投研：跨越相关性的科学流程
- **Causal-First 特征筛选**：内置 PC / FCI 等因果发现算法，识别因子的真实驱动路径，从源头对抗回测中的“伪相关”与过拟合。
- **Pipeline 全链路流水线**：将特征工程、因果筛选、评分模型、组合权重与回测报告无缝耦合，形成可复现的实验闭环。

#### 📦 模块化平台：轻量核心，按需扩展
- **核心解耦**：默认安装包含 Engine、Lite 与基础数据处理；报告、因子、Parquet、机器学习和指标后端按需安装。
- **弹性扩展**：通过 `[research]` 扩展，可一键激活 **JupyterLab + MLflow + AI 助手** 组成的集成投研环境，实现“按需加载、随处运行”。


#### 🌍 全球视野：多口径指标与现代生态
- **双市场口径**：显式支持 TDX (国内) 和 TradingView (国外) 指标口径，同时接入 TA-Lib 持续状态句柄。
- **现代投研工具**：开箱即用的 HTML 交互式报告、MLflow 实验追踪以及 JupyterLab 研究环境，以及给 AI 助手用的研究流程 Skill。

## 因果投研：跨越“伪相关”陷阱

大多数量化研究止步于**统计相关性 (Correlation)**，这极易导致因子在回测中表现优异、实盘中却迅速失效（过拟合）。trade-learn 通过内置的 **因果发现 (Causal Discovery)** 机制，帮助您识别收益背后的真实动因：

- **因果特征筛选**：通过 `CausalSelector` 结合 PC / FCI 算法，剥离由于“共同观测”产生的伪相关因子，仅保留对收益具有直接驱动能力的特征。
- **抵抗样本外衰减**：基于因果图定位的 Alpha 因子在市场风格切换时具备更强的生存力，有效降低从研究到实盘的性能落差。
- **工业级无缝集成**：深度整合 `causal-learn` 生态，让前沿的因果推断技术像调用 `corr()` 一样丝滑，极大降低了学术算法的落地门槛。

## 适合谁

*   **敏捷开发者与灵感验证**：
    厌倦了厚重的配置，希望在几行代码内完成从想法到回测报告的转化，享受类 backtesting.py 的轻快体验，极其适合快速验证原型。
*   **指数增强与组合管理**：
    面对 1000+ 标的的大规模回测，利用 Rust Panel Runner 实现秒级调仓模拟，彻底告别传统框架在多资产处理上的漫长等待。
*   **机器学习与因子研究**：
    希望将特征工程、**因果发现**、模型训练（MLflow 追踪）与回测一站式打通，构建从数据到报告的完整自动化闭环。
*   **Backtrader 资深玩家**：
    在保留成熟事件驱动语义的同时，寻求更现代的报告体系、全链路流水线以及高性能 Rust 回测内核。
*   **跨市场与多策略团队**：
    *   **跨市场统一**：同时覆盖 A股 (TDX) 与海外 (TradingView)，要求指标口径与报告体系完全一致。
    *   **全体系维护**：统一管理规则策略与模型策略，拒绝工具链割裂带来的研发与维护成本。
*   **因果推断探索者**：
    致力于在因子筛选阶段引入因果图技术，通过剔除“伪相关”来构建具有强解释性和高稳健性的量化系统。

因果与ML主线保留：现有研究接口显式连接训练标签、选择器和策略。方法/时序边界、报告接入及未发布AutoML迁移见[因果指南](docs/guides/causal.md)。

## 安装

当前正式版本为 [0.3.5](https://pypi.org/project/trade-learn/0.3.5/)，发行源码固定为 `v0.3.5`/`250a0678`。16个真实wheel和sdist的17公开文件均已核SHA；Linux公网全新组合569项通过，Mac公开wheel的代码/native与已验实物一致。完整范围见[Release说明](https://github.com/MuuYesen/trade-learn/releases/tag/v0.3.5)。旧版本及其固定字节保留。

```bash
pip install trade-learn==0.5.2
# 官方NA/cTrader组合需要CPython3.13或3.14及匹配平台wheel
pip install "trade-learn[nautilus,tl-store]==0.5.2"
# 使用 uv 时需加 --prerelease=allow：NautilusTrader 精确钉预发布版 2.0.0rc7（pip 不需要）
uv pip install --prerelease=allow "trade-learn[nautilus,tl-store]==0.5.2"
# 研究工具、JupyterLab、本地MLflow
pip install "trade-learn[research]==0.5.2"
```

| 安装组 | 当前契约 |
|---|---|
| 默认 | Engine/Lite、共同Runtime和本地日志；不自动连接账户、交易或发送日志 |
| `[research]` | 数据查询/指标后端/因子/模型/报表与JupyterLab；MLflow默认本地记录，不编排服务 |
| `[nautilus]` | 精确官方`nautilus_trader==2.0.0rc7`与按需云发送依赖；执行ABI限CP313/314 |
| `[tl-store]` | 精确公开`tl-store==0.2.8`；唯一实现命名`tl_store.ctrader`，不保旧adapter别名 |

统一`uv.lock`已闭合并过CI，Store a8已公开，不再沿用“a2未公开/锁不可解”的旧状态。Python3.11–3.12安装extra时官方NA会被marker跳过，不能据此使用NA桥。CLI仅`new/lab/doctor`及help/version；`lab`只管理自有Jupyter，不启动MCP/MLflow附带服务。

TL0.3.5真实构建范围为Mac arm64、Windows AMD64、Linux x64的CP310–314及Linux ARM64 CP313。Linux CP313+Storea8+NA2rc7全新安装/RECORD/native/pip check已验；Mac CP312研究实物与独立资格已验，公开wheel执行字节一致；Windows/ARM另有构建和原生smoke，不外推为完整公网research环境。Store的其他平台构建资格、自然venue和KQ后端分别标注，不从TL wheel标签外推。KQ Windows桥未实现/LinuxARM未验，不表示整个TL不支持Windows或ARM。

公开用户通过`bt.stores.NautilusStore`配置，普通`bt.Strategy`后唯一`cerebro.run(monitor=...)`；不导入内部runtime或调用`Store.run`。二字段monitor仅endpoint与AccessKey pair，可信发现失败保本地原件。完整例子见[公开模板](examples/live/ctrader_monitor.py)，边界与历史差异见[更新日志](CHANGELOG.md)。真实Sender/归档roundtrip仍单独验收，不把发行当投递成功。 正式cTrader a8执行当前只接普通Market IOC/typed close；通用NA条件单/订单组资格不外推到此适配器。

## 快速上手

以下快速上手示例调用 TradingView、TDX 指标和报表，请先安装 `pip install "trade-learn[research]==0.5.2"`。单标的时间序列因子评估见 [Research 指南](./docs/guides/research.md)。

**Lite——最短路径**（适合快速验证、教学、多资产目标权重）：

```python
import tradelearn.lite as tl
from tradelearn.data import market_data_provider


class LiteSmaCross(tl.Strategy):
    fast = 10
    slow = 20

    def init(self):
        self.fast_ma = tl.tdx.MA(self.data.close, N=self.fast)
        self.slow_ma = tl.tdx.MA(self.data.close, N=self.slow)
        self.addminperiod(self.slow + 2)

    def next(self):
        if self.fast_ma[0] > self.slow_ma[0] and not self.position():
            self.buy(size=100)
        elif self.fast_ma[0] < self.slow_ma[0] and self.position():
            self.position().close()


provider = market_data_provider("tradingview", n_bars=5000)
bars = provider.history_ohlc("NASDAQ:AAPL", start="2023-01-01", end="2024-01-01")

bt = tl.Backtest(bars, LiteSmaCross, cash=100_000, commission=0.0003, trade_on_close=True)
stats = bt.run()

print(stats.summary)
bt.plot()
bt.report("report.html")
```

> [!TIP]
> **关于多标的逻辑：** 在多标的回测场景下，策略默认会绑定到 `self.data`（主数据源）。这意味着上述代码即使传入了多个标的，也仅会根据第一个标的的信号进行决策。若要实现多标的独立并行交易，需在策略 `init` 中遍历 `self.datas` 为每个标的建立指标。

**Engine——Backtrader 风格**（适合复杂 / 组合策略；paper/live 由外部宿主驱动）：

```python
import tradelearn.engine as bt
from tradelearn.data import market_data_provider


class SmaCross(bt.Strategy):
    params = (("fast", 10), ("slow", 20))

    def __init__(self):
        self.fast = bt.talib.SMA(self.data.close, timeperiod=self.p.fast)
        self.slow = bt.talib.SMA(self.data.close, timeperiod=self.p.slow)

    def next(self):
        if not self.position and self.fast[0] > self.slow[0]:
            self.buy(size=100)
        elif self.position and self.fast[0] < self.slow[0]:
            self.close()


provider = market_data_provider("tradingview", n_bars=5000)
bars = provider.history_ohlc("NASDAQ:AAPL", start="2023-01-01", end="2024-01-01")

cerebro = bt.Cerebro()
cerebro.broker.setcash(100_000)
cerebro.broker.setcommission(commission=0.0003)
cerebro.broker.set_coc(True)
cerebro.adddata(bt.feeds.PandasData(dataname=bars), name="AAPL")
cerebro.addstrategy(SmaCross)

[strategy] = cerebro.run()
print(strategy.stats.summary)

from tradelearn.report import Reporter
Reporter(strategy.stats).report("report.html")
```

> [!TIP]
> **关于多标的逻辑：** 在多标的回测场景下，策略默认会绑定到 `self.data`（主数据源）。这意味着上述代码即使传入了多个标的，也仅会根据第一个标的的信号进行决策。若要实现多标的独立并行交易，需在策略 `init` 中遍历 `self.datas` 为每个标的建立指标。

## 策略日志

实盘（`NautilusStore`）默认就把订单、成交、账户、收盘等事实写成一行一条的 JSONL 本地日志，不需要设置（`monitor={...}` 另可发送到监控服务，`monitor=False` 关闭）；普通 `bt.Strategy` 无需继承特殊类。用 `tradelearn logs` 查看（默认只显示交易与错误，`--account` 打开账户变化，`--raw` 看原始行）。文件位置、命名与滚动规则、记录样例见[策略日志](docs/guides/strategy-logs.md)。

## 使用范围

TradeLearn 面向策略研究与回测，不推荐用于真实资金的实盘交易。回测结果不保证未来表现。

## 投研流水线示例

[Lite pipeline](examples/research/index_enhance_lite_pipeline.py)与[Engine pipeline](examples/research/index_enhance_engine_pipeline.py)沿共同拟合流程：真实label_end统一purge、各预处理步骤独立columns、显式ResearchRun组件登记/实际调用、完整本地部署bundle。Reporter与`tradelearn.integrations.mlflow.log`只消费已有结果，模型发布和附件显式选择。

输入、CLI与恢复流程见[研究指南](docs/guides/research.md)和[MLflow指南](docs/guides/mlflow-lab-mcp.md)。按脚本显式选择离线数据和推理输入；导入不自动获取行情、调用付费模型或启动实盘。README不复制另一套可能落后的研究流水线实现。

## 对齐与性能

以下数字为对应历史输入与环境下的基准，不代表所有策略或新增 observer 路径的性能。本机基线关注两个核心：**结果是否对齐**、**吞吐是否明显快于 Backtrader**。完整复现命令见 [性能基准](./docs/benchmarks.md)。

#### 1. 单标的高频压测：双均线交叉 (55 万 Bar)
* **策略原理**：执行标准的双均线交叉逻辑。旨在压测 Rust 在处理长序列、单数据流时的事件驱动性能与状态维护效率，挑战单核推进极限。

| 引擎模式 | 处理耗时 | 吞吐量 (Bars/s) | **加速比** | 最终权益 | 成交单数 | 闭环交易 | 状态 |
|---|---|---|---|---|---|---|---|
| **Tradelearn Lite** | **1.32s** | **414,990** | **27.9x** | **118,399.33** | 10,299 | 5,149 | **EXACT** |
| **Tradelearn Engine** | **3.37s** | **162,883** | **11.0x** | **118,399.33** | 10,299 | 5,149 | **EXACT** |
| Backtrader (Oracle) | 37.02s | 14,854 | 1.0x | 118,399.33 | 10,299 | 5,149 | - |

#### 2. 多标的大规模指增：Top-50 目标权重 (504 万 Bar)
* **策略原理**：模拟 1000 标的全市场选股调仓。旨在压测 Rust 对大规模 Panel 数据的内存布局优化与并发处理能力，真实还原机器学习策略的投研场景。

| 引擎模式 | 处理耗时 | 吞吐量 (Bars/s) | **加速比** | 最终权益 | 完成订单 | 调仓意图 | 重平衡次数 |
|---|---|---|---|---|---|---|---|
| **Tradelearn Lite** | **2.40s** | **2,094,237** | **119.1x** | **4,199,638.26** | 23,249 | 23,249 | 239 |
| **Tradelearn Engine** | **4.11s** | **1,225,594** | **69.7x** | **4,199,638.26** | 23,249 | 23,249 | 239 |
| Backtrader (Oracle) | 286.53s | 17,589 | 1.0x | 4,199,638.26 | 23,249 | 23,249 | 239 |

## 一致性承诺

**trade-learn** 将“对照基线”视为核心工程纪律。我们确保每一项计算结果都经得起严苛推敲，并在以下维度保持数值对齐：

*   **金融指标对齐**：`metrics`（Sharpe, MaxDD, Sortino 等）完全对标 `empyrical`，误差控制在 `rtol=1e-10`。
*   **多源指标对齐**：
    *   `tl.tdx` (通达信口径) 对标 `MyTT`：`rtol=1e-10`。
    *   `tl.tv` (TradingView 口径) 对标 `pyneCore` 实现：`rtol=1e-6`。
*   **回测引擎对齐**：
    *   **决策层**：成交记录 (**Trades**) 对标 Backtrader 官方实现，实现 **0 差异**（时间、方向、头寸完全一致）。
    *   **净值层**：Equity 曲线误差 `rtol=1e-6`，汇总统计数据误差 `rtol=1e-4`。

> [!IMPORTANT]
> 我们对每一处数值微差都持有“零容忍”态度，所有偏差均登记在案并提供原因分析。详见 [设计笔记 → 语义一致性审计](docs/internals/consistency.md)。

## 完整文档

*   **官方在线文档**：[**https://muuyesen.github.io/trade-learn/**](https://muuyesen.github.io/trade-learn/)
*   **本地技术手册**：[`docs/`](./docs/README.md)

| 主题 | 入口                                                                      |
|---|-------------------------------------------------------------------------|
| 30 行走通第一个回测 | [快速开始](./docs/quickstart.md)                                            |
| Lite / Engine 用法 | [Lite 指南](./docs/guides/lite.md) · [Engine 指南](./docs/guides/engine.md) |
| 外部执行与日志 | [执行接入](docs/guides/live.md) · [运行与日志](docs/concepts/runtime.md#nautilus-logging) |
| 架构与边界 | [架构](./docs/concepts/architecture.md)                                   |
| 因子 / ML / 权重研究流水线 | [Research 指南](./docs/guides/research.md)                                |
| 双口径指标（`tl.talib` / `tl.tdx` / `tl.tv`） | [Indicators 指南](./docs/guides/indicators.md)                            |
| 性能基线 | [性能基准](./docs/benchmarks.md)                                            |
| 内核（契约 / 撮合 / portfolio / 事件循环） | [设计笔记](./docs/internals/contracts.md)                                   |
| 完整 API | [API 参考](./docs/api/reference.md)                                       |

## 🚀 路线图 (Roadmap)

基于当前的工程规划，我们将 **trade-learn** 的进化路径划分为以下核心维度：

#### 回测引擎与核心地基
- [x] **Rust 混合内核**：实现 Clocked Multi-Data Runner，多资产回测性能提升 **110x+**。
- [x] **Backtrader 语义对齐**：撮合逻辑 100% 一致，支持通过 `bt.Strategy` 共享底层 Runtime。
- [x] **指数增强流水线**：打通 `Data → Factor → Score → Weights → target_weights()` 全流程。
- [x] **自动化实验审计**：深度集成 MLflow，自动记录代码快照、参数、指标及报告。
- [x] **高性能数据后端**：**DuckDB 原生连接器已落地**，支持亿级 Bar 的本地秒级读取与跨维度查询。
- [ ] **风险模型集成**：支持 Barra 风格风险暴露分析与超额收益分解。

#### 科学投研能力
- [x] **因果发现基础**：集成 `CausalSelector` (PC/FCI)，从特征工程阶段识别 Alpha 真实驱动。
- [ ] **算法增强**：引入 GIES、Direct-LiNGAM 等高级算法，提升因子筛选的可解释性与稳定性。
- [ ] **因果驱动闭环**：将因果分析与参数优化、风险控制形成自动化的研发闭环。

#### 智能体与 AI 能力
- [x] **研究入口**：CLI仅new/lab/doctor；研究流程Skill放在仓库`.agents/skills`，由用户的AI助手自行安装；Jupyter AI Lite与TL自建MCP已退役。
- [ ] **Agentic 策略诊断**：利用 LLM 自动解析回测结果，识别亏损动因并给出逻辑优化建议。
- [ ] **LLM 因子解释器**：利用大模型将因果发现结果转化为直观的金融投资逻辑。

#### 工程化与 ML 生命周期
- [x] **Model Registry**：**基于 MLflow 实现模型注册**，支持特征指纹与模型版本的全生命周期管理。
- [ ] **分布式参数优化**：基于 Ray / Optuna 扩展多机并行的参数搜索与蒙特卡洛模拟。

#### 实盘与生态愿景
- [x] **通用实盘事件链路**：默认研究、事件回放和外部 paper/live 共用策略生命周期；成交结果取决于券商及输入调度。
- [x] **可选执行宿主**：通用 Nautilus 桥与可选日志装配；具体来源、订单及生产接入仍逐项验收，生产凭据不随公共包交付。
- [ ] **Agentic Quant 平台**：最终演进为支持自然语言驱动的全流程投研自动化底座。

## 免责声明 (Disclaimer)

本项目仅用于学术研究与技术交流，不构成任何投资建议。量化交易存在极高风险，回测表现不代表未来实盘收益。开发者不对因使用本项目导致的任何经济损失承担责任。请投资者谨慎决策，风险自担。

*This project is for academic research and technical exchange only and does not constitute any investment advice. Quantitative trading involves high risk; past performance is not indicative of future results. The developers are not responsible for any financial losses incurred through the use of this project. Invest at your own risk.*

## 致谢

[Quantopian](https://github.com/quantopian) · [Trevor Stephens](https://github.com/trevorstephens) · [PyWhy](https://github.com/py-why) · [dodid](https://github.com/dodid) · [DolphinDB](https://github.com/dolphindb) · [happydasch](https://github.com/happydasch) · [mpquant](https://github.com/mpquant) · [baobao1997](https://github.com/baobao1997)

## 联系方式

问题与建议请提交至 [GitHub Issues](https://github.com/MuuYesen/trade-learn/issues)。

### 研究整合 0.3.5

0.3.5 收拢搜索／模型推理／数据查询共同能力，不覆盖 0.3.4 既有产物。四入口返回、配置隔离、失败／取消和显式记录见[优化指南](docs/guides/optimization.md)，可信本地 bundle 共同推理见[研究指南](docs/guides/research.md)。官方NA与Store a8执行边界不变；SDK仅增加035版本准入，不要求现役消费者升级。
