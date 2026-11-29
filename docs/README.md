# trade-learn 技术手册

<p align="center">
  <img src="tradelearn-logo.png" alt="trade-learn logo" width="620" />
</p>

本手册涵盖策略回测、因子与模型研究，以及可选的外部执行和日志接入。第一次使用请从[快速开始](quickstart.md)入手。

安装示例使用 [PyPI 正式版 0.3.6](https://pypi.org/project/trade-learn/0.3.6/)。`master` 上的 0.4.0 源码尚未发布。各版本的构建范围与变更见 [GitHub Releases](https://github.com/MuuYesen/trade-learn/releases)。

---

## 快速导航

<div class="grid cards" markdown>

-   **快速开始**
    ---
    运行第一个回测。
    [立即前往 &rarr;](quickstart.md)

-   **投研流水线**
    ---
    学习如何将因子研究、因果分析与机器学习集成。
    [探索 Pipeline &rarr;](guides/research.md)

-   **核心架构**
    ---
    了解 Lite、Engine 与共用内核的分工。
    [查看架构 &rarr;](concepts/architecture.md)

-   **一致性基准**
    ---
    查看与 Backtrader 及 Empyrical 的对齐数据。
    [性能与对齐 &rarr;](benchmarks.md)

</div>

---

## 文档地图

### 1. 策略开发 (Strategy Development)
*   **[模式对比](guides/strategy.md)**：Lite 与 Engine 模式的代码实现对比。
*   **[API 边界](concepts/api-boundary.md)**：公开 facade 与内部实现层的划分。
*   **[Lite 入门](guides/lite.md)**：最简单的策略书写方式。
*   **[Engine 指南](guides/engine.md)**：Backtrader 风格的高级策略控制。
*   **[执行接入与 Store](guides/live.md)**：公开NautilusStore、官方NA配置、Cerebro组装、生命周期及适配器能力边界。
*   **[指标生态](guides/indicators.md)**：支持 TDX、TradingView、TA-Lib 等口径。

### 2. 量化投研 (Research & ML)
*   **[研究指南](guides/research.md)**：构建可复现的投研流水线。
*   **[因果推断](guides/causal.md)**：用因果分析提出并检验研究假设。
*   **[实验追踪](guides/mlflow-lab-mcp.md)**：集成 MLflow 管理海量实验。

### 3. 底层内幕 (Internals)
*   **[Runtime 与 Runner](concepts/runtime.md)**：了解公共策略协调、行情分组、指标与匹配后端的责任。
*   **[Strategy observers](guides/strategy-observers.md)**：中性只读domain观察与外部装配接口；观察层本身不承担SDK发送；包内日志组件可选装配。
*   **[撮合机制](internals/matching.md)**：深入探讨撮合精度与事件循环。
*   **[API 参考](api/reference.md)**：详尽的函数签名与类定义。

---

## 社区与支持
*   **GitHub**: [MuuYesen/trade-learn](https://github.com/MuuYesen/trade-learn)
*   **问题与建议**: [GitHub Issues](https://github.com/MuuYesen/trade-learn/issues)

!!! note
    本文档持续随项目迭代更新。如果您发现任何描述不清或示例错误，欢迎在 GitHub 上提交 Issue 或 PR。
