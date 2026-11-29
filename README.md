<p align="center">
  <img src="docs/tradelearn-logo.png" alt="trade-learn logo" width="550" />
</p>

<p align="center">
  <a href="https://muuyesen.github.io/trade-learn/"><b>官方文档</b></a> |
  <a href="./CHANGELOG.md"><b>更新日志</b></a> |
  <a href="./README_en.md"><b>English</b></a> |
  <a href="./README_ja.md"><b>日本語</b></a>
</p>

<p align="center"><strong>用 Python 写策略和投研流程，用 Rust 运行事件驱动回测。</strong></p>

<p align="center">
  <a href="https://pypi.org/project/trade-learn/"><img src="https://img.shields.io/pypi/v/trade-learn?style=flat-square" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="License" />
</p>

**TradeLearn** 是一个量化研究与回测框架。你可以从单标的策略开始，也可以把因子、模型评分和组合权重接入同一套回测与报告流程。

## 安装

建议在 Python 3.11 及以上的虚拟环境中使用。[PyPI 正式版为 0.3.6](https://pypi.org/project/trade-learn/0.3.6/)，`master` 上的 0.4.0 源码尚未发布。

```bash
python -m pip install trade-learn==0.3.6
```
如需 JupyterLab、因子、模型、报告及 MLflow 记录，安装研究扩展。

```bash
python -m pip install "trade-learn[research]==0.3.6"
```
接入 NautilusTrader 或 cTrader 时，请按[执行接入指南](docs/guides/live.md)选择 Python 版本和适配器。版本历史与构建范围见[更新日志](CHANGELOG.md)和 [GitHub Releases](https://github.com/MuuYesen/trade-learn/releases)。

## 快速上手

下面用六天模拟行情跑一个 Lite 回测，直接查看结果摘要。完整策略和数据加载示例见[快速开始](docs/quickstart.md)。

```python
import pandas as pd
import tradelearn.lite as tl


class Example(tl.Strategy):
    def next(self):
        if len(self.data.close) == 2:
            self.buy(size=1)
        elif len(self.data.close) == 4 and self.position():
            self.position().close()


prices = [100, 101, 103, 102, 104, 105]
bars = pd.DataFrame(
    {"open": prices, "high": prices, "low": prices, "close": prices, "volume": 1_000},
    index=pd.date_range("2025-01-01", periods=len(prices), freq="D"),
)

stats = tl.Backtest(bars, Example, cash=10_000, commission=0.001).run()
print(stats.summary)
```

## 实现路径

Lite 和 Engine 共用策略运行内核，保留各自的用法。

- **Lite** 适合快速验证策略和测试目标权重组合。[Lite 指南](docs/guides/lite.md)
- **Engine** 提供 Backtrader 风格的策略接口，适合需要控制订单、数据源或分析器的回测。[Engine 指南](docs/guides/engine.md)

支持通达信、TradingView 和 TA-Lib 等指标口径。模块分工和兼容范围见[架构](docs/concepts/architecture.md)和 [API 边界](docs/concepts/api-boundary.md)。

## 投研与 AI 助手

- 用[研究指南](docs/guides/research.md)把数据、因子、模型与回测串起来。[Lite 示例](examples/research/index_enhance_lite_pipeline.py) · [Engine 示例](examples/research/index_enhance_engine_pipeline.py)
- 给 AI 助手安装[研究流程 Skill](.agents/skills/tradelearn-research/SKILL.md)时，复制整个 `.agents/skills/tradelearn-research/` 目录。Skill 负责样本切分、成本检查、稳健性检验和结果复现，调用方式以已安装的 TradeLearn 版本为准。
- 查看[性能基准](docs/benchmarks.md)和[一致性审计](docs/internals/consistency.md)，了解已验证的场景、对照结果和误差范围。

## 社区与支持

[GitHub Issues](https://github.com/MuuYesen/trade-learn/issues) · [Discord](https://discord.gg/JbqZ7p33ra)

本项目用于研究与技术交流，回测结果不代表未来表现。

## 致谢

[Quantopian](https://github.com/quantopian) · [Trevor Stephens](https://github.com/trevorstephens) · [PyWhy](https://github.com/py-why) · [dodid](https://github.com/dodid) · [DolphinDB](https://github.com/dolphindb) · [happydasch](https://github.com/happydasch) · [mpquant](https://github.com/mpquant) · [baobao1997](https://github.com/baobao1997)
