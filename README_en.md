<p align="center">
  <img src="docs/tradelearn-logo.png" alt="trade-learn logo" width="550" />
</p>

<p align="center">
  <a href="https://muuyesen.github.io/trade-learn/"><b>Documentation</b></a> |
  <a href="./CHANGELOG.md"><b>Changelog</b></a> |
  <a href="./README_zh.md"><b>简体中文</b></a> |
  <a href="./README_ja.md"><b>日本語</b></a>
</p>

<p align="center"><strong>Write strategies and research workflows in Python. Run event-driven backtests in Rust.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/trade-learn/"><img src="https://img.shields.io/pypi/v/trade-learn?style=flat-square" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="License" />
</p>

**TradeLearn** is a quantitative research and backtesting framework. Start with a single-asset strategy, or bring factors, model scores, and portfolio weights into the same backtesting and reporting workflow.

## Installation

Use a virtual environment with Python 3.11 or later. [PyPI ships 0.3.6](https://pypi.org/project/trade-learn/0.3.6/). The 0.4.0 source on `master` is awaiting release.

```bash
python -m pip install trade-learn==0.3.6
```
Install the research extra for JupyterLab, factors, models, reports, and MLflow tracking.

```bash
python -m pip install "trade-learn[research]==0.3.6"
```
For NautilusTrader or cTrader, check the required Python version and adapter in the [execution guide](docs/guides/live.md). See the [changelog](CHANGELOG.md) and [GitHub Releases](https://github.com/MuuYesen/trade-learn/releases) for version history and build coverage.

## Quick Start

Run a Lite backtest on six days of sample data and print the result summary. For complete strategy and data-loading examples, see [Quickstart](docs/quickstart.md).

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

## Implementation Path

Lite and Engine share the same strategy runtime and offer different interfaces.

- **Lite** is for quick strategy experiments and target-weight portfolios. [Lite guide](docs/guides/lite.md)
- **Engine** offers a Backtrader-style interface for strategies that need more control over orders, feeds, or analyzers. [Engine guide](docs/guides/engine.md)

TradeLearn supports TDX, TradingView, and TA-Lib indicators. For implementation and compatibility details, see the [architecture guide](docs/concepts/architecture.md) and [API boundaries](docs/concepts/api-boundary.md).

## Research and AI Assistants

- Follow the [research guide](docs/guides/research.md) to bring data, factors, models, and backtests together. [Lite example](examples/research/index_enhance_lite_pipeline.py) · [Engine example](examples/research/index_enhance_engine_pipeline.py)
- To install the [research Skill](.agents/skills/tradelearn-research/SKILL.md) for an AI assistant, copy the entire `.agents/skills/tradelearn-research/` directory. It covers sample splits, costs, robustness checks, and reproduction. Use the APIs supported by your installed version.
- See [benchmarks](docs/benchmarks.md) and the [consistency audit](docs/internals/consistency.md) for tested scenarios, comparison results, and tolerances.

## Community and Support

[GitHub Issues](https://github.com/MuuYesen/trade-learn/issues) · [Discord](https://discord.gg/JbqZ7p33ra)

TradeLearn is for research and technical exchange. Backtest results do not predict future performance.

## Acknowledgements

[Quantopian](https://github.com/quantopian) · [Trevor Stephens](https://github.com/trevorstephens) · [PyWhy](https://github.com/py-why) · [dodid](https://github.com/dodid) · [DolphinDB](https://github.com/dolphindb) · [happydasch](https://github.com/happydasch) · [mpquant](https://github.com/mpquant) · [baobao1997](https://github.com/baobao1997)
