<p align="center">
  <img src="docs/tradelearn-logo.png" alt="trade-learn logo" width="550" />
</p>

<p align="center">
  <a href="https://muuyesen.github.io/trade-learn/"><b>公式ドキュメント</b></a> |
  <a href="./CHANGELOG.md"><b>変更履歴</b></a> |
  <a href="./README_zh.md"><b>简体中文</b></a> |
  <a href="./README_en.md"><b>English</b></a>
</p>

<p align="center"><strong>Python で戦略とリサーチを記述し、Rust でイベント駆動バックテストを実行。</strong></p>

<p align="center">
  <a href="https://pypi.org/project/trade-learn/"><img src="https://img.shields.io/pypi/v/trade-learn?style=flat-square" alt="PyPI version" /></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="License" />
</p>

**TradeLearn** はクオンツリサーチとバックテストのフレームワークです。単一銘柄の戦略から始め、ファクター、モデルのスコア、ポートフォリオのウェイトを同じ手順で検証・レポートできます。

## インストール

Python 3.11 以上の仮想環境を推奨します。[PyPI の正式版は 0.3.6](https://pypi.org/project/trade-learn/0.3.6/) です。`master` の 0.4.0 ソースは未リリースです。

```bash
python -m pip install trade-learn==0.3.6
```
JupyterLab、ファクター、モデル、レポート、MLflow の実験記録を使う場合は、研究用の追加依存関係をインストールします。

```bash
python -m pip install "trade-learn[research]==0.3.6"
```
NautilusTrader や cTrader を使う場合は、[実行連携ガイド](docs/guides/live.md)で Python のバージョンとアダプターを確認してください。バージョン履歴とビルド対象は[変更履歴](CHANGELOG.md)と [GitHub Releases](https://github.com/MuuYesen/trade-learn/releases)に掲載しています。

## クイックスタート

6 日分のサンプルデータで Lite のバックテストを実行し、結果の概要を表示します。戦略やデータ取得の例は[クイックスタート](docs/quickstart.md)を参照してください。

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

## 実現パス

Lite と Engine は共通の戦略ランタイムを使い、それぞれ異なるインターフェースを提供します。

- **Lite** は戦略の試作や目標ウェイト型ポートフォリオの検証に適しています。[Lite ガイド](docs/guides/lite.md)
- **Engine** は Backtrader 形式のインターフェースを備え、注文、データフィード、アナライザーの細かな制御に対応します。[Engine ガイド](docs/guides/engine.md)

通達信、TradingView、TA-Lib の指標に対応しています。構成や互換性の詳細は[アーキテクチャ](docs/concepts/architecture.md)と [API の範囲](docs/concepts/api-boundary.md)を参照してください。

## リサーチと AI アシスタント

- [リサーチガイド](docs/guides/research.md)では、データ、ファクター、モデルとバックテストを組み合わせる方法を紹介します。[Lite の例](examples/research/index_enhance_lite_pipeline.py) · [Engine の例](examples/research/index_enhance_engine_pipeline.py)
- AI アシスタントに[リサーチ Skill](.agents/skills/tradelearn-research/SKILL.md)を導入するには、`.agents/skills/tradelearn-research/` ディレクトリ全体をコピーします。サンプル分割、コスト、頑健性検証、再現手順を扱います。API はインストール済みのバージョンに合わせてください。
- 検証済みのシナリオ、比較結果、許容誤差は[ベンチマーク](docs/benchmarks.md)と[整合性の検証](docs/internals/consistency.md)を参照してください。

## コミュニティとサポート

[GitHub Issues](https://github.com/MuuYesen/trade-learn/issues) · [Discord](https://discord.gg/JbqZ7p33ra)

本プロジェクトは研究と技術交流を目的としています。バックテストの結果は将来の成績を保証しません。

## 謝辞

[Quantopian](https://github.com/quantopian) · [Trevor Stephens](https://github.com/trevorstephens) · [PyWhy](https://github.com/py-why) · [dodid](https://github.com/dodid) · [DolphinDB](https://github.com/dolphindb) · [happydasch](https://github.com/happydasch) · [mpquant](https://github.com/mpquant) · [baobao1997](https://github.com/baobao1997)
