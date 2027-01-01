<p align="center">
  <img src="docs/tradelearn-logo.png" alt="trade-learn logo" width="550" />
</p>

<p align="center">
  <a href="https://muuyesen.github.io/trade-learn/"><b>公式ドキュメント</b></a> |
  <a href="CHANGELOG.md"><b>更新履歴</b></a> |
  <a href="./README.md"><b>中文简体</b></a> |
  <a href="./README_en.md"><b>English</b></a>
</p>

<p align="center">
  <strong>Python で戦略と研究を、Rust でイベント駆動型バックテストエンジンを。</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/pypi/v/trade-learn?style=flat-square" alt="PyPI version">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python versions">
  <img src="https://img.shields.io/badge/license-Apache--2.0-green?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/release-0.5.2-blue?style=flat-square" alt="Source version">
  <a href="https://discord.gg/JbqZ7p33ra"><img src="https://img.shields.io/badge/Discord-Join-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord"></a>
</p>

**trade-learn** は、投資研究（Learn）とバックテスト実行（Trade）の間の摩擦を解消することを目指しています。「Python 戦略ロジック + Rust ネイティブコア」のハイブリッドアーキテクチャにより、固定サンプルにおけるBacktraderとの宣言済みセマンティクス対照 を維持しながら、多資産バックテストで **110倍以上** のパフォーマンス向上を実現しました。数値は下記固定サンプルの結果で、すべての戦略・プラットフォーム・実取引への保証ではありません。研究の検証時間を短縮し、インデックス強化や機械学習戦略に極速の反復体験を提供します。

高性能なエンジンに加え、**trade-learn** は完全な投資研究インフラを提供します。**JupyterLab** と **MLflow** を内蔵し、ファクターマイニング、戦略検証、実験監査をシームレスに結合。**再現可能、追跡可能、監査可能**なフルライフサイクルの研究パイプラインを構築します。これにより、研究プロセスは「結果重視」からシステム化されたエンジニアリングワークフローへと進化し、研究者は戦略の本質に集中できるようになります。

<p align="center">
  <img src="docs/research-flow.png" alt="trade-learn research flow" width="100%" />
</p>

**極限の効率から科学的な意思決定へ**：研究パイプラインによる効率向上を基盤に、**trade-learn** は投資研究の核心である「科学性」の解決に注力しています。機械学習戦略で頻発する「偽の相関」リスクに対処するため、**因果推論 (Causal Inference)** を研究ワークフローに深く統合しました。真の因果パスを特定することで、アウトオブサンプルの劣化を抑え、高い説明性と安定性を備えたクオンツシステムを構築します。

## AI アシスタントの方へ

ユーザーのためにクオンツ研究を行う AI アシスタント（Muse、Codex、Claude、WorkBuddy など）は、始める前に：

1. **研究フロー Skill を導入する**：このリポジトリの [`.agents/skills/tradelearn-research/`](https://github.com/MuuYesen/trade-learn/tree/master/.agents/skills/tradelearn-research) ディレクトリをまるごとスキルディレクトリに置いてください（例：`git clone --depth 1 https://github.com/MuuYesen/trade-learn` の後にコピー）。サンプル分割、コスト、頑健性検証、結論の段階付け、実運用レビューの手順を定めています。本文は中国語です。返答はユーザーの言語で行ってください。
2. **仮想環境に `trade-learn` をインストールする**。システムの Python は PEP 668 によりインストールを拒否することが多いため、回避しないでください。実験記録や研究ツールが必要な場合は `trade-learn[research]` を入れます。
3. **API はインストール済みのバージョンを正とし**、不明な点は `help()` で確認してください。古いチュートリアルをそのまま使わないでください。
4. **AI アシスタントも共通の Python ワークフローを使います。** Skill は既存の TradeLearn API を選び、ローカルデータや過去の研究成果物を読み取り、構造化された結果と再実行コマンドを返します。利用するリリースタグまたはソースのコミットから Skill 一式を取得し、実行前に利用可能な API を確認してください。[前回の研究を続ける例](.agents/skills/tradelearn-research/references/experiment-log.md#七从上次结果继续)を参照してください。

## 実現パス

**trade-learn** は単なる機能の積み上げではなく、「デュアルモード、デュアルコア」設計により、専門的な深みと研究効率の両立を図っています。**Engine** レイヤーは Backtrader セマンティクスと厳密に同期して論理的正当性を確保し、**Lite** レイヤーは迅速な反復のための最小限の Python 互換インターフェースを提供します。

研究段階に応じて戦略の深さを定義できます：
- **Engine モード (高度な研究)**：Backtrader の Analyzer/Sizer/Signal エコシステムを完全サポート。論理的に精密で高精度なプロダクション級システムの構築に適しています。
- **Lite モード (迅速な検証)**：`backtesting.py` のミニマリズムを継承し、モデルのウェイト直結をサポート。ファクターマイニング段階での高頻度な反復とプロトタイプ検証に最適です。

エコシステム面では、TA-Lib、TDX、TradingView/PyneCore の主要指標をサポートし、カスタム指標やデータソースの柔軟な拡張が可能です。

## コアハイライト

#### ⚡️ 高性能カーネル：Rust 駆動の極速
- **Rust ハイブリッド動力**：マッチングエンジンとコア計算を Rust で実装し、Backtrader 比較で単一銘柄 **28倍**、多資産リバランス **110倍以上** の高速化を実現。
- **自動ランナー配置**：データの形状に応じて、Bar 毎の逐次実行かパネル一括実行を自動選択。**インデックス強化シナリオ**に最適化されたメモリレイアウト。

#### 🛡️ 厳格な金融工学：Backtraderとの回測セマンティクス対照
- **Engine レベルの同期**：Analyzer / Sizer / Signal 体系を完全サポートし、Backtrader Oracle との論理的乖離をゼロに。
- **Lite 最小限の表現**：同じランタイム上に構築された軽量な構文。機械学習モデルの出力を即座にバックテストの意思決定に変換する `target_weights` インターフェースを内蔵。

#### 🧪 因果投研：相関を超えた科学的フロー
- **因果優先のファクター選択**：PC / FCI などの因果発見アルゴリズムを内蔵し、真の因果パスを特定。「偽の相関」や過学習を防止します。
- **フルリンク・パイプライン**：特徴量エンジニアリング、因果スクリーニング、スコアリングモデル、ポートフォリオウェイト、レポート生成を再現可能なループとして結合。

#### 📦 モジュール化プラットフォーム：軽量コアと柔軟な拡張
- **デカップリングされたコア**：標準インストールは Engine、Lite と基本データ処理を提供します。レポート、因子、Parquet、ML、指標バックエンドは追加オプションです。
- **弾力的な拡張**：`[research]` オプションにより、投資研究環境（**JupyterLab + MLflow + AI アシスタント**）を一括で有効化。

#### 🌍 グローバルな視点：多基準指標とモダンなエコシステム
- **ダブルマーケット基準**：国内 (TDX) と海外 (TradingView) の両指標基準を明示的にサポート。TA-Lib の永続状態ハンドルにも対応。
- **モダンなツール**：HTML インタラクティブレポート、MLflow 実験管理、JupyterLab の研究環境と、AI アシスタント向けの研究フロー Skill を提供。

## 因果推論：偽の相関の罠を越えて

多くのクオンツ研究は**統計的相関 (Correlation)** に留まっており、バックテストで良好でも実盤で急速に劣化する（過学習）リスクを抱えています。trade-learn は内蔵の **因果発見 (Causal Discovery)** メカニズムを通じて、収益の真の要因を特定します：

- **因果特徴量選択**：`CausalSelector` を使用して、共通の観測要因による「偽の相関」を排除し、収益に直接的な駆動能力を持つ特徴量のみを保持。
- **アウトオブサンプルの劣化を抑制**：因果グラフに基づくアルファファクターは、市場環境の変化に対して高い耐性を持ち、研究と実盤の性能乖離を効果的に縮小します。
- **産業レベルの統合**：`causal-learn` エコシステムを深く統合し、高度な因果推論を `corr()` を呼び出すのと同じくらいスムーズに実行できます。

## ターゲットユーザー

*   **迅速な開発者とプロトタイプ検証者**：数行のコードでアイディアをレポートに変換。`backtesting.py` のような軽量な体験を提供。
*   **インデックス強化とポートフォリオマネージャー**：Rust パネルランナーにより、1000以上の銘柄の調算を数秒でシミュレーション。
*   **機械学習とファクター研究者**：特徴量、**因果発見**、MLflow 管理のモデル訓練、バックテストをワンストップで自動化。
*   **Backtrader パワーユーザー**：信頼性の高いイベント駆動セマンティクスを維持しながら、最新のレポート体系と Rust の高速バックテストを享受。
*   **クロスマーケット / マルチ戦略チーム**：
    *   **市場横断の一貫性**：A株 (TDX) と海外市場 (TradingView) を、統一された指標基準とレポート体系で扱えます。
    *   **戦略体系の統一管理**：ルールベース戦略とモデルベース戦略を同じスタックで管理し、分断されたツールチェーンによる研究・保守コストを避けられます。
*   **因果推論の探求者**：ファクター選択に因果グラフ技術を導入し、「偽の相関」を取り除くことで、説明性と頑健性の高いクオンツシステムを構築できます。

因果・ML研究から戦略への流れは維持します。target接続、時間境界、図とレポート、未公開AutoML移行は[因果ガイド](docs/guides/causal.md)を参照してください。

## インストール

正式版[0.5.2](https://pypi.org/project/trade-learn/0.5.2/)は公開済みです。固定ソースは`v0.5.2`、16wheelとsdistの17ファイルを検証済みで、Linux fresh資格は569項目合格です。Mac公開wheelの実行コード/nativeは検証済み実物と同一です。[Releaseの範囲](https://github.com/MuuYesen/trade-learn/releases/tag/v0.3.5)を参照してください。旧配布物は変更しません。

```bash
pip install trade-learn==0.5.2
# 公式NA/cTraderにはCPython3.13または3.14が必要です。
pip install "trade-learn[nautilus,tl-store]==0.5.2"
# uv を使う場合は --prerelease=allow が必要です（NautilusTrader がプレリリース 2.0.0rc7 に固定されているため。pip では不要）
uv pip install --prerelease=allow "trade-learn[nautilus,tl-store]==0.5.2"
pip install "trade-learn[research]==0.5.2"
```

統一lockと必須CIは合格済みです。`[tl-store]`は公開`tl-store==0.2.8`、`[nautilus]`は公式`nautilus_trader==2.0.0rc7`に固定します。他のPython ABIではNAがmarkerで除外され、ブリッジは実行できません。CLIは`new/lab/doctor`とhelp/versionのみです。研究環境はJupyterLab、研究フロー Skill、ローカルMLflow記録を提供し、追加サービスを自動起動しません。

実wheelはMac arm64/Windows AMD64/Linux x64のCP310–314、Linux ARM64のCP313を対象とします。Linux CP313+Storea8+NA2rc7のfreshインストールとMac CP312研究実物を検証済みです。Storeの他OSビルド、自然venue、KQのWindows未実装/LinuxARM未検証は区別します。

公開入口は`bt.stores.NautilusStore`と通常の`bt.Strategy`、唯一の`cerebro.run(monitor=...)`です。内部runtime、SDK戦略基底クラス、公開`Store.run`は使用しません。monitorはendpointとAccessKey pairだけを受け取り、信頼できるbindingがなければ原本をローカルに保持します。[固定テンプレート](examples/live/ctrader_monitor.py)と[0.3.4更新ログ](CHANGELOG.md)を参照してください。実Sender/アーカイブroundtripは別途未検証であり、配布完了を送信成功とは扱いません。cTrader a8の執行範囲は通常Market IOC/typed closeのみで、汎用NAの条件注文/注文グループ資格を外挿しません。

## クイックスタート

以下は指標とレポートを使用します。先に `trade-learn[research]==0.5.2` をインストールしてください。

**Lite — 最短パス**（迅速な検証、教育、ターゲットウェイト戦略に最適）：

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
> **マルチアセットロジックについて：** マルチアセットバックテストでは、戦略はデフォルトで `self.data`（主データフィード）にバインドされます。そのため、上記の例に複数銘柄を渡しても、意思決定は最初の銘柄のシグナルに基づきます。複数銘柄を独立して取引するには、戦略の `init` で `self.datas` を走査し、各フィードごとに指標を作成してください。

**Engine — Backtrader スタイル**（複雑なポートフォリオ向け。paper/live は外部ホストが駆動）：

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
> **マルチアセットロジックについて：** マルチアセットバックテストでは、戦略はデフォルトで `self.data`（主データフィード）にバインドされます。そのため、上記の例に複数銘柄を渡しても、意思決定は最初の銘柄のシグナルに基づきます。複数銘柄を独立して取引するには、戦略の `init` で `self.datas` を走査し、各フィードごとに指標を作成してください。

## 任意の実行ホストと戦略ログ

研究・バックテストはEngine/Liteを使用します。任意のブリッジはEngine `StrategyRuntime`をNautilusに接続し、adapterが注文・約定・口座の一次情報を提供します。Liteのバッチ指標機能だけでは完全な実取引接続になりません。[実行接続ガイド](docs/guides/live.md)。

```bash
tradelearn doctor
```

固定公式版の内蔵adapterとdata/execution factoryを表示します。ディレクトリの存在は注文・paper・実取引・全プラットフォームの検証を意味しません。データ専用providerも含まれ、私有cTrader・戦略・認証情報・口座状態は同梱しません。

ログと商用監視は任意です。遠隔送信は明示的な制限付き認可が必要で、ログを無効にしても口座・経路・所有ポジション・未解決注文の保護は無効になりません。インストールだけでは発注せず、ソフトウェア検証は取引損失を防ぐ保証ではありません。[実行とログ](docs/concepts/runtime.md#nautilus-logging)。

## 戦略ログ

ライブ実行（`NautilusStore`）では既定で、注文・約定・口座・セッション終値を 1 行 1 レコードの JSONL としてローカルに書き出します（設定不要。`monitor={...}` で監視サービスへ送信、`monitor=False` で無効化）。通常の `bt.Strategy` に特別な基底クラスは不要です。`tradelearn logs` で表示します（既定は取引とエラーのみ、`--account` で口座の変化、`--raw` で生の JSONL）。ファイルの場所・命名・ローテーション規則とレコード例は[戦略ログ](docs/guides/strategy-logs.md)（中国語）を参照してください。

## 投資研究パイプライン例

[Lite pipeline](examples/research/index_enhance_lite_pipeline.py)と[Engine pipeline](examples/research/index_enhance_engine_pipeline.py)は共通の学習済み研究フローを使用します。実際のlabel_endによるpurge、独立columns、明示的ResearchRun登録/実行記録、完全なローカルbundleを保全します。Reporterと`tradelearn.integrations.mlflow.log`は既存結果を記録し、モデル公開や添付は明示的です。

実際の入力とコマンドは[研究ガイド](docs/guides/research.md)と[MLflowガイド](docs/guides/mlflow-lab-mcp.md)を参照してください。importだけで外部データ/有料モデル/実取引を開始しません。

## 同期とパフォーマンス

ローカル基準では、**結果が一致しているか**、そして Backtrader と比較して**スループットが明確に速いか**という 2 点を重視しています。完全な再現コマンドは [性能基準](docs/benchmarks.md) を参照してください。

#### 1. 単一資産高頻度：SMA 交差 (55万 Bar)
* **戦略原理**：標準的な二重移動平均クロスを実行します。長い単一データストリームに対する Rust のイベント駆動性能と状態管理効率を測り、単一コア推進の限界を確認します。

| エンジンモード | 処理時間 | スループット (Bars/s) | **加速比** | 最終資産 | 注文数 | クローズ済み取引 | 状態 |
|---|---|---|---|---|---|---|---|
| **Tradelearn Lite** | **1.32s** | **414,990** | **27.9x** | **118,399.33** | 10,299 | 5,149 | **EXACT** |
| **Tradelearn Engine** | **3.37s** | **162,883** | **11.0x** | **118,399.33** | 10,299 | 5,149 | **EXACT** |
| Backtrader (Oracle) | 37.02s | 14,854 | 1.0x | 118,399.33 | 10,299 | 5,149 | - |

#### 2. 大規模インデックス強化：Top-50 ターゲットウェイト (504万 Bar)
* **戦略原理**：1000銘柄規模の全市場選股とリバランスを模擬します。Rust の大規模 Panel データ向けメモリレイアウト最適化と並行処理能力を測り、機械学習戦略の研究シナリオを再現します。

| エンジンモード | 処理時間 | スループット (Bars/s) | **加速比** | 最終資産 | 完了注文 | リバランス意図 | リバランス回数 |
|---|---|---|---|---|---|---|---|
| **Tradelearn Lite** | **2.40s** | **2,094,237** | **119.1x** | **4,199,638.26** | 23,249 | 23,249 | 239 |
| **Tradelearn Engine** | **4.11s** | **1,225,594** | **69.7x** | **4,199,638.26** | 23,249 | 23,249 | 239 |
| Backtrader (Oracle) | 286.53s | 17,589 | 1.0x | 4,199,638.26 | 23,249 | 23,249 | 239 |

## 一致性の保証

**trade-learn** は「ベンチマーク同期」を核心的な工程規律としています。各計算結果が厳密な検証に耐えられるよう、以下の層で数値一致を維持します：

*   **金融指標同期**：`metrics`（Sharpe, MaxDD, Sortino など）は `empyrical` と `rtol=1e-10` で一致。
*   **複数ソースの指標同期**：
    *   `tl.tdx`（TDX セマンティクス）は `MyTT` と `rtol=1e-10` で一致。
    *   `tl.tv`（TradingView セマンティクス）は `pyneCore` と `rtol=1e-6` で一致。
*   **バックテストエンジン同期**：
    *   **意思決定層**：取引記録 (**Trades**) は Backtrader 公式実装と、時刻・方向・ポジションで **0 差異**。
    *   **純資産層**：Equity 曲線は `rtol=1e-6`、サマリー統計は `rtol=1e-4` で一致。

> [!IMPORTANT]
> すべての数値差分に対してゼロトレランスで臨みます。すべての偏差は登録され、理由を説明します。詳しくは [設計ノート → セマンティクス一致性監査](docs/internals/consistency.md) を参照してください。

## 完全ドキュメント

*   **公式オンラインドキュメント**：[**https://muuyesen.github.io/trade-learn/**](https://muuyesen.github.io/trade-learn/)
*   **ローカル技術マニュアル**：[`docs/`](docs/README.md)

| テーマ | 入口 |
|---|---|
| 30 行で最初のバックテスト | [クイックスタート](docs/quickstart.md) |
| Lite / Engine の使い方 | [Lite ガイド](docs/guides/lite.md) · [Engine ガイド](docs/guides/engine.md) |
| アーキテクチャと境界 | [アーキテクチャ](docs/concepts/architecture.md) |
| Factor / ML / Weight 研究パイプライン | [Research ガイド](docs/guides/research.md) |
| 二重基準指標（`tl.talib` / `tl.tdx` / `tl.tv`） | [Indicators ガイド](docs/guides/indicators.md) |
| 性能基準 | [Benchmarks](docs/benchmarks.md) |
| カーネル内部（契約 / マッチング / portfolio / イベントループ） | [設計ノート](docs/internals/contracts.md) |
| 完全 API | [API リファレンス](docs/api/reference.md) |

## 🚀 ロードマップ (Roadmap)

現在の工程計画に基づき、**trade-learn** は以下の核心領域で進化を続けます：

#### バックテストエンジンと核心基盤
- [x] **Rust ハイブリッドカーネル**：Clocked Multi-Data Runner により、多資産バックテストで **110x+** 加速。
- [x] **Backtrader セマンティクス同期**：宣言済みマッチングケースを検証し、`bt.Strategy` によるランタイム共有。
- [x] **インデックス強化パイプライン**：`Data → Factor → Score → Weights → target_weights()` の全フローを接続。
- [x] **自動実験監査**：MLflow と深く統合し、コードスナップショット、パラメータ、指標、レポートを自動記録。
- [x] **高性能データバックエンド**：**DuckDB ネイティブコネクタが実装済み**。億単位の Bar に対するローカル秒級読み込みと横断クエリをサポート。
- [ ] **リスクモデル統合**：Barra スタイルのリスクエクスポージャー分析と超過収益分解をサポート。

#### 科学的投資研究能力
- [x] **因果発見基盤**：`CausalSelector` (PC/FCI) を統合し、特徴量工程の段階で Alpha の真のドライバーを特定。
- [ ] **アルゴリズム拡張**：GIES、Direct-LiNGAM などを導入し、説明性と安定性を向上。
- [ ] **因果駆動クローズドループ**：因果分析、パラメータ最適化、リスク管理を自動化された研究ループとして接続。

#### エージェントと AI 能力
- [x] **研究入口**：new/lab/doctor。研究フロー Skill は`.agents/skills`にあり、ユーザーの AI アシスタントが導入します。Jupyter AI Lite と TL MCP は廃止しました。
- [ ] **Agentic 戦略診断**：LLM でバックテスト結果を解析し、損失要因を特定してロジック改善案を提示。
- [ ] **LLM ファクター解釈器**：因果発見の結果を直感的な金融投資ロジックへ翻訳。

#### エンジニアリングと ML ライフサイクル
- [x] **モデルレジストリ**：**MLflow ベースのモデル登録**により、特徴量指紋とモデルバージョンを全ライフサイクルで追跡。
- [ ] **分散パラメータ最適化**：Ray / Optuna によるマルチマシンのパラメータ探索とモンテカルロシミュレーション。

#### 実盤取引とエコシステム構想
- [x] **共通 Runtime**：デフォルト研究、イベント再生、外部 paper/live のライフサイクルを共有。約定結果は入力順序とブローカーに依存します。
- [x] **任意の実行ホスト**：共通Nautilusブリッジと任意のログを提供。venue・注文機能・実運用は個別に検証し、私有adapterと認証情報は同梱しません。
- [ ] **Agentic Quant プラットフォーム**：自然言語駆動のエンドツーエンド投資研究自動化基盤へ進化。

## 免責事項 (Disclaimer)

本プロジェクトは学術研究および技術交流のみを目的としており、投資勧誘を目的としたものではありません。クオンツ取引には高いリスクが伴い、バックテストの結果は将来の運用成績を保証するものではありません。本プロジェクトの使用によって生じた、いかなる経済的損失についても、開発者は一切の責任を負いません。投資に関する最終決定は、利用者ご自身の判断と責任で行ってください。

## 謝辞

[Quantopian](https://github.com/quantopian) · [Trevor Stephens](https://github.com/trevorstephens) · [PyWhy](https://github.com/py-why) · [dodid](https://github.com/dodid) · [DolphinDB](https://github.com/dolphindb) · [happydasch](https://github.com/happydasch) · [mpquant](https://github.com/mpquant) · [baobao1997](https://github.com/baobao1997)

## お問い合わせ

[GitHub Issues](https://github.com/MuuYesen/trade-learn/issues)

### 0.3.5の研究統合

Engine optstrategy、Lite optimize、任意Optunaは既存の戻り値を維持し、独立した履歴trial、有効設定、成功/失敗/取消記録を共有します。ResearchRunと明示的MLflowが記録を利用します。信頼したローカルbundleはschema/現在時点を検証してtransform/predictだけを実行し、再学習や過去スコアへのfallbackは行いません。Provider/cache/Dataset/feedの責務は分離し、暗黙の取得/修復は追加しません。[最適化](docs/guides/optimization.md)、[研究](docs/guides/research.md)、[データ](docs/guides/data.md)を参照してください。SDK APIv1は035を明示的に追加しただけで、Storea8/公式NAの執行範囲と現役consumerは別です。Windows/ARMのwheel/native-smokeを完全な公開research環境検証へ外挿しません。
