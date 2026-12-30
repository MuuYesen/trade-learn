# 研究指南

研究输入与输出保持 Pandas。`FeatureSet → Pipeline → ModelScorer → Allocator` 分开定义与执行，学习组件只在成熟的训练样本上 fit，运行时仅 transform/predict。`ResearchResult` 是已有结果的交付对象；上下文不会自动拦截任意 sklearn.fit。

0.3.5已正式发行：文件Dataset、共同窗口、trial追踪、可信bundle推理和Reporter接线见本指南及[优化指南](optimization.md)。平台实测范围与既有能力限制见[Release说明](https://github.com/MuuYesen/trade-learn/releases/tag/v0.3.5)，不外推为完整BT/NA或所有模型生态资格。

## 先定义，再执行

以下输入 `bars` 为 UTC `MultiIndex(timestamp, symbol)` OHLCV。每个预处理步骤独立指定 columns；标签不混入模型特征。

```python
import pandas as pd
from sklearn.linear_model import Ridge
from tradelearn import research
from tradelearn.research.temporal import forward_return, purged_splits

feature_set = research.FeatureSet({
    "momentum": lambda p: p.close.pct_change(3, fill_method=None),
})
pipeline = research.Pipeline([
    research.preprocess.Winsorizer(columns=["momentum"]),
    research.preprocess.StandardScaler(columns=["momentum"]),
])
model = Ridge(alpha=1.)
scorer = research.ModelScorer(model, features=["momentum"], current=False)
allocator = research.Allocator(select=research.TopK(2),
                               weight=research.EqualWeight(gross=.8))

with research.ResearchRun("study") as run:
    for name, component in (("features", feature_set), ("pipeline", pipeline),
                            ("model", model), ("scorer", scorer), ("allocator", allocator)):
        run.register(name, component)
    features = run.call("features", "transform", bars)
    labels = forward_return(bars, horizon=2)
    sections = purged_splits(labels, train_end="2026-06-01", validation_end="2026-09-01")
    train = features.loc[sections["train"]].dropna()
    valid = features.loc[sections["validation"]]
    train = run.call("pipeline", "fit_transform", train)
    valid = run.call("pipeline", "transform", valid)
    run.call("model", "fit", train[["momentum"]], labels.loc[train.index, "forward_return"])
    scores = run.call("scorer", "predict", valid)
    weights = run.call("allocator", "build", scores) if not scores.empty else None
    result = run.finish(model=model, scores=scores, weights=weights,
                        artifacts={"train_end": "2026-06-01", "validation_end": "2026-09-01"})
```

`register`只登记定义和参数，重复名称绑定不同对象会拒绝。`call`记录真实方法、组件参数、输入输出摘要及成功/失败，外部模型也覆盖。直接调用已带追踪的 TL 方法仍沿用现有行为；需要完整执行证据时使用显式 call。`finish`不会训练、评估或补算缺失指标。

## 时间、标签及原行情

`forward_return`记录真实`label_end`。`observations`按每标的实际观测后移，`seconds`要求精确`t+h`观测，缺失保持NA。`purged_splits`排除跨下一段边界的训练/验证标签；训练时标签必须已成熟。简单`time_split(data, split=...)`保持`train < split / test >= split`，本身不做purge或walk-forward。

对特征和原行情复用同一个split边界：`research.split_bars(bars, split=...)`保留全部后段行情，包括没有未来标签的末尾Bar。不能按每标的机械`head(-5)`清理，也不能因标签成熟裁掉回测尾部或重选股票池。历史股票池、修订、复权、交易日历及特征是否可得由数据来源提供证据。

`temporal.assessment`计算单标的沿时间的多因子IC/RankIC及分块统计；截面评价用`FactorAnalyzer`，多期限/多因子用既有`MultiPeriodFactorAnalyzer`/`MultiFactorAnalyzer`，不将单标的冒充横截面。预测标签与成本后的可执行收益分别核验。

## 有界窗口与共同推理

Lite：`self.window(size=4)`默认单源，`data=self.datas`多源。Engine：独立`tradelearn.backtest.history.window(self, size=4, data=self.datas)`，不添加策略便利方法。详见[数据窗口](data.md#共同有界窗口)。FeatureSet接受标准面板，或携带`attrs['symbol']`的单源时间索引窗口；身份缺失拒绝，不猜symbol。窗口保来源时区；研究标准化到UTC。

运行只执行已拟合的pipeline/scorer。`ModelScorer(current=True)`只使用最新截面，最新截面缺特征不会退回旧评分；空评分代表没有决策，应直接返回，不能调用close_missing造成清仓。实际清仓要显式零目标。

最短完整模板共用[_workflow.py](../../examples/research/_workflow.py)，分别接[Lite](../../examples/research/index_enhance_lite_pipeline.py)与[Engine](../../examples/research/index_enhance_engine_pipeline.py)：

```bash
python -m examples.research.index_enhance_lite_pipeline --data 'bars/*.parquet' --split 2026-06-01 --output output/research-lite
python -m examples.research.index_enhance_engine_pipeline --data 'bars/*.parquet' --split 2026-06-01 --output output/research-engine
```

模板不会联网取数。指定`--mlflow-uri sqlite:///research.db`才在运行后实际记录共同MLflow，返回真实run_id/status/error；默认不上传原行情或发布模型。输出目录中的bundle需为空，避免覆盖旧产物。输出`bundle/state.joblib`与`bundle/manifest.json`保留FeatureSet、Pipeline、模型、Scorer、Allocator、窗口、输入schema、依赖版本、标签/purge元数据和SHA256完整性信息，`bundle/code`包含显式指定的特征定义模块；`train-labels.parquet`保留真实训练label_end，`research.json`保留步骤和分区摘要。输入Bars摘要含fingerprint，原行情不自动复制到模型产物。`ml.registry.save_bundle/load_bundle`是显式本地产物接口，加载需`trusted=True`，先核摘要与依赖版本；只加载可信joblib/pickle，恢复依赖同版本Python和研究库；外部定义通过`save_bundle(..., code_paths={"package/module.py": source_path}, dependencies=(...))`显式配套，加载先核代码摘要并将可信code目录加入本会话导入路径。不自动扫描/打包整个仓库或秘密，不是无依赖可执行文件。训练/推理前缀一致性和两个运行时执行由测试核验；保存本地产物不意味着注册模型或部署。

## 可选研究组件

`Allocator/TopK/EqualWeight/Constraints/MinVarianceWeight`从research facade导出，唯一实现在portfolio。`MinVarianceWeight(gross=.9)`通过`allocator.build(scores, returns=historical_returns)`调用`tradelearn.portfolio.min_variance_weights`（即`optimize_portfolio`无alpha、无基准的特例，历史样本协方差）；带alpha/基准/跟踪误差/行业带的指数增强直接用`optimize_portfolio`（见[因子指南](factor.md#portfolio-optimizer)）；returns须在决策前可得、样本完整且有限。当前仅支持单截面、long-only最小方差；不把score当期望收益。缺数据、非法解、不可行归一化明确失败；previous_weights尚无成本/换手模型，会明确拒绝，不能据此声称已约束换手。

`SymbolicFeatureGenerator.fit(train, columns=[...], target='label')`训练后，`transform`不读label。`to_dict()`给出已选表达式、输入顺序/dtype、训练范围、填补值、每一代全部候选（在上游剪枝之前快照）；不是自动转Rust/无依赖表达式。精确恢复保存拟合对象并保gplearn依赖。gplearn 0.4.3通过每代种群append边界捕获表达式和fitness；真实依赖测试核全量候选与恢复一致性，后续上游版本需重新验收。

`CausalSelector`的correlation/PC/FCI保持显式监督fit与无label transform，图/假设和空选择保留；详见[因果筛选](causal.md)。结构邻接不等于因果效应或收益证明。

Optuna保留独立`OptunaSearch/OptunaBacktestSearch`和原生trial建议接口；时间验证、完整trial、失败与预算证据由调用方及搜索集成负责，Test不得参与选型。无自动Experiment DSL。

## 回测验证与本地证据

`tradelearn.research.validation` 组织现有 Lite、Engine 和研究调用。每次评估由调用者提供执行函数，并用同一时间窗口、成本和实际成交产物复核。路径、结论分级及方法的适用条件见 [研究 Skill](../../.agents/skills/tradelearn-research/SKILL.md)。

- **候选与成本。** `compare_candidates(returns, baseline=..., periods=..., block_length=...)` 对齐候选与基准收益，记录失配和共同区间，给出候选减基准的配对夏普差。`run_scenarios(evaluate, scenarios, periods=...)` 用具名配置运行各场景并保留失败记录。每个成本情景应真正进入引擎配置。事先约定对齐策略及覆盖，避免把删掉的期间当成连续收益。
- **滚动验证。** `walk_forward_folds(index, train=..., test=..., holdout_start=...)` 生成非重叠的样本外窗口。`walk_forward(data, folds, evaluate=..., holdout_start=...)` 运行固定配置或只在训练窗口选择候选。执行函数接收该折切片和窗口，每次独立初始化。用 `warmup` 提供历史，用 `clock` 声明评分频率。声明的评分时间缺失、出现非有限收益或候选失败时，保留该折的状态。只把 `complete` 的运行当成完整验证。需要跨窗口保持原资金及持仓时，先进行连续回测，再从实际权益切片。
- **搜索。** `tradelearn.research.parameter_surface.stable_region` 在事前指定的轴与训练评分上平滑，并返回稳定区域、连通分量、贴边格和不可用格。调用者提供适用于比较口径的标准误并冻结分量选择规则。使用 `walk_forward` 的 `select` 调用在训练态选区域，由原策略和执行函数在测试段实际运行所选配置。 `cpcv_splits` 生成净化后的切分，`cpcv_paths` 给出组合路径分配。 `pbo` 用对齐的候选收益评估样本内选择在样本外的相对排名。默认选择样本内最大夏普。自定义的 `select` 只收到样本内收益，并返回确实回测过的候选列标签。
- **本地证据。** 使用 `tradelearn.report.artifacts.write_artifact_bundle` 保存已有回测，`write_validation` 把验证实例放到同一目录的 `validation.json`，然后用 `load_bundle` 和 `verify_inputs` 读取及核对版本、数据和配置。也可读仅包含清单、试验 JSON 或研究结果 JSON 的目录。输入不一致或缺少指纹时，记录为未复现。验证目录每次仅接受一个写入者。进程异常退出留下锁时，确认没有活动写入者再清理锁。`ResearchRun.finish().to_dict()` 提供研究步骤和配置。MLflow 保持显式调用，传入用户指定的 `uri`。

夏普标准误、配对区间及搜索折扣的输入与假设见 [Metrics Reference](../api/reference/metrics.md#sharpe-inference)。

## 报告、记录和模型加载

数据探索及因子`report`委托共同`Reporter.from_analysis(completed_tables)`；`to_analysis()`可先获得可检查结果。HTML/Excel使用同一表格，图表在HTML保留，Excel明确图形表示限制，不在渲染中fit/回测/联网。

独立MLflow在完成后调用：`tradelearn.integrations.mlflow.log(result_or_engine_strategies, research_result=result, ...)`，不重跑或默认上传行情/模型。ModelRegistry继续独立，发布和部署显式进行；本地模板不隐式注册或加载远端Production模型。

可选组件完整示例见[components.py](../../examples/research/components.py)：同一成熟分区连接符号生成、显式因果筛选、每步columns的预处理、原生Optuna试验、模型/Scorer、最小方差组合以及单/多期限多因子时间序列评价；保完整候选/全部trial/失败状态，Test不参与选型。小预算只证明接口与时间边界，不代表策略经济有效性。真实依赖测试覆盖PC和FCI、符号恢复及组合求解。


2026-11-12 恢复接线：Factor/DataExplorer 的完成结果缓存按输入值/索引/列/dtype/来源属性、组件配置及内部计算版本失效；返回独立表格快照。HTML 图按需单独缓存，Excel-only 不构建 HTML 图。因子标量保单位、不可计算原因和样本覆盖；多期限/多因子保各自命名空间。独立 `history.window` 与权重查询优先内部 `_decision_datetime`，外部对象可兼容旧时钟方法；不把 BT 日期序数当共同决策时间。旧 ML 独立脚本仅通过显式 FeatureFeed 声明训练所选额外 Lines 接新 Engine，研究算法不变。优化入口见[现行搜索](optimization.md)。

模型代码恢复还会拒绝已加载的同名叶模块与产物代码摘要冲突，提示在新进程加载，避免 Python 模块缓存静默复用另一版本定义。相同代码摘要可复用；信任确认、依赖版本和代码摘要都不会被自动跳过。


固定符号后端按真实Python边界选择：Python3.10为gplearn0.4.2，Python3.11+为0.4.3（上游0.4.3要求Python>=3.11/sklearn>=1.8）。旧0.4.2与新版sklearn组合仅在TL拥有的该estimator实例上接入sklearn公开validate_data，保输入特征/数量/有限值校验及可pickle状态；不改第三方类/全局实现、不绕过验证。两个版本的候选捕获、transform无标签与恢复分别验收；manifest仍记录实际运行版本，不外推跨minor模型可载。

### 同一冻结 bundle 的推理校验（0.3.5）

本地 `save_bundle/load_bundle(..., trusted=True)` 仍核依赖版本、状态与显式配套代码的 SHA256；hash 完整性不是来源可信证明。`tradelearn.ml.predict_bundle(bundle, bars)` 为研究窗口与 Engine／Lite 策略窗口共用的已拟合推理接缝：先核输入字段／dtype 和 Bars，再仅调用 FeatureSet.transform、Pipeline.transform、Scorer.predict；Scorer 必须引用该 bundle 的 model。输出必须属于输入窗口，当前评分只向 Scorer 提供最新时点特征，MultiIndex 输出也必须标记该最新时点，非有限输出明确失败，空窗口／空评分不复用旧评分。symbol-only 评分的时点边界来自上述输入限制，不代表能审计任意自定义 Scorer 内部是否私藏旧值；使用者仍只加载可信实现。该函数不 fit、不取数、不分配订单；需要权重时由原 Allocator 显式处理。现有 `examples/research/_workflow.py` 以及 Engine／Lite 两个研究模板使用此共同接缝。

```python
from tradelearn.ml import load_bundle, predict_bundle

bundle = load_bundle("fitted-bundle", trusted=True)
scores = predict_bundle(bundle, bars_window)
weights = None if scores.empty else bundle["allocator"].build(scores)
```

本地产物与 MLflow Registry 的 `ModelRegistry.load(reference)` 仍是两个明确来源；不隐式替换、加载或注册模型。数据查询继续沿现有 Dataset／DuckDB／BarsCache 的共同时间、标的、字段过滤和 Bars 校验。DuckDB 先验完整 OHLCV，再投影所选字段；仅选 close 不能掩盖非法 high/low。Provider 复用同一 UTC 边界转换，但保留原整日 end 包含全天的业务语义，本地查询 end 仍是精确包含端点。Feed 保原 BT 日期／时区与执行时钟语义；不把 Provider、缓存、Dataset、Feed 合成新数据层，不隐式联网或修复原数据。
