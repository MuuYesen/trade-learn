# 因子指南

> **待实现目标（2026-11-11）**：因子生成、单因子/多期限/多因子评价汇总、挖掘/筛选、联合建模与组合评价须明确区分；共用metrics及结果/报告，不以MultiFactorAnalyzer存在证明联合模型已完成。具体API仍按当前实现，见[统一改造状态](../concepts/api-boundary.md#pending-unification-20261111)。

`tradelearn.factor` 提供 alphalens 风格的因子清洗、分组收益、IC、换手和多周期报告。

## 标准入口

```python
from tradelearn.factor import FactorAnalyzer, clean_factor_and_forward_returns

clean = clean_factor_and_forward_returns(
    factors,
    factor="momentum",
    prices=prices,
    periods=(1, 5, 10),
    quantiles=5,
)

fa = FactorAnalyzer.from_clean_factor_data(clean)
fa.report("factor_report.html")
```

直接调用 `FactorAnalyzer(factor, prices=prices, return_period=h)` 时，分析器按交易日期排列各标的的价格，再将结果对齐原索引。起点或终点价格缺失时，该笔收益为空。分析器用同一标的第 `h` 根后续价格计算 `P[t+h] / P[t] - 1`，据此计算当期截面的 IC 和 Rank IC。每个标的最后 `h` 行缺少未来价格，无法形成该期限的标签。

传入 `forward_returns=` 时，分析器直接使用调用者提供的收益序列。比较多个期限时应为每个期限提供对应的收益，或使用上面的清洗入口自动生成 `forward_return_1`、`forward_return_5` 等列。`return_period` 还决定累计收益计算的非重叠采样间隔，`periods` 在单个 `FactorAnalyzer` 上表示年化期数。

## 单因子与多因子

- 单因子会进入多周期分析。
- 多因子会进入多因子对比分析。
- 报告默认覆盖传入的多个 forward return period，不需要为每个周期单独生成报告。

这里的 IC 与 Rank IC 按同一时间截面的多个标的计算。只有一个标的时，`FactorAnalyzer.ic()` 和 `factor_information_coefficient()` 会明确报错；单标的沿时间评估请使用 [研究指南](research.md)中的 `tradelearn.research.temporal.assessment`，并单独声明标签窗口和时间分块。

## Alpha101 缺失值修正

`alpha002` 和 `alpha003` 在滚动窗口不足、输入缺失或序列方差为零时返回 `NaN`。
旧实现把未定义的相关系数填成了零；修正后这些位置的历史输出会改变。
训练时应根据训练窗口选择有观测值的因子，不能把未定义的因子当作已观测零值。

`alpha066` 的价格比率分母为零时也保留 `NaN`，避免把除零产生的无穷值转换为有效排名。

Alpha101/Alpha191 的加权滚动窗口保留 NumPy 参考计算的求和顺序，避免浮点累加差异经后续排名放大。
加权均值和时间序列排名均要求窗口内观测有限；`NaN` 或无穷值离开窗口后恢复计算。

<a id="daily-attribution"></a>

## 单日 Brinson 与区间 Carino

从 `tradelearn.metrics` 导入 `brinson_daily`、`brinson_daily_by_group`、`carino_coefficient` 和 `carino_link`。`brinson_daily(wp, wb, rp_group, rb_group, Rp, Rb)` 接收四个对齐的组向量（同索引的 Series 或等长数组）。组合、基准各自权重含现金并合计 1，各组收益加权后分别与当日观察到的 `Rp`、`Rb` 对账。结果键为 `allocation`、`selection`、`interaction`，合计为 `Rp − Rb`。`brinson_daily_by_group` 接收同样的输入，返回按组（含现金组）逐行的 `allocation`、`selection`、`interaction`（DataFrame，索引为组标签），每列之和等于 `brinson_daily` 的对应结果。

`carino_link(effects, rp, rb, start=None, end=None)` 按含起止日的区间重算链接系数。每日效应 DataFrame 与两条日收益 Series 使用相同的唯一递增索引。区间内需要有限数据，收益必须大于 −100%。每日效应对账时，链接后合计等于组合与基准的累计收益之差。`carino_coefficient(rp, rb)` 接收两个标量，收益相等时使用连续极限。

<a id="style-estimation"></a>

## 市场及风格估计

从 `tradelearn.factor` 导入估计函数。输入形成历史日期索引、标的列的复权收盘矩阵。调用方核验复权锚点、历史股票池和数据可用时点。

- `estimate_market_model(adjusted_close, benchmark_close, as_of=..., required_assets=...)` 用同日区间的有效收益拟合每只标的的市场 beta、alpha 及特异方差。返回可用于 `FactorRiskModel` 的日频参数字典及样本元数据。历史标的覆盖不足时抛出 `InsufficientObservations` 并提供 `counts`。
- `estimate_style_exposures(adjusted_close, benchmark_close, cap, amount, industry, as_of=..., horizon="short"|"long", pb=None)` 返回截至该日的暴露表：`market`（恒为 1）、每个行业一列 `industry:<名称>` 虚拟变量，以及风格列。`cap` 是任一正的市值代理（如 SSGA 基准权重或 `approximate_market_cap` 的结果），`amount` 是日期 × 标的成交额，`industry` 是标的到 GICS 一级行业的映射。`horizon` 两档：`short` 为 60 日动量、等权 60 日贝塔与残差波动、以及短期反转（近 21 日收益半衰期 5 日加权取负）；`long` 为 Barra 口径的 12-1 动量（252 日前到 21 日前的对数收益）、半衰期 63 日的 252 日贝塔与残差波动，不含反转。两档通用：规模取 `log(cap)`，流动性取 `log(日均成交额 ÷ cap)`；各风格先按 `cap` 加权中心化（基准暴露约为 0）、等权标准差归一、±3σ 去极值后重新归一；残差波动对贝塔与规模正交，流动性对规模正交，反转对动量正交（√`cap` 加权回归残差再归一）。只有传入含正数的 `pb` 时才有 `value`（负对数市净率），否则该因子不参与，不报错也不填 0。价格窗口不完整的标的，价格类风格保持缺失。
- `estimate_style_factor_returns(exposures, asset_returns, cap)` 用期初暴露与当期实得收益做 √`cap` 加权最小二乘，含市场截距和全部行业虚拟变量，行业收益按 `cap` 加权和为 0 约束（市场项即 `cap` 加权平均收益），返回 `(因子收益, 个股残差)`。当日无成员的行业因子收益缺失。
- `estimate_style_model(..., as_of=..., return_date=..., horizon=...)` 一次返回标记为收益日的 `(date, symbol)` 暴露、日度因子收益（市场、行业、风格）和 `(date, symbol)` 个股残差；`as_of` 必须是上一基准交易日。拼接日结果后可交给 `PerformanceAttribution`，残差留给后续风险模型。
- `approximate_market_cap(close, weights, anchor_date)`：没有历史权重的日期，用锚定日权重与收盘价反推股数并固定，得到 `close × 权重 ÷ 锚定收盘` 的市值代理（权重单位）。不反映锚定日之外的股本变动，须传入拆股调整价。

调用归因前校验所有实际持仓和基准持仓的暴露覆盖。活跃贡献用组合和基准各自的每日贡献相减，再对指定区间调用 `carino_link`。

<a id="risk-model-estimation"></a>

## 风险模型估计

`FactorRiskModel` 只做给定参数的风险计算；协方差与特异风险由 `tradelearn.factor.risk_estimation` 估计，输出直接构造 `FactorRiskModel`（日频），市场无关，美股与日股共用。输入是风格模型每日产出的因子收益、个股残差与暴露（见上节）。

```python
from tradelearn.factor import estimate_risk_model

model = estimate_risk_model(factor_returns, residuals, exposures, cap, horizon="long")
model.portfolio_risk(weights)          # 日波动
model.active_risk(weights, benchmark)  # 日跟踪误差
```

- `factor_returns`：日期 × 因子；某日无成员的因子（缺失）按 0 计。`residuals`：`(date, symbol)` Series 或日期 × 标的表。`exposures`：预测当日的标的 × 因子暴露，含 `industry:*` 虚拟变量；`cap`：同日市值代理。历史只含预测日之前已知的数据。
- 因子协方差 `estimate_factor_covariance`：波动与相关分开用 EWMA 半衰期，两者都做 Newey-West 自相关修正（Bartlett 核，滞后数可调）；相关矩阵做特征值下限修复保证正定；收益不去均值。暂不含特征因子调整与波动状态调整，将来在 `_factor_covariance` 之后追加。
- 特异风险 `estimate_specific_risk`：个股残差 EWMA 方差；向「同行业 × 市值分桶」组内平均波动做收缩，强度 `n_eff/(n_eff+prior_observations)`；组内样本少于 `min_group_size` 退到行业，再退到全体；无残差的标的取组值；波动下限为截面中位数的 `floor_ratio`（默认 0.3）。
- 默认参数（`RISK_HORIZONS`，单位交易日；是起点，以偏差统计校验为准，不是调优常数）：

| 档位 | 波动半衰期 | 相关半衰期 | Newey-West 滞后 | 特异半衰期 |
|---|---|---|---|---|
| short（持有 1–20 日） | 42 | 126 | 2 | 42 |
| long（持有 ≥20 日） | 84 | 252 | 5 | 126 |

  依据：波动半衰期取持有期的约 2–4 倍以跟上当前波动水平；相关系数个数约为 K(K+1)/2（K≈17），需要更长记忆，EWMA 有效样本约为 2.9 个半衰期，故相关半衰期不低于 126；滞后数覆盖日度因子收益的短期自相关（short 2 日，long 约一周）。

### 偏差统计校验

`tradelearn.factor` 内的校验工具回答「预测风险是否与事后实现相符」：

```python
from tradelearn.factor import (rolling_model_builder, random_portfolios,
                               forecast_table, bias_summary, predicted_vs_realized)

build = rolling_model_builder(factor_returns, residuals, exposures_panel, cap_panel, horizon="long")
portfolios = random_portfolios(eligible, count=20, names=50, benchmark=benchmark_weights)
table = forecast_table(build, asset_returns, portfolios, forecast_dates)
bias_summary(table, window=150)           # 滚动偏差统计的分布
predicted_vs_realized(table, block=21)    # 预测与实现波动逐块对照
```

预测日 `d` 只用 `d` 之前的因子收益与残差。标准化收益 `z = 组合收益 / 预测波动`，偏差统计为窗口内 `z` 的标准差，校准良好时接近 1（大于 1 表示低估风险）；`bias_summary` 给出各组合、各窗口的分位数、落入 95% 区间 `1 ± 1.96/√(2·window)` 的比例和大于 1 的比例。随机组合和给定持仓（传入日期 × 标的的权重表，主动风险传入 `权重 − 基准权重`）走同一接口。回放脚本见 `scripts/risk_model_replay.py`。

偏差统计还可加 `robust=True`（四分位距 / 1.349，少数尾部日不会拉高），`forecast_table(..., factor_returns=...)` 额外给出 `z_factor` 与 `z_specific`，`bias_summary(table, window, column="z_specific")` 看偏差来自共同风险还是特异风险，`largest_deviations(table, 5)` 列出最极端的预测日。标准差口径与稳健口径相差很大时，偏差来自少数尾部事件而非系统性偏低。

<a id="portfolio-optimizer"></a>
## 组合权重优化器与可选风险因子

`tradelearn.portfolio.optimize_portfolio` 在 `FactorRiskModel` 上求解指数增强权重（市场无关，美股与日股共用；求解器 cvxpy/Clarabel，随 `research` extra 的 Riskfolio-Lib 安装，不新增依赖）。目标：最大化 `alpha·主动权重 − risk_aversion·持有期主动方差 − turnover_cost·|w − 当前持仓|₁`；约束：预算 1、只做多、个股上限 `max_weight`/`max_active_weight`、年化跟踪误差上限、`industry:*` 主动权重带、风格主动暴露带、持股数上限 `max_names`（两阶段：先松弛求解，保留最大的 N 只再求解）。约束不可行时按「风格带 → 行业带 → 跟踪误差」顺序放松并记入 `relaxed`（`on_infeasible="raise"` 则报错）。全部默认值在函数签名里，可覆盖。

`alpha` 是持有期（到下次调仓）预期收益；只有打分时用 `alpha_from_scores(scores, model, ic=0.05, horizon=5)`（`ic × 个股波动 × 标准分`）。

风险模型看不见 alpha 因子时，优化器会过度押注它：`add_alpha_factor` 把 alpha 分数作为附加风险因子（因子收益＝残差对标准化分数的逐日截面斜率，方差用 EWMA 估计）；`add_statistical_factors` 对回归残差做 PCA 取 1–3 个统计因子，针对主题尾部日低估。两者只用预测日之前的历史，互为补充：前者覆盖「自己押的因子」，后者覆盖「模型看不见的共同主题」。
