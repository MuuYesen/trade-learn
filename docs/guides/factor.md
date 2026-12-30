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
