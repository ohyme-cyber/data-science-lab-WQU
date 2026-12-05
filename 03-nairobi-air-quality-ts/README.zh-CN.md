[English](README.md) | **简体中文**

# 内罗毕 PM2.5 空气质量时间序列预测（滚动前向验证）

基于内罗毕 **10,000 小时传感器监测序列** 的多步长 PM2.5 预测系统，采用**严格因果滞后特征管道**与 **480 小时（20 天）滚动前向验证（Walk-Forward Validation）**。利用 `Ridge(24 lags) / AR(24)` 捕捉 24 小时昼夜周期后，相比持续性基线（Persistence），**1 小时预测 MAE 降低 30.7%**（`9.94 → 6.89 µg/m³`），**6 小时预测 MAE 降低 40.4%**（`11.52 → 6.87 µg/m³`）。

| 预测步长 | Persistence MAE (RMSE) | Ridge(24 lags) MAE (RMSE) | AR(24) MAE (RMSE) | ARMA(2,1) MAE (RMSE) |
|---|---|---|---|---|
| **1 小时后** | 9.938 (12.439) | **6.892** (**8.840**) | 6.893 (**8.840**) | 7.480 (9.429) |
| **6 小时后** | 11.516 (14.393) | **6.866** (**8.819**) | 6.897 (8.869) | 7.700 (9.749) |
| **24 小时后** | 9.056 (11.472) | 6.983 (8.862) | **6.969** (**8.829**) | 7.645 (9.618) |

![1小时滚动前向预测对比](results/walk_forward_forecast.png)

**核心技能：** Python · statsmodels (AutoReg, ARIMA) · scikit-learn · 时序重采样 · ACF/PACF 诊断 · 滚动前向验证 · 因果性单元测试

---

## 核心发现

1. **强 24 小时昼夜周期解释了为何 24 阶滞后全面战胜低阶 ARMA(2,1)。** 注意持续性基线在 6 小时处的 MAE（`11.516`）反而比 24 小时处（`9.056`）更差——因为 24 小时前恰好处在一天中的同一时段。`AR(24)` 与 `Ridge(24 lags)` 显式建模了这一 24 小时周期，在全部步长上均优于 `ARMA(2,1)`。
2. **跨 20 天测试窗口的滚动稳定性。** 即使在 24 小时超前预测任务上，`AR(24)` 仍将 MAE 稳定在 `6.969 µg/m³`（`RMSE = 8.829`），比基线误差降低 `23.0%`。
3. **仅在训练集上做 ACF/PACF 诊断。** 自相关与偏自相关图严格在 `9,520` 小时的训练片段上绘制，绝不偷看 `480` 小时测试窗口。

![训练集 ACF 与 PACF 诊断图](results/acf_pacf.png)

## 实现方法

- **严格因果特征构建（`src/ts_data.py`, `tests/test_time_series.py`）**：`build_causal_lags` 仅使用严格滞后项（`t-1..t-24`），并通过单元测试主动篡改未来目标值（`t >= 40`）来断言更早时刻的特征矩阵完全不变。
- **MongoDB 聚合管道参考（`reference_mongo_aggregation`）**：在基于 Parquet 本地复现的同时，提供等价的 MongoDB `$dateTrunc` + `$group` 小时级聚合管道。

## 复现方式

```bash
pip install -r ../requirements.txt
python data/download_data.py     # 拉取 Sensors.AFRICA 内罗毕公开监测数据（或使用 --from-parquet）
python run_experiment.py
python tests/test_time_series.py
```

## 数据来源与致谢

- **数据**：内罗毕公开空气质量传感器数据（Sensors.AFRICA / openAFRICA）。原始 Parquet 文件已 gitignore。
- *受数据科学课程主题启发，基于公开数据结构独立实现，不含任何课程材料或作业文件。*
