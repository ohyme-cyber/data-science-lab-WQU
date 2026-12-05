[English](README.md) | **简体中文**

# 尼泊尔地震建筑损毁预测：DuckDB 多表关联与数据泄漏审计

基于 2015 年尼泊尔地震公开普查数据（**234,824 栋建筑关联记录**）的端到端 SQL 提取与多分类风险建模。直连 CSV 的 **DuckDB 多表连接比带索引 SQLite 快 3.14×**（`1.122s` vs `3.526s`）；同时通过显式**数据泄漏审计**揭示：若误留震后勘测字段，模型准确率会被虚高 **+8.0 个百分点**（`62.24% → 70.26%`）。

| 模型（5 折分层 CV，仅限震前结构特征） | 准确率 Accuracy | Macro-F1 |
|---|---|---|
| 多数类基线（`Severe G4–G5`） | `0.5495` | `0.2364` |
| 逻辑回归（`class_weight="balanced"`） | `0.5299` | **`0.5092`** |
| 决策树（`max_depth=8`） | `0.6162` | `0.4486` |
| **HistGradientBoosting（`max_depth=8`）** | **`0.6224`** | `0.4692` |

![泄漏审计与特征重要性](results/leakage_audit_and_importance.png)

**核心技能：** Python · DuckDB · SQLite · SQL · scikit-learn · 数据泄漏审计 · 偏差-方差权衡 · 置换特征重要性

---

## 核心发现

1. **DuckDB vs. SQLite 多表分析连接基准测试。** 直接对 CSV 执行 `building_structure`、`building_damage` 与去重后 `id_map` 的三表 Join（`234,824` 行），**DuckDB 仅需 1.122s**，而建好主键索引的 **SQLite 需 3.526s**（加速 **3.14×**），且无需中间入库过程。
2. **震后特征泄漏审计（`+8.0 pts` 陷阱）。** `condition_post_eq`、`count_floors_post_eq`、`height_ft_post_eq` 等字段是地震发生*之后*现场勘测才记录的结果。若保留它们，准确率会虚跳至 `0.7026`，但这类模型在震前抗震加固筛查中完全不可用。
3. **区位与建筑结构主导地震易损性。** 严格基于震前特征的置换重要性显示，影响最大的因子依次为 `district_id`（`0.0547`）、`roof_type`（`0.0147`）、`height_ft_pre_eq`（`0.0128`）、`foundation_type`（`0.0126`）与 `age_building`（`0.0110`）。
4. **准确率与 Macro-F1 的权衡。** 由于 `Severe (G4–G5)` 占 `55.0%` 而中间档 `Moderate (G3)` 边界模糊（`24.5%`），采用类别平衡的逻辑回归获得了最高 Macro-F1（`0.5092`），而准确率（`0.5299`）低于梯度提升树。

![决策树深度偏差-方差曲线](results/depth_bias_variance.png)

## 实现方法

- **自动化泄漏守卫（`src/audit.py`, `tests/test_leakage_audit.py`）**：通过 `assert_no_post_eq_columns` 在训练前强制拦截一切震后字段。
- **可复现分层抽样评估（`run_experiment.py`）**：在全部 `234,824` 行上运行 SQL 引擎基准，并在确定性 `60,000` 行分层子集（`Low G1–G2`、`Moderate G3`、`Severe G4–G5`）上执行 5 折分层交叉验证。

## 复现方式

```bash
pip install -r ../requirements.txt
python data/download_data.py --from-dir <尼泊尔公开CSV目录>
python run_experiment.py
python tests/test_leakage_audit.py
```

## 数据来源与致谢

- **数据**：2015 Nepal Earthquake Open Data Portal（Kathmandu Living Labs / 尼泊尔国家计划委员会，`eq2015.npc.gov.np`）。原始 CSV 已 gitignore。
- *受数据科学课程主题启发，基于公开数据结构独立实现，不含任何课程材料或作业文件。*
