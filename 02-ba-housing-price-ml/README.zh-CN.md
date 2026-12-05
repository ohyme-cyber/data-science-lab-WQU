[English](README.md) | **简体中文**

# 布宜诺斯艾利斯公寓估价：正则化与空间泛化能力评估

基于无泄漏 `scikit-learn` 管道对布宜诺斯艾利斯联邦首都 **8,075 套公寓（覆盖 56 个社区）** 进行成交价预测。引入经纬度、社区编码与正则化后，5 折 CV MAE 从均值基线 **\$108,994 降至 \$47,203（Lasso）** 与 **\$37,554（HistGradientBoosting）**；同时引入 **按社区分组的 `GroupKFold`**，真实暴露模型面对**从未见过的社区**时的空间泛化差距。

| 模型 | 5 折 KFold MAE (USD) | 5 折 $R^2$ | 5 折 GroupKFold MAE（未见社区） | GroupKFold $R^2$ |
|---|---|---|---|---|
| 均值基线 | \$108,994 ± 2,114 | 0.000 | \$110,989 ± 22,583 | -0.155 |
| OLS（仅面积） | \$54,870 ± 1,464 | 0.670 | \$56,106 ± 11,930 | 0.555 |
| OLS（面积 + 经纬度 + 社区） | \$47,595 ± 910 | 0.773 | \$55,252 ± 11,858 | 0.599 |
| Ridge ($\alpha = 10$) | \$47,223 ± 991 | 0.773 | \$53,587 ± 13,130 | 0.611 |
| Lasso ($\alpha = 100$) | \$47,203 ± 1,031 | 0.772 | \$51,856 ± 15,314 | 0.626 |
| **HistGradientBoosting** | **\$37,554 ± 282** | **0.835** | **\$47,158 ± 16,775** | **0.649** |

![KFold 与 GroupKFold 对比](results/model_comparison.png)

**核心技能：** Python · scikit-learn Pipelines · category_encoders · Ridge / Lasso · 梯度提升树 · GroupKFold 空间验证 · 防数据泄漏

---

## 核心发现

1. **随机 K-Fold 会高估模型的空间外推能力。** 在标准 5 折 CV 下，`HistGradientBoosting` 达到 **\$37,554 MAE（$R^2 = 0.835$）**；但当整块留出未知社区（`GroupKFold`）时，MAE 上升至 **\$47,158（$R^2 = 0.649$）**，因为未知社区的 One-Hot 权重在训练折中从未出现过。
2. **正则化在预测未见社区时价值最大。** 在 `GroupKFold` 下，无正则化 OLS（`\$55,252` MAE）几乎只比仅用面积的 OLS（`\$56,106`）好一点点；而 **Lasso（$\alpha=100$）** 稀疏化了过拟合的社区指示特征，将未知社区 MAE 压低至 **\$51,856**。
3. **社区权重直观反映城市地段溢价。** 在控制面积、房间数与经纬度后，Ridge 学到最高正向溢价社区为 *Puerto Madero*（`+$295,204`）、*Las Cañitas*（`+$59,375`）与 *Palermo*（`+$51,880`），而折价显著的社区为 *Boca*（`-$65,781`）与 *Once*（`-$65,313`）。

![社区溢价与折价权重](results/top_neighborhood_weights.png)

## 实现方法

- **零泄漏管道（`src/models.py`）**：中位数插补、`StandardScaler` 与 `OneHotEncoder(handle_unknown="value")` 全部封装进 `ColumnTransformer` + `Pipeline`，确保测试折不参与任何统计量拟合。
- **单元测试（`tests/test_pipeline.py`）**：验证推理阶段遇到未知社区名不会报错，并断言 `GroupKFold` 训练/测试社区集合严格不相交。

## 复现方式

```bash
pip install -r ../requirements.txt
python data/download_data.py     # 获取 GCBA 布宜诺斯艾利斯公开数据（或使用 --from-dir）
python run_experiment.py
python tests/test_pipeline.py
```

## 数据来源与致谢

- **数据**：布宜诺斯艾利斯市政府公开数据（*Mercado Inmobiliario*, `data.buenosaires.gob.ar`）/ Properati Open Data Schema。原始 CSV 已 gitignore。
- *受数据科学课程主题启发，基于公开数据结构独立实现，不含任何课程材料或作业文件。*
