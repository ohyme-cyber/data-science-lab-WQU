**English** | [简体中文](README.zh-CN.md)

# Buenos Aires Apartment Valuation: Regularization & Spatial Generalization

Predicting apartment sale prices across **8,075 Capital Federal listings (56 neighborhoods)** using leakage-free `scikit-learn` pipelines. Adding geospatial + neighborhood encodings and regularization cuts 5-fold MAE from **\$108,994 (mean baseline) to \$47,203 (Lasso)** and **\$37,554 (HistGradientBoosting)**, while `GroupKFold` exposes the true generalization gap when predicting in **unseen neighborhoods**.

| Model | 5-Fold KFold MAE (USD) | 5-Fold $R^2$ | 5-Fold GroupKFold MAE (Unseen Barrio) | GroupKFold $R^2$ |
|---|---|---|---|---|
| Mean baseline | \$108,994 ± 2,114 | 0.000 | \$110,989 ± 22,583 | -0.155 |
| OLS (`area_m2` only) | \$54,870 ± 1,464 | 0.670 | \$56,106 ± 11,930 | 0.555 |
| OLS (`area + geo + neighborhood`) | \$47,595 ± 910 | 0.773 | \$55,252 ± 11,858 | 0.599 |
| Ridge ($\alpha = 10$) | \$47,223 ± 991 | 0.773 | \$53,587 ± 13,130 | 0.611 |
| Lasso ($\alpha = 100$) | \$47,203 ± 1,031 | 0.772 | \$51,856 ± 15,314 | 0.626 |
| **HistGradientBoosting** | **\$37,554 ± 282** | **0.835** | **\$47,158 ± 16,775** | **0.649** |

![KFold vs GroupKFold Comparison](results/model_comparison.png)

**Skills:** Python · scikit-learn Pipelines · category_encoders · Ridge / Lasso · Gradient Boosting · GroupKFold Spatial Validation · Leakage Prevention

---

## Key findings

1. **Random K-Fold overstates spatial generalization.** Under standard 5-fold CV, `HistGradientBoosting` achieves **\$37,554 MAE ($R^2 = 0.835$)**; when holding out entire neighborhoods (`GroupKFold`), MAE rises to **\$47,158 ($R^2 = 0.649$)** because neighborhood one-hot weights are unavailable for unseen barrios.
2. **Regularization helps most on unseen neighborhoods.** On `GroupKFold`, unregularized OLS (`\$55,252` MAE) barely improves over area-only OLS (`\$56,106`), whereas **Lasso ($\alpha=100$)** prunes noisy barrio indicators and reduces unseen-neighborhood MAE to **\$51,856**.
3. **Interpretable spatial premiums align with city geography.** Controlling for floor area, rooms, and coordinates, Ridge learns strong positive premiums for *Puerto Madero* (`+$295,204`), *Las Cañitas* (`+$59,375`), and *Palermo* (`+$51,880`), and discounts in *Boca* (`-$65,781`) and *Once* (`-$65,313`).

![Top Neighborhood Weights](results/top_neighborhood_weights.png)

## Approach

- **Zero-Leakage Pipelines (`src/models.py`)**: Median imputation, `StandardScaler`, and `OneHotEncoder(handle_unknown="value")` are wrapped inside `ColumnTransformer` + `Pipeline`, ensuring test folds never touch preprocessing statistics.
- **Unit Verification (`tests/test_pipeline.py`)**: Confirms unseen neighborhoods during inference map cleanly without errors and verifies `GroupKFold` produces strictly disjoint neighborhood sets.

## Reproduce

```bash
pip install -r ../requirements.txt
python data/download_data.py     # fetches GCBA Buenos Aires open data (or --from-dir)
python run_experiment.py
python tests/test_pipeline.py
```

## Data and acknowledgements

- **Data**: Buenos Aires City Government Open Data (*Mercado Inmobiliario*, `data.buenosaires.gob.ar`) / Properati Open Data schema. Raw CSVs are gitignored.
- *Independent portfolio implementation inspired by topics studied in data science coursework. Contains no proprietary course materials or assignment files.*
