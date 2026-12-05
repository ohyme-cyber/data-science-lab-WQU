**English** | [简体中文](README.zh-CN.md)

# Predicting Earthquake Building Damage with DuckDB & Leakage Auditing

End-to-end relational SQL extraction and multi-class severity modeling on **234,824 building records** from the 2015 Nepal Earthquake Open Data. Direct-CSV **DuckDB joins execute 3.14× faster than indexed SQLite** (`1.122s` vs `3.526s`), and an explicit **data leakage audit** reveals that leaving post-earthquake inspection columns in the feature set artificially inflates accuracy by **+8.0 percentage points** (`62.24% → 70.26%`).

| Model (5-Fold Stratified CV, Pre-Eq Features Only) | Accuracy | Macro-F1 |
|---|---|---|
| Majority baseline (`Severe G4–G5`) | `0.5495` | `0.2364` |
| Logistic Regression (`class_weight="balanced"`) | `0.5299` | **`0.5092`** |
| Decision Tree (`max_depth=8`) | `0.6162` | `0.4486` |
| **HistGradientBoosting (`max_depth=8`)** | **`0.6224`** | `0.4692` |

![Leakage Audit and Feature Importance](results/leakage_audit_and_importance.png)

**Skills:** Python · DuckDB · SQLite · SQL · scikit-learn · Data Leakage Auditing · Bias-Variance Analysis · Permutation Importance

---

## Key findings

1. **DuckDB vs. SQLite on multi-table analytical joins.** Joining `building_structure`, `building_damage`, and deduplicated `id_map` (`234,824` output rows) directly from CSVs takes **1.122s in DuckDB** vs **3.526s in indexed SQLite** (`3.14×` speedup) with zero intermediate database ingestion.
2. **Post-earthquake leakage audit (`+8.0 pts` trap).** Columns such as `condition_post_eq`, `count_floors_post_eq`, and `height_ft_post_eq` are recorded *after* the earthquake. Including them jumps accuracy from `0.6224` to `0.7026`, which is unusable for pre-disaster seismic retrofitting triage.
3. **Geography and construction type dominate structural risk.** Permutation importance on strictly pre-earthquake features ranks `district_id` (`0.0547`), `roof_type` (`0.0147`), `height_ft_pre_eq` (`0.0128`), `foundation_type` (`0.0126`), and `age_building` (`0.0110`) as the strongest predictors.
4. **Accuracy vs. Macro-F1 tradeoff.** Because `Severe (G4–G5)` accounts for `55.0%` of buildings while `Moderate (G3)` is an ambiguous middle tier (`24.5%`), class-balanced Logistic Regression achieves higher Macro-F1 (`0.5092`) at the cost of overall accuracy (`0.5299`).

![Decision Tree Depth Bias-Variance Sweep](results/depth_bias_variance.png)

## Approach

- **Automated Leakage Guard (`src/audit.py`, `tests/test_leakage_audit.py`)**: Enforces a hard assertion (`assert_no_post_eq_columns`) rejecting any post-earthquake inspection field before training begins.
- **Reproducible Stratification (`run_experiment.py`)**: Benchmarks SQL engines on all `234,824` joined rows and runs 5-fold Stratified CV on a deterministic `60,000`-row stratified sample (`Low G1–G2`, `Moderate G3`, `Severe G4–G5`).

## Reproduce

```bash
pip install -r ../requirements.txt
python data/download_data.py --from-dir <path-to-nepal-csvs>
python run_experiment.py
python tests/test_leakage_audit.py
```

## Data and acknowledgements

- **Data**: 2015 Nepal Earthquake Open Data Portal (Kathmandu Living Labs / Nepal National Planning Commission, `eq2015.npc.gov.np`). Raw CSVs are gitignored.
- *Independent portfolio implementation inspired by topics studied in data science coursework. Contains no proprietary course materials or assignment files.*
