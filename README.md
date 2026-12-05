**English** | [简体中文](README.zh-CN.md)

# Applied Data Science Lab Portfolio (WQU Track)

Personal machine learning & data science portfolio tracking independent, production-structured implementations inspired by the **WorldQuant University (WQU) Applied Data Science Lab** curriculum (8 end-to-end projects across 2 units).

> **Status:** `4 / 8` projects completed and verified (**Unit 1 Complete**; Unit 2 projects will be added sequentially).

## Curriculum Roadmap & Projects

### Unit 1: Foundational Data Science Workflow (Completed)

| # | Project | Status | Public Domain & Key Verified Result |
|---|---|---|---|
| 01 | [Housing in LatAm (Mexico EDA & Attribution)](01-latam-housing-eda/README.md) | **Done** | 2,100 → 1,146 cleaned listings; `Area + State + Type` explains **$R^2 = 0.5675$** of log-price |
| 02 | [Apartment Sales in Buenos Aires](02-ba-housing-price-ml/README.md) | **Done** | 8,075 listings, 56 barrios; 5-fold MAE **\$37,554** (HGB) / unseen-barrio `GroupKFold` **\$47,158** |
| 03 | [Air Quality in Nairobi (Time Series)](03-nairobi-air-quality-ts/README.md) | **Done** | 10,000 sensor hours; 480h walk-forward `Ridge(24 lags)` / `AR(24)` cuts MAE **30.7% (1h)** and **40.4% (6h)** |
| 04 | [Earthquake Damage in Nepal (SQL + Classification)](04-nepal-quake-damage-cls/README.md) | **Done** | 234,824 joined rows; DuckDB **3.14× faster** than SQLite; post-eq leakage audit exposes **+8.0 pts** trap |

### Unit 2: Applied Machine Learning & Statistical Modeling (Upcoming)

| # | Project | Status | Curriculum Scope |
|---|---|---|---|
| 05 | Bankruptcy in Poland | Planned | Imbalanced classification with Random Forest, Gradient Boosting, resampling & PR-AUC |
| 06 | Customer Segmentation in the US | Planned | Unsupervised clustering (K-Means) & PCA dimensionality reduction on consumer finance data |
| 07 | A/B Testing & Experimental Design | Planned | Hypothesis testing (chi-square, power analysis) and experiment evaluation pipeline |
| 08 | Volatility Forecasting in India | Planned | Financial return series & GARCH volatility modeling |

## Compliance & Disclaimer

- **Independent Implementation**: This is an independent personal study & portfolio repository inspired by the public WQU Applied Data Science Lab syllabus. It is **not affiliated with or endorsed by WorldQuant University**, and contains **zero** proprietary course notebooks, graded submissions, or WQU-packaged datasets.
- **Public Data Only**: Raw CSV/Parquet/SQLite datasets are excluded via `.gitignore` and fetched via each project's `data/download_data.py`.
