**English** | [简体中文](README.zh-CN.md)

# Latin America Housing Market EDA & Variance Decomposition

Exploratory analysis and statistical variance decomposition of **1,146 cleaned Mexican real estate listings** (from 2,100 raw records). Quantifies how property size (`area_m2`) and state-level location jointly explain **56.8% of log-price variance** ($R^2 = 0.5675$).

| Model Specification | $R^2$ on $\log(\text{Price USD})$ | Interpretation |
|---|---|---|
| `log(area_m2)` only | `0.3804` | Floor area alone accounts for ~38% of price variation |
| `state` fixed effects only | `0.0584` | State-level location alone explains ~6% |
| **Area + State + Property Type** | **`0.5675`** | Controlling for size reveals strong regional price-per-m² premiums |

![Median Price per m2 by State](results/price_per_m2_by_state.png)

**Skills:** Python · pandas · NumPy · Matplotlib · Data Cleaning · Feature Engineering (`price_per_m2`) · Variance Decomposition

---

## Key findings

1. **Size drives baseline price, but location shifts unit value.** Floor area correlates strongly with USD price ($r = 0.6111$), yet median unit prices vary nearly **2× across states**—from **\$955.88 / m²** in *Distrito Federal* down to **\$530.92 / m²** in *Tamaulipas*.
2. **Location and property type add +18.7 percentage points of explanatory power.** Moving from an area-only log-linear model ($R^2 = 0.3804$) to `Area + State + Property Type` lifts $R^2$ to `0.5675`, demonstrating that regional valuation differences only emerge clearly once property size is controlled for.

![Size vs Location Variance Decomposition](results/variance_decomposition.png)

## Approach

- **Defensive Cleaning (`src/clean.py`)**: Parses formatted currency strings (`"$67,965.56"`), enforces domain sanity bounds (`10 < area_m2 < 2000`, `price_usd > 5000`), trims 1%–99% extreme outliers, and records row retention counts (`2,100 → 1,146`).
- **Automated Verification (`tests/test_clean.py`)**: Unit-tests currency parsing and OLS $R^2$ monotonicity invariants.

## Reproduce

```bash
pip install -r ../requirements.txt
python data/download_data.py --from-dir <path-to-properati-csvs>
python run_analysis.py
python tests/test_clean.py
```

## Data and acknowledgements

- **Data**: Public Latin America real estate listings schema (Properati Open Data). Raw CSVs are excluded via `.gitignore`.
- *Independent portfolio implementation inspired by topics studied in data science coursework. Contains no proprietary course materials or assignment files.*
