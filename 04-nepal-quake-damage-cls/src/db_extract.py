"""Multi-table SQL extraction and DuckDB vs SQLite latency benchmark."""
import sqlite3
import time
from pathlib import Path
from typing import Dict, Tuple

import duckdb
import pandas as pd


SQL_JOIN_QUERY = """
WITH bldg_loc AS (
    SELECT
        building_id,
        MIN(district_id) AS district_id,
        COUNT(household_id) AS n_households
    FROM id_map
    GROUP BY building_id
)
SELECT
    s.building_id,
    l.district_id,
    l.n_households,
    s.count_floors_pre_eq,
    s.count_floors_post_eq,
    s.age_building,
    s.plinth_area_sq_ft,
    s.height_ft_pre_eq,
    s.height_ft_post_eq,
    s.land_surface_condition,
    s.foundation_type,
    s.roof_type,
    s.ground_floor_type,
    s.other_floor_type,
    s.position,
    s.plan_configuration,
    s.superstructure,
    s.condition_post_eq,
    d.damage_grade
FROM building_structure s
JOIN building_damage d ON s.building_id = d.building_id
JOIN bldg_loc l ON s.building_id = l.building_id
WHERE d.damage_grade IS NOT NULL
"""


def extract_and_benchmark(data_dir: Path) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run identical multi-table SQL join in DuckDB (direct CSV) and SQLite, returning DataFrame + timings."""
    struct_csv = (data_dir / "building_structure.csv").as_posix()
    dmg_csv = (data_dir / "building_damage.csv").as_posix()
    map_csv = (data_dir / "id_map.csv").as_posix()

    # 1. DuckDB direct-CSV analytical join
    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW building_structure AS SELECT * FROM read_csv_auto('{struct_csv}')")
    con.execute(f"CREATE VIEW building_damage AS SELECT * FROM read_csv_auto('{dmg_csv}')")
    con.execute(f"CREATE VIEW id_map AS SELECT * FROM read_csv_auto('{map_csv}')")
    df_duck = con.execute(SQL_JOIN_QUERY).fetchdf()
    duck_s = time.perf_counter() - t0
    con.close()

    # 2. SQLite in-memory load + join benchmark (subset of needed columns to stay lean)
    t0 = time.perf_counter()
    scon = sqlite3.connect(":memory:")
    pd.read_csv(struct_csv).to_sql("building_structure", scon, index=False)
    pd.read_csv(dmg_csv, usecols=["building_id", "damage_grade"]).to_sql("building_damage", scon, index=False)
    pd.read_csv(map_csv, usecols=["household_id", "building_id", "district_id"]).to_sql("id_map", scon, index=False)
    scon.execute("CREATE INDEX idx_bs ON building_structure(building_id)")
    scon.execute("CREATE INDEX idx_bd ON building_damage(building_id)")
    scon.execute("CREATE INDEX idx_im ON id_map(building_id)")
    _ = pd.read_sql_query(SQL_JOIN_QUERY, scon)
    sqlite_s = time.perf_counter() - t0
    scon.close()

    bench = {
        "rows_joined": int(len(df_duck)),
        "duckdb_seconds": round(duck_s, 3),
        "sqlite_seconds": round(sqlite_s, 3),
        "speedup_vs_sqlite": round(sqlite_s / duck_s, 2) if duck_s > 0 else 0.0,
    }
    return df_duck, bench
