"""Pre-earthquake vs post-earthquake feature separation and leakage audit."""
from typing import List

PRE_EQ_NUM_COLS: List[str] = [
    "count_floors_pre_eq",
    "age_building",
    "plinth_area_sq_ft",
    "height_ft_pre_eq",
    "n_households",
]

PRE_EQ_CAT_COLS: List[str] = [
    "district_id",
    "land_surface_condition",
    "foundation_type",
    "roof_type",
    "ground_floor_type",
    "other_floor_type",
    "position",
    "plan_configuration",
    "superstructure",
]

# Post-earthquake inspection columns that leak the target when predicting pre-quake risk!
POST_EQ_LEAKY_COLS: List[str] = [
    "count_floors_post_eq",
    "height_ft_post_eq",
    "condition_post_eq",
]

TARGET_COL = "damage_grade"


def assert_no_post_eq_columns(feature_cols: List[str]) -> None:
    """Fail fast if any post-earthquake inspection column enters a pre-quake feature list."""
    leaked = set(feature_cols) & set(POST_EQ_LEAKY_COLS)
    if leaked:
        raise ValueError(f"Post-earthquake leakage columns detected: {sorted(leaked)}")
