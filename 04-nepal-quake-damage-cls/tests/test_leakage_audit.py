"""Unit tests ensuring post-earthquake leakage columns are rejected."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.audit import PRE_EQ_CAT_COLS, PRE_EQ_NUM_COLS, assert_no_post_eq_columns


def test_pre_eq_columns_clean():
    assert_no_post_eq_columns(PRE_EQ_NUM_COLS + PRE_EQ_CAT_COLS)


def test_leaky_column_rejected():
    try:
        assert_no_post_eq_columns(PRE_EQ_NUM_COLS + ["condition_post_eq"])
    except ValueError:
        return
    raise AssertionError("Expected ValueError for condition_post_eq")


if __name__ == "__main__":
    test_pre_eq_columns_clean()
    test_leaky_column_rejected()
    print("All 04-nepal-quake-damage-cls audit tests passed.")
