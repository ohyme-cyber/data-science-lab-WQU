"""Stage 2015 Nepal Earthquake Open Data (Kathmandu Living Labs / NPC public schema).

Public source: https://eq2015.npc.gov.np/ (Nepal National Planning Commission Open Data)
Mirror / challenge format: DrivenData Richter's Predictor / Kaggle Nepal Earthquake dataset.

Usage:
    python data/download_data.py --from-dir /path/to/nepal_csvs
"""
import argparse
import shutil
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REQUIRED = ["building_structure.csv", "building_damage.csv", "id_map.csv", "household_demographics.csv"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage Nepal 2015 earthquake public CSV tables.")
    parser.add_argument("--from-dir", type=Path, help="Local directory containing the 4 Nepal open-data CSVs.")
    args = parser.parse_args()

    if args.from_dir:
        for fname in REQUIRED:
            src = args.from_dir / fname
            if not src.exists():
                raise FileNotFoundError(f"Expected {src}")
            shutil.copy2(src, OUT_DIR / fname)
        print(f"Staged {len(REQUIRED)} Nepal CSV tables into {OUT_DIR}")
    else:
        print(
            "Download the 2015 Nepal Earthquake Open Data tables (building_structure.csv, "
            "building_damage.csv, id_map.csv, household_demographics.csv) from https://eq2015.npc.gov.np/ "
            f"into {OUT_DIR}, or pass --from-dir <folder>."
        )


if __name__ == "__main__":
    main()
