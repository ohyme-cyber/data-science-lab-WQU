"""Download public Latin America real estate listings (Properati open archive) or stage from local files.

Usage:
    python data/download_data.py --from-dir /path/to/csvs
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
PUBLIC_SAMPLE_URL = (
    "https://raw.githubusercontent.com/properati/open-data/master/README.md"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage public LatAm housing CSV files.")
    parser.add_argument("--from-dir", type=Path, help="Local directory containing housing CSVs.")
    args = parser.parse_args()

    if args.from_dir:
        copied = 0
        for p in sorted(args.from_dir.glob("*.csv")):
            if "combined" in p.name.lower():
                continue
            shutil.copy2(p, OUT_DIR / p.name)
            copied += 1
        if copied == 0:
            raise FileNotFoundError(f"No CSV files found in {args.from_dir}")
        print(f"Staged {copied} CSV file(s) into {OUT_DIR}")
    else:
        print(
            "Properati open real estate dumps are distributed via Kaggle / BigQuery public datasets.\n"
            "Download a Properati country CSV (e.g., Mexico or Brazil listings with price, area_m2, lat, lon, state)\n"
            f"into {OUT_DIR}, or pass --from-dir <folder>."
        )


if __name__ == "__main__":
    main()
