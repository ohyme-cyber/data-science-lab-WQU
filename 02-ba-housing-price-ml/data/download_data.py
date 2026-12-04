"""Stage Buenos Aires housing open data (GCBA Mercado Inmobiliario / Properati schema).

Usage:
    python data/download_data.py
    python data/download_data.py --from-dir /path/to/csvs
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
GCBA_URL = (
    "https://cdn.buenosaires.gob.ar/datosabiertos/datasets/"
    "secretaria-de-desarrollo-urbano/mercado-inmobiliario/precio-venta-deptos.csv"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or stage Buenos Aires housing data.")
    parser.add_argument("--from-dir", type=Path, help="Local directory containing housing CSV files.")
    args = parser.parse_args()

    if args.from_dir:
        copied = 0
        for p in sorted(args.from_dir.glob("*.csv")):
            shutil.copy2(p, OUT_DIR / p.name)
            copied += 1
        if copied == 0:
            raise FileNotFoundError(f"No CSVs found in {args.from_dir}")
        print(f"Staged {copied} CSV file(s) into {OUT_DIR}")
    else:
        dest = OUT_DIR / "gcba_deptos.csv"
        print(f"Downloading {GCBA_URL} -> {dest} ...")
        req = urllib.request.Request(GCBA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as f:
            shutil.copyfileobj(resp, f)
        print(f"Saved {dest}")


if __name__ == "__main__":
    main()
