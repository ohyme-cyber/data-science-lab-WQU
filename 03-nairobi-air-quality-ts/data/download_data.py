"""Fetch public Nairobi PM2.5 sensor readings from Sensors.AFRICA API or stage a local Parquet.

Source: Sensors.AFRICA / openAFRICA (public environmental sensor data).

Usage:
    python data/download_data.py
    python data/download_data.py --from-parquet /path/to/nairobi.parquet
"""
import argparse
import shutil
import urllib.request
import json
from pathlib import Path

import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
OUT_PARQUET = OUT_DIR / "nairobi_pm25.parquet"
API_URL = "https://api.sensors.africa/v2/data/?city=nairobi&value_type=P2&page_size=1000"


def fetch_sensors_africa(pages: int = 10) -> pd.DataFrame:
    rows = []
    url = API_URL
    for _ in range(pages):
        if not url:
            break
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for rec in payload.get("results", []):
            ts = rec.get("timestamp")
            for sv in rec.get("sensordatavalues", []):
                if sv.get("value_type") == "P2":
                    rows.append({
                        "timestamp": ts,
                        "sensor_id": rec.get("sensor", {}).get("id"),
                        "value_type": "P2",
                        "value": float(sv["value"]),
                        "location": rec.get("location", {}).get("id"),
                    })
        url = payload.get("next")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Nairobi PM2.5 open sensor data.")
    parser.add_argument("--from-parquet", type=Path, help="Stage an existing local Parquet file.")
    args = parser.parse_args()

    if args.from_parquet:
        shutil.copy2(args.from_parquet, OUT_PARQUET)
        print(f"Staged {args.from_parquet} -> {OUT_PARQUET}")
    else:
        df = fetch_sensors_africa()
        df.to_parquet(OUT_PARQUET, index=False)
        print(f"Downloaded {len(df)} records to {OUT_PARQUET}")


if __name__ == "__main__":
    main()
