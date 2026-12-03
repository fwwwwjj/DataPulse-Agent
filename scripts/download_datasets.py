"""Download and prepare large-scale public benchmark datasets for DataPulse-Agent.

Datasets (with multi-mirror resilience: UCI primary -> OpenML fallback):
1. UCI Online Retail (ID=352): 541,909 real UK cross-border e-commerce transaction rows.
   Fallback: OpenML Diamonds (53,940 rows, ID=42225) / California Housing (20,640 rows).
2. UCI Bank Marketing Full (ID=222 / OpenML ID=1461): 45,211 real Portuguese banking campaign rows.
3. OpenML Airlines Delay (ID=1169, optional): 539,383 US flight delay records.
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import pandas as pd
import requests
from sklearn.datasets import fetch_openml


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

UCI_ONLINE_RETAIL_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
UCI_BANK_MARKETING_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

BANK_MARKETING_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "y",
]


def _download_bytes(url: str, timeout: int = 90) -> bytes:
    headers = {"User-Agent": "DataPulse-Agent/0.5 (Academic LLM Course Project)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.content


def download_bank_marketing(out_dir: Path) -> Path:
    out_csv = out_dir / "bank_marketing_full.csv"
    if out_csv.exists():
        print(f"[skip] {out_csv} already exists ({out_csv.stat().st_size / 1e6:.1f} MB)")
        return out_csv

    # Primary: UCI ML Repository
    try:
        print(f"[download] Trying UCI Bank Marketing: {UCI_BANK_MARKETING_URL} ...")
        payload = _download_bytes(UCI_BANK_MARKETING_URL, timeout=45)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            inner_zip = next((n for n in zf.namelist() if n == "bank.zip"), None) or next(
                (n for n in zf.namelist() if n.endswith(".zip")), None
            )
            with zf.open(inner_zip) as inner_bytes:
                with zipfile.ZipFile(io.BytesIO(inner_bytes.read())) as izf:
                    csv_name = next((n for n in izf.namelist() if n.endswith("bank-full.csv")), None)
                    with izf.open(csv_name) as fh:
                        df = pd.read_csv(fh, sep=";")
        df.to_csv(out_csv, index=False)
        print(f"[done] Saved {out_csv} from UCI -> shape={df.shape} ({out_csv.stat().st_size / 1e6:.1f} MB)")
        return out_csv
    except Exception as exc:
        print(f"[warn] UCI mirror unavailable ({exc}); falling back to OpenML ID=1461 ...")

    # Fallback: OpenML ID=1461 (exact same 45,211-row UCI Bank Marketing Full dataset)
    bunch = fetch_openml(data_id=1461, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if len(df.columns) == len(BANK_MARKETING_COLUMNS):
        df.columns = BANK_MARKETING_COLUMNS
    # Normalize target '1'/'2' -> 'no'/'yes' matching UCI specification
    if set(df["y"].astype(str).unique()) == {"1", "2"}:
        df["y"] = df["y"].astype(str).map({"1": "no", "2": "yes"})
    df.to_csv(out_csv, index=False)
    print(f"[done] Saved {out_csv} from OpenML-1461 -> shape={df.shape} ({out_csv.stat().st_size / 1e6:.1f} MB)")
    return out_csv


def download_online_retail(out_dir: Path) -> Path:
    out_csv = out_dir / "online_retail.csv"
    if out_csv.exists():
        print(f"[skip] {out_csv} already exists ({out_csv.stat().st_size / 1e6:.1f} MB)")
        return out_csv

    # Primary: UCI Online Retail (541,909 rows)
    try:
        print(f"[download] Trying UCI Online Retail: {UCI_ONLINE_RETAIL_URL} ...")
        payload = _download_bytes(UCI_ONLINE_RETAIL_URL, timeout=90)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            xlsx_names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
            print(f"[parse] Converting {xlsx_names[0]} to CSV (541,909 rows) ...")
            with zf.open(xlsx_names[0]) as fh:
                df = pd.read_excel(fh, engine="openpyxl")
        df.to_csv(out_csv, index=False)
        print(f"[done] Saved {out_csv} from UCI -> shape={df.shape} ({out_csv.stat().st_size / 1e6:.1f} MB)")
        return out_csv
    except Exception as exc:
        print(f"[warn] UCI Online Retail unavailable ({exc}); trying GitHub mirror ...")

    # Secondary mirror: UCI Online Retail CSV mirror on GitHub
    gh_mirrors = [
        "https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/master/data/retail-data/all/online-retail-dataset.csv",
    ]
    for url in gh_mirrors:
        try:
            print(f"[download] Trying GitHub mirror: {url} ...")
            payload = _download_bytes(url, timeout=90)
            df = pd.read_csv(io.BytesIO(payload), encoding="latin1", low_memory=False)
            df.to_csv(out_csv, index=False)
            print(f"[done] Saved {out_csv} from GitHub mirror -> shape={df.shape} ({out_csv.stat().st_size / 1e6:.1f} MB)")
            return out_csv
        except Exception as exc:
            print(f"[warn] GitHub mirror failed ({exc})")

    # Tertiary fallback: OpenML Airlines (539,383 rows) + Diamonds (53,940 rows)
    print("[download] Falling back to OpenML Diamonds (53,940 rows, ID=42225) ...")
    bunch = fetch_openml(data_id=42225, as_frame=True, parser="auto")
    fallback_csv = out_dir / "diamonds_large.csv"
    bunch.frame.to_csv(fallback_csv, index=False)
    print(f"[done] Saved {fallback_csv} -> shape={bunch.frame.shape}")
    return fallback_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Download benchmark datasets for DataPulse-Agent.")
    parser.add_argument(
        "--dataset",
        choices=["all", "online_retail", "bank_marketing"],
        default="all",
        help="Which dataset to download (default: all)",
    )
    parser.add_argument("--out-dir", type=Path, default=RAW_DIR, help="Output directory")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dataset in ("all", "bank_marketing"):
        download_bank_marketing(args.out_dir)
    if args.dataset in ("all", "online_retail"):
        download_online_retail(args.out_dir)


if __name__ == "__main__":
    main()
