"""Generate a compact bundled e-commerce demo dataset (2,500 rows) for instant offline testing."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "sample_ecommerce.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    n = 2500

    dates = pd.date_range("2025-01-01 08:00:00", periods=n, freq="3h")
    countries = rng.choice(
        ["United Kingdom", "Germany", "France", "EIRE", "Netherlands", "Spain"],
        size=n,
        p=[0.74, 0.08, 0.06, 0.05, 0.04, 0.03],
    )
    # Country-driven order size & price effects so statistical tests find genuine signals
    country_qty_boost = np.where(countries == "Netherlands", 12, np.where(countries == "EIRE", 6, 0))
    qty = (rng.integers(1, 18, size=n) + country_qty_boost).astype(float)
    price = np.round(rng.lognormal(mean=1.8, sigma=0.65, size=n), 2)
    inv = [f"54{1000 + i // 4}" for i in range(n)]
    cust = [f"{12000 + int(rng.integers(1, 350))}" if rng.random() > 0.22 else None for _ in range(n)]

    # Inject realistic dirty commerce rows (cancellations, negative qty, zero price, extreme outliers)
    for idx in range(0, 65):
        inv[idx] = f"C54{1000 + idx}"
        qty[idx] = -abs(qty[idx])
    for idx in range(65, 80):
        price[idx] = 0.0
    qty[100] = 4200.0
    price[101] = 1850.0

    df = pd.DataFrame(
        {
            "InvoiceNo": inv,
            "StockCode": [f"SKU{rng.integers(1000, 1400)}" for _ in range(n)],
            "Description": [f"PRODUCT ITEM {rng.integers(1, 200)}" for _ in range(n)],
            "Quantity": qty,
            "InvoiceDate": dates.astype(str),
            "UnitPrice": price,
            "CustomerID": cust,
            "Country": countries,
        }
    )
    # Inject 35 exact duplicate rows
    df = pd.concat([df, df.iloc[200:235]], ignore_index=True)
    df.to_csv(out_path, index=False)
    print(f"Generated {out_path} -> shape={df.shape}")


if __name__ == "__main__":
    main()
