"""Load and clean UK e-commerce transactions (UCI Online Retail II) and build weekly demand series.

Dataset: https://archive.ics.uci.edu/dataset/502/online+retail+ii  (Dec 2009 - Dec 2011, ~1M order lines,
a UK-based online retailer selling gifts and homeware). Download the .xlsx or a .csv export into data/.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLS = {"Invoice": "invoice", "StockCode": "stock_code", "Description": "description", "Quantity": "quantity",
        "InvoiceDate": "invoice_date", "Price": "price", "Customer ID": "customer_id", "CustomerID": "customer_id", "Country": "country"}
# Non-product codes in this dataset (postage, fees, manual adjustments, samples)
NON_PRODUCT = {"POST", "DOT", "M", "BANK CHARGES", "C2", "PADS", "D", "CRUK", "S", "AMAZONFEE", "B", "TEST001", "TEST002", "ADJUST", "ADJUST2"}


def read_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        sheets = pd.read_excel(path, sheet_name=None, dtype={"StockCode": str, "Invoice": str})
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, dtype={"StockCode": str, "Invoice": str}, encoding_errors="replace")
    df = df.rename(columns=COLS)
    df = df.loc[:, ~df.columns.duplicated()]
    missing = set(COLS.values()) - set(df.columns)
    if missing:
        raise ValueError(f"File is missing columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove cancellations, returns, zero/negative prices, non-product codes and exact duplicates.

    Returns the clean frame and a log of how many rows each rule removed (data-quality evidence).
    """
    log = {"rows_in": int(len(df))}
    d = df.copy()
    d["invoice"] = d["invoice"].astype(str)
    d["stock_code"] = d["stock_code"].astype(str).str.strip().str.upper()
    d["invoice_date"] = pd.to_datetime(d["invoice_date"])

    def drop(mask, name):
        nonlocal d
        log[name] = int(mask.sum())
        d = d[~mask]

    drop(d["invoice"].str.startswith("C"), "cancelled_invoices")
    drop(d["quantity"] <= 0, "non_positive_quantity")
    drop(d["price"] <= 0, "non_positive_price")
    drop(d["stock_code"].isin(NON_PRODUCT) | ~d["stock_code"].str.match(r"^\d"), "non_product_codes")
    drop(d.duplicated(), "exact_duplicates")
    d = d.assign(revenue=d["quantity"] * d["price"])
    log["rows_out"] = int(len(d))
    log["pct_removed"] = round(100 * (1 - log["rows_out"] / max(log["rows_in"], 1)), 2)
    return d.reset_index(drop=True), log


def weekly_demand(tx: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """Units sold per product per week for the top-N products by revenue; missing weeks are zero sales.

    Long format: [stock_code, week, units, avg_price, description]. Weeks start on Monday.
    """
    top = tx.groupby("stock_code")["revenue"].sum().nlargest(top_n).index
    t = tx[tx["stock_code"].isin(top)].copy()
    t["week"] = t["invoice_date"].dt.to_period("W-SUN").dt.start_time
    g = t.groupby(["stock_code", "week"]).agg(units=("quantity", "sum"), revenue=("revenue", "sum")).reset_index()
    weeks = pd.date_range(g["week"].min(), g["week"].max(), freq="W-MON")
    full = pd.MultiIndex.from_product([top, weeks], names=["stock_code", "week"]).to_frame(index=False)
    out = full.merge(g, on=["stock_code", "week"], how="left").fillna({"units": 0.0, "revenue": 0.0})
    price = t.groupby("stock_code").apply(lambda x: x["revenue"].sum() / x["quantity"].sum(), include_groups=False)
    desc = t.groupby("stock_code")["description"].agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else "")
    out["avg_price"] = out["stock_code"].map(price)
    out["description"] = out["stock_code"].map(desc)
    # drop the first and last week: usually partial weeks at the edges of the extract
    edge = {weeks.min(), weeks.max()}
    out = out[~out["week"].isin(edge)]
    return out.sort_values(["stock_code", "week"]).reset_index(drop=True)


def demo_transactions(n_products: int = 30, start: str = "2009-12-01", end: str = "2011-12-09", seed: int = 3) -> pd.DataFrame:
    """Synthetic order lines with trend, yearly (Q4) seasonality, product effects and noise.

    Offline testing only. Never put demo numbers on a CV.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    rows = []
    for p in range(n_products):
        code = f"{20000 + p}"
        base = rng.uniform(5, 60)
        price = round(float(rng.uniform(0.8, 12)), 2)
        trend = rng.uniform(-0.0004, 0.0012)
        amp = rng.uniform(0.2, 0.9)
        for i, d in enumerate(days):
            season = 1 + amp * np.exp(-((d.dayofyear - 330) / 35.0) ** 2)  # peak in late November
            weekday = 0.6 if d.dayofweek == 5 else 1.0
            lam = max(base * (1 + trend * i) * season * weekday / 7, 0.05)
            q = rng.poisson(lam * 7) // 3
            if q > 0:
                rows.append((f"{500000 + len(rows)}", code, f"PRODUCT {p}", int(q), d + pd.Timedelta(hours=10),
                             price, 12000 + int(rng.integers(0, 3000)), "United Kingdom"))
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"])
    # inject the kinds of dirty rows the real data has, so the cleaning rules are exercised
    bad = df.sample(60, random_state=seed).copy()
    bad["Invoice"] = "C" + bad["Invoice"]
    bad["Quantity"] = -bad["Quantity"]
    post = df.sample(20, random_state=seed + 1).copy()
    post["StockCode"] = "POST"
    return pd.concat([df, bad, post, df.sample(15, random_state=seed + 2)], ignore_index=True)
