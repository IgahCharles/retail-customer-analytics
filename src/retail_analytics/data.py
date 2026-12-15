"""Loading and cleaning the UCI Online Retail II transactions."""
from __future__ import annotations

import pathlib
from collections import defaultdict

import pandas as pd

COLUMNS = {"Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
           "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
           "Customer ID": "customer_id", "Country": "country"}
# Real products have five-digit codes, sometimes with a letter suffix (85123A). Postage (POST, DOT),
# manual adjustments (M, ADJUST), bank charges, fees and gift vouchers are not products.
PRODUCT_CODE = r"^\d{5}[A-Za-z]{0,2}$"


def load_raw(path: str | pathlib.Path) -> pd.DataFrame:
    """Read the original Excel workbook (both sheets) or the compressed CSV made from it."""
    path = pathlib.Path(path)
    dtypes = {"Invoice": str, "StockCode": str}
    if path.suffix in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None, dtype=dtypes)
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        df = pd.read_csv(path, dtype=dtypes, parse_dates=["InvoiceDate"])
    return df.rename(columns=COLUMNS)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return sales lines ready for analysis, and a log of every row that was removed and why.

    Steps: drop exact duplicates; separate cancellations (invoices starting with "C"); keep real
    products with a positive quantity and price; remove the purchase lines that a later cancellation
    reversed; add revenue = quantity x price.
    """
    df = raw.copy()
    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str).str.strip()
    log = {"raw_lines": int(len(df))}
    df = df.drop_duplicates()
    log["duplicate_lines"] = log["raw_lines"] - int(len(df))
    is_cancel = df["invoice"].str.startswith("C")
    cancels = df[is_cancel]
    log["cancellation_lines"] = int(is_cancel.sum())
    sales = df[~is_cancel]
    product = sales["stock_code"].str.match(PRODUCT_CODE)
    log["non_product_lines"] = int((~product).sum())
    sales = sales[product]
    valid = (sales["quantity"] > 0) & (sales["price"] > 0)
    log["non_positive_lines"] = int((~valid).sum())
    sales = sales[valid]
    sales, reversed_lines = _net_cancellations(sales, cancels)
    log["cancelled_order_lines"] = reversed_lines
    sales = sales.assign(revenue=sales["quantity"] * sales["price"],
                         customer_id=sales["customer_id"].astype("Int64"))
    log["clean_lines"] = int(len(sales))
    return sales.sort_values("invoice_date").reset_index(drop=True), log


def _net_cancellations(sales: pd.DataFrame, cancels: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove each purchase line that a later cancellation reversed.

    A cancellation is matched to the most recent earlier purchase of the same customer, product and
    quantity. Without this, cancelled orders - including one of 80,995 units worth 168,470 - would
    count as revenue.
    """
    c = cancels.dropna(subset=["customer_id"])
    c = c[c["quantity"] < 0]
    s = sales.dropna(subset=["customer_id"])
    pool: dict[tuple, list] = defaultdict(list)
    for idx, cid, code, qty, when in zip(s.index, s["customer_id"], s["stock_code"], s["quantity"], s["invoice_date"]):
        pool[(int(cid), code, int(qty))].append((when, idx))
    for lst in pool.values():
        lst.sort()
    drop = []
    order = sorted(zip(c["invoice_date"], c["customer_id"], c["stock_code"], -c["quantity"]))
    for when, cid, code, qty in order:
        lst = pool.get((int(cid), code, int(qty)))
        if not lst:
            continue
        j = None
        for i in range(len(lst) - 1, -1, -1):          # the most recent purchase before the cancellation
            if lst[i][0] <= when:
                j = i
                break
        if j is not None:
            drop.append(lst.pop(j)[1])
    return sales.drop(index=drop), len(drop)


def customers_only(sales: pd.DataFrame) -> pd.DataFrame:
    """Sales lines of identified customers (about 77% of lines have a customer id)."""
    return sales.dropna(subset=["customer_id"])
