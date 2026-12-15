"""Cohort retention: of the customers who first bought in a month, how many came back later?"""
from __future__ import annotations

import pandas as pd


def cohort_retention(sales: pd.DataFrame, periods: int = 12) -> tuple[pd.DataFrame, pd.Series]:
    """Return (retention, cohort sizes).

    retention: one row per first-purchase month, one column per month since then (0..periods); each cell
    is the share of the cohort that bought in that month. Month 0 is 100% by definition.
    """
    month = sales["invoice_date"].dt.to_period("M")
    first = month.groupby(sales["customer_id"]).transform("min")
    age = pd.Series(month.array.asi8 - first.array.asi8, index=sales.index, name="month")
    active = pd.DataFrame({"cohort": first, "month": age, "customer_id": sales["customer_id"]}).drop_duplicates()
    counts = active.groupby(["cohort", "month"])["customer_id"].nunique().unstack(fill_value=0)
    sizes = counts[0]
    retention = counts.div(sizes, axis=0).loc[:, :periods]
    # a cohort cannot be observed beyond the end of the data: blank those cells instead of showing 0%
    last = month.max()
    for cohort in retention.index:
        visible = (last - cohort).n
        retention.loc[cohort, retention.columns > visible] = float("nan")
    retention.index = retention.index.astype(str)
    sizes.index = sizes.index.astype(str)
    return retention, sizes


def average_curve(retention: pd.DataFrame, sizes: pd.Series) -> pd.Series:
    """Retention by month since first purchase, averaged over cohorts weighted by their size."""
    weights = retention.notna().mul(sizes, axis=0)
    return (retention.fillna(0) * weights).sum() / weights.sum()
