"""RFM segmentation: Recency, Frequency and Monetary value of every customer."""
from __future__ import annotations

import pandas as pd

# (segment, rule on the recency and frequency scores, suggested action) - checked in this order
SEGMENTS = [
    ("Champions", lambda r, f: r == 5 and f >= 4, "Reward them: early access, loyalty perks; ask for reviews and referrals."),
    ("Loyal customers", lambda r, f: r >= 3 and f >= 4, "Upsell higher-value products; a loyalty programme."),
    ("Potential loyalists", lambda r, f: r >= 4 and 2 <= f <= 3, "Membership offers and personal recommendations."),
    ("New customers", lambda r, f: r == 5 and f == 1, "A good welcome and a second-purchase incentive."),
    ("Promising", lambda r, f: r == 4 and f == 1, "Build the relationship with a small offer."),
    ("Need attention", lambda r, f: r == 3 and f == 3, "Personalised, limited-time offers."),
    ("About to sleep", lambda r, f: r == 3 and f <= 2, "Reminders and popular products."),
    ("Can't lose them", lambda r, f: r <= 2 and f == 5, "Win them back now: personal contact, strong offers."),
    ("At risk", lambda r, f: r <= 2 and 3 <= f <= 4, "Personalised reactivation campaigns."),
    ("Hibernating", lambda r, f: r <= 2 and f <= 2, "Low-cost reactivation only."),
]
ACTIONS = {name: action for name, _, action in SEGMENTS}
ORDER = [name for name, _, _ in SEGMENTS]


def _quintile(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """Scores 1-5 by rank, so ties never produce empty or uneven bins."""
    ranks = values.rank(method="first", ascending=higher_is_better)
    return pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)


def segment(r: int, f: int) -> str:
    for name, rule, _ in SEGMENTS:
        if rule(r, f):
            return name
    return "Other"


def rfm_table(sales: pd.DataFrame, snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer: recency (days), frequency (invoices), monetary (revenue), scores and segment."""
    snapshot = snapshot or (sales["invoice_date"].max().normalize() + pd.Timedelta(days=1))
    g = sales.groupby("customer_id")
    rfm = pd.DataFrame({
        "recency_days": (snapshot - g["invoice_date"].max()).dt.days,
        "frequency": g["invoice"].nunique(),
        "monetary": g["revenue"].sum().round(2),
    })
    rfm["r_score"] = _quintile(rfm["recency_days"], higher_is_better=False)
    rfm["f_score"] = _quintile(rfm["frequency"])
    rfm["m_score"] = _quintile(rfm["monetary"])
    rfm["rfm_code"] = rfm["r_score"].astype(str) + rfm["f_score"].astype(str) + rfm["m_score"].astype(str)
    rfm["segment"] = [segment(r, f) for r, f in zip(rfm["r_score"], rfm["f_score"])]
    return rfm


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Customers, revenue and typical behaviour per segment, with the suggested action."""
    total_customers, total_revenue = len(rfm), rfm["monetary"].sum()
    s = rfm.groupby("segment").agg(customers=("monetary", "size"), revenue=("monetary", "sum"),
                                   median_recency_days=("recency_days", "median"),
                                   median_orders=("frequency", "median"),
                                   median_revenue=("monetary", "median"))
    s["share_of_customers"] = s["customers"] / total_customers
    s["share_of_revenue"] = s["revenue"] / total_revenue
    s["action"] = s.index.map(ACTIONS)
    return s.reindex([n for n in ORDER if n in s.index])
