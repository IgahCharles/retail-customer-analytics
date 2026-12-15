"""Market basket analysis: which products are bought together, with support, confidence and lift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def pair_rules(sales: pd.DataFrame, min_support: float = 0.01, item: str = "stock_code",
               basket: str = "invoice") -> pd.DataFrame:
    """Association rules "if a basket has A, it also has B" for every pair of items that appear together in
    at least `min_support` of the baskets.

    support    = share of baskets with A and B
    confidence = share of the baskets with A that also have B
    lift       = confidence / share of baskets with B  (above 1: bought together more often than by chance)
    """
    pairs = sales[[basket, item]].drop_duplicates()
    baskets = pairs[basket].astype("category")
    items = pairs[item].astype("category")
    n = baskets.cat.categories.size
    m = sparse.csr_matrix((np.ones(len(pairs), dtype=np.int32), (baskets.cat.codes, items.cat.codes)),
                          shape=(n, items.cat.categories.size))
    count = np.asarray(m.sum(axis=0)).ravel()
    frequent = np.flatnonzero(count >= min_support * n)
    sub = m[:, frequent]
    co = (sub.T @ sub).tocoo()
    keep = (co.row != co.col) & (co.data >= min_support * n)
    i, j, both = frequent[co.row[keep]], frequent[co.col[keep]], co.data[keep]
    names = items.cat.categories
    rules = pd.DataFrame({
        "antecedent": names[i], "consequent": names[j], "baskets": both,
        "support": both / n, "confidence": both / count[i], "lift": both * n / (count[i] * count[j]),
    })
    return rules.sort_values(["lift", "support"], ascending=False).reset_index(drop=True)


def describe(rules: pd.DataFrame, sales: pd.DataFrame, item: str = "stock_code") -> pd.DataFrame:
    """Add product names (the most common description of each code)."""
    names = sales.groupby(item)["description"].agg(lambda s: s.mode().iat[0] if not s.mode().empty else "")
    out = rules.copy()
    out.insert(1, "antecedent_name", out["antecedent"].map(names))
    out.insert(3, "consequent_name", out["consequent"].map(names))
    return out
