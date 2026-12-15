import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from retail_analytics import cohorts, rfm  # noqa: E402


def sales(rows):
    return pd.DataFrame(rows, columns=["customer_id", "invoice", "invoice_date", "revenue"]).assign(
        invoice_date=lambda d: pd.to_datetime(d["invoice_date"]))


class RfmTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        rows = []
        for c in range(200):
            for k in range(1 + c % 9):
                rows.append([c, f"{c}-{k}", pd.Timestamp("2011-01-01") + pd.Timedelta(days=int(rng.integers(0, 330))), float(rng.gamma(2, 20))])
        self.table = rfm.rfm_table(sales(rows), snapshot=pd.Timestamp("2011-12-01"))

    def test_scores_are_quintiles(self):
        for col in ("r_score", "f_score", "m_score"):
            self.assertEqual(sorted(self.table[col].unique()), [1, 2, 3, 4, 5])
            self.assertEqual(self.table[col].value_counts().min(), 40)

    def test_recent_customers_get_high_recency_scores(self):
        typical = self.table.groupby("r_score")["recency_days"].median()
        self.assertTrue(typical.is_monotonic_decreasing)       # score 5 = the most recent buyers

    def test_segment_rules(self):
        self.assertEqual(rfm.segment(5, 5), "Champions")
        self.assertEqual(rfm.segment(5, 1), "New customers")
        self.assertEqual(rfm.segment(1, 5), "Can't lose them")
        self.assertEqual(rfm.segment(1, 1), "Hibernating")
        every = {rfm.segment(r, f) for r in range(1, 6) for f in range(1, 6)}
        self.assertNotIn("Other", every)

    def test_summary_shares_add_up(self):
        s = rfm.segment_summary(self.table)
        self.assertAlmostEqual(s["share_of_customers"].sum(), 1.0)
        self.assertAlmostEqual(s["share_of_revenue"].sum(), 1.0)


class CohortTest(unittest.TestCase):
    def test_retention_by_month(self):
        df = sales([
            [1, "a", "2011-01-05", 10], [1, "b", "2011-02-07", 10],          # back in month 1
            [2, "c", "2011-01-20", 10], [2, "d", "2011-03-01", 10],          # back in month 2
            [3, "e", "2011-02-02", 10],                                      # February cohort, never back
        ])
        retention, sizes = cohorts.cohort_retention(df, periods=3)
        self.assertEqual(sizes["2011-01"], 2)
        self.assertEqual(retention.loc["2011-01", 0], 1.0)
        self.assertEqual(retention.loc["2011-01", 1], 0.5)
        self.assertEqual(retention.loc["2011-01", 2], 0.5)
        self.assertTrue(np.isnan(retention.loc["2011-02", 2]))           # not observable yet


if __name__ == "__main__":
    unittest.main()
