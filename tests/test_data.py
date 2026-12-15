import pathlib
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from retail_analytics import data  # noqa: E402


def raw(rows):
    return pd.DataFrame(rows, columns=["invoice", "stock_code", "description", "quantity", "invoice_date", "price",
                                       "customer_id", "country"]).assign(invoice_date=lambda d: pd.to_datetime(d["invoice_date"]))


class CleanTest(unittest.TestCase):
    def test_cancelled_orders_duplicates_and_non_products_are_removed(self):
        df = raw([
            ["1001", "85123A", "HEART", 6, "2010-01-01 10:00", 2.5, 1.0, "UK"],
            ["1001", "85123A", "HEART", 6, "2010-01-01 10:00", 2.5, 1.0, "UK"],     # exact duplicate
            ["1002", "22423", "CAKESTAND", 80995, "2010-01-02 09:00", 2.0, 2.0, "UK"],
            ["C1003", "22423", "CAKESTAND", -80995, "2010-01-02 09:05", 2.0, 2.0, "UK"],  # reverses the order above
            ["1004", "POST", "POSTAGE", 1, "2010-01-03 12:00", 18.0, 3.0, "France"],   # not a product
            ["1005", "21212", "CASES", 10, "2010-01-04 12:00", 0.0, 3.0, "France"],    # free line
            ["1006", "21212", "CASES", 10, "2010-01-05 12:00", 0.5, None, "UK"],      # guest checkout
        ])
        sales, log = data.clean(df)
        self.assertEqual(list(sales["invoice"]), ["1001", "1006"])
        self.assertEqual(log["duplicate_lines"], 1)
        self.assertEqual(log["cancelled_order_lines"], 1)
        self.assertEqual(log["non_product_lines"], 1)
        self.assertEqual(log["non_positive_lines"], 1)
        self.assertAlmostEqual(sales["revenue"].sum(), 6 * 2.5 + 10 * 0.5)
        self.assertEqual(len(data.customers_only(sales)), 1)

    def test_a_cancellation_only_reverses_an_earlier_matching_purchase(self):
        df = raw([
            ["C2001", "22423", "CAKESTAND", -2, "2010-02-01 09:00", 10.0, 7.0, "UK"],   # before any purchase
            ["2002", "22423", "CAKESTAND", 2, "2010-02-02 09:00", 10.0, 7.0, "UK"],
            ["2003", "22423", "CAKESTAND", 3, "2010-02-03 09:00", 10.0, 7.0, "UK"],
            ["C2004", "22423", "CAKESTAND", -3, "2010-02-04 09:00", 10.0, 7.0, "UK"],
        ])
        sales, log = data.clean(df)
        self.assertEqual(list(sales["invoice"]), ["2002"])
        self.assertEqual(log["cancelled_order_lines"], 1)


if __name__ == "__main__":
    unittest.main()
