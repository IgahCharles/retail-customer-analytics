import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from retail_analytics import basket, clv  # noqa: E402

TRUE = dict(r=0.6, alpha=8.0, a=0.3, b=3.0)


class BetaGeoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        T = rng.uniform(30, 78, 4000)
        cls.sim = clv.simulate(4000, **TRUE, T=T, holdout=26, seed=11)
        cls.model = clv.BetaGeo().fit(cls.sim["x"], cls.sim["t_x"], cls.sim["T"])

    def test_recovers_the_purchase_rate_parameters(self):
        self.assertAlmostEqual(self.model.r, TRUE["r"], delta=0.25 * TRUE["r"])
        self.assertAlmostEqual(self.model.alpha, TRUE["alpha"], delta=0.3 * TRUE["alpha"])
        self.assertAlmostEqual(self.model.r / self.model.alpha, TRUE["r"] / TRUE["alpha"], delta=0.1 * TRUE["r"] / TRUE["alpha"])

    def test_predicts_holdout_purchases(self):
        s = self.sim
        predicted = self.model.expected_purchases(26, s["x"], s["t_x"], s["T"]).sum()
        self.assertAlmostEqual(predicted / s["x_holdout"].sum(), 1.0, delta=0.08)

    def test_p_alive_is_one_without_repeat_purchases_and_falls_with_silence(self):
        m = self.model
        self.assertEqual(m.p_alive(0, 0, 40), 1.0)
        recent, silent = m.p_alive(5, 39, 40), m.p_alive(5, 5, 40)
        self.assertGreater(recent, silent)


class GammaGammaTest(unittest.TestCase):
    def test_recovers_the_average_purchase_value(self):
        rng = np.random.default_rng(3)
        p, q, v = 4.0, 4.0, 300.0                       # population mean p*v/(q-1) = 400
        n = 3000
        x = rng.integers(1, 12, n)
        nu = rng.gamma(q, 1 / v, n)
        m = np.array([rng.gamma(p, 1 / nu_i, k).mean() for nu_i, k in zip(nu, x)])
        gg = clv.GammaGamma().fit(x, m)
        self.assertAlmostEqual(gg.population_mean(), 400, delta=40)
        # few purchases: the estimate shrinks towards the population mean
        one = gg.expected_value(np.array([1]), np.array([2000.0]))[0]
        many = gg.expected_value(np.array([50]), np.array([2000.0]))[0]
        self.assertLess(one, many)


class BasketTest(unittest.TestCase):
    def test_support_confidence_and_lift(self):
        baskets = [["a", "b"], ["a", "b"], ["a", "c"], ["b"], ["c"]] * 4
        df = pd.DataFrame([(i, it) for i, items in enumerate(baskets) for it in items], columns=["invoice", "stock_code"])
        rules = basket.pair_rules(df, min_support=0.1)
        r = rules[(rules["antecedent"] == "a") & (rules["consequent"] == "b")].iloc[0]
        self.assertAlmostEqual(r["support"], 0.4)
        self.assertAlmostEqual(r["confidence"], 2 / 3)
        self.assertAlmostEqual(r["lift"], (2 / 3) / (3 / 5))


if __name__ == "__main__":
    unittest.main()
