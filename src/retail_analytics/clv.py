"""Customer lifetime value with the BG/NBD and Gamma-Gamma models, implemented from the papers.

BG/NBD (Fader, Hardie and Lee, 2005, "Counting Your Customers the Easy Way"): while alive, a customer buys
at a Poisson rate lambda ~ Gamma(r, alpha); after every repeat purchase they drop out with probability
p ~ Beta(a, b). From each customer's frequency x, recency t_x and age T it predicts future purchases and the
probability that the customer is still active.

Gamma-Gamma (Fader, Hardie and Lee, 2005, "RFM and CLV: Using Iso-Value Curves"): the value of a customer's
purchases varies around their own mean, which varies across customers. It predicts each customer's expected
average purchase value, shrinking customers with few purchases towards the population mean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special

WEEK = pd.Timedelta(days=7)


def rfm_summary(sales: pd.DataFrame, calibration_end, holdout_end=None) -> pd.DataFrame:
    """Per customer: x (repeat purchase days), t_x and T (in weeks), the mean value of the repeat purchases,
    and - with a holdout period - the number of purchase days in the holdout (x_holdout)."""
    calibration_end = pd.Timestamp(calibration_end)
    days = (sales.assign(day=sales["invoice_date"].dt.normalize())
            .groupby(["customer_id", "day"])["revenue"].sum().reset_index())
    cal = days[days["day"] <= calibration_end]
    g = cal.groupby("customer_id")
    first, last, n = g["day"].min(), g["day"].max(), g["day"].count()
    out = pd.DataFrame({
        "x": n - 1,
        "t_x": (last - first) / WEEK,
        "T": (calibration_end - first) / WEEK,
    })
    repeat = cal[cal["day"] > cal["customer_id"].map(first)]
    out["monetary"] = repeat.groupby("customer_id")["revenue"].mean().reindex(out.index).fillna(0.0)
    if holdout_end is not None:
        hold = days[(days["day"] > calibration_end) & (days["day"] <= pd.Timestamp(holdout_end))]
        out["x_holdout"] = hold.groupby("customer_id")["day"].count().reindex(out.index).fillna(0).astype(int)
        out["value_holdout"] = hold.groupby("customer_id")["revenue"].sum().reindex(out.index).fillna(0.0)
    return out


@dataclass
class BetaGeo:
    """BG/NBD model. Fit with .fit(x, t_x, T); times are in the unit of t_x and T (here weeks)."""
    r: float = np.nan
    alpha: float = np.nan
    a: float = np.nan
    b: float = np.nan

    @staticmethod
    def _neg_ll(log_params, x, t_x, T):
        r, alpha, a, b = np.exp(log_params)
        a1 = special.gammaln(r + x) - special.gammaln(r) + r * np.log(alpha)
        a2 = special.gammaln(a + b) + special.gammaln(b + x) - special.gammaln(b) - special.gammaln(a + b + x)
        a3 = -(r + x) * np.log(alpha + T)
        with np.errstate(divide="ignore", invalid="ignore"):
            a4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + t_x), -np.inf)
        ll = a1 + a2 + np.logaddexp(a3, a4)
        return -ll.sum()

    def fit(self, x, t_x, T) -> "BetaGeo":
        x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
        best = None
        for start in ([0.0, 0.0, 0.0, 0.0], [-1.0, 1.0, -0.5, 1.0], [0.5, 2.0, 0.5, 0.5]):
            res = optimize.minimize(self._neg_ll, np.array(start), args=(x, t_x, T), method="Nelder-Mead",
                                    options={"maxiter": 8000, "xatol": 1e-7, "fatol": 1e-7})
            if best is None or res.fun < best.fun:
                best = res
        self.r, self.alpha, self.a, self.b = np.exp(best.x)
        self.log_likelihood = -best.fun
        return self

    def params(self) -> dict:
        return {"r": self.r, "alpha": self.alpha, "a": self.a, "b": self.b}

    def p_alive(self, x, t_x, T):
        x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
        with np.errstate(divide="ignore", invalid="ignore"):
            odds = np.where(x > 0, self.a / (self.b + x - 1) * ((self.alpha + T) / (self.alpha + t_x)) ** (self.r + x), 0.0)
        return 1.0 / (1.0 + odds)

    def expected_purchases(self, t, x, t_x, T):
        """E[number of purchases in the next t periods | x, t_x, T] (eq. 10 of the paper)."""
        x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
        r, alpha, a, b = self.r, self.alpha, self.a, self.b
        hyp = special.hyp2f1(r + x, b + x, a + b + x - 1, t / (alpha + T + t))
        first = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp)
        with np.errstate(divide="ignore", invalid="ignore"):
            odds = np.where(x > 0, a / (b + x - 1) * ((alpha + T) / (alpha + t_x)) ** (r + x), 0.0)
        return first / (1 + odds)

    def expected_purchases_new(self, t):
        """E[purchases in (0, t]] for a customer just acquired - the model's average customer."""
        r, alpha, a, b = self.r, self.alpha, self.a, self.b
        return (a + b - 1) / (a - 1) * (1 - (alpha / (alpha + t)) ** r * special.hyp2f1(r, b, a + b - 1, t / (alpha + t)))


@dataclass
class GammaGamma:
    """Gamma-Gamma model of purchase values, fitted on customers with at least one repeat purchase."""
    p: float = np.nan
    q: float = np.nan
    v: float = np.nan

    @staticmethod
    def _neg_ll(log_params, x, m):
        p, q, v = np.exp(log_params)
        ll = (special.gammaln(p * x + q) - special.gammaln(p * x) - special.gammaln(q) + q * np.log(v)
              + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v))
        return -ll.sum()

    def fit(self, x, monetary) -> "GammaGamma":
        x, m = np.asarray(x, dtype=float), np.asarray(monetary, dtype=float)
        keep = (x > 0) & (m > 0)
        res = optimize.minimize(self._neg_ll, np.array([1.0, 1.0, 1.0]), args=(x[keep], m[keep]),
                                method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-8, "fatol": 1e-8})
        self.p, self.q, self.v = np.exp(res.x)
        return self

    def params(self) -> dict:
        return {"p": self.p, "q": self.q, "v": self.v}

    def population_mean(self) -> float:
        return self.p * self.v / (self.q - 1)

    def expected_value(self, x, monetary):
        """Each customer's expected average purchase value (customers without repeats get the mean)."""
        x, m = np.asarray(x, dtype=float), np.asarray(monetary, dtype=float)
        return np.where(x > 0, self.p * (self.v + x * m) / (self.p * x + self.q - 1), self.population_mean())


def customer_value(bg: BetaGeo, gg: GammaGamma, summary: pd.DataFrame, months: int = 12,
                   monthly_discount: float = 0.01) -> pd.Series:
    """Discounted expected revenue over the next `months` months (weeks as the model unit)."""
    weeks_per_month = 52 / 12
    value = gg.expected_value(summary["x"], summary["monetary"])
    total = np.zeros(len(summary))
    prev = np.zeros(len(summary))
    for i in range(1, months + 1):
        cum = bg.expected_purchases(i * weeks_per_month, summary["x"], summary["t_x"], summary["T"])
        total += (cum - prev) * value / (1 + monthly_discount) ** i
        prev = cum
    return pd.Series(total, index=summary.index, name=f"clv_{months}m")


def simulate(n: int, r: float, alpha: float, a: float, b: float, T, holdout: float, seed: int = 0) -> pd.DataFrame:
    """Customers drawn from the BG/NBD process: x, t_x, T in the calibration period and x_holdout after it.
    Used to test that the fitting code recovers the truth."""
    rng = np.random.default_rng(seed)
    T = np.broadcast_to(np.asarray(T, dtype=float), (n,))
    lam = rng.gamma(r, 1 / alpha, n)
    p = rng.beta(a, b, n)
    rows = []
    for i in range(n):
        t, x, t_x, hold, alive = 0.0, 0, 0.0, 0, True
        while alive:
            t += rng.exponential(1 / lam[i])
            if t > T[i] + holdout:
                break
            if t <= T[i]:
                x, t_x = x + 1, t
            else:
                hold += 1
            alive = rng.random() >= p[i]          # after every repeat purchase: drop out with probability p
        rows.append((x, t_x, T[i], hold))
    return pd.DataFrame(rows, columns=["x", "t_x", "T", "x_holdout"])
