"""Run the whole analysis: clean the data, compute every result, write the figures, tables, summary and the
dashboard.  Usage:  python scripts/download_data.py   then   python run_analysis.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from retail_analytics import basket, charts, clv, cohorts, dashboard, data, rfm  # noqa: E402

RAW = ROOT / "data" / "raw" / "online_retail_II.csv.gz"
FIG, TAB, DOCS = ROOT / "reports" / "figures", ROOT / "reports" / "tables", ROOT / "docs"
CALIBRATION_END, HOLDOUT_END = "2011-06-09", "2011-12-09"     # the last 26 weeks are the holdout
REPO = "https://github.com/IgahCharles/retail-customer-analytics"


def main():
    t0 = time.time()
    for d in (FIG, TAB, DOCS):
        d.mkdir(parents=True, exist_ok=True)
    if not RAW.exists():
        sys.exit(f"Data not found: {RAW}. Run: python scripts/download_data.py")
    sales, log = data.clean(data.load_raw(RAW))
    cust = data.customers_only(sales)
    print(f"cleaned in {time.time() - t0:.0f}s: {log}")

    # ---- KPIs and trend (December 2011 is cut off on the 9th, so monthly views stop in November)
    full = sales[sales["invoice_date"] < "2011-12-01"]
    monthly = full.groupby(full["invoice_date"].dt.to_period("M"))["revenue"].sum()
    by_country = sales.groupby("country")["revenue"].sum().sort_values(ascending=False).head(12)
    orders = sales["invoice"].nunique()
    kpi = {
        "revenue": float(sales["revenue"].sum()), "orders": int(orders), "customers": int(cust["customer_id"].nunique()),
        "products": int(sales["stock_code"].nunique()), "countries": int(sales["country"].nunique()),
        "average_order_value": float(sales["revenue"].sum() / orders),
        "uk_share": float(by_country.get("United Kingdom", 0) / sales["revenue"].sum()),
        "repeat_customer_share": float((cust.groupby("customer_id")["invoice"].nunique() > 1).mean()),
        "nov_2011_vs_nov_2010": float(monthly[pd.Period("2011-11", "M")] / monthly[pd.Period("2010-11", "M")] - 1),
    }

    # ---- RFM
    table_rfm = rfm.rfm_table(cust)
    seg = rfm.segment_summary(table_rfm)
    seg.round(4).to_csv(TAB / "rfm_segments.csv")

    # ---- cohorts
    # whole months only (December 2011 stops on the 9th); December 2009 is the first month of the data, so its
    # "new" customers include long-standing ones - it is shown but left out of the average curve
    retention, sizes = cohorts.cohort_retention(cust[cust["invoice_date"] < "2011-12-01"], periods=12)
    curve = cohorts.average_curve(retention.drop(index="2009-12"), sizes.drop(index="2009-12"))
    retention.round(4).to_csv(TAB / "cohort_retention.csv")

    # ---- CLV: fit on the calibration period, check on the 26-week holdout
    summary = clv.rfm_summary(cust, CALIBRATION_END, HOLDOUT_END)
    bg = clv.BetaGeo().fit(summary["x"], summary["t_x"], summary["T"])
    summary["predicted_holdout"] = bg.expected_purchases(26, summary["x"], summary["t_x"], summary["T"])
    bucket = summary["x"].clip(upper=7).astype(int).astype(str).replace({"7": "7+"})
    validation = summary.groupby(bucket).agg(customers=("x", "size"), actual=("x_holdout", "mean"),
                                             predicted=("predicted_holdout", "mean"))
    validation = validation.reindex([str(i) for i in range(7)] + ["7+"])
    validation.round(3).to_csv(TAB / "clv_holdout_validation.csv")
    gg = clv.GammaGamma().fit(summary["x"], summary["monetary"])
    repeaters = summary[summary["x"] > 0]
    # refit on all the data to score customers today, then value the next 12 months
    today = clv.rfm_summary(cust, HOLDOUT_END)
    bg_all = clv.BetaGeo().fit(today["x"], today["t_x"], today["T"])
    gg_all = clv.GammaGamma().fit(today["x"], today["monetary"])
    today["p_alive"] = bg_all.p_alive(today["x"], today["t_x"], today["T"])
    today["clv_12m"] = clv.customer_value(bg_all, gg_all, today, months=12, monthly_discount=0.01)
    today = today.join(table_rfm["segment"])
    clv_seg = today.groupby("segment")["clv_12m"].median().reindex(rfm.ORDER).dropna()
    clv_seg.round(2).to_csv(TAB / "clv_by_segment.csv")
    top10 = today["clv_12m"].sort_values(ascending=False)
    top_share = float(top10.head(int(len(top10) * 0.1)).sum() / top10.sum())

    # ---- market baskets
    rules = basket.describe(basket.pair_rules(sales, min_support=0.01), sales)
    rules.head(50).round(4).to_csv(TAB / "basket_rules_top50.csv", index=False)
    # one direction per pair for the showcase
    shown = rules.assign(pair=[tuple(sorted(p)) for p in zip(rules["antecedent"], rules["consequent"])])
    shown = shown.sort_values(["lift", "confidence"], ascending=False).drop_duplicates("pair").head(12)

    results = {
        "data": log, "kpi": kpi,
        "rfm": {k: {"customers": int(v["customers"]), "share_of_customers": round(float(v["share_of_customers"]), 4),
                    "share_of_revenue": round(float(v["share_of_revenue"]), 4)} for k, v in seg.iterrows()},
        "retention": {"month_1": round(float(curve[1]), 4), "month_6": round(float(curve[6]), 4),
                      "month_12": round(float(curve[12]), 4)},
        "clv": {"bgnbd_calibration": {k: round(float(v), 4) for k, v in bg.params().items()},
                "holdout_weeks": 26, "holdout_actual": int(summary["x_holdout"].sum()),
                "holdout_predicted": round(float(summary["predicted_holdout"].sum()), 1),
                "holdout_error": round(float(summary["predicted_holdout"].sum() / summary["x_holdout"].sum() - 1), 4),
                "mae_per_customer": round(float(np.mean(np.abs(summary["predicted_holdout"] - summary["x_holdout"]))), 3),
                "correlation": round(float(np.corrcoef(summary["predicted_holdout"], summary["x_holdout"])[0, 1]), 3),
                "gamma_gamma": {k: round(float(v), 4) for k, v in gg.params().items()},
                "frequency_value_correlation": round(float(np.corrcoef(repeaters["x"], repeaters["monetary"])[0, 1]), 3),
                "expected_revenue_12m": round(float(today["clv_12m"].sum()), 0),
                "top_10pct_share_of_clv": round(top_share, 4)},
        "basket": {"rules": int(len(rules)), "top": shown[["antecedent_name", "consequent_name", "support", "confidence", "lift"]]
                   .round(3).to_dict("records")},
    }
    (ROOT / "reports" / "summary.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    # ---- figures for the README
    charts.monthly_revenue(monthly, FIG / "monthly_revenue.png")
    charts.rfm_segments(seg, FIG / "rfm_segments.png")
    charts.cohort_heatmap(retention, FIG / "cohort_retention.png")
    charts.clv_holdout(validation, FIG / "clv_holdout.png")
    charts.clv_by_segment(clv_seg, FIG / "clv_by_segment.png")

    # ---- the dashboard
    c = results["clv"]
    pct = lambda v: f"{v:.0%}"  # noqa: E731
    rules_table = dashboard.table(
        shown[["antecedent_name", "consequent_name", "support", "confidence", "lift"]].rename(columns={
            "antecedent_name": "If the basket has", "consequent_name": "it also has"}),
        {"support": lambda v: f"{v:.1%}", "confidence": lambda v: f"{v:.0%}", "lift": lambda v: f"{v:.1f}"})
    seg_table = dashboard.table(
        seg.reset_index()[["segment", "customers", "share_of_revenue", "median_recency_days", "median_orders", "action"]]
        .rename(columns={"segment": "Segment", "customers": "Customers", "share_of_revenue": "Revenue share",
                         "median_recency_days": "Days since last order", "median_orders": "Orders", "action": "Suggested action"}),
        {"Customers": lambda v: f"{int(v):,}", "Revenue share": lambda v: f"{v:.1%}",
         "Days since last order": lambda v: f"{v:.0f}", "Orders": lambda v: f"{v:.0f}"})
    page = dashboard.page(
        "Customer analytics for an online retailer",
        "Who are the best customers, who is slipping away, what will they be worth, and what do they buy together? "
        "One million real transactions of a UK online gift retailer, December 2009 to December 2011.",
        [("Code on GitHub", REPO), ("Method and results (README)", REPO + "#readme"),
         ("Data: UCI Online Retail II", "https://archive.ics.uci.edu/dataset/502/online+retail+ii")],
        [("Revenue (cleaned)", charts.money(kpi["revenue"])), ("Orders", f"{kpi['orders']:,}"),
         ("Identified customers", f"{kpi['customers']:,}"), ("Average order", f"£{kpi['average_order_value']:,.0f}"),
         ("Champions' share of revenue", pct(results['rfm']['Champions']['share_of_revenue'])),
         ("CLV model error on holdout", f"{c['holdout_error']:+.1%}")],
        [("Revenue by month", f"Every autumn sales climb towards Christmas: November 2011 was {kpi['nov_2011_vs_nov_2010']:+.0%} "
          "on November 2010. December 2011 is left out because the data stops on the 9th.", dashboard.monthly(monthly)),
         ("RFM segments", f"Customers scored 1-5 on recency, frequency and monetary value. Champions are "
          f"{pct(results['rfm']['Champions']['share_of_customers'])} of customers but bring "
          f"{pct(results['rfm']['Champions']['share_of_revenue'])} of the revenue.", dashboard.segments(seg) + seg_table),
         ("Cohort retention", f"About {pct(results['retention']['month_1'])} of new customers buy again the next month, and "
          f"{pct(results['retention']['month_12'])} are active in their 12th month.", dashboard.cohort(retention)),
         ("Customer lifetime value", f"A BG/NBD model fitted on the first 78 weeks predicted {c['holdout_predicted']:,.0f} purchases "
          f"in the last 26 weeks; {c['holdout_actual']:,} happened ({c['holdout_error']:+.1%}). The top 10% of customers hold "
          f"{pct(c['top_10pct_share_of_clv'])} of the expected value of the next 12 months.",
          '<div class="grid2"><div>' + dashboard.holdout(validation) + "</div><div>" + dashboard.clv_segments(clv_seg) + "</div></div>"),
         ("Bought together", f"{len(rules):,} rules link products that appear together in at least 1% of baskets. "
          "Lift says how many times more often than by chance - the strongest pairs are sets sold as parts.", rules_table),
         ("Revenue by country", f"The United Kingdom brings {pct(kpi['uk_share'])} of the revenue (log scale).",
          dashboard.countries(by_country))],
        'Data: D. Chen, <a href="https://archive.ics.uci.edu/dataset/502/online+retail+ii">Online Retail II</a>, '
        'UCI Machine Learning Repository, CC BY 4.0. Analysis by <a href="https://github.com/IgahCharles">IgahCharles</a>.')
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s")
    print(json.dumps({k: results[k] for k in ("kpi", "retention", "clv")}, indent=1, default=str))


if __name__ == "__main__":
    main()
