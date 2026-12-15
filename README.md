# Customer analytics for an online retailer

[![tests](https://github.com/IgahCharles/retail-customer-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/IgahCharles/retail-customer-analytics/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Who are the best customers, who is slipping away, what will each customer be worth next year, and which
products sell together?** An end-to-end analysis of one million real transactions of a UK online gift retailer
(UCI Online Retail II, December 2009 - December 2011), with a customer lifetime value model implemented from
the original papers and validated on a holdout period.

**[Open the interactive dashboard →](https://igahcharles.github.io/retail-customer-analytics/)**

## Key results

| Question | Answer |
|---|---|
| How big is the business? | £19.0M of revenue after cleaning, 39,246 orders, 5,839 identified customers in 43 countries; 85% of revenue from the UK |
| Who matters most? | **Champions** - 14% of customers - bring **52%** of the revenue; the top 10% of customers hold 56% of next year's expected value |
| Who is slipping away? | 826 customers are *At risk* or *Can't lose them*: they used to buy often but have gone quiet - a win-back target worth 8.7% of historical revenue |
| Do customers come back? | About 21% of new customers buy again the next month, and 18% are active in their 12th month |
| Can we predict future purchases? | Fitted on 78 weeks, the BG/NBD model predicted **7,563** purchases in the following 26 weeks; **7,719** happened (**-2.0%**) |
| What sells together? | 1,052 association rules; the strongest link parts of the same set (Poppy's Playhouse rooms, lift 46) - natural bundles |

![Monthly revenue](reports/figures/monthly_revenue.png)

## Approach

### 1. Data cleaning - the step that changes the answer

| Step | Lines |
|---|---:|
| Raw transaction lines | 1,067,371 |
| Exact duplicates removed | 34,335 |
| Cancellation lines set aside (invoices starting with C) | 19,104 |
| Non-products removed (postage, fees, manual adjustments, vouchers) | 4,790 |
| Zero or negative quantity or price | 5,928 |
| **Purchases reversed by a later cancellation** | **6,227** |
| Clean sales lines | 996,987 |

Most analyses of this dataset drop the cancellation lines but keep the orders they cancelled. Each cancellation
here is matched to the most recent earlier purchase of the same customer, product and quantity, and that
purchase is removed. This removes, for example, a single order of 80,995 paper birdies worth £168,470 that was
cancelled minutes later - and keeps it out of revenue, RFM and CLV.

### 2. RFM segmentation

Every customer is scored 1-5 on **R**ecency, **F**requency and **M**onetary value (rank-based quintiles, so ties
never produce uneven bins) and placed in one of ten segments with a suggested action.

![RFM segments](reports/figures/rfm_segments.png)

### 3. Cohort retention

Customers are grouped by the month of their first purchase. December 2009 is the first month of the data, so
its "new" customers include long-standing ones: it is shown but left out of the average. Only whole months are
used (the data stops on 9 December 2011).

![Cohort retention](reports/figures/cohort_retention.png)

### 4. Customer lifetime value: BG/NBD + Gamma-Gamma, implemented from the papers

- **BG/NBD** (Fader, Hardie & Lee, 2005): while active, a customer buys at a Poisson rate λ ~ Gamma(r, α); after
  every repeat purchase they drop out with probability p ~ Beta(a, b). The likelihood, the conditional
  expectation of future purchases (with the Gaussian hypergeometric function) and P(alive) are written in
  [`src/retail_analytics/clv.py`](src/retail_analytics/clv.py) and fitted by maximum likelihood with SciPy.
- **Gamma-Gamma** (Fader, Hardie & Lee, 2005): purchase values vary around each customer's own mean; estimates
  for customers with few purchases shrink towards the population mean (£397). Its key assumption holds here:
  purchase frequency and value are almost uncorrelated (r = 0.13).
- **Validation**: fitted on the first 78 weeks, checked on the last 26. The model's error on the total is
  -2.0%, and it tracks every frequency group:

![CLV holdout validation](reports/figures/clv_holdout.png)

Refitted on all the data, the models value each customer's next 12 months (discounted at 1% a month):

![CLV by segment](reports/figures/clv_by_segment.png)

The tests check the implementation on data simulated from the model itself: it recovers the true parameters
and predicts the simulated holdout within 8%.

### 5. Market basket analysis

Pairs of products that appear together in at least 1% of the 39,246 baskets, with support, confidence and lift,
computed with a sparse basket x product matrix.

| If the basket has | it also has | support | confidence | lift |
|---|---|---:|---:|---:|
| Poppy's Playhouse livingroom | Poppy's Playhouse bedroom | 1.2% | 82% | 45.7 |
| Poppy's Playhouse livingroom | Poppy's Playhouse kitchen | 1.2% | 84% | 44.7 |
| Small marshmallows pink bowl | Small dolly mix design orange bowl | 1.2% | 76% | 41.3 |
| Wooden tree Christmas Scandinavian | Wooden star Christmas Scandinavian | 1.1% | 79% | 40.4 |
| Set/10 blue spotty party candles | Set/10 pink polkadot party candles | 1.2% | 78% | 37.8 |

## Run it yourself

```bash
pip install -r requirements.txt
python scripts/download_data.py      # about 44 MB from the UCI repository
python run_analysis.py               # about 30 seconds
pytest -q                            # 12 tests, no download needed
```

`run_analysis.py` writes the figures and tables in `reports/`, every number above in `reports/summary.json`,
and the dashboard in `docs/index.html`.

```
src/retail_analytics/
  data.py       loading and cleaning (cancellation matching)
  rfm.py        RFM scores and segments
  cohorts.py    cohort retention
  clv.py        BG/NBD and Gamma-Gamma, with a simulator for tests
  basket.py     association rules for pairs
  charts.py     README figures       dashboard.py   the HTML dashboard
```

## Data and references

- Data: D. Chen, [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine
  Learning Repository - CC BY 4.0. Not included in this repository; the download script fetches it.
- P. S. Fader, B. G. S. Hardie and K. L. Lee (2005), "Counting your customers" the easy way: an alternative to
  the Pareto/NBD model, *Marketing Science* 24(2).
- P. S. Fader, B. G. S. Hardie and K. L. Lee (2005), RFM and CLV: using iso-value curves for customer base
  analysis, *Journal of Marketing Research* 42(4).

## Author

**Charles Igah** - Ph.D. candidate in computer vision and robotics (Universidad de Navarra), research engineer at
CEIT and Lecturer at Pan-Atlantic University.
[Portfolio](https://igahcharles.github.io) · [LinkedIn](https://www.linkedin.com/in/charles-igah-887a8ba9/) · [Google Scholar](https://scholar.google.com/citations?user=KdwtNi0AAAAJ&hl=en)
