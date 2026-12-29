# Day 7: Customer Segmentation (RFM + k-means)

## Problem
A UK online gift wholesaler wants to know which customers are worth which kind of attention. I build
Recency / Frequency / Monetary (RFM) features, cluster customers, check that the clusters are
stable, and attach one practical action to each segment.

## Dataset
UCI **Online Retail II** (Chen, 2012): 1,067,371 invoice lines, 2009-12-01 to 2011-12-09.
Source: <https://archive.ics.uci.edu/dataset/502/online+retail+ii>. Licence: CC BY 4.0.
It is downloaded at runtime into `data/` (git-ignored) and cached as CSV after the first run
(reading the Excel file takes about 1 minute).

Cleaning (row counts from `results/metrics.json`): 1,067,371 raw rows, 1,033,036 after removing exact
duplicates (the two yearly sheets overlap in early Dec 2010), 797,885 with a customer ID,
779,425 after removing cancellations ("C" invoices) and non-positive quantity/price, 776,577 after
keeping only product stock codes (drops POST, BANK CHARGES etc.). Result: 5,852 customers.
Customers with no ID (about 23% of lines) cannot be segmented and are dropped.

## Approach
1. RFM at snapshot date 2011-12-10: recency (days since last order), frequency (distinct invoices),
   monetary (sum of quantity x price, sales only; returns are excluded, not netted off).
2. `log1p` then standardise (RFM is heavily right-skewed), k-means with 10 inits.
3. k is **4**. Silhouette is best at k=2 (0.44) which is too coarse to act on; k=4 (0.365) beats k=3
   (0.346) and k=5 (0.342) and is still very stable across seeds (table below). This is a judgement
   call, not a proof.
4. Stability: (a) 20 single-init runs with other seeds; (b) 30 fits on random 80% subsamples
   (scaler and k-means fit on the subsample only, then all customers are labelled) compared with
   the reference labels by adjusted Rand index (ARI; 1 = identical partition).
5. Baseline: rule-based quintile RFM scores, summed into 3 bands.
6. Temporal check: re-segment using data before 2011-06-13 only, then look at what the same
   customers did in the following 180 days.

## Results
Segments (full period; names come from comparing cluster medians with overall medians):

| Segment | Customers | Median recency (days) | Median orders | Median spend | Share of customers | Share of revenue | Action |
|---|---|---|---|---|---|---|---|
| Champions | 1,177 | 16 | 13 | 4,910 | 20% | 73% | Reward and retain: early access, loyalty perks; do not discount. |
| At-risk big spenders | 1,459 | 180 | 5 | 1,463 | 25% | 17% | Win back now: personal outreach before they lapse. |
| Recent low spenders | 1,243 | 24 | 3 | 720 | 21% | 6% | Grow basket size: bundles/threshold offers, second-order nudge. |
| Lapsed low spenders | 1,973 | 400 | 1 | 278 | 34% | 4% | Cheap reactivation only: one email, then suppress. |

Spend is in the dataset's currency units (GBP). The actions are my recommendations from the
profiles; they were not tested.

Stability (k=4):

| Check | Mean ARI | Min ARI |
|---|---|---|
| 20 other random seeds | 0.954 | 0.918 |
| 30 random 80% subsamples | 0.958 | 0.892 |

Stability falls as k grows (mean seed ARI: k=4 0.959, k=6 0.884, k=8 0.735), which is the main reason
not to use more segments. Full sweep in `results/metrics.json`.

Baseline: k-means and the quintile-score bands agree only moderately (ARI 0.44). On the temporal
check, segments explain 5.3% of the variance in next-180-day spend for k-means versus 2.5% for the
3-band quintile baseline. Both are low: spend is dominated by a few very large customers, so
segments are a coarse guide, not a forecast.

Temporal check (segments built from data before 2011-06-13; the segmentation produced two groups
both named "Champions" by my naming rule):

| Segment (past data) | Customers | Active in next 180 days | Mean next-180-day spend |
|---|---|---|---|
| Champions (2) | 812 | 93% | 3,737 |
| Champions (1) | 710 | 69% | 535 |
| At-risk big spenders | 1,469 | 55% | 474 |
| Lapsed low spenders | 1,961 | 26% | 198 |

The ordering of segments matches their names, which supports them. But "Champions (1)" looks
no better than the at-risk group, so the median-based naming rule is crude.

![segments and stability](results/segments_and_stability.png)

## How to run
```
pip install -r requirements.txt
python src/main.py     # about 1 min after the first download, writes results/
pytest                 # offline, a few seconds
```

## Limitations
- Customers with no ID are dropped; the 2009-2011 data come from one wholesaler (many customers are
  businesses), so the segments will not transfer to consumer retail.
- Returns are excluded rather than subtracted, so heavy returners look better than they are.
- k=4 is a judgement call; silhouette scores are modest (0.37), so clusters are slices of a
  continuum, not well-separated groups. High stability shows the slicing is reproducible, not that
  it is "true".
- The snapshot is the end of the data, so recency of old customers reflects a 2-year window.
- No actions were tested; no uplift or business impact is claimed.
- Segment names come from a simple median rule and can be duplicated for other k or periods.
