# Day 3: SQL Analytics on Bike Rentals

## Problem
Answer eight business-style questions about a bike-sharing system using only SQL
(joins, CTEs, window functions) on SQLite. Python just downloads the data, runs each
query file, cross-checks a few answers in pandas, and draws a chart.

## Dataset
- **UCI Bike Sharing Dataset** (Capital Bikeshare, Washington D.C., 2011-2012):
  `day.csv` (731 days) and `hour.csv` (17,379 hours).
  Source: <https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset>.
- Licence: CC BY 4.0 as listed on the UCI page. Please cite Fanaee-T & Gama (2013),
  *Event labeling combining ensemble detectors and background knowledge*,
  Progress in Artificial Intelligence.
- Downloaded at runtime into `data/` (git-ignored). Weather columns are min-max scaled in the
  source; they are rescaled to Celsius / % / km/h at load time using the documented maxima (41, 100, 67).

## Approach
`sql/schema.sql` creates `daily`, `hourly` and three lookup tables (season, weather, weekday),
with foreign keys, so the queries need real joins. Each question is one file:

| File | Question | SQL features |
|---|---|---|
| `q1_monthly_yoy_growth.sql` | Monthly growth 2011 to 2012 | CTE, `LAG` |
| `q2_weather_by_season.sql` | Avg daily rentals by season and weather | 2 joins, `GROUP BY` |
| `q3_peak_hours.sql` | Top 3 hours on working vs non-working days | join hourly to daily, CTE, `RANK` |
| `q4_rolling_average_drops.sql` | Days furthest below their trailing 7-day average | window frame, join |
| `q5_registered_share_by_weekday.sql` | Casual share by weekday | join, aggregation |
| `q6_temperature_bands.sql` | Rentals by 5 degree temperature band | CTE, `CASE` |
| `q7_cumulative_share.sql` | Running share of each year's volume | `SUM() OVER` partitions |
| `q8_top_days_per_month.sql` | Best day in each of the 24 months | `ROW_NUMBER`, `AVG() OVER` |

Correctness checks (in `src/main.py`, all passed): SQL monthly totals equal a pandas groupby over
24 months; the SQL busiest working-day hour equals the pandas one; weekday casual shares match;
hourly rows sum to the daily totals.

## Results
Full outputs are in `results/q*.csv`; key numbers in `results/metrics.json`.

| Question | Finding |
|---|---|
| Q1 growth | 1,243,103 rentals in 2011 vs 2,049,576 in 2012 (+64.9%). Monthly growth ranged from +41.3% (Jun) to +157.4% (Mar) |
| Q2 weather | Clear days beat mist/cloudy and rain/snow in every season, e.g. Summer 5,878 vs 5,222 vs 2,752 (only 4 rain days) |
| Q3 peak hours | Working days: 17h (525 avg), 18h, 8h (commute). Non-working days: 13h (373), 12h, 14h |
| Q4 drops | Largest fall: 2012-10-29, 22 rentals vs a 7,047 trailing average (-99.7%), a light rain/snow day |
| Q5 casual share | 31.6% Sun and 32.2% Sat vs 12.1% to 16.0% Mon-Fri |
| Q6 temperature | Avg daily rentals rise from 1,438 (<5 C) to 5,726 (25-30 C), then dip to 5,410 above 30 C |
| Q7 seasonality | 42.2% of 2011 and 45.7% of 2012 volume was reached by end of June |
| Q8 best days | One best day per month; e.g. 2011-07-04 (6,043) was 32.5% above July 2011's average |

![Overview](results/overview.png)

## How to run
```bash
pip install -r requirements.txt
python src/main.py     # downloads data (~1 MB), builds data/bikes.db, writes results/
pytest                 # offline, uses a tiny simulated fixture
```
Runtime is a few seconds. You can also open `data/bikes.db` in the `sqlite3` shell and run any `.sql` file.

## Limitations
- Two years of one city: the 2011 to 2012 growth mixes system expansion with demand and cannot be
  separated here. Nothing is causal; these are descriptive aggregates.
- Q1 uses `LAG(12)` by row, so it relies on all 24 months being present (checked at run time).
- Q4's biggest drops coincide with rain/snow days, and the dataset's own readme mentions Hurricane Sandy
  on 2012-10-30 as a known event; the data itself does not contain event labels, so I make no claim
  beyond that. The ranking also favours days after a high-volume week.
- Q2 cells for light rain/snow have only 3 to 10 days.
- Q6 bands are fixed-width and mix seasons and years, so temperature is confounded with the 2012 growth.
- The tests use a tiny simulated fixture (labelled as such), not real data.
