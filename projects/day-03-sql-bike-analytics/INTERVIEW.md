# Interview questions

1. Q1 uses `LAG(rentals, 12)` over rows rather than joining 2012 to 2011 on month. What assumption does this make, and how would the result break if a month were missing? (`sql/q1_monthly_yoy_growth.sql`, `tests/test_queries.py` `test_yoy_growth`)
2. In Q4, why does the window frame end at `1 PRECEDING`, and what would change if it included the current day or if the first seven days were not filtered out? (`sql/q4_rolling_average_drops.sql`)
3. Q3 joins `hourly` to `daily` to get the working-day flag. Why not use the `workingday` column already in `hour.csv`, and what are the risks of the join (fan-out, missing keys)? (`sql/q3_peak_hours.sql`, `src/db.py`)
4. What is the difference between `RANK`, `DENSE_RANK` and `ROW_NUMBER`, and why was each chosen in Q3 and Q8? (`sql/q3_peak_hours.sql`, `sql/q8_top_days_per_month.sql`)
5. How do the cross-checks and the fixture tests give you confidence in the SQL, and what bug could they still miss? (`src/main.py` `cross_check`, `tests/test_queries.py`)

## Extension exercises
1. Add a ninth query that finds the longest streak of consecutive days above the overall median using the gaps-and-islands technique (`ROW_NUMBER` difference), and verify it against a pandas implementation.
2. Add indexes on `hourly(dteday)` variants and use `EXPLAIN QUERY PLAN` to show how Q3 changes with and without the index; report timings on the full data.
