-- Q1: How much did monthly rentals grow from 2011 to 2012?
-- Assumes every month is present (true for the full data: 24 months; main.py checks it).
-- CTE aggregates months; LAG over the same calendar month gives year-over-year growth.
WITH monthly AS (
  SELECT 2011 + yr AS year, mnth AS month, SUM(cnt) AS rentals
  FROM daily
  GROUP BY yr, mnth
)
SELECT year, month, rentals,
       LAG(rentals, 12) OVER (ORDER BY year, month) AS rentals_prev_year,
       ROUND(100.0 * (rentals - LAG(rentals, 12) OVER (ORDER BY year, month))
             / LAG(rentals, 12) OVER (ORDER BY year, month), 1) AS yoy_growth_pct
FROM monthly
ORDER BY year, month;
