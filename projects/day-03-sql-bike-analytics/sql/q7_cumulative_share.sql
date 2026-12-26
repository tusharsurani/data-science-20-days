-- Q7: When in the year is each year's volume reached? Running total and share of the
-- year per month, using SUM() OVER with a partition (cumulative) and a plain partition total.
WITH monthly AS (
  SELECT 2011 + yr AS year, mnth AS month, SUM(cnt) AS rentals
  FROM daily
  GROUP BY yr, mnth
)
SELECT year, month, rentals,
       SUM(rentals) OVER (PARTITION BY year ORDER BY month) AS cumulative_rentals,
       ROUND(100.0 * SUM(rentals) OVER (PARTITION BY year ORDER BY month)
             / SUM(rentals) OVER (PARTITION BY year), 1) AS cumulative_share_pct
FROM monthly
ORDER BY year, month;
