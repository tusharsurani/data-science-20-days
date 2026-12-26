-- Q8: Best single day in each month (all 24 months), with its weather and
-- how far above that month's average it was. ROW_NUMBER picks one day per month.
WITH ranked AS (
  SELECT d.dteday, d.yr, d.mnth, d.cnt, d.weathersit,
         AVG(d.cnt) OVER (PARTITION BY d.yr, d.mnth) AS month_avg,
         ROW_NUMBER() OVER (PARTITION BY d.yr, d.mnth ORDER BY d.cnt DESC, d.dteday) AS rn
  FROM daily d
)
SELECT r.dteday, r.cnt, w.weather_name, ROUND(r.month_avg, 0) AS month_avg,
       ROUND(100.0 * (r.cnt - r.month_avg) / r.month_avg, 1) AS pct_above_month_avg
FROM ranked r
JOIN weather_lookup w ON w.weathersit = r.weathersit
WHERE r.rn = 1
ORDER BY r.dteday;
