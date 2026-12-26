-- Q4: Which days fell furthest below their trailing 7-day average?
-- Window frame covers the 7 PRECEDING days only (the day itself is excluded),
-- and the first 7 days are skipped because they lack a full window.
WITH rolling AS (
  SELECT dteday, cnt,
         AVG(cnt) OVER (ORDER BY dteday ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS trailing_avg,
         COUNT(*) OVER (ORDER BY dteday ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS window_days
  FROM daily
)
SELECT r.dteday, w.weather_name, r.cnt, ROUND(r.trailing_avg, 0) AS trailing_7d_avg,
       ROUND(100.0 * (r.cnt - r.trailing_avg) / r.trailing_avg, 1) AS pct_vs_trailing
FROM rolling r
JOIN daily d ON d.dteday = r.dteday
JOIN weather_lookup w ON w.weathersit = d.weathersit
WHERE r.window_days = 7
ORDER BY pct_vs_trailing ASC
LIMIT 10;
