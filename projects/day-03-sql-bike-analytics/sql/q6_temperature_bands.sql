-- Q6: How do rentals change with temperature? Fixed 5-degree-wide bands via CASE
-- (temp_c is the normalised temperature rescaled to Celsius at load time).
WITH banded AS (
  SELECT cnt,
         CASE WHEN temp_c < 5  THEN '1: <5 C'
              WHEN temp_c < 10 THEN '2: 5-10 C'
              WHEN temp_c < 15 THEN '3: 10-15 C'
              WHEN temp_c < 20 THEN '4: 15-20 C'
              WHEN temp_c < 25 THEN '5: 20-25 C'
              WHEN temp_c < 30 THEN '6: 25-30 C'
              ELSE '7: 30+ C' END AS temp_band
  FROM daily
)
SELECT temp_band, COUNT(*) AS days, ROUND(AVG(cnt), 0) AS avg_daily_rentals,
       MIN(cnt) AS min_rentals, MAX(cnt) AS max_rentals
FROM banded
GROUP BY temp_band
ORDER BY temp_band;
