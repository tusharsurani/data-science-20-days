-- Q3: Which three hours of the day are busiest on working vs non-working days?
-- Hourly rows are joined to daily rows for the working-day flag; RANK picks the top 3.
WITH hour_avg AS (
  SELECT d.workingday, h.hr, AVG(h.cnt) AS avg_rentals
  FROM hourly h
  JOIN daily d ON d.dteday = h.dteday
  GROUP BY d.workingday, h.hr
),
ranked AS (
  SELECT *, RANK() OVER (PARTITION BY workingday ORDER BY avg_rentals DESC) AS rnk
  FROM hour_avg
)
SELECT CASE workingday WHEN 1 THEN 'Working day' ELSE 'Non-working day' END AS day_type,
       rnk AS rank, hr AS hour, ROUND(avg_rentals, 1) AS avg_rentals
FROM ranked
WHERE rnk <= 3
ORDER BY workingday DESC, rnk;
