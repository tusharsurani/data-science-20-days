-- Q5: Do casual riders concentrate on weekends? Share of casual vs registered by weekday.
SELECT wd.weekday_name,
       SUM(d.casual) AS casual,
       SUM(d.registered) AS registered,
       ROUND(100.0 * SUM(d.casual) / SUM(d.cnt), 1) AS casual_share_pct
FROM daily d
JOIN weekday_lookup wd ON wd.weekday = d.weekday
GROUP BY wd.weekday
ORDER BY wd.weekday;
