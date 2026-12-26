-- Q2: Average daily rentals by season and weather condition (two joins),
-- with the number of days behind each average so thin cells are visible.
SELECT s.season_name, w.weather_name,
       COUNT(*) AS days,
       ROUND(AVG(d.cnt), 0) AS avg_daily_rentals
FROM daily d
JOIN season_lookup  s ON s.season = d.season
JOIN weather_lookup w ON w.weathersit = d.weathersit
GROUP BY s.season, w.weathersit
ORDER BY s.season, w.weathersit;
