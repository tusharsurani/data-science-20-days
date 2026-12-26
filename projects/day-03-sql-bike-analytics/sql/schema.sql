-- Lookup tables so the analytics queries need real joins.
CREATE TABLE season_lookup (season INTEGER PRIMARY KEY, season_name TEXT NOT NULL);
INSERT INTO season_lookup VALUES (1,'Winter'),(2,'Spring'),(3,'Summer'),(4,'Autumn');

CREATE TABLE weather_lookup (weathersit INTEGER PRIMARY KEY, weather_name TEXT NOT NULL);
INSERT INTO weather_lookup VALUES
  (1,'Clear'),(2,'Mist/Cloudy'),(3,'Light rain/snow'),(4,'Heavy rain/snow');

-- weekday: 0 = Sunday ... 6 = Saturday (as in the UCI file)
CREATE TABLE weekday_lookup (weekday INTEGER PRIMARY KEY, weekday_name TEXT NOT NULL);
INSERT INTO weekday_lookup VALUES
  (0,'Sun'),(1,'Mon'),(2,'Tue'),(3,'Wed'),(4,'Thu'),(5,'Fri'),(6,'Sat');

CREATE TABLE daily (
  instant INTEGER PRIMARY KEY, dteday TEXT NOT NULL UNIQUE,
  season INTEGER REFERENCES season_lookup(season),
  yr INTEGER, mnth INTEGER, holiday INTEGER,
  weekday INTEGER REFERENCES weekday_lookup(weekday),
  workingday INTEGER,
  weathersit INTEGER REFERENCES weather_lookup(weathersit),
  temp_c REAL, hum_pct REAL, windspeed_kmh REAL,
  casual INTEGER, registered INTEGER, cnt INTEGER
);

CREATE TABLE hourly (
  instant INTEGER PRIMARY KEY,
  dteday TEXT NOT NULL REFERENCES daily(dteday),
  hr INTEGER, weathersit INTEGER REFERENCES weather_lookup(weathersit),
  casual INTEGER, registered INTEGER, cnt INTEGER
);
CREATE INDEX idx_hourly_day ON hourly(dteday);
