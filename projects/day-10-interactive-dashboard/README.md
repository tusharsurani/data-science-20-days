# Day 10: Interactive Analytics Dashboard (UCI Bike Sharing)

## Problem
Give a non-technical reader a way to explore daily bike-rental demand: filter by date, season, weather and day type, see headline KPIs, and read three views that each answer one question. The focus is on structure: data logic is kept apart from the Streamlit interface so it can be tested.

## Dataset
UCI Bike Sharing (Capital Bikeshare, Washington DC), `day.csv`: 731 days, 2011-01-01 to 2012-12-31. Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. Licence: CC BY 4.0. Downloaded at runtime into `data/` (git-ignored). Normalised temperature and wind are converted back to °C and km/h using the dataset documentation.

## Approach
- `src/data.py`: download, validate, decode categories, convert units.
- `src/analytics.py`: filters, KPIs and the tables behind each view (pure pandas, no Streamlit).
- `src/app.py`: Streamlit + Plotly interface only. Sidebar filters, 4 KPI tiles, 3 tabs:
  1. **Growth and seasonality**: average daily rentals per month, one line per year.
  2. **Who rides when**: casual vs registered riders by weekday.
  3. **Temperature and weather**: mean rentals per 5 °C bin by weather type (marker size = days in bin).
- `src/main.py`: downloads the data, writes `results/metrics.json` and `results/overview.png` (static summary, all days, no filters).
- Empty filter selections show a warning instead of failing.

## Results
Descriptive numbers for all 731 days (from `results/metrics.json`). No model is fitted, so there is no baseline comparison.

| Finding | Value |
|---|---|
| Total rentals | 3,292,679 |
| Average per day | 4,504 |
| Average per day, 2011 / 2012 | 3,406 / 5,600 (+64%) |
| Registered share of rentals | 81% |
| Casual share, working days / weekends and holidays | 13% / 32% |
| Average per day: clear / mist-cloudy / light rain-snow | 4,877 / 4,036 / 1,803 (463 / 247 / 21 days) |
| Correlation of temperature with daily rentals | 0.63 |

![overview](results/overview.png)

Every month of 2012 is above the same month of 2011, so the seasonal view mixes growth with seasonality.

## How to run
```
pip install -r requirements.txt
python src/main.py               # downloads data, writes results (a few seconds)
streamlit run src/app.py         # the dashboard
pytest                           # offline, about 1 s, small simulated fixture
```
Tests use a small simulated fixture in the real schema (values are made up for testing only). The AppTest smoke tests patch data loading so they need no network. I also started the server once and the health endpoint returned HTTP 200; I did not inspect the browser rendering by eye.

## Limitations
- Two years, one city; the 2011 to 2012 growth partly reflects system expansion, which the data does not describe.
- Weather categories are unbalanced (only 21 light rain/snow days, none heavy), so those bins are noisy.
- The temperature view is correlational: it does not control for year, season or weekday.
- Filters are combined with AND; deselecting everything in one filter yields no days.
- Daily data only; the hourly `hour.csv` is not used.
