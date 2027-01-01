# Interview questions

1. Why is the analytics code kept out of `app.py`, and what exactly do the unit tests in `test_logic.py` cover that the AppTest smoke tests do not? (`src/analytics.py`, `tests/test_logic.py`, `tests/test_app.py`)
2. How are the temperature, humidity and wind columns converted, and what would go wrong if the raw normalised values were shown? (`src/data.py`, `clean`)
3. The monthly trend view has two years with strong growth. What does that do to the seasonal reading, and how would you present it better? (`src/analytics.py`, `monthly_trend`; `results/metrics.json`, `avg_daily_by_year`)
4. How does the app behave when filters match no days or the date picker has only one date, and where is that tested? (`src/app.py`; `tests/test_app.py`)
5. Why is `st.cache_data` used, and how does the AppTest patch data loading to stay offline? (`src/app.py`, `get_data`; `tests/test_app.py`, `_app`)

## Extension exercises
1. Add a fourth view using the hourly `hour.csv` (rentals by hour, working vs non-working day) and extend the data layer and tests for it.
2. Add a "compare two periods" mode with KPI deltas, and test the delta logic in `analytics.py` without Streamlit.
