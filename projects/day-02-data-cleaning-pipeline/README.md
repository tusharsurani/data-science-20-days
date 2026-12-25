# Day 2: Reusable Data Cleaning Pipeline

## Problem
Turn the raw Titanic table into a clean, analysis-ready table using small, tested functions, produce a before/after data quality report, and justify every missing-value decision.

## Dataset
- Titanic, seaborn-data copy: <https://github.com/mwaskom/seaborn-data> (`titanic.csv`), downloaded at runtime into `data/` (git-ignored). 891 passengers, 15 columns.
- Licence: seaborn-data is BSD-3-Clause licensed; the underlying passenger list is a widely redistributed public historical record. The seaborn copy is not the untouched Kaggle file: it already contains derived columns (`class`, `who`, `adult_male`, `alive`, `alone`, `embark_town`).

## Approach
Each step is a pure function in `src/cleaning.py` (takes a DataFrame, returns a new one). `clean()` applies them in a fixed order. `src/report.py` summarises quality before and after; `src/main.py` runs everything.

| Column / issue | Decision | Why (evidence from `results/metrics.json`) |
|---|---|---|
| `class`, `alive`, `embark_town` | Drop | Verified one-to-one with `pclass`, `survived`, `embarked`, so they add nothing. |
| `who`, `adult_male` | Drop | Derived from age and sex by the data authors. They disagree with a simple "male and 16+" rule on 124 rows, all with missing age, so they carry guessed values. |
| `alone` | Drop and rebuild | Matches `sibsp + parch == 0` on all rows; rebuilt from the source columns, with `family_size` added. |
| `age` (177 missing, 19.9%) | Median of the passenger's `pclass` × `sex` group, plus an `age_missing` flag | Too many to drop. A single global median ignores that age differs by class. Missingness is not random: survival is 29.4% when age is missing vs 40.6% when known, so the flag keeps that signal. |
| `embarked` (2 missing) | Fill with the mode (`S`), plus a flag | Only 2 rows; the most common port is the least-risky guess. |
| `deck` (688 missing, 77%) | New category `Unknown` | Missing mostly means no cabin was recorded. Survival is 29.9% with no deck vs 67.0% with one, so missingness is informative. Guessing a deck would be invention. |
| `fare == 0` (15 rows) | Keep, add `fare_zero` flag | Cannot tell real free tickets from data gaps, so flag rather than alter. |
| Duplicate rows (107) | Keep | There is no passenger ID, so identical rows (e.g. siblings travelling together on one ticket type) cannot be told apart from true duplicates. |

`clean(df, medians=...)` accepts age medians fitted elsewhere, so if you later split into train and test you can fit them on train only. `main.py` fits on the full table because no model is trained here, so no leakage applies to this project's numbers.

## Results

| Metric | Before | After |
|---|---|---|
| Rows | 891 | 891 |
| Columns | 15 | 15 |
| Missing cells | 869 | 0 |
| Duplicate rows | 107 | 107 (kept on purpose) |
| Rule violations (age range, fare, sex, class, survived) | not counted | 0 |
| Age median / std | 28.0 / 14.53 (known ages only) | 26.0 / 13.30 |

The column count is unchanged by coincidence: 6 dropped (3 redundant and 3 derived, with `alone` rebuilt), and 5 added (`age_missing`, `embarked_missing`, `fare_zero`, `family_size`, `age_group`) plus the rebuilt `alone`.

![Before and after](results/quality_before_after.png)

Note the age std falls from 14.53 to 13.30: median imputation shrinks spread, which the right-hand chart shows as a taller middle bar.

## How to run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/main.py     # downloads data (needs internet once), writes results/ and data/titanic_clean.csv
pytest                 # offline, uses a 6-row hand-made fixture (test data only)
```

## Limitations
- Median imputation distorts the age distribution (smaller variance) and is a guess for each of the 177 passengers; the `age_missing` flag lets users handle that differently.
- Group medians are fitted on the full data in `main.py`; refit on training data only before any modelling.
- The decision on duplicates is a judgement call without a unique ID.
- Seaborn's copy was already pre-processed, so this is not a cleaning of the original raw source.
- No outlier treatment beyond range checks; fares up to 512 are real first-class fares and were left alone.
