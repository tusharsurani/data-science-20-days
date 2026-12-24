# Day 1: Penguin Data Exploration

## Problem
Explore the Palmer Penguins data and answer five specific questions, each with one chart and a statement of what the finding does *not* show. This is descriptive EDA, not modelling.

## Dataset
- Palmer Penguins, seaborn-data copy: <https://github.com/mwaskom/seaborn-data> (`penguins.csv`), downloaded at runtime into `data/` (git-ignored).
- 344 penguins, 3 species, 3 islands, 2007–2009 field seasons (Gorman, Williams & Fraser 2014; Horst, Hill & Gorman, `palmerpenguins` package).
- Licence: the Palmer Penguins data is released under CC0 (public domain dedication).
- Missing values: 2 rows lack all four measurements; 11 rows lack `sex` (sex is missing for 11, measurements for 2).

## Approach
Pandas for summaries, matplotlib for charts. Rows with a missing value are dropped only for the specific question being asked (so `n` differs slightly per question). Analysis functions live in `src/analysis.py`; `src/main.py` makes charts and `results/metrics.json`. No modelling and no train/test split, so there is no leakage risk. The one classifier-like check (Q3) is in-sample and only measures separability.

## Results

| # | Question | Finding (from `results/metrics.json`) | Chart |
|---|----------|---------|-------|
| 1 | Do species differ in body mass? | Gentoo mean 5076 g vs Adelie 3701 g and Chinstrap 3733 g. Adelie and Chinstrap are almost the same. | `q1_mass_by_species.png` |
| 2 | Does flipper length track body mass? | Pooled r = 0.87; within species r = 0.47 (Adelie), 0.64 (Chinstrap), 0.70 (Gentoo). | `q2_flipper_mass.png` |
| 3 | Do bill length and depth relate? | Pooled r = −0.24, but within every species r is positive (0.39, 0.65, 0.64): Simpson's paradox. Nearest-species-mean on these two bill measures alone labels 93.6% of birds correctly (in-sample). | `q3_bill_simpson.png` |
| 4 | How big is the male/female mass gap? | Male/female mean ratio: Adelie 1.20 (95% bootstrap 1.17–1.23), Gentoo 1.17 (1.15–1.20), Chinstrap 1.12 (1.07–1.16). | `q4_dimorphism.png` |
| 5 | Is island independent of species? | No. Torgersen is only Adelie, Biscoe is mostly Gentoo (124 of 168), Chinstrap occur only on Dream. | `q5_island_species.png` |

![Bill length vs depth](results/q3_bill_simpson.png)

### Limits of each finding
1. **Mass:** means only; sex mix differs a little by species and the data are three seasons at one study site, so this is not a population estimate.
2. **Flipper/mass:** the pooled r of 0.87 is inflated by between-species differences. Correlation is not causation; both reflect overall body size.
3. **Bills:** the Simpson's-paradox pattern shows pooled correlation can have the opposite sign to the within-group one. The 93.6% is in-sample with no hold-out, so it is not a performance estimate.
4. **Dimorphism:** the intervals reflect sampling noise only (small n, 34 per sex for Chinstrap). Ratios of means, not individual-level differences. Rows without `sex` are dropped.
5. **Islands:** species and island are almost completely confounded, so island effects cannot be separated from species effects. Adelie is the only species seen on all three islands.

## How to run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/main.py     # downloads data (needs internet once), writes results/
pytest                 # offline, uses small synthetic fixtures (test data only)
```

## Limitations
- Observational data from one archipelago; no inference beyond these birds.
- Only simple, linear summaries; no significance tests. Bootstrap intervals are used only for Q4.
- The download needs internet on first run; later runs use the cached `data/penguins.csv`.
