# Interview questions

1. Why does the pooled bill length/depth correlation have the opposite sign to the within-species correlations, and how would you detect this in a new dataset? (`src/analysis.py`, `results/q3_bill_simpson.png`)
2. How did you handle missing values, and what changes if you drop rows globally rather than per question? (`src/analysis.py`, `src/main.py`)
3. How is the bootstrap interval for the male/female ratio built, and what does it leave out? (`src/analysis.py`, `dimorphism_ratio`)
4. Why is the 93.6% species-separability number not a model accuracy, and how would you get an honest one? (`src/analysis.py`, `nearest_centroid_accuracy`)
5. Which of your tests would catch the uppercase `MALE`/`FEMALE` label bug, and what else could silently break on a new data copy? (`tests/test_analysis.py`)

## Extension exercises
1. Add a train/test split and fit a simple classifier for species, comparing it with a majority-class baseline.
2. Test whether the Q4 dimorphism ratios differ between species, for example with a permutation test, and add a chart.
