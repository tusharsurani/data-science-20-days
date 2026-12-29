# Interview questions

1. Why are recency, frequency and monetary log-transformed and standardised before k-means, and where is the scaler fit in the stability test? (`src/rfm.py`, `transform`, `subsample_stability`)
2. How was k=4 chosen, and what do the silhouette and stability columns say about that choice? (`src/main.py`, `K`; `results/metrics.json`, `k_sweep`)
3. What does ARI measure, and why is it used instead of comparing raw cluster labels across seeds? (`src/rfm.py`, `seed_stability`)
4. What cleaning decisions affect the monetary value, and how could they bias the segments? (`src/rfm.py`, `clean`; `README.md`, Limitations)
5. What does the temporal check show that the stability check cannot, and why is its explained variance so low? (`src/main.py`, `eta_squared`, temporal block; `results/metrics.json`)

## Extension exercises
1. Net returns against monetary value and test whether segment membership changes for heavy returners.
2. Replace k-means with a Gaussian mixture or hierarchical clustering and compare stability (ARI) and next-180-day spend separation.
