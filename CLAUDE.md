# Project standards

Each run builds one project from `plan.json`. Quality and honesty matter more than size.

## Scope
- Write only inside the project folder named in the prompt. Do not use git.
- Look at earlier projects for style, and avoid repeating their analysis.
- Match the difficulty level in the plan. Do not over-engineer beginner projects.

## Required files
- `README.md`: problem, dataset with source and licence, approach, results table, at least one chart, how to run, limitations.
- `requirements.txt`: only what is needed, with pinned versions. Use CPU builds.
- `src/`: readable Python with type hints. `python src/main.py` reproduces the results (for API or dashboard projects, it prepares the data and model).
- `tests/`: meaningful pytest tests that run offline in under 2 minutes on small fixtures.
- `results/metrics.json`: the key numbers, written by the code.
- `INTERVIEW.md`: five questions an interviewer could ask about this project, each with a pointer to the relevant file, but no model answer. End with two extension exercises for the owner.

## Honesty
- Run the code. Every number in the README must come from an actual run.
- Never invent data, results, users or business impact. Label simulated data clearly.
- If a dataset cannot be downloaded, use a similar public one and say so. Do not silently substitute synthetic data.
- Report weak results plainly. Always compare with a simple baseline when modelling.
- Fit preprocessing on training data only and check for leakage.

## Limits
- Keep the full run under 15 minutes on a 2-core CPU with no GPU.
- Do not commit raw datasets, virtual environments, secrets or any file over 10 MB. Download data at runtime into `data/`, and add a `.gitignore` for it.
- Do not require paid services or API keys.

Before finishing, run `python src/main.py` and `pytest` from the project folder and fix any failures.
