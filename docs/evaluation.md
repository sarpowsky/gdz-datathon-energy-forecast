# Evaluation

A summary of the competition's *Evaluation* page, written for this repository.
The original text is on Kaggle (competition `grid-up-datathon`) and is not
copied here.

## Metric

**RMSLE** (root mean squared logarithmic error):

```
RMSLE = sqrt( mean( (log(1 + prediction) - log(1 + actual))^2 ) )
```

- Lower is better.
- **Negative predictions are scored as 0.**
- The log scale weighs a small and a very large transformer equally: a 2×
  error on a 100 kWh meter costs the same as a 2× error on a 1 GWh meter. The
  organisers chose it for a fleet whose sizes span several orders of
  magnitude.

Consequence for modelling: an L2 objective on `log1p(tuketim)` optimises this
metric directly (see `docs/MODELING-PLAN.md`).

## Scoring process

- The leaderboard has a public and a private part. The final ranking uses the
  **private** leaderboard.
- The top 20 teams on the private leaderboard share their notebooks with
  Coderspace, GDZ Elektrik and ADM Elektrik. After a notebook review, up to 10
  teams are invited to present their work to a jury online.
- The final evaluation combines the Kaggle result with the jury's assessment.

This project finished **91st of 493** on the private leaderboard (RMSLE
1.03576), outside the notebook-review cut. See `docs/LEDGER.md`.
