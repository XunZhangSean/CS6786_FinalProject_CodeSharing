# CS 6786 Final Project: shared code

Calibrated CVAE forecasts of IT power, used in stochastic MPC for an AI data center with PV and a battery.
Course project for CS 6786 (Probabilistic Machine Learning for Scientific Discovery), Cornell, Fall 2026.

This repo is private; please don't share it outside the team.

## Who does what

| Part | Owner |
|---|---|
| Thermal model (two-zone RC, Ψ), PV forecasting, battery | Xun |
| CVAE forecaster, SMPC integration | Jinsung |
| NLR data preparation, CVAE evaluation | Caroline |

## Layout

Each part has its own top-level folder:

```
thermal/     thermal model, Ψ, reference plant
pv/          Xun's solar scenarios and held-out evaluation
integration/ Xun's battery model and thermal/electrical scenario adapter
cvae/        IT-power forecaster
smpc/        stochastic MPC
data_prep/   NLR data loading and cleaning
```

Each folder has a short README; fill in how to run your code there, and add a `requirements.txt` listing its packages (Python 3.9+).

## Data

Raw data is not in the repo because it is several GB. Each of us downloads it locally into `data/`, which git ignores.

- NLR GenAI workload power data: https://data.nlr.gov/submissions/312
- M100 ExaData (Marconi100): https://zenodo.org/records/7589131
- NLR Solar Power Data for Integration Studies (for PV)

## Working together

- Pull before you start working, and commit small changes with clear messages.
- Don't commit data, large outputs (over about 10 MB) or Word files.
- Shared time settings, provisional until we confirm them at the meeting: a 10 s step and a 6-step (60 s) horizon.
