# CS 6786 Final Project Code

Probabilistic IT Power Forecasting and Stochastic Model Predictive Control for AI Data-Center Cooling

## Layout

```
thermal/     thermal model, reference plant
cvae/        IT-power forecaster
pv/          solar scenarios and held-out evaluation
integration/ battery model and thermal/electrical scenario adapter
smpc/        stochastic MPC
```

## Data

- NLR GenAI workload power data: https://data.nlr.gov/submissions/312
- M100 ExaData (Marconi100): https://zenodo.org/records/7589131
- NLR Solar Power Data for Integration Studies (for PV): https://www.nlr.gov/grid/solar-power-data
