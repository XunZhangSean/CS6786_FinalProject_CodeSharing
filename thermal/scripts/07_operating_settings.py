"""Matched-grid identification and threshold sensitivity on the synthetic plant."""
import csv
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import ReferencePlant, ThermalData, default_plant_params, fit_rc, generate_id_data, rollout

out = ROOT / "results/verified_thermal"
out.mkdir(parents=True, exist_ok=True)
def trace(seed):
    plant = ReferencePlant(default_plant_params(), dt=1, seed=seed)
    return generate_id_data(plant, hours=6, dt_ctrl=5, seed=seed, it_jitter=0.03)[0]

def aggregate(d, factor):
    def means(x):
        return x.reshape(-1, factor, d.N).mean(axis=1)
    return ThermalData(d.T[::factor], means(d.P), means(d.Ta), d.dt*factor, means(d.q))

train, valid = trace(201), trace(202)
with (out/"matched_grid.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step_s","H","common_origins","rmse_60s_K"])
    for dt in [5,10,20,30,60]:
        h = 60//dt
        tr, va = [aggregate(d, dt//5) for d in (train, valid)]
        par = fit_rc(tr,horizon=h).params
        pred, target = rollout(*par.discretize(dt),va,h)
        err = (pred-target)[-1,::h]
        w.writerow([dt,h,len(err),np.sqrt(np.mean(err**2))])

with (out/"thresholds.csv").open("w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["available_fraction","cap_C","peak_C","any_zone_fraction","max_excess_K"])
    # Replay identical power at 10 s with temperature feedback and a derated actuator.
    src = aggregate(valid,2)
    for factor in [1.0,0.8]:
        plant = ReferencePlant(default_plant_params(),dt=1,seed=203)
        y = plant.reset(T0=27,q0=src.P[0])
        past = src.P[0]
        states = []
        for p,ta in zip(src.P,src.Ta):
            cmd = np.maximum(0,past + 20*(y-27)) * factor
            y,info = plant.step(p,cmd,ta,10)
            states.append(info["T_true"].max())
            past = p
        s = np.array(states)
        for cap in [29,30,31]:
            w.writerow([factor,cap,s.max(),np.mean(s>cap),max(0,s.max()-cap)])

