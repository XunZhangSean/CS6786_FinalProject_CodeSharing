"""Joint one-sided warming bound on independent synthetic AR(1) episodes."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from thermal import load_model

out = ROOT / "results/verified_thermal"
m = load_model(out / "thermal_model_dt10_Tf6.npz")
def warming(seed, n, phi):
    e = np.random.default_rng(seed).normal(0, 50, (n,6,2))
    for i in range(1,6):
        e[:,i] = phi*e[:,i-1] + np.sqrt(1-phi**2)*e[:,i]
    return e.reshape(n,-1) @ m["Psi"].T

# Freeze a pointwise reference bound from the misspecified iid forecaster.
upper = np.quantile(warming(610,20000,0),0.95,axis=0)
cal = warming(611,2000,0.9)
test = warming(612,10000,0.9)
score = (cal-upper).max(axis=1)
rank = int(np.ceil((len(score)+1)*0.95))
delta = max(0,float(np.partition(score,rank-1)[rank-1]))
def coverage(bound):
    return float(np.mean((test<=bound).all(axis=1)))
s = dict(n_forecast=20000,n_cal=len(cal),n_test=len(test),rank=rank,
         raw_joint=coverage(upper),adjusted_joint=coverage(upper+delta),added_K=delta,
         target="all 6 lead times and both zones, synthetic warming error",alpha=0.05)
(out/"path_calibration.json").write_text(json.dumps(s,indent=2))
print(s)

