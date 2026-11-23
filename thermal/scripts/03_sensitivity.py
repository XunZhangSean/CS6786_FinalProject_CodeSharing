"""Sensitivity of the two-zone model to design choices, using the synthetic reference plant.

A) control step dt, with the horizon fixed at 60 s
B) cooling actuator lag: two-zone model without the lag vs. with the lag known / estimated
C) parameter mismatch: 20 randomly perturbed plants, nominal model vs. refitted model
D) amount of identification data

All errors are validation RMSE of the 60-s-ahead temperature prediction, mean over zones.
Figures, CSV and JSON go to results/. Runs in about a minute.
"""
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import (ReferencePlant, default_plant_params, fit_rc, generate_id_data,  # noqa: E402
                     multistep_rmse, perturb_params)
from _style import INK2, SERIES, apply  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "verified_thermal"
OUT.mkdir(parents=True, exist_ok=True)
plt = apply()
HORIZON_S = 60.0
summary = {}


def make_data(p, dt_ctrl=10.0, hours=24.0, seed=0):
    plant = ReferencePlant(p, dt=1.0, seed=seed)
    data, _ = generate_id_data(plant, hours=hours, dt_ctrl=dt_ctrl, it_jitter=0.03, seed=seed)
    return data


def rmse_end(params, valid, Tf):
    """Validation RMSE at the end of the horizon, mean over zones (K)."""
    return float(multistep_rmse(params, valid, Tf)[-1].mean())


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ A) control step
rows_a = []
for dt in [5, 10, 20, 30, 60]:
    Tf = int(HORIZON_S / dt)
    tr, va = make_data(default_plant_params(), dt_ctrl=dt, seed=10).split(0.7)
    res = fit_rc(tr, horizon=Tf)
    rows_a.append({"dt_s": dt, "Tf": Tf, "rmse_60s_K": round(rmse_end(res.params, va, Tf), 4),
                   "C1": round(res.params.C[0]), "C2": round(res.params.C[1])})
write_csv(OUT / "sens_dt.csv", rows_a)
summary["A_control_step"] = rows_a

fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot([r["dt_s"] for r in rows_a], [r["rmse_60s_K"] for r in rows_a], color=SERIES[0], marker="o")
for r in rows_a:
    ax.annotate(f"{r['rmse_60s_K']:.2f}", (r["dt_s"], r["rmse_60s_K"]), xytext=(0, 8),
                textcoords="offset points", ha="center", fontsize=9, color=INK2)
ax.set_ylim(bottom=0)
ax.set_xlabel("control step dt (s); horizon fixed at 60 s")
ax.set_ylabel("60-s-ahead RMSE (K)")
ax.set_title("Prediction error vs. control step")
fig.tight_layout()
fig.savefig(OUT / "sens_dt.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ B) cooling lag
tau_grid = [0, 5, 10, 15, 20, 30, 40, 50, 60, 80]
rows_b = []
for tau in [0, 10, 20, 40, 60]:
    data = make_data(replace(default_plant_params(), tau_q=float(tau)), seed=20)
    tr, va = data.split(0.7)
    r_no = rmse_end(fit_rc(tr, horizon=6).params, va, 6)
    trk, vak = data.with_cooling_lag(tau).split(0.7)
    r_known = rmse_end(fit_rc(trk, horizon=6).params, vak, 6)
    fits = [(fit_rc(data.with_cooling_lag(tg).split(0.7)[0], horizon=6), tg) for tg in tau_grid]
    best, tau_hat = min(fits, key=lambda f: f[0].rmse)  # pick the lag by training loss only
    r_est = rmse_end(best.params, data.with_cooling_lag(tau_hat).split(0.7)[1], 6)
    rows_b.append({"tau_true_s": tau, "rmse_no_lag_K": round(r_no, 4),
                   "rmse_lag_known_K": round(r_known, 4), "tau_estimated_s": tau_hat,
                   "rmse_lag_estimated_K": round(r_est, 4)})
write_csv(OUT / "sens_lag.csv", rows_b)
summary["B_cooling_lag"] = rows_b

fig, ax = plt.subplots(figsize=(6.2, 4.0))
x = [r["tau_true_s"] for r in rows_b]
ax.plot(x, [r["rmse_no_lag_K"] for r in rows_b], color=SERIES[0], marker="o",
        label="two-zone model, no lag")
ax.plot(x, [r["rmse_lag_known_K"] for r in rows_b], color=SERIES[1], marker="o",
        label="two-zone model + lag (known)")
ax.plot(x, [r["rmse_lag_estimated_K"] for r in rows_b], color=SERIES[2], marker="o", ls="--",
        label="two-zone model + lag (estimated from data)")
for r in rows_b:
    ax.annotate(f"est. {r['tau_estimated_s']:g} s", (r["tau_true_s"], r["rmse_lag_estimated_K"]),
                xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=INK2)
ax.set_ylim(bottom=0)
ax.set_xlabel("true cooling lag of the plant (s)")
ax.set_ylabel("60-s-ahead RMSE (K)")
ax.set_title("Effect of the cooling actuator lag")
ax.legend(fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "sens_lag.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ C) parameter mismatch
nominal = default_plant_params()
nom_params = fit_rc(make_data(nominal, seed=30).split(0.7)[0], horizon=6).params
rows_c = []
for i in range(20):
    p_i = perturb_params(nominal, rel_std=0.3, seed=100 + i)
    tr, va = make_data(p_i, seed=200 + i).split(0.7)
    refit = fit_rc(tr, horizon=6).params
    rows_c.append({"plant": i, "rmse_nominal_model_K": round(rmse_end(nom_params, va, 6), 4),
                   "rmse_refit_K": round(rmse_end(refit, va, 6), 4),
                   "C_air1": round(float(p_i.C_air[0])), "tau_q": round(p_i.tau_q, 1)})
write_csv(OUT / "sens_mismatch.csv", rows_c)
nom = np.array([r["rmse_nominal_model_K"] for r in rows_c])
ref = np.array([r["rmse_refit_K"] for r in rows_c])
summary["C_mismatch"] = {"n_plants": len(rows_c), "rel_std": 0.3,
                         "median_rmse_nominal_K": float(np.median(nom)),
                         "median_rmse_refit_K": float(np.median(ref)),
                         "max_rmse_nominal_K": float(nom.max()), "max_rmse_refit_K": float(ref.max()),
                         "share_refit_better": float(np.mean(ref < nom))}

fig, ax = plt.subplots(figsize=(4.8, 4.6))
lim = 1.08 * max(nom.max(), ref.max())
ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=":")
ax.scatter(nom, ref, s=36, color=SERIES[0], edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ax.set_aspect("equal")
ax.set_xlabel("RMSE, nominal model (K)")
ax.set_ylabel("RMSE, model refitted to this plant (K)")
ax.set_title("20 perturbed plants (+/-30 %)")
ax.annotate("below the line: refitting helps", (0.04 * lim, 0.9 * lim), fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "sens_mismatch.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ D) amount of data
data = make_data(default_plant_params(), hours=48, seed=40)
n_valid = int(12 * 3600 / data.dt)
valid = data.segment(data.n - n_valid, data.n)
rows_d = []
for hours in [1, 2, 4, 8, 16, 36]:
    res = fit_rc(data.segment(0, int(hours * 3600 / data.dt)), horizon=6)
    rows_d.append({"train_hours": hours, "rmse_60s_K": round(rmse_end(res.params, valid, 6), 4),
                   "C1": round(float(res.params.C[0])), "C1_rel_std": round(float(res.rel_std[0]), 4),
                   "g_12": round(float(res.params.G[0, 1]), 2)})
write_csv(OUT / "sens_datalength.csv", rows_d)
summary["D_data_length"] = rows_d

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
h = [r["train_hours"] for r in rows_d]
axes[0].plot(h, [r["rmse_60s_K"] for r in rows_d], color=SERIES[0], marker="o")
axes[0].set_xscale("log", base=2)
axes[0].set_xticks(h, [str(v) for v in h])
axes[0].set_ylim(bottom=0)
axes[0].set_xlabel("training data (hours)")
axes[0].set_ylabel("60-s-ahead RMSE on 12 h (K)")
axes[0].set_title("Validation error")
C1 = np.array([r["C1"] for r in rows_d], float)
err = 2 * C1 * np.array([r["C1_rel_std"] for r in rows_d])
axes[1].errorbar(h, C1, yerr=err, color=SERIES[0], marker="o", capsize=3)
axes[1].set_xscale("log", base=2)
axes[1].set_xticks(h, [str(v) for v in h])
axes[1].set_xlabel("training data (hours)")
axes[1].set_ylabel("fitted C_1 (kJ/K), +/- 2 std")
axes[1].set_title("Parameter estimate")
fig.tight_layout()
fig.savefig(OUT / "sens_datalength.png", dpi=150)
plt.close(fig)

(OUT / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
