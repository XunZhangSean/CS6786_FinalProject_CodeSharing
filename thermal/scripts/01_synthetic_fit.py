"""Synthetic test of the two-zone fit (proposal Section 5, step 1).

Case A  plant = exactly the two-zone model (no thermal mass, no cooling lag).
        The fit should recover the true parameters: this checks the method and code.
Case B  plant = air + thermal-mass nodes, 20 s cooling lag, IT power changing every second.
        The two-zone model is now only an approximation: this measures model mismatch
        and exports A, B, B_a and Psi for the MPC.

Run from the project folder:   python thermal/scripts/01_synthetic_fit.py
Outputs are written to results/.
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from thermal import (ReferencePlant, default_plant_params, export_model, fit_rc,  # noqa: E402
                     generate_id_data, multistep_rmse, rollout)

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "verified_thermal"
OUT.mkdir(parents=True, exist_ok=True)
DT_CTRL = 10.0  # controller step, s (to be agreed with Jinsung)
TF = 6          # horizon in steps: 6 x 10 s = 60 s, the CVAE forecast window

# Plot styling (light theme): categorical slots in fixed order, recessive grid.
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def save_params(path, res, truth=None):
    tv = None if truth is None else truth.vector()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["param", "fitted", "rel_std"] + (["true", "rel_err"] if tv is not None else []))
        for i, (nm, v, s) in enumerate(zip(res.names, res.params.vector(), res.rel_std)):
            row = [nm, f"{v:.6g}", f"{s:.4g}"]
            if tv is not None:
                row += [f"{tv[i]:.6g}", f"{(v - tv[i]) / tv[i]:.4g}"]
            w.writerow(row)


def case_a():
    p = replace(default_plant_params(), g_am=np.zeros(2), tau_q=0.0, meas_std=0.02)
    plant = ReferencePlant(p, dt=1.0, seed=1)
    data, _ = generate_id_data(plant, hours=6, dt_ctrl=DT_CTRL, align_inputs=True, seed=1)
    train, _ = data.split(0.7)
    print("=" * 72)
    print("Case A: plant = two-zone model, sensor noise 0.02 K")
    for H in (1, TF):
        res = fit_rc(train, horizon=H)
        print(f"\n-- loss over {H}-step-ahead predictions")
        print(res.table(truth=p.air_only()))
        save_params(OUT / f"caseA_params_H{H}.csv", res, p.air_only())


def case_b():
    p = default_plant_params()
    plant = ReferencePlant(p, dt=1.0, seed=2)
    data, log = generate_id_data(plant, hours=24, dt_ctrl=DT_CTRL, it_jitter=0.03, seed=2)
    train, valid = data.split(0.7)
    print("=" * 72)
    print("Case B: plant = air + mass nodes, 20 s cooling lag, 1-s IT power")
    print(f"data: {data.n} steps of {DT_CTRL:g} s; air temperature range "
          f"{data.T.min():.1f} to {data.T.max():.1f} degC")

    fits = {"fit, 1-step loss": fit_rc(train, horizon=1),
            f"fit, {TF}-step loss": fit_rc(train, horizon=TF)}
    for name, res in fits.items():
        print(f"\n-- {name}")
        print(res.table())
        save_params(OUT / f"caseB_params_{'H1' if '1-step' in name else f'H{TF}'}.csv", res)
    print(f"\nfor reference: C_air = {p.C_air}, C_air + C_mass = {p.C_air + p.C_mass} kJ/K")

    models = {"physics guess: air only": p.air_only(),
              "physics guess: air + mass lumped": p.lumped()}
    models.update({name: res.params for name, res in fits.items()})
    rmse = {name: multistep_rmse(m, valid, TF) for name, m in models.items()}

    secs = [f"{(h + 1) * DT_CTRL:g}s" for h in range(TF)]
    print("\nValidation RMSE (K) of h-step-ahead prediction, mean over zones")
    print(f"{'model':>34} " + " ".join(f"{s:>8}" for s in secs))
    with open(OUT / "caseB_validation_rmse.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "zone"] + secs)
        for name, r in rmse.items():
            print(f"{name:>34} " + " ".join(f"{v:8.4f}" for v in r.mean(axis=1)))
            for z in range(r.shape[1]):
                w.writerow([name, z + 1] + [f"{v:.5f}" for v in r[:, z]])

    best = fits[f"fit, {TF}-step loss"].params
    path = OUT / f"thermal_model_dt{DT_CTRL:g}_Tf{TF}.npz"
    export_model(path, best, DT_CTRL, TF)
    print(f"\nexported A, B, B_a, Phi, Psi, Gamma_a -> {path}")
    plot_case_b(models, rmse, best, valid)


def plot_case_b(models, rmse, best, valid):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: skipping plots (pip install matplotlib)")
        return
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})

    # 1) prediction error versus horizon
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = (np.arange(TF) + 1) * DT_CTRL
    for color, (name, r) in zip(SERIES, rmse.items()):
        ls = "--" if f"{TF}-step" in name else "-"  # the two fits can overlap; keep both visible
        ax.plot(x, r.mean(axis=1), color=color, lw=1.6, ls=ls, marker="o", ms=5, label=name)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("prediction horizon (s)")
    ax.set_ylabel("validation RMSE (K), mean over zones")
    ax.set_title("Two-zone model: prediction error vs. horizon", loc="left", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "caseB_rmse_vs_horizon.png", dpi=150)
    plt.close(fig)

    # 2) one hour of validation data, zone 1: measured vs 60-s-ahead prediction
    A, B, B_a = best.discretize(valid.dt)
    pred, _ = rollout(A, B, B_a, valid, TF)
    n_show = int(3600 / valid.dt)
    t_min = (np.arange(n_show) + TF) * valid.dt / 60.0
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(t_min, valid.T[TF:TF + n_show, 0], color=INK2, lw=1.2, label="measured")
    ax.plot(t_min, pred[-1, :n_show, 0], color=SERIES[0], lw=1.6,
            label=f"predicted {TF * valid.dt:g} s ahead ({TF}-step fit)")
    ax.set_xlabel("time in validation set (min)")
    ax.set_ylabel("zone 1 air temperature (degC)")
    ax.set_title("Validation: measured vs. predicted temperature, zone 1", loc="left", fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "caseB_prediction_zone1.png", dpi=150)
    plt.close(fig)
    print(f"plots -> {OUT}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    case_a()
    case_b()
