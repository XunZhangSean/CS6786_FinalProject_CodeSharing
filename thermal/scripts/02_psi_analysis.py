"""What Psi does, and why forecasts should be calibrated on warming, not on power.

Uses the model exported by 01_synthetic_fit.py (results/verified_thermal/thermal_model_dt10_Tf6.npz).
Figures (results/):
  psi_structure.png          Psi as a heatmap (block lower-triangular)
  psi_error_shapes.png       warming caused by three power-error shapes with the same peak
  psi_error_correlation.png  same per-step error spread, different time correlation
Numbers: results/psi_summary.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import load_model  # noqa: E402
from _style import BLUES, INK2, SERIES, apply  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "verified_thermal"
OUT.mkdir(parents=True, exist_ok=True)
plt = apply()
m = load_model(OUT / "thermal_model_dt10_Tf6.npz")
A, B, Psi, dt, Tf = m["A"], m["B"], m["Psi"], m["dt"], m["Tf"]
N = A.shape[0]
summary = {"dt_s": dt, "Tf": Tf, "C_kJ_per_K": m["C"].tolist()}

# ---------------------------------------------------------------- 1) structure
fig, ax = plt.subplots(figsize=(6.2, 5.0))
im = ax.imshow(Psi * 1e3, cmap=BLUES, vmin=0)
rows = [f"T z{i + 1} +{(h + 1) * dt:g}s" for h in range(Tf) for i in range(N)]
cols = [f"P z{i + 1} @{j * dt:g}s" for j in range(Tf) for i in range(N)]
ax.set_xticks(range(Tf * N), cols, rotation=90, fontsize=7)
ax.set_yticks(range(Tf * N), rows, fontsize=7)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.85)
cb.set_label("warming per kW held for one step (mK/kW)", color=INK2)
cb.outline.set_visible(False)
ax.set_title("Psi: future IT power (columns) -> future warming (rows)")
fig.tight_layout()
fig.savefig(OUT / "psi_structure.png", dpi=150)
plt.close(fig)

# weight of each step's power on the end-of-horizon temperature (zone 1 power -> zone 1 temp)
w_end = Psi[(Tf - 1) * N, 0::N]
summary["end_weight_mK_per_kW_by_step"] = (w_end * 1e3).round(4).tolist()
summary["end_weight_ratio_first_to_last"] = float(w_end[0] / w_end[-1])

# ---------------------------------------------------------------- 2) error shapes
peak = 100.0  # kW, same peak power error in every shape
shapes = {}
for name, idx in [("10-s spike at the start", [0]), ("10-s spike at the end", [Tf - 1]),
                  (f"sustained for {Tf * dt:g} s", list(range(Tf)))]:
    e = np.zeros((Tf, N))
    e[idx, 0] = peak
    shapes[name] = (Psi @ e.ravel()).reshape(Tf, N)[:, 0]
summary["warming_K_from_100kW_error_shapes"] = {k: v.round(4).tolist() for k, v in shapes.items()}

fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = (np.arange(Tf) + 1) * dt
label_dy = [-7, 7, 0]  # the two spike lines end close together; separate their labels
for color, dy, (name, w) in zip(SERIES, label_dy, shapes.items()):
    ax.plot(x, w, color=color, marker="o", label=name)
    ax.annotate(f"{w[-1]:.2f} K", (x[-1], w[-1]), xytext=(6, dy), textcoords="offset points",
                va="center", fontsize=9, color=INK2)
ax.set_xlim(x[0] - 3, x[-1] + 9)
ax.set_ylim(bottom=0)
ax.set_xlabel("time ahead (s)")
ax.set_ylabel("extra warming of zone 1 (K)")
ax.set_title(f"Same peak power error ({peak:g} kW), very different warming")
ax.legend(fontsize=9, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "psi_error_shapes.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 3) correlation
rng = np.random.default_rng(0)
sigma, phi, n = 50.0, 0.9, 20000
e_iid = sigma * rng.standard_normal((n, Tf, N))
e_ar = np.empty((n, Tf, N))
e_ar[:, 0] = sigma * rng.standard_normal((n, N))
for t in range(1, Tf):
    e_ar[:, t] = phi * e_ar[:, t - 1] + np.sqrt(1 - phi ** 2) * sigma * rng.standard_normal((n, N))
idx = (Tf - 1) * N  # zone 1 at the end of the horizon
warm = {"independent from step to step": e_iid.reshape(n, -1) @ Psi[idx],
        f"persistent (AR(1), phi = {phi:g})": e_ar.reshape(n, -1) @ Psi[idx]}
power_q95 = {k: float(np.quantile(e[:, :, 0], 0.95)) for k, e in
             zip(warm, [e_iid, e_ar])}
warm_q95 = {k: float(np.quantile(v, 0.95)) for k, v in warm.items()}
summary["correlation_demo"] = {"sigma_kW": sigma, "phi": phi,
                               "per_step_power_error_q95_kW": power_q95,
                               "end_warming_q95_K": warm_q95}

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax = axes[0]
for color, e in zip(SERIES, [e_iid, e_ar]):
    for s in range(4):
        ax.plot(np.arange(Tf) * dt, e[s, :, 0], color=color, lw=1.2, alpha=0.9)
ax.axhline(0, color=INK2, lw=0.8)
ax.set_xlabel("forecast step (s)")
ax.set_ylabel("IT power error, zone 1 (kW)")
ax.set_title("Example error paths (same per-step spread)")
ax = axes[1]
bins = np.linspace(-0.8, 0.8, 61)
for color, (name, v) in zip(SERIES, warm.items()):
    ax.hist(v, bins=bins, color=color, alpha=0.55, label=name)
    ax.axvline(warm_q95[name], color=color, lw=1.6, ls="--")
    ax.annotate(f"95%: {warm_q95[name]:.2f} K", (warm_q95[name], ax.get_ylim()[1] * 0.0),
                xytext=(4, 150 if "indep" in name else 110), textcoords="offset points",
                fontsize=9, color=INK2)
ax.set_xlabel(f"warming of zone 1 after {Tf * dt:g} s (K)")
ax.set_ylabel("count")
ax.set_title("Resulting warming differs")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "psi_error_correlation.png", dpi=150)
plt.close(fig)

(OUT / "psi_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
