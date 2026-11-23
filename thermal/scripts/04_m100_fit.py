"""Fit the two-zone RC model to Marconi100 data (proposal Section 5, step 1, real data).

Zones = two adjacent racks (see thermal/m100.py for how T, P and Ta are built).
Steps:
  1. screen racks by IPMI power coverage and variability, pick the main rack pair
  2. build 20-s zone series, cut at gaps, split by date (first 70 % train, rest validation)
  3. fit the RC model (1-step and 60-s loss; also with zero rack coupling)
  4. compare with persistence and an algebraic "no thermal mass" model (SustainDC-like)
  5. repeat the fit on several other rack pairs (robustness)
  6. export the fitted model at the MPC step (10 s) and figures/tables to results/

Usage:  python thermal/scripts/04_m100_fit.py data/m100/extracted 21-04
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import (RCParams, bootstrap_fit, export_model, fit_rc, multistep_rmse,  # noqa: E402
                     rollout)
from thermal.m100 import (node_stats, rack_nodes, rack_zone_series, read_metric,  # noqa: E402
                          segments_from_frames, to_grid)
from _style import INK2, SERIES, apply  # noqa: E402

DATA, YM = Path(sys.argv[1]), sys.argv[2]
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results" / "m100_exploratory"  # optional output folder
OUT.mkdir(parents=True, exist_ok=True)
STEP = 20.0                 # s, IPMI sampling period
H_FIT = 3                   # 3 x 20 s = 60 s, the controller horizon
H_EVAL = 15                 # evaluate up to 5 min ahead
ROWS = [range(0, 18), range(18, 33), range(33, 49)]  # racks per room row
plt = apply()
summary = {"year_month": YM, "step_s": STEP}


# ---------------------------------------------------------------- helpers
def persistence_rmse(items, H):
    se, cnt = 0.0, 0
    for d in items:
        m = d.n - H + 1
        err = np.stack([d.T[h + 1:h + 1 + m] - d.T[:m] for h in range(H)])
        se = se + (err ** 2).sum(axis=1)
        cnt += m
    return np.sqrt(se / cnt)


def fit_algebraic(items):
    """T - Ta = P / g + b per zone (no thermal mass), least squares on training data."""
    N = items[0].N
    coef = []
    for i in range(N):
        X = np.concatenate([d.P[:, i] for d in items])
        y = np.concatenate([d.T[1:, i] - d.Ta[:, i] for d in items])
        a, b = np.linalg.lstsq(np.column_stack([X, np.ones_like(X)]), y, rcond=None)[0]
        coef.append((a, b))
    return coef


def algebraic_rmse(coef, items, H):
    se, cnt = 0.0, 0
    for d in items:
        m = d.n - H + 1
        err = []
        for h in range(H):
            pred = np.column_stack([d.Ta[h:h + m, i] + a * d.P[h:h + m, i] + b
                                    for i, (a, b) in enumerate(coef)])
            err.append(pred - d.T[h + 1:h + 1 + m])
        se = se + (np.stack(err) ** 2).sum(axis=1)
        cnt += m
    return np.sqrt(se / cnt)


def build_pair(racks):
    frames = [rack_zone_series(DATA, YM, r, step=STEP) for r in racks]
    start = max(f.index[0] for f in frames)
    end = min(f.index[-1] for f in frames)
    frames = [f.loc[start:end] for f in frames]
    segs = segments_from_frames(frames, STEP, min_steps=180)
    return frames, segs


def split_by_time(segs, frac=0.7):
    """Cut at `frac` of the covered time span; a segment that straddles the cut is split."""
    t_start = segs[0][1]
    t_end = segs[-1][1] + np.timedelta64(int(segs[-1][0].n * STEP), "s")
    cut = t_start + (t_end - t_start) * frac
    train, valid = [], []
    for d, t0 in segs:
        m = int((cut - t0).total_seconds() // STEP)
        if m >= d.n:
            train.append(d)
        elif m <= 0:
            valid.append(d)
        else:
            if m >= 2 * H_EVAL:
                train.append(d.segment(0, m))
            if d.n - m >= 2 * H_EVAL:
                valid.append(d.segment(m, d.n))
    return train, valid, cut


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------- 1) screen racks
stats = node_stats(DATA, "ipmi_pub", "total_power", YM)
rack_rows = []
for row_id, row in enumerate(ROWS):
    for r in row:
        s = stats.reindex(rack_nodes(r))
        rack_rows.append({"rack": r, "row": row_id, "nodes_with_data": int(s["n"].notna().sum()),
                          "samples_median": float(np.nanmedian(s["n"])) if s["n"].notna().any() else 0.0,
                          "mean_node_power_W": float(np.nanmean(s["mean"])) if s["n"].notna().any() else np.nan,
                          "mean_node_power_std_W": float(np.nanmean(s["std"])) if s["n"].notna().any() else np.nan})
write_csv(OUT / "m100_rack_screening.csv", rack_rows)
full = max(r["samples_median"] for r in rack_rows)
good = {r["rack"]: r for r in rack_rows
        if r["nodes_with_data"] >= 18 and r["samples_median"] >= 0.8 * full}
pairs = []
for row in ROWS:
    for r in row:
        if r in good and r + 1 in good and r + 1 in row:
            pairs.append((r, r + 1, good[r]["mean_node_power_std_W"] + good[r + 1]["mean_node_power_std_W"]))
pairs.sort(key=lambda p: -p[2])
print(f"{len(good)} racks pass screening; {len(pairs)} adjacent pairs")
main_pair = pairs[0][:2]
summary["main_pair"] = list(main_pair)

# ---------------------------------------------------------------- 2-4) main pair
frames, segs = build_pair(main_pair)
train, valid, cut = split_by_time(segs)
n_tr, n_va = sum(d.n for d in train), sum(d.n for d in valid)
summary["segments"] = {"n": len(segs), "train_steps": n_tr, "valid_steps": n_va,
                       "train_hours": n_tr * STEP / 3600, "valid_hours": n_va * STEP / 3600,
                       "split_time": str(cut)}
print(summary["segments"])

fits = {"RC, 60-s loss, no offset": fit_rc(train, horizon=H_FIT),
        "RC + offset, 60-s loss": fit_rc(train, horizon=H_FIT, fit_offset=True),
        "RC + offset, no rack coupling": fit_rc(train, horizon=H_FIT, fixed={"g_12": 0.0},
                                                fit_offset=True)}
for name, res in fits.items():
    print(f"\n-- {name}\n{res.table()}")
alg = fit_algebraic(train)
rmse = {name: multistep_rmse(res.params, valid, H_EVAL, res.offset).mean(axis=1)
        for name, res in fits.items()}
rmse["algebraic, no thermal mass"] = algebraic_rmse(alg, valid, H_EVAL).mean(axis=1)
rmse["persistence (T stays the same)"] = persistence_rmse(valid, H_EVAL).mean(axis=1)

best = fits["RC + offset, 60-s loss"]
summary["fits"] = {name: {"params": {k: float(v) for k, v in res.params.as_dict().items()},
                          "offset_K": None if res.offset is None else res.offset.round(3).tolist(),
                          "rel_std": dict(zip(res.names, np.nan_to_num(res.rel_std).round(4).tolist())),
                          "time_constants_s": res.params.time_constants().round(1).tolist()}
                   for name, res in fits.items()}
summary["algebraic"] = {"inv_g_K_per_kW": [a for a, _ in alg], "bias_K": [b for _, b in alg]}
summary["valid_rmse_K"] = {name: dict(zip([f"{(h + 1) * STEP:g}s" for h in range(H_EVAL)],
                                          r.round(4).tolist())) for name, r in rmse.items()}
print("\nValidation RMSE (K), mean over zones, at 20 s / 60 s / 300 s:")
for name, r in rmse.items():
    print(f"  {name:34s} {r[0]:.3f}  {r[2]:.3f}  {r[-1]:.3f}")

# parameter uncertainty: block bootstrap over blocks of the training data (6 h, or
# shorter when there is little data, so that there are at least about 10 blocks)
block = int(max(180, min(6 * 3600 / STEP, n_tr // 10)))
summary["bootstrap_block_hours"] = block * STEP / 3600
boot = bootstrap_fit(train, horizon=H_FIT, n_boot=40, block_steps=block, seed=1, fit_offset=True)
names = RCParams.names(2)
npar = len(names)
tau_boot = np.array([RCParams.from_vector(v[:npar], 2).time_constants() for v in boot])
boot_rows = []
for j, nm in enumerate(names + ["d_1", "d_2", "tau_slow_s", "tau_fast_s"]):
    if j < npar + 2:
        col = boot[:, j]
        est = best.params.vector()[j] if j < npar else best.offset[j - npar]
    else:
        col = tau_boot[:, j - npar - 2]
        est = best.params.time_constants()[j - npar - 2]
    lo, med, hi = np.percentile(col, [2.5, 50, 97.5])
    boot_rows.append({"param": nm, "fit": round(float(est), 4), "boot_2.5%": round(float(lo), 4),
                      "boot_median": round(float(med), 4), "boot_97.5%": round(float(hi), 4)})
write_csv(OUT / "m100_params_bootstrap.csv", boot_rows)
summary["bootstrap_95"] = boot_rows
print(f"\nBlock bootstrap (40 resamples of {block * STEP / 3600:.1f}-h blocks), 95 % intervals:")
for r in boot_rows:
    print(f"  {r['param']:>10} fit {r['fit']:>10.4g}  [{r['boot_2.5%']:.4g}, {r['boot_97.5%']:.4g}]")

# typical operating point of the racks
Pk = np.concatenate([d.P for d in train])
dT = np.concatenate([d.T[1:] - d.Ta for d in train])
summary["operating_point"] = {"rack_power_kW_mean": Pk.mean(0).round(2).tolist(),
                              "rack_power_kW_p5_p95": np.percentile(Pk, [5, 95], axis=0).round(2).tolist(),
                              "T_minus_Ta_K_mean": dT.mean(0).round(2).tolist()}
# per kW of mean rack power: lets us scale a rack to a zone of any size
summary["per_kW_of_rack_power"] = {
    "C_kJ_per_K_per_kW": (best.params.C / Pk.mean(0)).round(3).tolist(),
    "g_a_kW_per_K_per_kW": (best.params.g_a / Pk.mean(0)).round(4).tolist()}

# export the model at the MPC step
export_model(OUT / "m100_model_dt10_Tf6.npz", best.params, dt=10.0, Tf=6, offset=best.offset)

# ---------------------------------------------------------------- figures for the main pair
# a) one day of data (three panels, shared time axis)
day = frames[0].index[0].normalize() + np.timedelta64(int(len(frames[0]) * STEP * 0.35), "s")
day = day.normalize()
fig, axes = plt.subplots(3, 1, figsize=(8.0, 6.6), sharex=True)
for color, r, f in zip(SERIES, main_pair, frames):
    s = f.loc[day:day + np.timedelta64(1, "D")]
    hrs = (s.index - day).total_seconds() / 3600
    axes[0].plot(hrs, s["P_kW"], color=color, lw=1.0, label=f"rack {r}")
    axes[1].plot(hrs, s["T"], color=color, lw=1.0, label=f"rack {r}")
    axes[2].plot(hrs, s["Ta"], color=color, lw=1.0, label=f"rack {r}")
axes[0].set_ylabel("rack IT power (kW)")
axes[1].set_ylabel("T: mean 'pcie' temp (degC)")
axes[2].set_ylabel("Ta: mean inlet temp (degC)")
axes[2].set_xlabel(f"hour of {day.date()}")
fig.suptitle(f"Marconi100, racks {main_pair[0]} and {main_pair[1]}: one day of 20-s data",
             x=0.01, ha="left", fontsize=11)
axes[0].legend(fontsize=9, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout()
fig.savefig(OUT / "m100_day.png", dpi=150)
plt.close(fig)

# b) validation RMSE vs horizon
fig, ax = plt.subplots(figsize=(7.0, 5.0))
x = (np.arange(H_EVAL) + 1) * STEP
for color, (name, r) in zip(SERIES, rmse.items()):
    ls = "--" if "no rack coupling" in name else "-"  # can overlap the coupled fit
    ax.plot(x, r, color=color, ls=ls, marker="o", ms=4, label=name)
ax.set_ylim(bottom=0)
ax.axvline(60, color=INK2, lw=0.8, ls=":")
ax.annotate("controller horizon (60 s)", (64, ax.get_ylim()[1] * 0.97), fontsize=8,
            color=INK2, va="top")
ax.set_xlabel("prediction horizon (s)")
ax.set_ylabel("validation RMSE (K), mean over the 2 racks")
ax.set_title("Marconi100: prediction error vs. horizon")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.14), ncol=2)
fig.tight_layout()
fig.savefig(OUT / "m100_rmse_vs_horizon.png", dpi=150)
plt.close(fig)

# c) two hours of validation data: measured vs 60-s-ahead predictions (rack 1)
d = max(valid, key=lambda s: s.n)
A, B, B_a = best.params.discretize(STEP)
pred, _ = rollout(A, B, B_a, d, H_FIT, best.offset)
n_show = min(int(2 * 3600 / STEP), pred.shape[1])
a1, b1 = alg[0]
alg_pred = d.Ta[H_FIT - 1:H_FIT - 1 + n_show, 0] + a1 * d.P[H_FIT - 1:H_FIT - 1 + n_show, 0] + b1
t_min = (np.arange(n_show) + H_FIT) * STEP / 60
fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(t_min, d.T[H_FIT:H_FIT + n_show, 0], color=INK2, lw=1.2, label="measured")
axes[0].plot(t_min, pred[-1, :n_show, 0], color=SERIES[0], lw=1.4, label="RC model, 60 s ahead")
axes[0].plot(t_min, alg_pred, color=SERIES[1], lw=1.1, ls="--", label="algebraic (no thermal mass)")
axes[0].set_ylabel(f"rack {main_pair[0]} T (degC)")
fig.suptitle("Marconi100 validation: measured vs. predicted rack temperature",
             x=0.01, ha="left", fontsize=11)
axes[0].legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
axes[1].plot(t_min, d.P[H_FIT - 1:H_FIT - 1 + n_show, 0], color=INK2, lw=1.0)
axes[1].set_ylabel("rack power (kW)")
axes[1].set_xlabel("minutes into a validation segment")
fig.tight_layout()
fig.savefig(OUT / "m100_prediction.png", dpi=150)
plt.close(fig)

# d) is g_a constant? effective conductance P / (T - Ta) vs node fan speed (main rack)
try:
    nodes = rack_nodes(main_pair[0])
    fans = [to_grid(read_metric(DATA, "ipmi_pub", f"fan{x}_{y}", YM, nodes), STEP,
                    frames[0].index[0], frames[0].index[-1] + np.timedelta64(int(STEP), "s"))
            for x in range(4) for y in range(2)]
    fan = np.nanmean(np.stack([g.mean(axis=1).to_numpy() for g in fans]), axis=0)
    f0 = frames[0]
    g_eff = f0["P_kW"].to_numpy() / (f0["T"] - f0["Ta"]).to_numpy()
    ok = np.isfinite(fan) & np.isfinite(g_eff) & ((f0["T"] - f0["Ta"]).to_numpy() > 1)
    rng = np.random.default_rng(0)
    sel = rng.choice(np.flatnonzero(ok), size=min(5000, ok.sum()), replace=False)
    corr = float(np.corrcoef(fan[ok], g_eff[ok])[0, 1])
    summary["fan_vs_effective_conductance_corr"] = corr
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.scatter(fan[sel], g_eff[sel], s=8, color=SERIES[0], alpha=0.35, linewidth=0)
    ax.set_xlabel("mean node fan speed (RPM)")
    ax.set_ylabel("P / (T - Ta) (kW/K)")
    ax.set_title(f"Rack {main_pair[0]}: cooling conductance rises with fan speed (r = {corr:.2f})")
    fig.tight_layout()
    fig.savefig(OUT / "m100_fan_conductance.png", dpi=150)
    plt.close(fig)
except Exception as e:  # fan metrics missing or unreadable
    print("fan analysis skipped:", e)

# ---------------------------------------------------------------- 5) other rack pairs
others = []
seen_rows = {}
for a, b, _ in pairs[1:]:
    row = next(i for i, rr in enumerate(ROWS) if a in rr)
    if seen_rows.get(row, 0) >= 2 or {a, b} & set(main_pair):
        continue
    seen_rows[row] = seen_rows.get(row, 0) + 1
    others.append((a, b))
pair_rows = []
for pr in [tuple(main_pair)] + others[:6]:
    try:
        _, sg = build_pair(pr)
        tr, va, _ = split_by_time(sg)
        res = fit_rc(tr, horizon=H_FIT, fit_offset=True)
        r_rc = multistep_rmse(res.params, va, H_EVAL, res.offset)[[2, -1]].mean(axis=1)
        r_pe = persistence_rmse(va, H_EVAL)[[2, -1]].mean(axis=1)
        tc = res.params.time_constants()
        pair_rows.append({"racks": f"{pr[0]}-{pr[1]}", "C1_kJ_per_K": round(res.params.C[0]),
                          "C2_kJ_per_K": round(res.params.C[1]),
                          "g_a1_kW_per_K": round(float(res.params.g_a[0]), 3),
                          "g_a2_kW_per_K": round(float(res.params.g_a[1]), 3),
                          "g_12_kW_per_K": round(float(res.params.G[0, 1]), 4),
                          "tau_slow_s": round(float(tc[0])), "tau_fast_s": round(float(tc[-1])),
                          "rmse_60s_RC_K": round(float(r_rc[0]), 3),
                          "rmse_60s_persistence_K": round(float(r_pe[0]), 3),
                          "rmse_300s_RC_K": round(float(r_rc[1]), 3),
                          "rmse_300s_persistence_K": round(float(r_pe[1]), 3),
                          "train_h": round(sum(d.n for d in tr) * STEP / 3600, 1)})
        print(pair_rows[-1])
    except Exception as e:
        print(f"pair {pr} skipped: {e}")
write_csv(OUT / "m100_rack_pairs.csv", pair_rows)
summary["rack_pairs"] = pair_rows

(OUT / "m100_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(f"\nwritten to {OUT}: m100_*.png, m100_*.csv, m100_summary.json, m100_model_dt10_Tf6.npz")
