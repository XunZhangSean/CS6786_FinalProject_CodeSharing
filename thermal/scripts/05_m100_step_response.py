"""Thermal step response of single Marconi100 nodes, measured directly from the data.

Rack-level power in April 2021 barely moves (+/- 1 kW around 13-18 kW), so a rack-level fit
cannot see the dynamics. Single nodes, however, jump between ~0.4 and ~2 kW when GPU jobs
start or stop. This script finds clean power steps on single nodes and averages how the
node temperature ('pcie') responds, then fits

    dT(t) = K * dP * (1 - exp(-t / tau))          (first order)
    dT(t) = dP * (K1 (1 - exp(-t/tau1)) + K2 (1 - exp(-t/tau2)))   (two time constants)

and a one-zone RC model per node (horizon 60 s) compared with persistence.

Usage: python thermal/scripts/05_m100_step_response.py data/m100/extracted 21-04 [racks...] [--events-only]
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import scipy
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import ThermalData, fit_rc, multistep_rmse  # noqa: E402
from thermal.identify import rollout  # noqa: E402
from thermal.m100 import metric_path, rack_nodes, read_metric, to_grid  # noqa: E402
from _style import INK2, SERIES, apply  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data", type=Path)
parser.add_argument("year_month")
parser.add_argument("racks", nargs="*", type=int)
parser.add_argument("--out", type=Path, default=ROOT / "results" / "verified_events")
parser.add_argument("--events-only", action="store_true", help="Skip the separate continuous per-node fits.")
args = parser.parse_args()
DATA, YM, OUT = args.data, args.year_month, args.out
RACKS = args.racks or [0, 5, 10, 20, 25, 30, 35, 40, 45]
if len(set(RACKS)) != len(RACKS):
    parser.error("rack IDs must be unique")
OUT.mkdir(parents=True, exist_ok=True)
STEP = 20.0
PRE, POST = 30, 90          # bins before / after a step (10 min / 30 min)
W = 15                      # bins in the flat windows that define a clean step (5 min)
MIN_DP = 0.5                # kW, minimum step size
FILL_BINS = 2
METRICS = ("total_power", "pcie", "ambient")
month_start = pd.to_datetime(YM, format="%y-%m", utc=True)
month_end = month_start + pd.offsets.MonthBegin(1)
cut = (month_start + (month_end - month_start) * 0.7).ceil(f"{int(STEP)}s")
plt = apply()

@dataclass
class Event:
    rack: int
    node: str
    onset: pd.Timestamp
    start: pd.Timestamp
    end_exclusive: pd.Timestamp
    split: str
    delta_power: float
    filled_bins: int
    data: ThermalData
    temp_response: np.ndarray
    inlet_response: np.ndarray


def grids_for_rack(rack):
    nodes = rack_nodes(rack)
    # Use the nominal UTC month for all nodes and all sensors.
    return {m: to_grid(read_metric(DATA, "ipmi_pub", m, YM, nodes), STEP, month_start, month_end)
            for m in METRICS}


def add_events(rack, node, grid_index, P, T, Ta, filled, up, down):
    # The centered candidate at k uses [k-W,k) and [k,k+W). Rolling
    # statistics avoid a Python iteration over every bin in the month.
    roll = pd.Series(P, copy=False).rolling(W, min_periods=W)
    means = roll.mean().to_numpy()
    stds = roll.std(ddof=0).to_numpy()
    candidates = np.arange(PRE, len(P) - POST + 1)
    left, right = candidates - 1, candidates + W - 1
    delta = means[right] - means[left]
    candidates = candidates[(np.abs(delta) >= MIN_DP) & (stds[left] < 0.08) & (stds[right] < 0.08)]
    next_index = PRE
    for k in candidates:
        if k < next_index:
            continue
        s, e = k - PRE, k + POST
        power, temp, inlet = P[s:e], T[s:e], Ta[s:e]
        if not (np.isfinite(power).all() and np.isfinite(temp).all() and np.isfinite(inlet).all()):
            continue
        after_mean = means[k + W - 1]
        if np.abs(power[PRE:] - after_mean).max() >= 0.25:
            continue
        dP = after_mean - means[k - 1]
        # Prevent observations from the same node/time being counted twice.
        # Include the lookback of forward-filled sensors in the validation embargo.
        next_index = k + PRE + POST
        start = grid_index[s]
        end = grid_index[e - 1] + pd.Timedelta(seconds=STEP)
        split = "embargo"
        if end <= cut:
            split = "train"
        elif start >= cut + pd.Timedelta(seconds=STEP * FILL_BINS):
            split = "validation"
        event = Event(rack, str(node), grid_index[k], start, end, split, dP,
                      int(filled[s:e].sum()),
                      ThermalData(T=temp.copy(), P=power[:-1].copy(), Ta=inlet[:-1].copy(), dt=STEP),
                      (temp - temp[PRE-3:PRE].mean()) / abs(dP),
                      inlet - inlet[PRE-3:PRE].mean())
        (up if dP > 0 else down).append(event)


events_up, events_down, node_fits = [], [], []
for rack in RACKS:
    observed = grids_for_rack(rack)
    g = {m: observed[m].ffill(limit=FILL_BINS) for m in METRICS}
    for node in g["total_power"].columns:
        P = g["total_power"][node].to_numpy() / 1000.0
        T = g["pcie"].get(node)
        Ta = g["ambient"].get(node)
        if T is None or Ta is None:
            continue
        T, Ta = T.to_numpy(), Ta.to_numpy()
        n = len(P)
        filled = np.logical_or.reduce([observed[m][node].isna().to_numpy() for m in METRICS])
        add_events(rack, node, g["total_power"].index, P, T, Ta, filled, events_up, events_down)
        if args.events_only:
            continue
        # ---- one-zone RC fit per node on its own data (first 70 % train, rest validation)
        ok = np.isfinite(P) & np.isfinite(T) & np.isfinite(Ta)
        runs, i = [], 0
        while i < n:
            if not ok[i]:
                i += 1
                continue
            j = i
            while j < n and ok[j]:
                j += 1
            if j - i > 200:
                runs.append(ThermalData(T=T[i:j, None], P=P[i:j - 1, None], Ta=Ta[i:j - 1], dt=STEP))
            i = j
        if len(runs) == 0 or np.nanstd(P) < 0.2:
            continue
        total = sum(d.n for d in runs)
        cut, acc, tr, va = 0.7 * total, 0, [], []
        for d in runs:
            if acc + d.n <= cut:
                tr.append(d)
            elif acc >= cut:
                va.append(d)
            else:
                m = int(cut - acc)
                if m > 50:
                    tr.append(d.segment(0, m))
                if d.n - m > 50:
                    va.append(d.segment(m, d.n))
            acc += d.n
        if not tr or not va:
            continue
        try:
            res = fit_rc(tr, horizon=3, fit_offset=True)
        except Exception:
            continue
        r_rc = multistep_rmse(res.params, va, 15, res.offset)[:, 0]
        pe = []  # persistence RMSE 60 s (3 steps) and 300 s (15 steps) ahead
        for h in (2, 14):
            # multistep_rmse(..., 15) scores n - 15 + 1 starts at every h.
            num = sum(((d.T[h + 1:h + 1 + d.n - 14] - d.T[:d.n - 14]) ** 2).sum() for d in va)
            den = sum(d.n - 14 for d in va)
            pe.append(np.sqrt(num / den))
        node_fits.append({"rack": rack, "node": node, "C_kJ_per_K": round(float(res.params.C[0]), 1),
                          "g_a_kW_per_K": round(float(res.params.g_a[0]), 4),
                          "tau_s": round(float(res.params.time_constants()[0]), 1),
                          "P_std_kW": round(float(np.nanstd(P)), 3),
                          "rmse60_rc": round(float(r_rc[2]), 4), "rmse60_persist": round(float(pe[0]), 4),
                          "rmse300_rc": round(float(r_rc[14]), 4), "rmse300_persist": round(float(pe[1]), 4)})
    print(f"rack {rack}: {len(events_up)} up / {len(events_down)} down steps so far, {len(node_fits)} node fits")

t = (np.arange(-PRE, POST)) * STEP
summary = {"racks": RACKS, "n_up": len(events_up), "n_down": len(events_down)}


def step1(t, K, tau):
    return np.where(t > 0, K * (1 - np.exp(-t / tau)), 0.0)


def step2(t, K1, tau1, K2, tau2):
    return np.where(t > 0, K1 * (1 - np.exp(-t / tau1)) + K2 * (1 - np.exp(-t / tau2)), 0.0)


curves = {}
for name, ev, sign in [("power up", events_up, 1), ("power down", events_down, -1)]:
    if len(ev) < 5:
        continue
    Y = np.stack([e.temp_response for e in ev]) * sign
    mean = Y.mean(0)
    lo, hi = np.percentile(Y, [25, 75], axis=0)
    p1, _ = curve_fit(step1, t, mean, p0=[5, 300], bounds=([0, 1], [100, 2e4]))
    try:
        p2, _ = curve_fit(step2, t, mean, p0=[2, 60, 3, 1000], bounds=([0, 1, 0, 1], [100, 2e4, 100, 1e5]))
        if p2[1] > p2[3]:
            p2 = np.array([p2[2], p2[3], p2[0], p2[1]])
    except Exception:
        p2 = np.full(4, np.nan)
    curves[name] = (mean, lo, hi, p1, p2)
    Ta_drift = float(np.mean([e.inlet_response[-1] for e in ev]))
    summary[name] = {"n": len(ev), "median_abs_dP_kW": float(np.median([abs(e.delta_power) for e in ev])),
                     "K_K_per_kW_first_order": float(p1[0]), "tau_s_first_order": float(p1[1]),
                     "two_tc": {"K_fast": float(p2[0]), "tau_fast_s": float(p2[1]),
                                "K_slow": float(p2[2]), "tau_slow_s": float(p2[3])},
                     "dT_after_60s_K_per_kW": float(mean[PRE + 3]),
                     "dT_after_1780s_K_per_kW": float(mean[-1]),
                     "mean_inlet_change_K": Ta_drift}
    print(name, json.dumps(summary[name], indent=1))

if node_fits:
    with open(OUT / "m100_node_fits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(node_fits[0]))
        w.writeheader()
        w.writerows(node_fits)
    arr = {k: np.array([r[k] for r in node_fits], float) for k in node_fits[0] if k not in ("node",)}
    summary["node_fits"] = {"n": len(node_fits),
                            "tau_s_median": float(np.median(arr["tau_s"])),
                            "tau_s_p25_p75": np.percentile(arr["tau_s"], [25, 75]).tolist(),
                            "C_median": float(np.median(arr["C_kJ_per_K"])),
                            "g_a_median": float(np.median(arr["g_a_kW_per_K"])),
                            "rmse60_rc_median": float(np.median(arr["rmse60_rc"])),
                            "rmse60_persist_median": float(np.median(arr["rmse60_persist"])),
                            "rmse300_rc_median": float(np.median(arr["rmse300_rc"])),
                            "rmse300_persist_median": float(np.median(arr["rmse300_persist"])),
                            "share_rc_better_300s": float(np.mean(arr["rmse300_rc"] < arr["rmse300_persist"]))}
    print(json.dumps(summary["node_fits"], indent=1))

# ---------------------------------------------------------------- RC fit on the step windows only
events = sorted(events_up + events_down, key=lambda e: (e.onset, e.rack, int(e.node)))
tr = [e.data for e in events if e.split == "train"]
va = [e for e in events if e.split == "validation"]
manifest = pd.DataFrame([dict(rack=e.rack, node=e.node, onset_utc=e.onset, start_utc=e.start,
                              end_exclusive_utc=e.end_exclusive, split=e.split,
                              delta_power_kW=e.delta_power, bins_with_a_filled_metric=e.filled_bins)
                         for e in events])
manifest.to_csv(OUT / "events.csv", index=False)
if not tr or not va:
    raise ValueError("the calendar split requires at least one event on each side")
fits = {label: fit_rc(tr, horizon=3, fit_offset=offset)
        for label, offset in [("rc", False), ("rc_offset", True)]}
for label, fit in fits.items():
    if not fit.success:
        raise RuntimeError(f"{label} fit failed on training data: {fit.message}")
summary["event_fits"] = {
    label: {"C_kJ_per_K": float(fit.params.C[0]), "g_a_kW_per_K": float(fit.params.g_a[0]),
            "tau_s": float(fit.params.time_constants()[0]), "gain_K_per_kW": float(1 / fit.params.g_a[0]),
            "offset_K": None if fit.offset is None else float(fit.offset[0])}
    for label, fit in fits.items()}


def paired_errors(fit, d, h, future_inputs):
    """Squared errors for the same event, lead and forecast origins."""
    A, B, B_a = fit.params.discretize(d.dt)
    m = d.n - h + 1
    if future_inputs == "observed_trajectory":
        pred, target = rollout(A, B, B_a, d, h, fit.offset)
        y, yhat = target[-1], pred[-1]
    else:
        # The latest completed observation bin supplies T, P and inlet at
        # the origin. Every further input is held at that same bin's value.
        u = d.u[:m]
        ta = d.Ta[:m] if fit.offset is None else d.Ta[:m] + fit.offset
        y, yhat = d.T[h:], d.T[:m]
        for _ in range(h):
            yhat = yhat @ A.T + u @ B.T + ta @ B_a.T
    return ((y - yhat)**2).ravel(), ((y - d.T[:m])**2).ravel()


event_rows = []
for label, fit in fits.items():
    modes = ["observed_trajectory", "held_at_origin"] if label == "rc_offset" else ["observed_trajectory"]
    for mode in modes:
        for h in (3, 15):
            for e in va:
                sq_rc, sq_base = paired_errors(fit, e.data, h, mode)
                event_rows.append(dict(model=label, inputs=mode, horizon_s=int(h * STEP),
                                       rack=e.rack, node=e.node, onset_utc=e.onset,
                                       day=e.onset.strftime("%Y-%m-%d"), origins=len(sq_rc),
                                       rc_sse_K2=sq_rc.sum(), persistence_sse_K2=sq_base.sum()))
scores = pd.DataFrame(event_rows)
scores.to_csv(OUT / "event_scores.csv", index=False)
summary["validation"] = []
for (label, mode, h), group in scores.groupby(["model", "inputs", "horizon_s"], sort=False):
    daily = group.groupby("day")[["origins", "rc_sse_K2", "persistence_sse_K2"]].sum().to_numpy()
    n, sum_rc, sum_pe = daily.sum(axis=0)
    rmse_rc, rmse_pe = np.sqrt(sum_rc / n), np.sqrt(sum_pe / n)
    # A paired cluster bootstrap keeps each day's simultaneous nodes and
    # overlapping forecast origins together. Conditional on this fitted model.
    rng = np.random.default_rng(2026)
    drawn = rng.integers(0, len(daily), size=(4000, len(daily)))
    totals = daily[drawn].sum(axis=1)
    diff = np.sqrt(totals[:, 1] / totals[:, 0]) - np.sqrt(totals[:, 2] / totals[:, 0])
    row = dict(model=label, inputs=mode, horizon_s=int(h), n_events=len(group),
               n_event_days=len(daily), n_paired_origins=int(n), rmse_rc_K=float(rmse_rc),
               rmse_persistence_K=float(rmse_pe), rc_minus_persistence_K=float(rmse_rc - rmse_pe),
               relative_reduction_pct=float(100 * (1 - rmse_rc / rmse_pe)),
               delta_day_bootstrap_95_K=np.percentile(diff, [2.5, 97.5]).tolist())
    summary["validation"].append(row)
    print(row, flush=True)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


summary["settings"] = dict(year_month=YM, interval_s=STEP, cut_utc=cut.isoformat(),
                           embargo_s=STEP*FILL_BINS, pre_bins=PRE, post_bins=POST, plateau_bins=W,
                           min_abs_step_kW=MIN_DP, max_plateau_std_kW=0.08, max_post_deviation_kW=0.25,
                           ffill_limit_bins=FILL_BINS, horizon_fit_steps=3, bootstrap_days_reps=4000,
                           bootstrap_seed=2026, continuous_node_fits_requested=not args.events_only,
                           python=platform.python_version(), scipy=scipy.__version__, pandas=pd.__version__,
                           numpy=np.__version__, pyarrow=pyarrow.__version__,
                           command=[Path(sys.argv[0]).name, *sys.argv[1:]],
                           script_sha256=sha256(Path(__file__)),
                           input_sha256={str(p.relative_to(DATA)): sha256(p) for m in METRICS
                                         for p in sorted(metric_path(DATA, "ipmi_pub", m, YM).glob("*.parquet"))})
summary["event_split_counts"] = manifest["split"].value_counts().to_dict()
summary["event_split_nodes"] = manifest.groupby("split")["node"].nunique().to_dict()
(OUT / "m100_step_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(figsize=(7.2, 4.4))
tm = t / 60
for color, (name, (mean, lo, hi, p1, p2)) in zip(SERIES, curves.items()):
    ax.fill_between(tm, lo, hi, color=color, alpha=0.15, linewidth=0)
    ax.plot(tm, mean, color=color, lw=1.8, label=f"{name}: mean of {summary[name]['n']} steps")
    fit = step2(t, *p2) if np.isfinite(p2).all() else step1(t, *p1)
    ax.plot(tm, fit, color=color, lw=1.0, ls="--")
rc = summary["event_fits"]["rc_offset"]
if rc:
    ax.plot(tm, step1(t, rc["gain_K_per_kW"], rc["tau_s"]), color=SERIES[2], lw=1.6,
            label=f"Training-window RC fit at fixed inlet (tau = {rc['tau_s']:.0f} s)")
ax.axvline(0, color=INK2, lw=0.8)
ax.axvline(1, color=INK2, lw=0.8, ls=":")
ax.text(1.15, 0.35, "60 s", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2)
ax.set_xlabel("minutes after the power step")
ax.set_ylabel("node 'pcie' temperature change per kW (K/kW)")
ax.set_title("Marconi100 nodes: measured thermal step response")
ax.legend(fontsize=8, loc="upper left")
ax.annotate("dashed: two-time-constant fit; band: 25-75 % of steps", (0.99, 0.02),
            xycoords="axes fraction", ha="right", fontsize=8, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "m100_step_response.png", dpi=150)
plt.close(fig)
print(f"figure -> {OUT / 'm100_step_response.png'}")
