"""Forecast the M100 rack PCIe proxy from completed 20 s bins.

Use the first adjacent pair in each physical row. Training alone fixes node membership.
Pool squared errors over both racks and forecast origins. Compare input information
sets on the same origins. UTC days form the blocks for paired bootstrap intervals.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from thermal import ThermalData, fit_rc
from thermal.m100 import rack_zone_series

STEP = 20
HORIZONS = (3, 15)
PAIRS = ((0, 1), (18, 19), (33, 34))
METHODS = ("persistence", "RC_current_inputs", "RC_realized_inputs")


def blocks(frames):
    """Yield continuous blocks wholly within one UTC day and one partition."""
    frame = pd.concat(frames, axis=1, join="inner").dropna()
    day = frame.index.normalize()
    boundary = (frame.index.to_series().diff() != pd.Timedelta(seconds=STEP)) | (day != np.roll(day, 1))
    for _, chunk in frame.groupby(boundary.cumsum()):
        if len(chunk) > max(HORIZONS):
            yield chunk


def inputs(chunk):
    # Each observation is a bin mean. The state is timestamped at its right edge.
    # Input from the NEXT complete bin drives the offline transition.
    return ThermalData(T=chunk["T"].values, P=chunk["P_kW"].values[1:],
                       Ta=chunk["Ta"].values[1:], dt=STEP)


def score(chunk, fit):
    d = inputs(chunk)
    A, B, Ba = fit.params.discretize(STEP)
    m = len(chunk) - max(HORIZONS)
    current = d.T[:m]
    last_p = chunk["P_kW"].values[:m]
    last_ta = chunk["Ta"].values[:m] + fit.offset
    held, oracle = current.copy(), current.copy()
    rows = []
    for j in range(max(HORIZONS)):
        held = held @ A.T + last_p @ B.T + last_ta @ Ba.T
        oracle = oracle @ A.T + d.P[j:j+m] @ B.T + (d.Ta[j:j+m] + fit.offset) @ Ba.T
        if j + 1 in HORIZONS:
            target = d.T[j+1:j+1+m]
            row = {"day": str(chunk.index[0].date()), "seconds": (j+1)*STEP, "origin_zone_count": target.size}
            row.update({name: float(np.square(pred - target).sum())
                        for name, pred in zip(METHODS, (current, held, oracle))})
            rows.append(row)
    return rows


def summarize(daily):
    rows = []
    for (pair, horizon), days in daily.groupby(["racks", "seconds"]):
        sums = days[list(METHODS)].to_numpy()
        counts = days["origin_zone_count"].to_numpy()
        point = np.sqrt(sums.sum(axis=0) / counts.sum())
        chosen = np.random.default_rng(20261122).integers(len(days), size=(4000, len(days)))
        boot = np.sqrt(sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)[:, None])
        for k, name in enumerate(METHODS):
            lo, hi = np.quantile(boot[:, k] - boot[:, 0], [0.025, 0.975])
            rows.append({"racks": pair, "horizon_s": horizon, "method": name, "rmse_K": point[k],
                         "rmse_minus_persistence_K": point[k] - point[0], "day_boot_lo_K": lo,
                         "day_boot_hi_K": hi, "days": len(days), "zone_origins": counts.sum()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/verified_racks")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start, cut, stop = pd.to_datetime(["2021-04-01", "2021-04-22", "2021-05-01"], utc=True)
    meta = {"train_start": str(start), "cut": str(cut), "stop": str(stop), "step_s": STEP,
            "minimum_node_train_power_coverage": 0.9, "max_forward_fill_bins": 2, "fits": []}
    records = []
    for pair in PAIRS:
        frames = [rack_zone_series(args.data, "21-04", r, step=STEP, start=start, end=stop,
                                   coverage_end=cut) for r in pair]
        print(pair, [len(f.attrs["nodes"]) for f in frames], flush=True)
        # Left labels identify the bin, a completed observation becomes available at the right edge.
        # Blocks spanning midnight or the cutoff are discarded at the boundary.
        train = [f.loc[f.index < cut].shift(freq=pd.Timedelta(seconds=STEP)) for f in frames]
        test = [f.loc[f.index >= cut].shift(freq=pd.Timedelta(seconds=STEP)) for f in frames]
        sessions = [inputs(c) for c in blocks(train)]
        if not sessions:
            meta["fits"].append({"racks": pair, "status": "insufficient training data"})
            continue
        fit = fit_rc(sessions, horizon=3, fit_offset=True)
        name = "-".join(str(i) for i in pair)
        row_count = len(records)
        for c in blocks(test):
            records.extend(dict(racks=name, **r) for r in score(c, fit))
        meta["fits"].append({"racks": pair, "nodes": [f.attrs["nodes"] for f in frames],
                             "train_transitions": sum(d.n for d in sessions),
                             "test_contiguous_blocks": (len(records)-row_count)//len(HORIZONS),
                             "parameters": fit.params.as_dict(), "offset_K": fit.offset.tolist()})
    if not records:
        raise RuntimeError("No eligible test-day blocks")
    daily = pd.DataFrame(records).groupby(["racks", "seconds", "day"], as_index=False).sum(numeric_only=True)
    daily.to_csv(args.out / "daily_sse.csv", index=False)
    table = summarize(daily)
    table.to_csv(args.out / "rack_rmse.csv", index=False)
    (args.out / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

