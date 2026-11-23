"""Load Marconi100 (M100 ExaData) IPMI data into ThermalData for the two-zone fit.

Zone = one rack (20 nodes; rack r holds nodes 20r .. 20r+19).
    T_i  : mean over the rack's nodes of the IPMI 'pcie' temperature (rear of the node,
           used as a proxy for exhaust air temperature), degC
    P_i  : sum of 'total_power' over the rack's nodes, kW
    Ta_i : mean of 'ambient' (node inlet air temperature), degC
    q_i  : 0 (not measured per rack; the cooling air is the g_a (Ta - T) term)
IPMI samples every ~20 s per node; samples are averaged into fixed bins of `step` s.

Needs pandas and pyarrow (only this module does).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import ThermalData

NODES_PER_RACK = 20


def rack_nodes(rack: int) -> list:
    return [str(n) for n in range(NODES_PER_RACK * rack, NODES_PER_RACK * (rack + 1))]


def metric_path(root, plugin: str, metric: str, year_month: str) -> Path:
    return Path(root) / f"year_month={year_month}" / f"plugin={plugin}" / f"metric={metric}"


def read_metric(root, plugin, metric, year_month, nodes=None,
                columns=("timestamp", "value", "node")):
    """Read one metric (optionally only some nodes) into a pandas DataFrame."""
    import pandas as pd
    import pyarrow.parquet as pq
    filters = [("node", "in", list(nodes))] if nodes is not None else None
    tab = pq.read_table(metric_path(root, plugin, metric, year_month),
                        columns=list(columns), filters=filters)
    df = tab.to_pandas()
    if "node" in df:
        df["node"] = df["node"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def node_stats(root, plugin, metric, year_month, batch_size=5_000_000):
    """Count, mean and std of a metric per node, streaming over the parquet file(s)."""
    import pandas as pd
    import pyarrow.parquet as pq
    acc = None
    for f in sorted(metric_path(root, plugin, metric, year_month).glob("*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(columns=["node", "value"], batch_size=batch_size):
            d = b.to_pandas()
            d["node"] = d["node"].astype(str)
            v = pd.to_numeric(d["value"], errors="coerce")
            g = pd.DataFrame({"node": d["node"], "v": v, "v2": v * v}).groupby("node").agg(
                n=("v", "count"), s=("v", "sum"), s2=("v2", "sum"))
            acc = g if acc is None else acc.add(g, fill_value=0)
    acc["mean"] = acc["s"] / acc["n"]
    acc["std"] = np.sqrt(np.maximum(acc["s2"] / acc["n"] - acc["mean"] ** 2, 0))
    return acc[["n", "mean", "std"]]


def to_grid(df, step: float, start, end):
    """Average each node's samples into bins of `step` s -> DataFrame (bins x nodes)."""
    import pandas as pd
    b = df["timestamp"].dt.floor(f"{int(step)}s")
    g = df.groupby([b, "node"])["value"].mean().unstack("node")
    idx = pd.date_range(start, end, freq=f"{int(step)}s", inclusive="left")
    return g.reindex(idx)


def rack_zone_series(root, year_month, rack, step=20.0, start=None, end=None,
                     min_node_cover=0.9, ffill_bins=2, temp_metric="pcie", coverage_end=None):
    """Per-bin T, P (kW) and Ta of one rack, as a DataFrame with NaN where data are missing.

    Nodes with less than `min_node_cover` of bins in the month are dropped (they are
    probably down); the rack zone is then the remaining nodes. A bin is valid only if
    every kept node has power and at least half have temperatures (after a short
    forward fill of `ffill_bins` bins).
    """
    import pandas as pd
    nodes = rack_nodes(rack)
    raw = {m: read_metric(root, "ipmi_pub", m, year_month, nodes)
           for m in ("total_power", temp_metric, "ambient")}
    t0 = start or min(d["timestamp"].min() for d in raw.values()).floor("D")
    t1 = end or max(d["timestamp"].max() for d in raw.values()).ceil("D")
    grids = {m: to_grid(d, step, t0, t1).ffill(limit=ffill_bins) for m, d in raw.items()}
    power_grid = grids["total_power"]
    coverage_grid = power_grid if coverage_end is None else power_grid.loc[power_grid.index < coverage_end]
    cover = coverage_grid.notna().mean()
    keep = sorted(cover[cover >= min_node_cover].index, key=int)
    P = grids["total_power"].reindex(columns=keep)
    T = grids[temp_metric].reindex(columns=keep)
    Ta = grids["ambient"].reindex(columns=keep)
    half = max(1, (len(keep) + 1) // 2)
    out = pd.DataFrame({
        "P_kW": P.sum(axis=1, min_count=len(keep)) / 1000.0,
        "T": T.mean(axis=1).where(T.notna().sum(axis=1) >= half),
        "Ta": Ta.mean(axis=1).where(Ta.notna().sum(axis=1) >= half),
    })
    out.attrs.update(rack=rack, nodes=keep, step=step)
    return out


def segments_from_frames(frames, step: float, min_steps: int = 180):
    """Cut aligned per-zone frames (each with T, P_kW, Ta) into gap-free ThermalData pieces.

    Returns a list of (ThermalData, start timestamp) for runs of at least min_steps steps.
    """
    T = np.column_stack([f["T"].to_numpy() for f in frames])
    P = np.column_stack([f["P_kW"].to_numpy() for f in frames])
    Ta = np.column_stack([f["Ta"].to_numpy() for f in frames])
    ok = np.isfinite(T).all(1) & np.isfinite(P).all(1) & np.isfinite(Ta).all(1)
    idx = frames[0].index
    out, k, n = [], 0, len(ok)
    while k < n:
        if not ok[k]:
            k += 1
            continue
        j = k
        while j < n and ok[j]:
            j += 1
        if j - k - 1 >= min_steps:  # bins k..j-1 -> temperatures k..j-1, inputs k..j-2
            out.append((ThermalData(T=T[k:j], P=P[k:j - 1], Ta=Ta[k:j - 1], dt=step), idx[k]))
        k = j
    return out
