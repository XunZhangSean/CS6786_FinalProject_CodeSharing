"""Run offline validation and export aligned controller inputs."""
import argparse
import csv
import json
import platform
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_source import (ARCHIVE, ARCHIVE_SHA256, LOCAL_ARCHIVE, MEMBERS, SOURCE_PAGE, START,
                          download_source, load_source)
from .model import HORIZON, SLOTS_PER_DAY, ResidualModel, origins_for_days, windows

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "pv"
CAL_START = (datetime(2006, 9, 1) - START).days
TEST_START = (datetime(2006, 11, 1) - START).days
SEED = 6786
N_SAMPLES = 200
CAPACITY_KW = 100.0


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval_metrics(scenarios, targets, previous):
    lo, hi = np.quantile(scenarios, [0.05, 0.95], axis=1)
    coverage = (lo <= targets) & (targets <= hi)
    score = hi - lo + 20 * (np.maximum(lo-targets, 0) + np.maximum(targets-hi, 0))
    realized_ramps = np.diff(targets, axis=-1, prepend=previous[:, None])
    generated_ramps = np.diff(scenarios, axis=-1, prepend=np.broadcast_to(
        previous[:, None, None], scenarios.shape[:2] + (1,)))
    rlo, rhi = np.quantile(generated_ramps, [0.05, 0.95], axis=1)
    return dict(coverage=float(coverage.mean()), width_kw=float((hi-lo).mean()),
                interval_score_kw=float(score.mean()),
                path_coverage=float(coverage.all(axis=1).mean()),
                ramp_coverage=float(((rlo <= realized_ramps) & (realized_ramps <= rhi)).mean()),
                mean_abs_ramp_kw_per_5min=float(np.abs(realized_ramps).mean()),
                ensemble_mean_abs_ramp_kw_per_5min=float(np.abs(generated_ramps).mean()))


def plot_evidence(path, point_scores, interval_rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.5), layout="constrained")
    colors = {"persistence": "#ae632b", "day_ahead": "#687482", "blend": "#166665"}
    names = {"persistence": "Persistence", "day_ahead": "Day-ahead", "blend": "Fitted blend"}
    for model in colors:
        selected = [r for r in point_scores if r["window"] == "10_to_14_local"
                    and r["model"] == model and r["lead_end_min"] != "all"]
        left.plot([r["lead_end_min"] for r in selected], [r["mae_kw"] for r in selected],
                  color=colors[model], lw=2, label=names[model])
    left.set(xlabel="End of target interval (min ahead)", ylabel="Mean absolute error (kW)",
             title="Point forecasts, 10:00–14:00")
    left.legend(frameon=False, fontsize=9)
    cats = ["all_hours", "10_to_14_local"]
    for i, (model, label, color) in enumerate([
            ("clock_only", "Clock only", "#87919e"),
            ("analog", "Clock + power", "#166665")]):
        vals = [next(r["coverage"] for r in interval_rows if r["window"] == cat and
                     r["model"] == model) for cat in cats]
        right.bar(np.arange(2) + i*.33-.165, np.array(vals)*100, width=.30,
                  color=color, label=label)
    right.axhline(90, ls="--", color="#333333", lw=1, label="Nominal 90%")
    right.set(xticks=[0,1], xticklabels=["All hours", "10:00–14:00"],
              ylabel="Target slots covered (%)", title="Central 90% scenario intervals",
              ylim=(0, 102))
    right.legend(loc="lower left", fontsize=8, frameon=False)
    for ax in (left, right):
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Ithaca-area simulated PV, Nov–Dec 2006   |   100 kW nameplate", fontsize=12)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LOCAL_ARCHIVE,
                        help="Local two-file archive to read or create")
    parser.add_argument("--redownload", action="store_true", help="Rebuild the two-file archive from NLR")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.redownload or not args.source.is_file():
        download_source(args.source)
    actual, da = load_source(args.source)
    c = CAL_START*SLOTS_PER_DAY
    t = TEST_START*SLOTS_PER_DAY
    model = ResidualModel.fit(actual[:c], da[:c], actual[c-1], actual[c:t], da[c:t])
    origins = origins_for_days(TEST_START, 365, HORIZON)
    target = windows(actual, origins)*CAPACITY_KW
    known_da = windows(da, origins)
    slots = origins % SLOTS_PER_DAY
    previous = actual[origins-1]
    fixed_rng, clock_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    shape = (len(origins), N_SAMPLES, HORIZON)
    paths, clock_paths = (np.empty(shape, dtype=np.float32) for _ in range(2))
    point = np.empty_like(target)
    for i, slot in enumerate(slots):
        mean, samples = model.forecast(previous[i], known_da[i], slot, fixed_rng, N_SAMPLES)
        _, clock = model.forecast(previous[i], known_da[i], slot, clock_rng, N_SAMPLES,
                                  conditional=False)
        point[i] = mean * CAPACITY_KW
        paths[i] = samples * CAPACITY_KW
        clock_paths[i] = clock * CAPACITY_KW
    prev_kw = previous*CAPACITY_KW
    points = {"persistence": np.broadcast_to(prev_kw[:,None], target.shape),
              "day_ahead": known_da*CAPACITY_KW, "blend": point}
    # Quantize exported scenarios and truth to the same precision before evaluating
    # closed intervals, so an exactly equal source value stays inside a tied bound.
    target = target.astype(np.float32)
    prev_kw = prev_kw.astype(np.float32)
    orig_times = np.array([(START + timedelta(minutes=5*int(k))).isoformat() for k in origins])
    args.output.mkdir(parents=True, exist_ok=True)
    shared = dict(capacity_kw=CAPACITY_KW, native_dt_s=300, issue_stride_s=3600)
    np.savez_compressed(args.output/"test_replay.npz", origin_local=orig_times, pv_kw=paths,
                        point_pv_kw=point.astype(np.float32), actual_pv_kw=target, **shared)
    example = 12  # fixed first test day at noon
    np.savez_compressed(args.output/"controller_example.npz", origin_local=orig_times[example],
                        pv_kw=paths[example], actual_pv_kw=target[example],
                        point_pv_kw=point[example].astype(np.float32), **shared)

    point_scores, interval_rows = [], []
    for label, mask in [("all_hours", np.ones(len(slots), dtype=bool)),
                        ("10_to_14_local", (slots >= 120) & (slots < 168))]:
        for model_name, estimate in points.items():
            err = estimate[mask] - target[mask]
            for lead in ["all", *range(1, HORIZON+1)]:
                arr = err if lead == "all" else err[:, lead-1]
                point_scores.append(dict(window=label, model=model_name,
                    lead_end_min="all" if lead == "all" else 5*lead, n_target_slots=arr.size,
                    mae_kw=float(np.abs(arr).mean()), rmse_kw=float(np.sqrt(np.mean(arr**2)))))
        for model_name, ensemble in [("analog", paths), ("clock_only", clock_paths)]:
            interval_rows.append(dict(window=label, model=model_name, nominal_marginal=0.9,
                n_origins=int(mask.sum()), n_target_slots=int(target[mask].size),
                **interval_metrics(ensemble[mask], target[mask], prev_kw[mask])))
    write_csv(args.output/"point_scores.csv", point_scores)
    write_csv(args.output/"interval_scores.csv", interval_rows)
    plot_evidence(args.output/"pv_validation.png", point_scores, interval_rows)
    summary = dict(source_page=SOURCE_PAGE, archive=ARCHIVE, archive_sha256=ARCHIVE_SHA256,
                   member_sha256=MEMBERS, source_type="NLR simulated DPV", nameplate_source_mw=18,
                   capacity_scenario_kw=CAPACITY_KW, train="2006-01-01 through 2006-08-31",
                   residual_library="2006-09-01 through 2006-10-31",
                   test="2006-11-01 through 2006-12-31",
                   n_test_days=365-TEST_START, n_test_origins=int(len(origins)),
                   test_issuance_minutes=60, target_resolution_minutes=5,
                   n_samples=N_SAMPLES, n_neighbor_days=model.n_neighbors, seed=SEED,
                   fitted_persistence_weights=model.persistence_weights.tolist(),
                   train_always_dark_slots=np.where(model.dark_slots)[0].tolist(),
                   python=platform.python_version(), numpy=np.__version__,
                   matplotlib=matplotlib.__version__)
    (args.output/"run_metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for row in interval_rows:
        print(row)
    print(f"Wrote {len(origins)} hourly forecasts into {args.output}.")


if __name__ == "__main__":
    main()
