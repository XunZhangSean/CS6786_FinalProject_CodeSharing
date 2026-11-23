"""Reproducible 60-s thermal/electrical interface test and 24-h energy audit."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from thermal import default_plant_params, load_model
from .adapter import evaluate_actions, hold_pv_slots
from .battery import Battery, electrical_balance


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fixed_it_paths(s, h):
    """Seeded synthetic fixture in kW, two zones, with persistent common variation."""
    rng = np.random.default_rng(6786)
    common = rng.normal(0, 26, (s, 1, 1))
    local = rng.normal(0, 6, (s, h, 2))
    return np.maximum(0, np.array([515., 460.]) + common + local)


def horizon_demo(model, battery, pv, it, temperature_c=27.0):
    s, h, n = it.shape
    dt = model["dt"]
    # Shared first-half charge/second-half discharge exercises both action modes.
    # Match the terminal state exactly for odd H as well (one idle middle slot).
    power = np.zeros(h)
    power[:h//2] = battery.charge_limit_kw
    if h//2:
        power[-(h//2):] = -battery.charge_limit_kw * battery.eta_charge * battery.eta_discharge
    plant = default_plant_params()
    q = np.broadcast_to(np.array([500., 445.]), (h, n)).copy()
    out = evaluate_actions(
        model, it, pv, dt_s=dt, t0_c=np.full(n, temperature_c), boundary_c=np.full((h, n), 20.),
        cooling_kw=q, cop=3., battery=battery, initial_kwh=250., battery_kw=power,
        zone_limit_kw=plant.q_max, cooling_limit_kw=float(plant.q_max.sum()), terminal_kwh=250.)
    error = out["grid_kw"] + out["used_pv_kw"] - out["load_kw"] - power
    gain_kwh = h * dt / 3600 * battery.charge_limit_kw * battery.eta_charge
    summary = dict(n_scenarios=s, horizon=h, dt_s=dt, cop=3.0, cooling_kw=q[0].tolist(),
                   boundary_c=20., t0_c=temperature_c, q_total_cap_kw=float(plant.q_max.sum()),
                   charge_kw=power.tolist(), grid_min_kw=float(out["grid_kw"].min()),
                   grid_max_kw=float(out["grid_kw"].max()),
                   max_balance_error_kw=float(np.max(np.abs(error))),
                   min_energy_kwh=float(out["energy_kwh"].min()),
                   max_energy_kwh=float(out["energy_kwh"].max()),
                   terminal_energy_kwh=float(out["energy_kwh"][-1]),
                   max_continuous_charge_gain_kwh=gain_kwh,
                   max_continuous_charge_gain_soc_percentage_points=100*gain_kwh/battery.capacity_kwh,
                   temperature_min_c=float(out["temperature_c"].min()),
                   temperature_max_c=float(out["temperature_c"].max()))
    return out, summary


def day_demo(actual_pv, battery, path):
    """Equal-initial/equal-terminal cycle on one day at the actual PV cadence."""
    if actual_pv.shape != (288,):
        raise ValueError("expected one day of 288 consecutive 5-minute PV intervals")
    dt = 300.
    hour = np.arange(288) / 12
    load = np.full(288, 1290.)  # 975 kW IT, 945 kW heat removal, COP 3.
    power = np.zeros(288)
    power[(hour >= 11) & (hour < 13)] = 100.
    power[(hour >= 18) & (hour < 20)] = -100. * battery.eta_charge * battery.eta_discharge
    energy = battery.trajectory(250., power, dt, terminal_kwh=250.)
    grid, pv_used, curtail = electrical_balance(load, actual_pv, power)
    idle, _, _ = electrical_balance(load, actual_pv, np.zeros_like(power))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["elapsed_s","available_pv_kw","signed_battery_ac_kw","energy_start_kwh",
                         "energy_end_kwh","grid_kw","idle_grid_kw","curtailed_pv_kw"])
        writer.writerows(zip(np.arange(288)*dt, actual_pv, power, energy[:-1], energy[1:], grid, idle, curtail))
    return dict(dt_s=dt, facility_load_kw=float(load[0]), min_energy_kwh=float(energy.min()),
                max_energy_kwh=float(energy.max()), terminal_energy_kwh=float(energy[-1]),
                charge_ac_kwh=float(np.maximum(power, 0).sum()*dt/3600),
                discharge_ac_kwh=float(np.maximum(-power, 0).sum()*dt/3600),
                pv_available_kwh=float(actual_pv.sum()*dt/3600),
                scheduled_grid_kwh=float(grid.sum()*dt/3600), idle_grid_kwh=float(idle.sum()*dt/3600),
                extra_grid_kwh=float((grid-idle).sum()*dt/3600),
                max_balance_error_kw=float(np.max(np.abs(grid+pv_used-load-power))),
                simultaneous_charge_discharge_slots=int(np.count_nonzero((power > 0) & (power < 0))))


def inputs(args, model):
    h, dt = model["Tf"], model["dt"]
    if args.synthetic_pv:
        s = 200
        pv = np.broadcast_to(np.linspace(30., 80., s)[:, None], (s, h)).copy()
        solar_day = 90*np.maximum(0, np.sin(np.pi*(np.arange(288)/12-6)/12))
        description = dict(mode="synthetic PV fixture", day="illustrative 24 h")
    else:
        with np.load(args.pv, allow_pickle=False) as ex:
            pv = hold_pv_slots(ex["pv_kw"], float(ex["native_dt_s"]), dt, h)
        with np.load(args.replay, allow_pickle=False) as replay:
            origins = np.asarray(replay["origin_local"]).astype("datetime64[m]")
            if len(origins) < 24 or float(replay["native_dt_s"]) != 300. or (
                    origins[0] != origins[0].astype("datetime64[D]") or
                    np.any(np.diff(origins[:24]) != np.timedelta64(60, "m"))):
                raise ValueError("expected first 24 hourly origins starting at local midnight")
            solar_day = np.asarray(replay["actual_pv_kw"][:24], dtype=float).reshape(-1)
            description = dict(mode="locally generated PV forecast and public simulated PV replay",
                               day=str(origins[0].astype("datetime64[D]")),
                               source_clock="PV source local convention",
                               pv_example_sha256=digest(args.pv), replay_sha256=digest(args.replay))
    if args.team_inputs:
        # Paired IT and PV paths supplied together by the caller on a common grid.
        with np.load(args.team_inputs, allow_pickle=False) as team:
            if not np.isclose(float(team["dt_s"]), dt, rtol=0, atol=1e-9):
                raise ValueError("team input dt_s does not match thermal export")
            it = team["it_kw"]
            pv = team["pv_kw"]
        description["it_and_pv_horizon"] = "external paired trajectories"
        description["team_inputs_sha256"] = digest(args.team_inputs)
    else:
        it = fixed_it_paths(len(pv), h)
        description["it_horizon"] = "synthetic seeded trajectories, paired by row independently of PV"
        description["it_seed"] = 6786
    return pv, it, solar_day, description


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT/"results/verified_thermal/thermal_model_dt10_Tf6.npz")
    p.add_argument("--pv", type=Path, default=ROOT/"results/pv/controller_example.npz")
    p.add_argument("--replay", type=Path, default=ROOT/"results/pv/test_replay.npz")
    p.add_argument("--team-inputs", type=Path, help="optional NPZ of paired it_kw, pv_kw and dt_s")
    p.add_argument("--synthetic-pv", action="store_true", help="explicit alternative for standalone fixture")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out_dir = args.out or ROOT/"results/integration"/("fixture" if args.synthetic_pv else "replay")
    model = load_model(args.model)
    pv, it, solar_day, description = inputs(args, model)
    battery = Battery()
    out, horizon = horizon_demo(model, battery, pv, it)
    out_dir.mkdir(parents=True, exist_ok=True)
    day = day_demo(solar_day, battery, out_dir/"daily_balance.csv")
    summary = dict(inputs=description, model_sha256=digest(args.model),
                   battery_assumptions=asdict(battery), horizon=horizon, day=day)
    np.savez_compressed(out_dir/"horizon_outputs.npz", it_kw=it, pv_kw=pv, **out)
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    (out_dir/"summary.json").write_text(serialized+"\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
