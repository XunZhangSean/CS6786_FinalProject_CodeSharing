"""Evaluate common thermal and battery actions on paired IT/PV scenario paths."""
import numpy as np

from .battery import _finite_array, electrical_balance


def hold_pv_slots(slot_kw, native_dt_s, dt_s, horizon, *, elapsed_s=0):
    """Repeat native PV *interval means* as flat controller intervals.

    slot_kw[...,0] is the first forecast interval following issue. elapsed_s is
    the offset from its start to the first requested interval. Crossing a native
    boundary advances to the next slot of this same forecast vintage.
    """
    pv = _finite_array(slot_kw, "slot_kw")
    if pv.ndim < 1 or np.any(pv < 0) or not (
            np.isfinite(dt_s) and np.isfinite(native_dt_s) and np.isfinite(elapsed_s)
            and dt_s > 0 and native_dt_s > 0 and elapsed_s >= 0):
        raise ValueError("invalid PV intervals or grid")
    ratio, offset = native_dt_s / dt_s, elapsed_s / dt_s
    if (not isinstance(horizon, (int, np.integer)) or horizon < 1
            or not np.isclose(ratio, round(ratio), rtol=0, atol=1e-9)
            or round(ratio) < 1 or not np.isclose(offset, round(offset), rtol=0, atol=1e-9)):
        raise ValueError("require an integer horizon and aligned, nested PV/control intervals")
    slots = (round(offset) + np.arange(horizon)) // round(ratio)
    if slots[-1] >= pv.shape[-1]:
        raise ValueError("requested grid extends past PV forecast support")
    return pv[..., slots]


def evaluate_actions(model, it_kw, pv_kw, *, dt_s, t0_c, boundary_c, cooling_kw,
                     cop, battery, initial_kwh, battery_kw, zone_limit_kw,
                     cooling_limit_kw, terminal_kwh=None):
    """Evaluate a fixed schedule. Shapes follow integration/README.md."""
    it = _finite_array(it_kw, "it_kw")
    pv = _finite_array(pv_kw, "pv_kw")
    t0 = _finite_array(t0_c, "t0_c")
    ta = _finite_array(boundary_c, "boundary_c")
    q = _finite_array(cooling_kw, "cooling_kw")
    limits = _finite_array(zone_limit_kw, "zone_limit_kw")
    h, n = model["Tf"], model["A"].shape[0]
    if not np.isclose(dt_s, model["dt"], rtol=0, atol=1e-9):
        raise ValueError("forecast dt_s differs from the thermal model")
    if it.ndim != 3 or it.shape[1:] != (h, n) or not it.shape[0]:
        raise ValueError(f"it_kw must have shape (S,{h},{n})")
    if pv.shape != it.shape[:2] or t0.shape != (n,) or ta.shape != (h, n) or q.shape != (h, n):
        raise ValueError("incompatible PV, initial temperature, boundary or cooling shape")
    if np.any(it < 0) or np.any(pv < 0) or not np.isfinite(cop) or cop <= 0:
        raise ValueError("expected nonnegative power and positive COP")
    if (limits.shape != (n,) or not np.isfinite(cooling_limit_kw) or cooling_limit_kw < 0
            or np.any(q < 0) or np.any(q > limits) or np.any(q.sum(axis=1) > cooling_limit_kw)):
        raise ValueError("infeasible planned cooling")
    if np.shape(battery_kw) != (h,):
        raise ValueError("battery actions must be a shared (H,) schedule")

    s = it.shape[0]
    boundary_term = model["Gamma_a"] @ (ta + model["Ta_offset"]).ravel()
    temperature = ((it - q).reshape(s, h*n) @ model["Psi"].T
                   + model["Phi"] @ t0 + boundary_term).reshape(s, h, n)
    energy = battery.trajectory(initial_kwh, battery_kw, dt_s, terminal_kwh=terminal_kwh)
    load = it.sum(axis=2) + q.sum(axis=1) / cop
    grid, used, curtailed = electrical_balance(load, pv, battery_kw)
    return dict(temperature_c=temperature, energy_kwh=energy, load_kw=load,
                grid_kw=grid, used_pv_kw=used, curtailed_pv_kw=curtailed)
