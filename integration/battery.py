"""AC-side battery power, stored energy, and non-exporting facility balance."""
from dataclasses import dataclass

import numpy as np


def _finite_array(values, name):
    a = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float = 500.0
    min_soc: float = 0.10
    max_soc: float = 0.90
    charge_limit_kw: float = 100.0
    discharge_limit_kw: float = 100.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95

    def __post_init__(self):
        _finite_array(list(vars(self).values()), "battery parameters")
        if self.capacity_kwh <= 0 or not 0 <= self.min_soc < self.max_soc <= 1:
            raise ValueError("invalid capacity or SOC bounds")
        if min(self.charge_limit_kw, self.discharge_limit_kw) < 0:
            raise ValueError("negative power limit")
        if not (0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1):
            raise ValueError("efficiencies must be in (0, 1]")

    def trajectory(self, initial_kwh, signed_ac_kw, dt_s, *, terminal_kwh=None):
        """Replay a shared schedule, positive AC power = charge. Return E[0:H+1]."""
        p = _finite_array(signed_ac_kw, "signed_ac_kw")
        if p.ndim != 1 or not p.size:
            raise ValueError("signed_ac_kw must be a nonempty 1-D schedule")
        if not np.isfinite(dt_s) or dt_s <= 0 or not np.isfinite(initial_kwh):
            raise ValueError("invalid dt_s or initial energy")
        if np.any(p > self.charge_limit_kw) or np.any(-p > self.discharge_limit_kw):
            raise ValueError("AC charge or discharge power exceeds its limit")
        dc_kw = self.eta_charge * np.maximum(p, 0) - np.maximum(-p, 0) / self.eta_discharge
        energy = initial_kwh + np.r_[0.0, np.cumsum(dc_kw * (dt_s / 3600))]
        tolerance = 1e-9 * max(1.0, self.capacity_kwh)
        if (energy.min() < self.min_soc * self.capacity_kwh - tolerance or
                energy.max() > self.max_soc * self.capacity_kwh + tolerance):
            raise ValueError("schedule violates stored energy limits")
        if terminal_kwh is not None and (
                not np.isfinite(terminal_kwh) or abs(energy[-1] - terminal_kwh) > tolerance):
            raise ValueError("terminal energy target missed")
        return energy


def electrical_balance(load_kw, available_pv_kw, signed_ac_kw):
    """Use as much PV as possible after applying a shared signed battery schedule.

    load and PV have identical shape (..., H). The schedule has shape (H,).
    Electric load includes IT and cooling. Returns scenario-wise import, PV use
    and curtailment in kW. Export is prohibited, grid charging is permitted.
    """
    load = _finite_array(load_kw, "load_kw")
    pv = _finite_array(available_pv_kw, "available_pv_kw")
    power = _finite_array(signed_ac_kw, "signed_ac_kw")
    if load.ndim < 1 or pv.shape != load.shape or power.shape != (load.shape[-1],):
        raise ValueError("load and PV shapes must match, with a shared (H,) schedule")
    if np.any(load < 0) or np.any(pv < 0):
        raise ValueError("electric load and available PV must be nonnegative")
    required = load + power
    if np.any(required < 0):
        raise ValueError("battery discharge would export power even with all PV curtailed")
    pv_used = np.minimum(required, pv)
    return required - pv_used, pv_used, pv - pv_used
