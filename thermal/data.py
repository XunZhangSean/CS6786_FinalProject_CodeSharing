"""Container for identification data sampled at the control step dt."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .rc_model import as_zone_array


@dataclass
class ThermalData:
    """One contiguous stretch of data (no gaps) at a fixed step dt.

    T  : (n+1, N) measured zone temperatures at t_0, ..., t_n, degC
    P  : (n, N)   IT power averaged over [t_k, t_{k+1}), kW
    q  : (n, N)   heat removal averaged over the same interval, kW
                  (None -> zeros, e.g. Marconi100 where cooling is folded into g_a and T^a)
    Ta : (n,) or (n, N) boundary temperature over the interval, degC
    dt : step in seconds

    For data with gaps, cut it into several ThermalData objects and pass a list
    to the fitting functions.
    """

    T: np.ndarray
    P: np.ndarray
    Ta: np.ndarray
    dt: float
    q: Optional[np.ndarray] = None

    def __post_init__(self):
        self.T = np.asarray(self.T, dtype=float)
        self.P = np.asarray(self.P, dtype=float)
        if self.T.ndim == 1:  # single zone given as 1-D series
            self.T = self.T[:, None]
        if self.P.ndim == 1:
            self.P = self.P[:, None]
        n, N = self.P.shape
        if self.T.shape != (n + 1, N):
            raise ValueError(f"T has shape {self.T.shape}, expected ({n + 1}, {N})")
        self.q = (np.zeros((n, N)) if self.q is None
                  else np.asarray(self.q, dtype=float).reshape(n, N))
        self.Ta = as_zone_array(self.Ta, n, N)
        self.dt = float(self.dt)
        for name in ("T", "P", "q", "Ta"):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} contains NaN or inf; split the data at gaps")

    @property
    def n(self) -> int:
        return self.P.shape[0]

    @property
    def N(self) -> int:
        return self.P.shape[1]

    @property
    def u(self) -> np.ndarray:
        """Net heat input P - q, kW."""
        return self.P - self.q

    def segment(self, start: int, stop: int) -> "ThermalData":
        """Steps start..stop-1 (temperatures start..stop)."""
        return ThermalData(T=self.T[start:stop + 1], P=self.P[start:stop],
                           q=self.q[start:stop], Ta=self.Ta[start:stop], dt=self.dt)

    def with_cooling_lag(self, tau: float, q0=None) -> "ThermalData":
        """Copy whose q is the interval average of a first-order lag of the recorded q.

        Use it when the recorded q is the *commanded* cooling and the delivered cooling
        follows it with time constant tau [s]. tau <= 0 returns an unchanged copy.
        q0 is the delivered cooling at the start (default: the first command).
        """
        if tau <= 0:
            return self.segment(0, self.n)
        a = np.exp(-self.dt / tau)
        r = tau / self.dt * (1.0 - a)  # weight of the starting value in the interval average
        s = self.q[0].copy() if q0 is None else np.broadcast_to(np.asarray(q0, float), (self.N,)).copy()
        q_avg = np.empty_like(self.q)
        for k in range(self.n):
            c = self.q[k]
            q_avg[k] = c + (s - c) * r
            s = c + (s - c) * a
        return ThermalData(T=self.T, P=self.P, q=q_avg, Ta=self.Ta, dt=self.dt)

    def split(self, frac: float = 0.7):
        """First `frac` of the steps for training, the rest for validation."""
        m = int(round(self.n * frac))
        return self.segment(0, m), self.segment(m, self.n)


def as_list(data) -> list:
    """Accept one ThermalData or a list of them; check that dt and N agree."""
    items = [data] if isinstance(data, ThermalData) else list(data)
    if not items:
        raise ValueError("no data given")
    dt, N = items[0].dt, items[0].N
    for d in items:
        if not np.isclose(d.dt, dt) or d.N != N:
            raise ValueError("all data segments must share dt and the number of zones")
    return items
