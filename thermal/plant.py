"""Reference plant: a finer and richer thermal simulator that plays the "real" data hall.

Each zone has an air node T_i and a thermal-mass node M_i (servers, racks, floor):

    C_i    dT_i/dt = P_i - q_i + g_ia (T^a - T_i) + g_im (M_i - T_i) + sum_j g_ij (T_j - T_i)
    C_m,i  dM_i/dt = g_im (T_i - M_i)

and, optionally, a first-order lag between commanded and delivered cooling:

    tau_q  dq_i/dt = q_cmd,i - q_i

The plant runs at a fine step (default 1 s). The controller's two-zone model has no
mass node and no lag, so it is deliberately simpler than this plant: that gap is the
model mismatch we want to test. With g_am = 0 and tau_q = 0 the plant reduces exactly
to the two-zone model, which is used to check the fitting code.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .rc_model import RCParams, laplacian, zoh


@dataclass
class PlantParams:
    """Parameters of the reference plant (units: kJ/K, kW/K, s, kW, K)."""

    C_air: np.ndarray            # (N,) heat capacity of air + fast-coupled parts
    C_mass: np.ndarray           # (N,) heat capacity of the slow thermal mass
    g_a: np.ndarray              # (N,) air <-> ambient (envelope)
    g_am: np.ndarray             # (N,) air <-> thermal mass
    G: np.ndarray                # (N, N) air <-> air between zones, symmetric, zero diagonal
    tau_q: float = 0.0           # cooling actuator time constant; 0 = no lag
    q_max: Optional[np.ndarray] = None  # (N,) max heat removal; None = unlimited
    meas_std: float = 0.05       # temperature sensor noise, K
    proc_std: float = 0.0        # random disturbance on air temperatures, K per sqrt(s)

    def __post_init__(self):
        for name in ("C_air", "C_mass", "g_a", "g_am"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=float).ravel())
        self.G = np.asarray(self.G, dtype=float)
        N = self.C_air.size
        self.q_max = (np.full(N, np.inf) if self.q_max is None
                      else np.broadcast_to(np.asarray(self.q_max, dtype=float), (N,)).copy())
        for name in ("C_mass", "g_a", "g_am"):
            if getattr(self, name).shape != (N,):
                raise ValueError(f"{name} must have shape ({N},)")
        if self.G.shape != (N, N) or not np.allclose(self.G, self.G.T) or np.any(np.diag(self.G) != 0):
            raise ValueError("G must be (N, N), symmetric, with a zero diagonal")
        if np.any(self.C_air <= 0) or np.any(self.C_mass <= 0) or self.tau_q < 0:
            raise ValueError("heat capacities must be positive and tau_q non-negative")

    @property
    def N(self) -> int:
        return self.C_air.size

    def air_only(self) -> RCParams:
        """Two-zone model that ignores the mass node (exact when g_am = 0, tau_q = 0)."""
        return RCParams(self.C_air, self.g_a, self.G)

    def lumped(self) -> RCParams:
        """Two-zone model that lumps air and mass together (slow-time-scale limit)."""
        return RCParams(self.C_air + self.C_mass, self.g_a, self.G)


def default_plant_params() -> PlantParams:
    """Placeholder two-zone AI hall (about 1 MW IT in total).

    Rough physical reasoning, to be replaced by values fitted on Marconi100:
      C_air  ~ air (rho*cp*V, V ~ 1500 m^3 per zone) plus fast-coupled parts
      C_mass ~ servers, racks and floor (tens of tonnes, cp ~ 0.5 kJ/(kg K))
      g_am   ~ convective h*A between air and equipment
    """
    return PlantParams(
        C_air=[3000.0, 2500.0],
        C_mass=[30000.0, 25000.0],
        g_a=[1.0, 0.8],
        g_am=[60.0, 50.0],
        G=[[0.0, 5.0], [5.0, 0.0]],
        tau_q=20.0,
        q_max=[700.0, 600.0],
        meas_std=0.05,
        proc_std=0.0,
    )


def perturb_params(p: PlantParams, rel_std: float = 0.2, seed=None) -> PlantParams:
    """Multiply every physical parameter by an independent log-normal factor.

    Use it to build "wrong" plants for model-mismatch tests.
    """
    rng = np.random.default_rng(seed)

    def f(x):
        x = np.asarray(x, dtype=float)
        return x * np.exp(rel_std * rng.standard_normal(x.shape))

    iu = np.triu_indices(p.N, 1)
    G = np.zeros_like(p.G)
    G[iu] = f(p.G[iu])
    return replace(p, C_air=f(p.C_air), C_mass=f(p.C_mass), g_a=f(p.g_a),
                   g_am=f(p.g_am), G=G + G.T, tau_q=float(f(p.tau_q)))


class ReferencePlant:
    """Fine-step simulator of the plant.

    Typical closed-loop use (one controller step of dt_ctrl seconds):
        plant = ReferencePlant(default_plant_params(), dt=1.0, seed=0)
        y = plant.reset(T0=27.0)
        y, info = plant.step(P_it, q_cmd, T_amb, duration=dt_ctrl)

    P_it  : (N,) held over the step, or (n_sub, N) at the plant step (n_sub = duration/dt)
    q_cmd : (N,) commanded heat removal, held over the step, clipped to [0, q_max]
    T_amb : scalar or (N,) held over the step, or (n_sub, N)
    y     : measured air temperatures at the end of the step (with sensor noise)
    """

    def __init__(self, params: PlantParams, dt: float = 1.0, seed=None):
        self.params = params
        self.dt = float(dt)
        self.N = params.N
        self.rng = np.random.default_rng(seed)
        self._build()
        self.reset()

    def _build(self):
        p, N = self.params, self.N
        self._lag = p.tau_q > 0
        nx = 3 * N if self._lag else 2 * N
        Ac = np.zeros((nx, nx))
        Bc = np.zeros((nx, 3 * N))  # input w = [P (N), q_cmd (N), T^a (N)]
        T, M = slice(0, N), slice(N, 2 * N)
        Ca, Cm = p.C_air, p.C_mass
        Ac[T, T] = -(np.diag(p.g_a + p.g_am) + laplacian(p.G)) / Ca[:, None]
        Ac[T, M] = np.diag(p.g_am / Ca)
        Ac[M, T] = np.diag(p.g_am / Cm)
        Ac[M, M] = -np.diag(p.g_am / Cm)
        Bc[T, :N] = np.diag(1.0 / Ca)
        Bc[T, 2 * N:] = np.diag(p.g_a / Ca)
        if self._lag:
            Q = slice(2 * N, 3 * N)
            Ac[T, Q] = -np.diag(1.0 / Ca)
            Ac[Q, Q] = -np.eye(N) / p.tau_q
            Bc[Q, N:2 * N] = np.eye(N) / p.tau_q
        else:
            Bc[T, N:2 * N] = -np.diag(1.0 / Ca)
        self._Ad, self._Bd = zoh(Ac, Bc, self.dt)

    # ----- state -----
    @property
    def T(self) -> np.ndarray:
        """True air temperatures (N,)."""
        return self.x[:self.N].copy()

    @property
    def M(self) -> np.ndarray:
        """True thermal-mass temperatures (N,)."""
        return self.x[self.N:2 * self.N].copy()

    @property
    def q_act(self) -> np.ndarray:
        """Heat removal currently delivered (N,)."""
        return self.x[2 * self.N:].copy() if self._lag else self._q_last.copy()

    def reset(self, T0=27.0, M0=None, q0=None) -> np.ndarray:
        N = self.N
        T0 = np.broadcast_to(np.asarray(T0, dtype=float), (N,))
        M0 = T0 if M0 is None else np.broadcast_to(np.asarray(M0, dtype=float), (N,))
        q0 = np.zeros(N) if q0 is None else np.broadcast_to(np.asarray(q0, dtype=float), (N,))
        parts = [T0, M0, q0] if self._lag else [T0, M0]
        self.x = np.concatenate(parts).astype(float)
        self._q_last = q0.copy()
        self.t = 0.0
        return self.measure()

    def measure(self) -> np.ndarray:
        return self.T + self.params.meas_std * self.rng.standard_normal(self.N)

    def _per_substep(self, v, n_sub: int, name: str) -> np.ndarray:
        v = np.asarray(v, dtype=float)
        if v.ndim == 0 or v.shape == (self.N,):
            return np.broadcast_to(v, (n_sub, self.N))
        if v.shape == (n_sub, self.N):
            return v
        raise ValueError(f"{name} must be scalar, ({self.N},) or ({n_sub}, {self.N}); got {v.shape}")

    def step(self, P_it, q_cmd, T_amb, duration: float):
        """Advance the plant by `duration` seconds; return (measured T, info dict)."""
        n_sub = int(round(duration / self.dt))
        if n_sub < 1 or not np.isclose(n_sub * self.dt, duration):
            raise ValueError("duration must be a positive multiple of the plant step dt")
        N, p = self.N, self.params
        P = self._per_substep(P_it, n_sub, "P_it")
        Ta = self._per_substep(T_amb, n_sub, "T_amb")
        q_cmd = np.clip(np.broadcast_to(np.asarray(q_cmd, dtype=float), (N,)), 0.0, p.q_max)
        sd = p.proc_std * np.sqrt(self.dt)
        # Exact interval mean of the lagged actuator for a constant command.
        # This is the heat delivered during the interval, used in electrical metering.
        q_mean = q_cmd.copy()
        if self._lag:
            weight = -np.expm1(-duration / p.tau_q) * p.tau_q / duration
            q_mean += (self.q_act - q_cmd) * weight
        for s in range(n_sub):
            w = np.concatenate([P[s], q_cmd, Ta[s]])
            self.x = self._Ad @ self.x + self._Bd @ w
            if sd > 0:
                self.x[:N] += sd * self.rng.standard_normal(N)
        self._q_last = q_cmd.copy()
        self.t += n_sub * self.dt
        info = {
            "t": self.t,
            "T_true": self.T,
            "M": self.M,
            "q_cmd": q_cmd.copy(),
            "q_act_mean": q_mean,
            "P_mean": P.mean(axis=0),
            "Ta_mean": Ta.mean(axis=0),
        }
        return self.measure(), info
