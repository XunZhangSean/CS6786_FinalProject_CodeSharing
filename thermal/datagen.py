"""Excitation signals and identification data generated with the reference plant."""
from __future__ import annotations

import numpy as np

from .data import ThermalData
from .plant import ReferencePlant


def random_levels(n: int, low, high, hold, rng, quantum: int = 1) -> np.ndarray:
    """Piecewise-constant random signal with shape (n, N); zones switch independently.

    low, high : (N,) range of the levels for each zone
    hold      : (min, max) hold time in samples; rounded to multiples of `quantum`,
                so with quantum = samples-per-control-step the switches line up
                with control instants
    """
    low = np.atleast_1d(np.asarray(low, dtype=float))
    high = np.broadcast_to(np.asarray(high, dtype=float), low.shape)
    qmin = max(1, int(round(hold[0] / quantum)))
    qmax = max(qmin, int(round(hold[1] / quantum)))
    out = np.empty((n, low.size))
    for i in range(low.size):
        k = 0
        while k < n:
            h = quantum * int(rng.integers(qmin, qmax + 1))
            out[k:k + h, i] = rng.uniform(low[i], high[i])
            k += h
    return out


def ambient_profile(n: int, dt: float, mean: float = 22.0, amp: float = 6.0,
                    peak_hour: float = 15.0, start_hour: float = 0.0) -> np.ndarray:
    """Daily cosine of outdoor temperature, one value per step, shape (n,)."""
    hours = start_hour + np.arange(n) * dt / 3600.0
    return mean + amp * np.cos(2 * np.pi * (hours - peak_hour) / 24.0)


def generate_id_data(plant: ReferencePlant, hours: float = 24.0, dt_ctrl: float = 10.0,
                     T_ref=27.0, kp: float = 20.0, dither: float = 60.0,
                     dither_hold_s=(30.0, 300.0), it_low=None, it_high=None,
                     it_hold_s=(20.0, 600.0), it_jitter: float = 0.0,
                     align_inputs: bool = False, Ta_mean: float = 22.0, Ta_amp: float = 6.0,
                     T0=None, seed: int = 0):
    """Run the plant in closed loop and return identification data at dt_ctrl.

    Cooling policy (only meant to excite the dynamics, not to be a good controller):
        q_cmd = P(t_k) + kp * (T_meas - T_ref) + dither_k
    IT power is random and piecewise constant at the plant step, plus optional white
    jitter (a fraction of the level). With align_inputs=True IT power only switches at
    control instants and has no jitter, so a two-zone plant gives data that the discrete
    two-zone model fits exactly (used to check the fitting code).

    Returns
        data : ThermalData at dt_ctrl, with q = commanded cooling (what a controller knows)
        log  : dict with the fine-step IT power, true air and mass temperatures, delivered q
    """
    rng = np.random.default_rng(seed)
    N = plant.N
    n_sub = int(round(dt_ctrl / plant.dt))
    if not np.isclose(n_sub * plant.dt, dt_ctrl):
        raise ValueError("dt_ctrl must be a multiple of the plant step")
    n = int(round(hours * 3600.0 / dt_ctrl))
    it_low = np.full(N, 100.0) if it_low is None else np.broadcast_to(it_low, (N,))
    it_high = np.full(N, 450.0) if it_high is None else np.broadcast_to(it_high, (N,))
    T_ref = np.broadcast_to(np.asarray(T_ref, dtype=float), (N,))

    quantum = n_sub if align_inputs else 1
    hold = (it_hold_s[0] / plant.dt, it_hold_s[1] / plant.dt)
    P = random_levels(n * n_sub, it_low, it_high, hold, rng, quantum)
    if it_jitter > 0 and not align_inputs:
        P = np.maximum(P * (1.0 + it_jitter * rng.standard_normal(P.shape)), 0.0)
    d = random_levels(n, -dither * np.ones(N), dither * np.ones(N),
                      (dither_hold_s[0] / dt_ctrl, dither_hold_s[1] / dt_ctrl), rng)
    Ta = ambient_profile(n, dt_ctrl, Ta_mean, Ta_amp)

    y = plant.reset(T_ref if T0 is None else T0)
    T_meas = np.empty((n + 1, N))
    T_true = np.empty((n + 1, N))
    M = np.empty((n + 1, N))
    q_cmd, q_act, P_mean = (np.empty((n, N)) for _ in range(3))
    T_meas[0], T_true[0], M[0] = y, plant.T, plant.M
    for k in range(n):
        Pk = P[k * n_sub:(k + 1) * n_sub]
        q = Pk[0] + kp * (y - T_ref) + d[k]
        y, info = plant.step(Pk, q, Ta[k], dt_ctrl)
        T_meas[k + 1], T_true[k + 1], M[k + 1] = y, info["T_true"], info["M"]
        q_cmd[k], q_act[k], P_mean[k] = info["q_cmd"], info["q_act_mean"], info["P_mean"]

    data = ThermalData(T=T_meas, P=P_mean, q=q_cmd, Ta=Ta, dt=dt_ctrl)
    log = {"t": np.arange(n + 1) * dt_ctrl, "P_fine": P, "T_true": T_true, "M": M,
           "q_cmd": q_cmd, "q_act": q_act, "Ta": Ta}
    return data, log
