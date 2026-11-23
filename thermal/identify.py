"""Least-squares identification of the N-zone RC model (proposal Section 3.4, step 1).

Two stages:
1. fit_linear_ls: closed-form linear least squares on a trapezoidal approximation of
   Eq. (1). Fast but slightly biased; used only as the starting point.
2. fit_rc: nonlinear least squares on the exact ZOH model. The loss is the squared
   error of h-step-ahead predictions, h = 1..horizon, started from every measured
   state. horizon = Tf matches how the controller uses the model over its horizon.

Optional offset (fit_offset=True): a constant d_i [K] added to the boundary temperature,
    C_i dT_i/dt = P_i - q_i + g_ia (T^a_i + d_i - T_i) + ...
It stands for heat that does not scale with P (idle parts, sensor placement). Without it,
real data force T - T^a = P / g through zero and the fitted gain and time constant are
set by the temperature level instead of the dynamics. Psi does not depend on d; in the
MPC, use T^a + d wherever T^a appears.

Parameters C, g are optimized as logarithms so they stay positive.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from .data import ThermalData, as_list
from .rc_model import RCParams


def rollout(A, B, B_a, d: ThermalData, horizon: int, offset=None):
    """h-step-ahead predictions from every start k = 0..n-horizon.

    Returns pred and target, both (horizon, m, N) with m = n - horizon + 1;
    pred[h, k] predicts T[k + h + 1] from the measured T[k] and the known inputs.
    offset (N,) is added to T^a (see the module docstring).
    """
    m = d.n - horizon + 1
    if m < 1:
        raise ValueError(f"segment has {d.n} steps, shorter than the horizon {horizon}")
    Ta = d.Ta if offset is None else d.Ta + np.asarray(offset, dtype=float)
    X = d.T[:m].copy()
    pred = np.empty((horizon, m, d.N))
    for h in range(horizon):
        X = X @ A.T + d.u[h:h + m] @ B.T + Ta[h:h + m] @ B_a.T
        pred[h] = X
    target = np.stack([d.T[h + 1:h + 1 + m] for h in range(horizon)])
    return pred, target


def fit_linear_ls(data, floor: float = 1e-3, intercept: bool = False):
    """Zone-by-zone linear least squares; returns a rough RCParams (and offsets).

    For zone i:  (T_{k+1,i} - T_{k,i}) / dt  ~  u_i / C_i + (g_ia / C_i)(T^a_i - Tbar_i)
                                              + sum_j (g_ij / C_i)(Tbar_j - Tbar_i) [+ c_i],
    with Tbar = (T_k + T_{k+1}) / 2. Conductances are floored at `floor` kW/K and the
    two estimates of each g_ij are averaged. With intercept=True also returns the
    offsets d_i = c_i C_i / g_ia [K] as a second value.
    """
    items = as_list(data)
    N = items[0].N
    C, g_a, Gh, off = np.empty(N), np.empty(N), np.zeros((N, N)), np.zeros(N)
    for i in range(N):
        others = [j for j in range(N) if j != i]
        X, y = [], []
        for d in items:
            Tbar = 0.5 * (d.T[:-1] + d.T[1:])
            cols = [d.u[:, i], d.Ta[:, i] - Tbar[:, i]] + [Tbar[:, j] - Tbar[:, i] for j in others]
            if intercept:
                cols.append(np.ones(d.n))
            X.append(np.column_stack(cols))
            y.append((d.T[1:, i] - d.T[:-1, i]) / d.dt)
        coef = np.linalg.lstsq(np.vstack(X), np.concatenate(y), rcond=None)[0]
        if coef[0] <= 0:
            warnings.warn(f"zone {i + 1}: non-positive 1/C estimate; using C = 1e4 kJ/K as a start")
            coef = coef.copy()
            coef[0] = 1e-4
        C[i] = 1.0 / coef[0]
        g_a[i] = max(coef[1] * C[i], floor)
        for c, j in zip(coef[2:2 + len(others)], others):
            Gh[i, j] = max(c * C[i], floor)
        if intercept:
            off[i] = float(np.clip(coef[-1] * C[i] / g_a[i], -50.0, 50.0))
    params = RCParams(C, g_a, 0.5 * (Gh + Gh.T))
    return (params, off) if intercept else params


@dataclass
class FitResult:
    params: RCParams
    dt: float
    horizon: int
    rmse: float            # RMS of the training residuals over all horizons, K
    rel_std: np.ndarray    # approx. relative std of each parameter (NaN if fixed)
    names: list
    success: bool
    message: str
    fixed: dict = field(default_factory=dict)
    offset: Optional[np.ndarray] = None       # (N,) K, when fit_offset=True
    offset_std: Optional[np.ndarray] = None   # (N,) K, approx. std of the offsets

    def table(self, truth: Optional[RCParams] = None) -> str:
        """Readable parameter table; with `truth`, also the relative error."""
        head = f"{'param':>7} {'fitted':>11} {'rel.std':>8}"
        if truth is not None:
            head += f" {'true':>11} {'rel.err':>8}"
        lines = [head]
        tv = None if truth is None else truth.vector()
        for i, (nm, v, s) in enumerate(zip(self.names, self.params.vector(), self.rel_std)):
            row = f"{nm:>7} {v:11.4g} " + ("   fixed" if np.isnan(s) else f"{100 * s:7.2f}%")
            if tv is not None:
                err = (v - tv[i]) / tv[i] if tv[i] != 0 else np.nan
                row += f" {tv[i]:11.4g} {100 * err:7.2f}%"
            lines.append(row)
        if self.offset is not None:
            for i, (o, s) in enumerate(zip(self.offset, self.offset_std)):
                lines.append(f"{'d_' + str(i + 1):>7} {o:11.4g}  +/-{s:.3g} K")
        tc = ", ".join(f"{t:.0f}" for t in self.params.time_constants())
        lines.append(f"time constants (s): {tc}    training RMSE: {self.rmse:.4f} K"
                     f"    horizon: {self.horizon} x {self.dt:g} s")
        return "\n".join(lines)


def fit_rc(data, horizon: int = 1, init: Optional[RCParams] = None,
           fixed: Optional[dict] = None, fit_offset: bool = False, verbose: int = 0,
           **lsq_kwargs) -> FitResult:
    """Fit C, g_a and G (and optionally offsets d) on h-step-ahead prediction error.

    data       : ThermalData or a list of them (e.g. gap-free segments of Marconi100 data)
    horizon    : number of steps ahead in the loss (1 = one-step; Tf = controller horizon)
    init       : starting parameters (default: fit_linear_ls)
    fixed      : {name: value} to hold parameters fixed, names as in RCParams.names(N),
                 e.g. {"g_12": 0.0} for uncoupled zones
    fit_offset : also fit a constant offset d_i [K] on the boundary temperature
    lsq_kwargs are passed to scipy.optimize.least_squares (e.g. xtol, max_nfev).

    rel_std comes from the Gauss-Newton covariance. With horizon > 1 the residuals
    overlap and are correlated, so treat it as optimistic (see bootstrap_fit).
    """
    items = as_list(data)
    N, dt = items[0].N, items[0].dt
    names = RCParams.names(N)
    off0 = np.zeros(N)
    if init is None:
        if fit_offset:
            init, off0 = fit_linear_ls(items, intercept=True)
        else:
            init = fit_linear_ls(items)
    fixed = dict(fixed or {})
    unknown = set(fixed) - set(names)
    if unknown:
        raise ValueError(f"unknown parameter names {unknown}; valid: {names}")
    fixed_idx = np.array([names.index(k) for k in fixed], dtype=int)
    fixed_val = np.array([fixed[k] for k in fixed], dtype=float)
    free = np.array([i for i, nm in enumerate(names) if nm not in fixed], dtype=int)
    lo, hi = np.log(1e-6), np.log(1e9)
    theta0 = np.clip(np.log(np.maximum(init.vector(), 1e-6)), lo, hi)
    nf = free.size

    def split(z):
        v = np.exp(theta0)
        v[free] = np.exp(z[:nf])
        v[fixed_idx] = fixed_val
        return RCParams.from_vector(v, N), (z[nf:] if fit_offset else None)

    def residuals(z) -> np.ndarray:
        params, off = split(z)
        A, B, B_a = params.discretize(dt)
        parts = []
        for d in items:
            pred, target = rollout(A, B, B_a, d, horizon, off)
            parts.append((pred - target).ravel())
        return np.concatenate(parts)

    z0 = np.concatenate([theta0[free], off0]) if fit_offset else theta0[free]
    lb = np.concatenate([np.full(nf, lo), np.full(N, -50.0)]) if fit_offset else np.full(nf, lo)
    ub = np.concatenate([np.full(nf, hi), np.full(N, 50.0)]) if fit_offset else np.full(nf, hi)
    opts = dict(method="trf", bounds=(lb, ub), verbose=verbose)
    opts.update(lsq_kwargs)
    sol = least_squares(residuals, z0, **opts)

    r = sol.fun
    dof = max(r.size - z0.size, 1)
    rel_std = np.full(len(names), np.nan)
    off_std = np.full(N, np.nan) if fit_offset else None
    try:
        cov = (r @ r / dof) * np.linalg.inv(sol.jac.T @ sol.jac)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        rel_std[free] = sd[:nf]  # std of log(theta) ~ relative std
        if fit_offset:
            off_std = sd[nf:]
    except np.linalg.LinAlgError:
        warnings.warn("J^T J is singular: some parameters are not identifiable from this data")
    params, off = split(sol.x)
    return FitResult(params=params, dt=dt, horizon=horizon,
                     rmse=float(np.sqrt(np.mean(r ** 2))), rel_std=rel_std, names=names,
                     success=bool(sol.success), message=str(sol.message), fixed=fixed,
                     offset=None if off is None else np.asarray(off, float), offset_std=off_std)


def bootstrap_fit(data, horizon: int = 1, n_boot: int = 50, block_steps: Optional[int] = None,
                  seed: int = 0, **fit_kwargs) -> np.ndarray:
    """Block bootstrap of fit_rc: resample gap-free blocks with replacement and refit.

    data        : ThermalData or a list of them
    block_steps : if given, every segment is first cut into blocks of this many steps
                  (e.g. one day); otherwise each segment is one block
    Returns an array (n_boot, n_params [+ N offsets]), columns in the order of
    RCParams.names(N), followed by the offsets when fit_offset=True.
    Blocks keep the time correlation inside them, so the spread is more honest than
    the Gauss-Newton rel_std of fit_rc.
    """
    items = as_list(data)
    if block_steps:
        blocks = []
        for d in items:
            for s in range(0, d.n, block_steps):
                e = min(s + block_steps, d.n)
                if e - s >= max(2 * horizon, 10):
                    blocks.append(d.segment(s, e))
    else:
        blocks = items
    if len(blocks) < 2:
        raise ValueError("need at least two blocks to bootstrap")
    rng = np.random.default_rng(seed)
    init = fit_rc(blocks, horizon=horizon, **fit_kwargs).params
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(blocks), len(blocks))
        res = fit_rc([blocks[i] for i in pick], horizon=horizon, init=init, **fit_kwargs)
        v = res.params.vector()
        out.append(v if res.offset is None else np.concatenate([v, res.offset]))
    return np.array(out)


def multistep_rmse(params: RCParams, data, horizon: int, offset=None) -> np.ndarray:
    """RMSE of h-step-ahead predictions on `data`, shape (horizon, N), in K."""
    items = as_list(data)
    A, B, B_a = params.discretize(items[0].dt)
    se, count = 0.0, 0
    for d in items:
        pred, target = rollout(A, B, B_a, d, horizon, offset)
        se = se + ((pred - target) ** 2).sum(axis=1)
        count += pred.shape[1]
    return np.sqrt(se / count)
