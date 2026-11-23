"""Save and load the fitted thermal model for the MPC code."""
from __future__ import annotations

import numpy as np

from .psi import build_gamma, build_phi, build_psi
from .rc_model import RCParams

_INFO = ("Discrete model: T_{k+1} = A T_k + B (P_k - q_k) + B_a Ta_k (Ta per zone). "
         "Stacked over Tf steps (time-major): T_stack = Phi T_k + Psi (P - q)_stack "
         "+ Gamma_a (Ta + Ta_offset)_stack, where T_stack = [T_{k+1}; ...; T_{k+Tf}] and "
         "inputs = [x_k; ...; x_{k+Tf-1}]. Units: degC, kW, kJ/K, kW/K, s.")


def export_model(path, params: RCParams, dt: float, Tf: int, offset=None, **extra) -> None:
    """Write A, B, B_a, Phi, Psi, Gamma_a and the physical parameters to an .npz file.

    offset (N,) [K], if the model was fitted with fit_offset=True, is saved as Ta_offset:
    use Ta + Ta_offset wherever Ta appears.
    """
    A, B, B_a = params.discretize(dt)
    off = np.zeros(params.N) if offset is None else np.asarray(offset, dtype=float)
    np.savez(path, A=A, B=B, B_a=B_a, Phi=build_phi(A, Tf), Psi=build_psi(A, B, Tf),
             Gamma_a=build_gamma(A, B_a, Tf), C=params.C, g_a=params.g_a, G=params.G,
             Ta_offset=off, dt=float(dt), Tf=int(Tf), info=np.array(_INFO), **extra)


def load_model(path) -> dict:
    """Load an exported model as a dict of arrays (scalars as Python numbers)."""
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    out["dt"], out["Tf"], out["info"] = float(out["dt"]), int(out["Tf"]), str(out["info"])
    out["params"] = RCParams(out["C"], out["g_a"], out["G"])
    out.setdefault("Ta_offset", np.zeros(out["params"].N))
    return out
