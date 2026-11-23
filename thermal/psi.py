"""Stacked prediction matrices over a forecast horizon of Tf steps (proposal Eq. 6).

Stacking order (time-major):
    future temperatures  [T_{k+1}; T_{k+2}; ...; T_{k+Tf}]          (Tf*N,)
    future inputs        [u_k; u_{k+1}; ...; u_{k+Tf-1}]              (Tf*N,)

Prediction:
    T_stack = Phi @ T_k + Psi @ (P - q)_stack + Gamma_a @ Ta_stack

Psi is the response operator: it maps a future IT-power trajectory to the warming
it causes. The cooling q enters through the same matrix with a minus sign.
"""
from __future__ import annotations

import numpy as np


def build_gamma(A: np.ndarray, M: np.ndarray, Tf: int) -> np.ndarray:
    """Block lower-triangular map from stacked inputs (through M) to stacked states.

    Block (h, j) = A^(h-j) M for j <= h, where row block h is T_{k+h+1}
    and column block j is the input at step k+j.
    """
    N = A.shape[0]
    M = np.atleast_2d(M)
    m = M.shape[1]
    AM = [M]
    for _ in range(Tf - 1):
        AM.append(A @ AM[-1])
    Gam = np.zeros((Tf * N, Tf * m))
    for h in range(Tf):
        for j in range(h + 1):
            Gam[h * N:(h + 1) * N, j * m:(j + 1) * m] = AM[h - j]
    return Gam


def build_psi(A: np.ndarray, B: np.ndarray, Tf: int) -> np.ndarray:
    """Response operator Psi (Tf*N, Tf*N): future IT power -> warming."""
    return build_gamma(A, B, Tf)


def build_phi(A: np.ndarray, Tf: int) -> np.ndarray:
    """Free response (Tf*N, N): [A; A^2; ...; A^Tf]."""
    out, P = [], np.eye(A.shape[0])
    for _ in range(Tf):
        P = A @ P
        out.append(P)
    return np.vstack(out)


def predict_stacked(A, B, B_a, T0, u_stack, Ta_stack) -> np.ndarray:
    """Stacked prediction (Tf*N,) from T0 (N,), u_stack (Tf*N,), Ta_stack (Tf*N,)."""
    N = A.shape[0]
    Tf = len(u_stack) // N
    return (build_phi(A, Tf) @ T0 + build_psi(A, B, Tf) @ u_stack
            + build_gamma(A, B_a, Tf) @ Ta_stack)
