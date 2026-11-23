"""N-zone RC thermal model used by the controller (proposal Eq. 1 and Eq. 5).

Units used everywhere in this package:
    temperature  degC (differences in K)
    power        kW
    heat cap.    kJ/K
    conductance  kW/K
    time         s

Continuous model, zone i:
    C_i dT_i/dt = P_i - q_i + g_ia (T^a_i - T_i) + sum_j g_ij (T_j - T_i)

Discrete model (exact zero-order hold over dt):
    T_{k+1} = A T_k + B u_k + B_a T^a_k,      u_k = P_k - q_k

T^a may differ by zone (e.g. measured inlet temperature on Marconi100), so
B_a is (N, N). For one shared ambient temperature use T^a_k = Ta * ones(N).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm


def laplacian(G: np.ndarray) -> np.ndarray:
    """Graph Laplacian of the zone-to-zone conductance matrix G."""
    G = np.asarray(G, dtype=float)
    return np.diag(G.sum(axis=1)) - G


def zoh(Ac: np.ndarray, Bc: np.ndarray, dt: float):
    """Exact zero-order-hold discretization of dx/dt = Ac x + Bc w over dt seconds."""
    n, m = Bc.shape
    M = np.zeros((n + m, n + m))
    M[:n, :n] = Ac
    M[:n, n:] = Bc
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


@dataclass
class RCParams:
    """Parameters of the N-zone RC model.

    C   : (N,)   heat capacity of each zone, kJ/K
    g_a : (N,)   conductance between each zone and its boundary temperature T^a, kW/K
    G   : (N, N) conductance between zones, symmetric, zero diagonal, kW/K
    """

    C: np.ndarray
    g_a: np.ndarray
    G: np.ndarray

    def __post_init__(self):
        self.C = np.asarray(self.C, dtype=float).ravel()
        self.g_a = np.asarray(self.g_a, dtype=float).ravel()
        self.G = np.asarray(self.G, dtype=float)
        N = self.C.size
        if self.g_a.shape != (N,) or self.G.shape != (N, N):
            raise ValueError("C and g_a must have shape (N,), G must have shape (N, N)")
        if not np.allclose(self.G, self.G.T) or np.any(np.diag(self.G) != 0):
            raise ValueError("G must be symmetric with a zero diagonal")
        if np.any(self.C <= 0) or np.any(self.g_a < 0) or np.any(self.G < 0):
            raise ValueError("C must be positive; g_a and G must be non-negative")

    @property
    def N(self) -> int:
        return self.C.size

    def continuous(self):
        """Return Ac (N, N) and Bc (N, 2N) for the input w = [u (N), T^a (N)]."""
        Ac = -(np.diag(self.g_a) + laplacian(self.G)) / self.C[:, None]
        Bc = np.hstack([np.diag(1.0 / self.C), np.diag(self.g_a / self.C)])
        return Ac, Bc

    def discretize(self, dt: float):
        """Return A (N, N), B (N, N), B_a (N, N) of Eq. (5) for time step dt [s]."""
        Ad, Bd = zoh(*self.continuous(), dt)
        N = self.N
        return Ad, Bd[:, :N], Bd[:, N:]

    def time_constants(self) -> np.ndarray:
        """Time constants of the free response, s (sorted, slowest first)."""
        lam = np.linalg.eigvals(self.continuous()[0]).real
        return np.sort(-1.0 / lam)[::-1]

    def vector(self) -> np.ndarray:
        """Parameters as a flat vector [C_1..C_N, g_a1..g_aN, g_ij (i < j)]."""
        iu = np.triu_indices(self.N, 1)
        return np.concatenate([self.C, self.g_a, self.G[iu]])

    @staticmethod
    def names(N: int) -> list:
        iu = np.triu_indices(N, 1)
        return ([f"C_{i + 1}" for i in range(N)]
                + [f"g_a{i + 1}" for i in range(N)]
                + [f"g_{i + 1}{j + 1}" for i, j in zip(*iu)])

    @classmethod
    def from_vector(cls, v, N: int) -> "RCParams":
        v = np.asarray(v, dtype=float)
        G = np.zeros((N, N))
        iu = np.triu_indices(N, 1)
        G[iu] = v[2 * N:]
        return cls(C=v[:N], g_a=v[N:2 * N], G=G + G.T)

    def as_dict(self) -> dict:
        return dict(zip(self.names(self.N), self.vector()))


def discretize(C, g_a, G, dt):
    """Shortcut: A, B, B_a for given C, g_a, G and dt (see RCParams.discretize)."""
    return RCParams(C, g_a, G).discretize(dt)


def as_zone_array(Ta, n: int, N: int) -> np.ndarray:
    """Broadcast a boundary temperature given as scalar, (n,) or (n, N) to (n, N)."""
    Ta = np.asarray(Ta, dtype=float)
    if Ta.ndim == 0:
        return np.full((n, N), float(Ta))
    if Ta.ndim == 1:
        if Ta.shape[0] != n:
            raise ValueError(f"Ta has length {Ta.shape[0]}, expected {n}")
        return np.repeat(Ta[:, None], N, axis=1)
    if Ta.shape != (n, N):
        raise ValueError(f"Ta has shape {Ta.shape}, expected ({n}, {N})")
    return Ta


def simulate(A, B, B_a, T0, u, Ta) -> np.ndarray:
    """Run the discrete model from T0 with inputs u (n, N) and Ta (n,) or (n, N).

    Returns T with shape (n + 1, N), T[0] = T0.
    """
    u = np.atleast_2d(np.asarray(u, dtype=float))
    n, N = u.shape
    Ta = as_zone_array(Ta, n, N)
    T = np.empty((n + 1, N))
    T[0] = T0
    for k in range(n):
        T[k + 1] = A @ T[k] + B @ u[k] + B_a @ Ta[k]
    return T
