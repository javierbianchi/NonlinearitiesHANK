# Loads the KV income process; Rouwenhorst discretization and invariant distribution. Used by the robustness scenarios.
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import sequence_jacobian as sj
from scipy import linalg


def load_KV_income_process(
    markov_path: str,
    grid_path: str,
    *,
    quarterly_mean_income: float = 1.0,
    income_floor_annual_share: Optional[float] = None,
    force_min_income_zero: bool = False,
    postprocess_income_grid: Optional[Callable[..., np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Pi = linalg.expm(np.loadtxt(markov_path))
    Pi /= np.sum(Pi, axis=1)[:, np.newaxis]
    pi = sj.utilities.discretize.stationary(Pi)
    e_grid = np.exp(np.loadtxt(grid_path))
    if postprocess_income_grid is None:
        e_grid = np.asarray(e_grid, dtype=float)
        e_grid /= np.dot(pi, e_grid)
        e_grid = float(quarterly_mean_income) * e_grid
    else:
        e_grid = postprocess_income_grid(
            pi=pi,
            e_grid=e_grid,
            quarterly_mean_income=float(quarterly_mean_income),
            income_floor_annual_share=income_floor_annual_share,
            force_min_income_zero=bool(force_min_income_zero),
        )
    return Pi, pi, e_grid


def rouwenhorst(n: int, rho: float, sigma_eps: float) -> Tuple[np.ndarray, np.ndarray]:
    p = (1.0 + rho) / 2.0
    q = p
    P = np.array([[1.0]])
    for m in range(2, n + 1):
        P_new = np.zeros((m, m))
        P_new[:-1, :-1] += p * P
        P_new[:-1, 1:] += (1.0 - p) * P
        P_new[1:, :-1] += (1.0 - q) * P
        P_new[1:, 1:] += q * P
        P = P_new
        P[1:-1] /= 2.0
    psi = sigma_eps / np.sqrt(1.0 - rho**2) * np.sqrt(n - 1)
    states = np.linspace(-psi, psi, n)
    return states, P


def invariant_dist(P: np.ndarray, tol: float = 1.0e-14, maxit: int = 100000) -> np.ndarray:
    dist = np.ones(P.shape[0]) / P.shape[0]
    for _ in range(maxit):
        new = dist @ P
        if np.max(np.abs(new - dist)) < tol:
            return new
        dist = new
    return dist
