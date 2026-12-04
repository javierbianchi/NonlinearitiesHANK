# C2, C3 and C4 from the density at the policy knots, a formula independent of the recursion. Run by `prepare_appendix_cases.py` on every appendix case, the baseline included: it gives the fourth-order term of Figure 4 (10,000-point model), Table C.1 and the robustness tables. The main figures' C2 and C3 come from `recursion_higher.py` instead.
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from integration import TRUNC

NMAX = 4


def density_polynomials(sd, mmax):
    P = [Polynomial([1.])]
    for m in range(mmax):
        P.append(P[-1].deriv()-Polynomial([1.+m, 1./sd**2])*P[-1])
    return P


def level_density_derivatives(gap, base, mu, sd, mmax):
    gap = np.asarray(gap, float)
    safe = np.maximum(gap, np.finfo(float).tiny)
    z = np.log(safe/base)-mu
    v = z/sd
    inside = (gap > 0) & (v > -TRUNC) & (v < TRUNC)
    safe, z, v = np.where(inside, safe, 1.), np.where(inside, z, 0.), np.where(inside, v, 0.)
    f = np.where(inside, np.exp(-.5*v**2)/(sd*np.sqrt(2*np.pi)*safe), 0.)
    return [np.where(inside, f*P(z)/safe**m, 0.) for m, P in enumerate(density_polynomials(sd, mmax))]


def knot_derivatives(model, delta=0., nmax=NMAX):
    A = (1+model.r)*np.asarray(model.a)+model.transfer+float(delta)
    total = {n: 0. for n in range(2, nmax+1)}
    borrowing = {n: 0. for n in range(2, nmax+1)}
    by_atom = np.zeros((nmax+1, model.nz, model.nk))
    for b in range(model.nb):
        for z in range(model.nz):
            xp, cp = model.x_pts[b, z], model.c_pts[b, z]
            base, q = np.asarray(model.base[z], float), np.asarray(model.q, float)
            slopes = np.diff(cp)/np.diff(xp)
            jumps = np.diff(np.r_[1., slopes, slopes[-1]])
            cond_A, cond_base = np.repeat(A, len(base)), np.tile(base, len(A))
            cond_w = np.repeat(model.D[b, z], len(base))*np.tile(q, len(A))
            low = np.nextafter(cond_A+cond_base*np.exp(model.mu-TRUNC*model.sd), -np.inf)
            high = np.nextafter(cond_A+cond_base*np.exp(model.mu+TRUNC*model.sd), np.inf)
            first = np.searchsorted(xp, low, side="left")
            last = np.searchsorted(xp, high, side="right")
            counts = np.maximum(last-first, 0)
            pair = np.repeat(np.arange(len(cond_A)), counts)
            start = np.cumsum(counts)-counts
            knot = np.repeat(first, counts)+np.arange(len(pair))-np.repeat(start, counts)
            keep = (jumps[knot] != 0) & (cond_w[pair] > 0)
            pair, knot = pair[keep], knot[keep]
            dens = level_density_derivatives(xp[knot]-cond_A[pair], cond_base[pair],
                                             model.mu, model.sd, nmax-2)
            for n in range(2, nmax+1):
                term = (-1)**(n-2)*jumps[knot]*cond_w[pair]*dens[n-2]
                total[n] += float(term.sum())
                borrowing[n] += float(term[knot == 0].sum())
                by_atom[n, z] += np.bincount(pair % len(base), weights=term, minlength=len(base))
    return total, borrowing, by_atom
