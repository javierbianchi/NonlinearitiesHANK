# Extends that recursion to second, third and fourth derivatives. Gives C2 and C3, which `run_pe_paper.py` uses for the Taylor approximations.
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres

from recursion import NoiseCx


def u2(c): return -1/c**2
def u3(c): return 2/c**3
def u4(c): return -6/c**4


class NoiseHigher(NoiseCx):

    def __init__(self, model, nodes=16):
        super().__init__(model, nodes)
        from integration import policy_intervals, quadrature_on_intervals, TRUNC
        A = self.R*np.asarray(model.a)+float(model.transfer)
        self.H = np.zeros(self.shape)
        self.Hp = np.zeros(self.shape)
        self.points = {}
        for b in range(model.nb):
            for z in range(model.nz):
                xp, cp = model.x_pts[b,z], model.c_pts[b,z]
                base = np.asarray(model.base[z], float)
                gap = xp[0]-A[:,None]
                safe = np.maximum(gap, np.finfo(float).tiny)
                logy = np.log(safe/base[None,:])
                v = (logy-model.mu)/model.sd
                inside = (gap > 0) & (v > -TRUNC) & (v < TRUNC)
                h = np.where(inside, np.exp(-.5*v**2)/(model.sd*np.sqrt(2*np.pi)*safe), 0.)
                hp = -h/safe*(1+(logy-model.mu)/model.sd**2)
                self.H[b,z] = h@model.q
                self.Hp[b,z] = hp@model.q
                intervals = policy_intervals(A, model.base[z], xp, cp, model.mu, model.sd)
                quad = quadrature_on_intervals(intervals,model.mu,model.sd,nodes=self.nodes)
                ip = np.asarray(quad["interval"],int)
                source = np.asarray(intervals["source"],int)[ip]
                atom = np.asarray(intervals["atom"],int)[ip]
                y = np.asarray(intervals["base"])[ip][:,None]*np.exp(quad["xi"])
                x = A[source,None]+y
                slope = np.asarray(intervals["slope"])[ip]
                c = (np.asarray(intervals["c_ref"])[ip,None]
                     +slope[:,None]*(A[source,None]-np.asarray(intervals["x_ref"])[ip,None]+y))
                wt = np.asarray(quad["weight"])*np.asarray(model.q)[atom,None]
                xx = x.ravel()
                lo, hi = xx < xp[0], xx >= xp[-1]
                jj = np.clip(np.searchsorted(xp,xx,side="right")-1,0,model.na-2)
                fraction = np.where(lo|hi, 0., (xx-xp[jj])/(xp[jj+1]-xp[jj]))
                jj = np.where(hi, model.na-2, jj)
                fraction = np.where(hi, 1., fraction)
                self.points[b,z] = dict(rows=np.broadcast_to(source[:,None],x.shape).ravel().astype(np.int32),
                                        lo=lo, jj=jj.astype(np.int32), fraction=fraction,
                                        weight=wt.ravel(), c=c.ravel())

    def _evaluate(self, b, z, values, below):
        p = self.points[b,z]
        out = (1-p["fraction"])*values[p["jj"]]+p["fraction"]*values[p["jj"]+1]
        return np.where(p["lo"], below, out)

    def direct(self, fun):
        out = np.zeros(self.shape)
        for (b,z), p in self.points.items():
            out[b,z] = np.bincount(p["rows"], weights=p["weight"]*fun(b,z,p["c"]), minlength=self.model.na)
        return self._P(out)

    def _linear_solve(self, name, update):
        rhs = update(np.zeros(self.shape)).ravel()
        op = LinearOperator((rhs.size,rhs.size),
                            matvec=lambda v: v-(update(v.reshape(self.shape)).ravel()-rhs),dtype=float)
        sol, info = gmres(op,rhs,rtol=1e-13,atol=0,restart=80,maxiter=50)
        if info:
            raise RuntimeError(f"{name}: GMRES failed (info={info})")
        out = sol.reshape(self.shape)
        residual = float(np.max(np.abs(update(out)-out)))
        print(f"[recursion] {name}: max fixed-point residual {residual:.3g}",flush=True)
        return out, residual

    def solve_all(self, tol=1e-11):
        started = time.perf_counter()
        conv = self.solve(tol=tol, verbose=False)
        cx = self.cx
        c, b_, R = np.asarray(self.model.c_pts), self.beta, self.R
        Wx = self.Wx(cx)
        c0, cx0 = c[:,:,0], cx[:,:,0]
        jump1 = u2(c0)*(cx0-1)
        B2 = b_*R**3*self._P(self.H*jump1[:,:,None])
        DX = {key:self._evaluate(*key,cx[key],1.) for key in self.points}
        force2 = b_*R**3*self.direct(lambda bb,z,C: u3(C)*DX[bb,z]**2)+B2
        def wxx(v): return force2+b_*R**3*self._P(self._apply(self.M,v))
        cxx, res2 = self._linear_solve("cxx", lambda v: (wxx(v)*(1-cx)**2-u3(c)*cx**2)/(u2(c)+Wx))
        Wxx = wxx(cxx)
        DXX = {key:self._evaluate(*key,cxx[key],0.) for key in self.points}
        cxx0 = cxx[:,:,0]
        jump2 = u3(c0)*(cx0**2-1)+u2(c0)*cxx0
        B3 = b_*R**4*self._P(self.H*jump2[:,:,None]-self.Hp*jump1[:,:,None])
        force3 = b_*R**4*self.direct(lambda bb,z,C: u4(C)*DX[bb,z]**3+3*u3(C)*DX[bb,z]*DXX[bb,z])+B3
        def wxxx(v): return force3+b_*R**4*self._P(self._apply(self.M,v))
        cxxx, res3 = self._linear_solve("cxxx", lambda v: (wxxx(v)*(1-cx)**3-3*Wxx*(1-cx)*cxx
                                                            -u4(c)*cx**3-3*u3(c)*cx*cxx)/(u2(c)+Wx))
        self.cxx, self.cxxx = cxx, cxxx
        return dict(cx_residual=conv["residual"], cxx_residual=res2, cxxx_residual=res3,
                    seconds=time.perf_counter()-started)

    def aggregate(self):
        D = np.asarray(self.model.D)
        cx, cxx, cxxx = self.cx, self.cxx, self.cxxx
        j1 = cx[:,:,0]-1
        GH = np.sum(D*self.H,axis=-1)
        GHp = np.sum(D*self.Hp,axis=-1)
        lam = float(np.sum(D*self.low_mass))
        C1 = float(np.sum(D*(self.low_mass+self._apply(self.N,cx))))
        I2 = float(np.sum(D*self._apply(self.N,cxx)))
        K2 = float(np.sum(GH*j1))
        I3 = float(np.sum(D*self._apply(self.N,cxxx)))
        K3a = float(np.sum(GH*cxx[:,:,0]))
        K3b = float(-np.sum(GHp*j1))
        g_kink = float(np.sum(GH))
        return dict(C1=C1, C2=I2+K2, C3=I3+K3a+K3b, Lambda=lam,
                    C2_curvature=I2, C2_kink=K2,
                    C3_integral=I3, C3_kink_cxx=K3a, C3_kink_gprime=K3b,
                    density_at_kink=g_kink,
                    mean_cx_plus_at_kink=float(np.sum(GH*cx[:,:,0])/g_kink),
                    E_cxx_given_unconstrained=I2/(1-lam))


class GenericHigherRecursion:

    def __init__(self, model, nodes=None):
        from scipy.special import ndtr
        from integration import (policy_intervals, quadrature_on_intervals, TRUNC,
                                              _policy_coefficients)
        m = self.model = model
        if getattr(m, "labor", False):
            raise ValueError("The recursion is not implemented for endogenous labor supply")
        self.nodes = int(nodes or m.nodes)
        self.shape = (m.nb, m.nz, m.na)
        self.R = 1.0+m.r
        beta = np.asarray(m.beta, float)
        beta = beta[:, None] if beta.ndim == 1 else beta
        self.disc = (beta*(1.0-float(getattr(m, "delta", 0.))))[:, :, None]
        self.gamma = 1.0/float(getattr(m, "eis", 1.))
        self.c = np.asarray(m.c_pts, float)
        cap = getattr(m, "marginal_utility_cap", None)
        self.c_floor = float(cap)**(-1.0/self.gamma) if cap else 0.
        support = float(ndtr(TRUNC)-ndtr(-TRUNC)) if m.sd > 0 else 1.
        A = self.R*np.asarray(m.a)+float(m.transfer)
        self.H, self.Hp = np.zeros(self.shape), np.zeros(self.shape)
        self.low, self.low_mass = np.zeros(self.shape), np.zeros(self.shape)
        self.M, self.N, self.points = {}, {}, {}
        for b in range(m.nb):
            for z in range(m.nz):
                base, q = self._state(m.base, b, z), self._state(m.q, b, z)
                positive = (base > 0) & (q > 0)
                bb, qq = base[positive], q[positive]
                zero = float(q[(base == 0) & (q > 0)].sum())
                xp, cp = m.x_pts[b, z], m.c_pts[b, z]
                rows, cash, weights = [], [], []
                if len(bb):
                    pieces = policy_intervals(A, bb, xp, cp, m.mu, m.sd)
                    quad = quadrature_on_intervals(pieces, m.mu, m.sd, nodes=self.nodes)
                    j = quad["interval"]
                    xx = A[pieces["source"][j], None]+pieces["base"][j, None]*np.exp(quad["xi"])
                    rows.append(np.broadcast_to(pieces["source"][j, None], xx.shape).ravel())
                    cash.append(xx.ravel())
                    weights.append((quad["weight"]*qq[pieces["atom"][j, None]]).ravel())
                    gap = xp[0]-A[:, None]
                    safe = np.maximum(gap, np.finfo(float).tiny)
                    logy = np.log(safe/bb[None, :])
                    v = (logy-m.mu)/m.sd
                    inside = (gap > 0) & (v > -TRUNC) & (v < TRUNC)
                    h = np.where(inside, np.exp(-.5*v**2)/(m.sd*np.sqrt(2*np.pi)*safe), 0.)
                    self.H[b, z] = h@qq
                    self.Hp[b, z] = (-h/safe*(1+(logy-m.mu)/m.sd**2))@qq
                if zero:
                    rows.append(np.arange(m.na)); cash.append(A); weights.append(np.full(m.na, zero*support))
                rr, xx, ww = np.concatenate(rows), np.concatenate(cash), np.concatenate(weights)
                slope, xref, cref = _policy_coefficients(xx, xp, cp)
                cc = cref+slope*(xx-xref)
                if np.any(cc < 0) or (not self.c_floor and np.any(cc <= 0)):
                    raise ValueError(f"Nonpositive next-period consumption in state {(b, z)}")
                active = cc > self.c_floor
                lo, hi = xx < xp[0], xx >= xp[-1]
                jj = np.clip(np.searchsorted(xp, xx, side="right")-1, 0, m.na-2)
                frac = np.where(lo | hi, 0., (xx-xp[jj])/(xp[jj+1]-xp[jj]))
                jj = np.where(hi, m.na-2, jj); frac = np.where(hi, 1., frac)
                self.points[b, z] = dict(rows=rr, lo=lo, jj=jj, fraction=frac, weight=ww, c=cc, active=active)
                up = ~lo
                r2, c2 = np.r_[rr[up], rr[up]], np.r_[jj[up], jj[up]+1]
                plain = np.r_[ww[up]*(1-frac[up]), ww[up]*frac[up]]
                u2w = self._masked(self.u2, cc[up], active[up])
                self.N[b, z] = sp.coo_matrix((plain, (r2, c2)), shape=(m.na, m.na)).tocsr()
                self.M[b, z] = sp.coo_matrix((plain*np.r_[u2w, u2w], (r2, c2)), shape=(m.na, m.na)).tocsr()
                self.low[b, z] = np.bincount(rr[lo], weights=ww[lo]*self._masked(self.u2, cc[lo], active[lo]),
                                             minlength=m.na)
                self.low_mass[b, z] = np.bincount(rr[lo], weights=ww[lo], minlength=m.na)

    @staticmethod
    def _state(value, b, z):
        a = np.asarray(value, float)
        return a if a.ndim == 1 else (a[z] if a.ndim == 2 else a[b, z])

    @staticmethod
    def _masked(fun, c, active):
        return np.where(active, fun(np.where(active, c, 1.)), 0.)

    def u2(self, c): g = self.gamma; return -g*c**(-g-1)
    def u3(self, c): g = self.gamma; return g*(g+1)*c**(-g-2)
    def u4(self, c): g = self.gamma; return -g*(g+1)*(g+2)*c**(-g-3)

    def expected(self, array):
        m = self.model
        if hasattr(m, "joint_P"):
            return (np.asarray(m.joint_P)@array.reshape(m.nb*m.nz, -1)).reshape(array.shape)
        out = np.einsum("zw,bwa->bza", m.P, array)
        if hasattr(m, "beta_transition"):
            out = np.einsum("bc,cza->bza", m.beta_transition, out)
        return out

    def _apply(self, mats, values):
        return np.asarray([[mats[b, z]@values[b, z] for z in range(self.model.nz)] for b in range(self.model.nb)])

    def _evaluate(self, key, values, below):
        p = self.points[key]
        out = (1-p["fraction"])*values[p["jj"]]+p["fraction"]*values[p["jj"]+1]
        return np.where(p["lo"], below, out)

    def direct(self, fun):
        out = np.zeros(self.shape)
        for (b, z), p in self.points.items():
            values = np.where(p["active"], fun((b, z), np.where(p["active"], p["c"], 1.)), 0.)
            out[b, z] = np.bincount(p["rows"], weights=p["weight"]*values, minlength=self.model.na)
        return self.expected(out)

    def Wx(self, v):
        return self.disc*self.R**2*self.expected(self.low+self._apply(self.M, v))

    def _preconditioner(self, coef):
        from scipy.sparse.linalg import splu
        m = self.model
        if hasattr(m, "joint_P"):
            own = np.diag(np.asarray(m.joint_P)).reshape(m.nb, m.nz)
        else:
            bt = np.asarray(getattr(m, "beta_transition", np.eye(m.nb)))
            own = np.diag(bt)[:, None]*np.diag(np.asarray(m.P))[None, :]
        coef = np.broadcast_to(coef, self.shape)
        blocks = {key: splu((sp.eye(m.na)-sp.diags(coef[key]*own[key])@M).tocsc()) for key, M in self.M.items()}
        def apply(v):
            v = np.asarray(v).reshape(self.shape); out = np.empty_like(v)
            for key, lu in blocks.items():
                out[key] = lu.solve(v[key])
            return out.ravel()
        n = int(np.prod(self.shape))
        return LinearOperator((n, n), matvec=apply, dtype=float)

    def _solve_cx(self, tol=1e-11, maxit=60):
        m, c = self.model, self.c
        value = np.clip(np.concatenate([np.diff(m.c_pts, axis=2)/np.diff(m.x_pts, axis=2),
                                        (np.diff(m.c_pts, axis=2)/np.diff(m.x_pts, axis=2))[:, :, -1:]], axis=2), 1e-8, 1.)
        update = lambda v: self.Wx(v)/(self.u2(c)+self.Wx(v))
        for it in range(maxit+1):
            proposed = update(value); residual = proposed-value
            gap = float(np.max(np.abs(residual)))
            if gap <= tol:
                return value, gap, it
            W = self.Wx(value)
            factor = self.u2(c)/(self.u2(c)+W)**2*self.disc*self.R**2
            op = LinearOperator((value.size, value.size), dtype=float,
                matvec=lambda v: (v.reshape(self.shape)-factor*self.expected(self._apply(self.M, v.reshape(self.shape)))).ravel())
            step, info = gmres(op, residual.ravel(), M=self._preconditioner(factor), rtol=1e-10,
                               atol=tol*.01, restart=80, maxiter=40)
            step = step.reshape(self.shape); accepted = False
            for power in range(14):
                trial = value+.5**power*step
                if np.all(np.isfinite(trial)) and trial.min() > 0 and trial.max() <= 1+1e-12:
                    if float(np.max(np.abs(update(trial)-trial))) < gap:
                        value, accepted = trial, True; break
            if not accepted:
                value = proposed
        raise RuntimeError(f"c_x fixed point failed: residual {gap}")

    def _linear_solve(self, name, update, coef):
        rhs = update(np.zeros(self.shape)).ravel()
        op = LinearOperator((rhs.size, rhs.size), dtype=float,
                            matvec=lambda v: v-(update(v.reshape(self.shape)).ravel()-rhs))
        sol, info = gmres(op, rhs, M=self._preconditioner(coef), rtol=1e-13, atol=0, restart=80, maxiter=50)
        out = sol.reshape(self.shape)
        residual = float(np.max(np.abs(update(out)-out)/np.maximum(1., np.abs(out))))
        if info and residual > 1e-6:
            raise RuntimeError(f"{name}: GMRES failed (info={info}, relative residual={residual})")
        return out, residual

    def solve_all(self):
        started = time.perf_counter()
        c, R, d = self.c, self.R, self.disc
        cx, r1, iterations = self._solve_cx()
        Wx = self.Wx(cx)
        c0, cx0 = c[:, :, 0], cx[:, :, 0]
        jump1 = self.u2(c0)*(cx0-1)
        B2 = d*R**3*self.expected(self.H*jump1[:, :, None])
        DX = {k: self._evaluate(k, cx[k], 1.) for k in self.points}
        force2 = d*R**3*self.direct(lambda k, C: self.u3(C)*DX[k]**2)+B2
        wxx = lambda v: force2+d*R**3*self.expected(self._apply(self.M, v))
        cxx, r2 = self._linear_solve("cxx", lambda v: (wxx(v)*(1-cx)**2-self.u3(c)*cx**2)/(self.u2(c)+Wx),
                                     d*R**3*(1-cx)**2/(self.u2(c)+Wx))
        Wxx = wxx(cxx)
        DXX = {k: self._evaluate(k, cxx[k], 0.) for k in self.points}
        jump2 = self.u3(c0)*(cx0**2-1)+self.u2(c0)*cxx[:, :, 0]
        B3 = d*R**4*self.expected(self.H*jump2[:, :, None]-self.Hp*jump1[:, :, None])
        force3 = d*R**4*self.direct(lambda k, C: self.u4(C)*DX[k]**3+3*self.u3(C)*DX[k]*DXX[k])+B3
        wxxx = lambda v: force3+d*R**4*self.expected(self._apply(self.M, v))
        cxxx, r3 = self._linear_solve("cxxx", lambda v: (wxxx(v)*(1-cx)**3-3*Wxx*(1-cx)*cxx
                                                         -self.u4(c)*cx**3-3*self.u3(c)*cx*cxx)/(self.u2(c)+Wx),
                                      d*R**4*(1-cx)**3/(self.u2(c)+Wx))
        self.cx, self.cxx, self.cxxx = cx, cxx, cxxx
        return dict(cx_residual=r1, cx_newton_iterations=iterations, cxx_residual=r2, cxxx_residual=r3,
                    seconds=time.perf_counter()-started)

    def aggregate(self):
        D = np.asarray(self.model.D)
        cx, cxx, cxxx = self.cx, self.cxx, self.cxxx
        j1 = cx[:, :, 0]-1
        GH, GHp = np.sum(D*self.H, axis=-1), np.sum(D*self.Hp, axis=-1)
        lam = float(np.sum(D*self.low_mass))
        I2 = float(np.sum(D*self._apply(self.N, cxx)))
        K2 = float(np.sum(GH*j1))
        I3 = float(np.sum(D*self._apply(self.N, cxxx)))
        K3a, K3b = float(np.sum(GH*cxx[:, :, 0])), float(-np.sum(GHp*j1))
        return dict(C1=float(np.sum(D*(self.low_mass+self._apply(self.N, cx)))), C2=I2+K2, C3=I3+K3a+K3b,
                    Lambda=lam, C2_curvature=I2, C2_kink=K2, C3_integral=I3, C3_kink_cxx=K3a,
                    C3_kink_gprime=K3b, density_at_kink=float(np.sum(GH)))


def recursion_coefficients(model, nodes=None):
    rec = GenericHigherRecursion(model, nodes)
    convergence = rec.solve_all()
    return dict(**rec.aggregate(), convergence=convergence)
