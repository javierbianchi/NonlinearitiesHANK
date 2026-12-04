# Recursion for the first derivative of the policy with respect to the transfer (Appendix B).
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres


def _level(x, xp, cp):
    clipped = np.clip(x, xp[0], xp[-1])
    value = np.interp(clipped, xp, cp)
    tail = (cp[-1]-cp[-2])/(xp[-1]-xp[-2])
    value = np.where(x > xp[-1], cp[-1]+tail*(x-xp[-1]), value)
    return np.where(x < xp[0], x, value)


class NoiseCx:

    def __init__(self, model, nodes=8):
        from integration import policy_intervals, quadrature_on_intervals, TRUNC
        if model.sd <= 0:
            raise ValueError("Cx validation requires strictly positive continuous noise")
        if getattr(model, "interpolation", "linear") != "linear":
            raise ValueError("This validation requires linear level interpolation")
        self.model, self.nodes = model, int(nodes)
        self.shape = (model.nb, model.nz, model.na)
        self.R = 1.0+model.r
        self.beta = np.asarray(model.beta)[:, None, None]
        self.u2 = -1.0/np.asarray(model.c_pts)**2
        A = self.R*np.asarray(model.a)+float(model.transfer)
        self.M, self.N = [], []
        self.low = np.zeros(self.shape)
        self.low_mass = np.zeros(self.shape)
        self.pl_u2 = np.zeros(self.shape)
        self.pl_slope = np.zeros(self.shape)
        self.density_euler = np.zeros(self.shape)
        self.density_consumption = np.zeros(self.shape)
        self.endpoint_euler = np.zeros(self.shape)
        self.endpoint_consumption = np.zeros(self.shape)
        started = time.perf_counter()
        for b in range(model.nb):
            rowM, rowN = [], []
            for z in range(model.nz):
                xp, cp = model.x_pts[b,z], model.c_pts[b,z]
                intervals = policy_intervals(A, model.base[z], xp, cp, model.mu, model.sd)
                quad = quadrature_on_intervals(intervals,model.mu,model.sd,nodes=self.nodes)
                ip = np.asarray(quad["interval"],int)
                source = np.asarray(intervals["source"],int)[ip]
                atom = np.asarray(intervals["atom"],int)[ip]
                B = np.asarray(intervals["base"])[ip]
                y = B[:,None]*np.exp(quad["xi"])
                x = A[source,None]+y
                slope = np.asarray(intervals["slope"])[ip]
                c = (np.asarray(intervals["c_ref"])[ip,None]
                     +slope[:,None]*(A[source,None]-np.asarray(intervals["x_ref"])[ip,None]+y))
                if not np.all(np.isfinite(c)) or np.any(c <= 0):
                    raise ValueError("Nonpositive consumption encountered in derivative integration")
                wt = np.asarray(quad["weight"])*np.asarray(model.q)[atom,None]
                rows = np.broadcast_to(source[:,None],x.shape).ravel()
                xx, ww = x.ravel(), wt.ravel()
                mu2 = -1.0/c.ravel()**2
                lo, hi = xx < xp[0], xx >= xp[-1]
                inside = ~(lo|hi)
                jj = np.clip(np.searchsorted(xp,xx[inside],side="right")-1,0,model.na-2)
                fraction = (xx[inside]-xp[jj])/(xp[jj+1]-xp[jj])
                rr = np.r_[rows[inside],rows[inside],rows[hi]]
                cc = np.r_[jj,jj+1,np.full(np.count_nonzero(hi),model.na-1)]
                plain = np.r_[ww[inside]*(1-fraction),ww[inside]*fraction,ww[hi]]
                weighted = np.r_[ww[inside]*mu2[inside]*(1-fraction),
                                 ww[inside]*mu2[inside]*fraction,ww[hi]*mu2[hi]]
                rowN.append(sp.coo_matrix((plain,(rr,cc)),shape=(model.na,model.na)).tocsr())
                rowM.append(sp.coo_matrix((weighted,(rr,cc)),shape=(model.na,model.na)).tocsr())
                self.low[b,z] = np.bincount(rows[lo],weights=ww[lo]*mu2[lo],minlength=model.na)
                self.low_mass[b,z] = np.bincount(rows[lo],weights=ww[lo],minlength=model.na)
                self.pl_u2[b,z] = np.bincount(rows,weights=(wt*(-1/c**2)*slope[:,None]).ravel(),minlength=model.na)
                self.pl_slope[b,z] = np.bincount(rows,weights=(wt*slope[:,None]).ravel(),minlength=model.na)
                score = -(1.0+(quad["xi"]-model.mu)/model.sd**2)/y
                self.density_euler[b,z] = np.bincount(rows,weights=(-wt/c*score).ravel(),minlength=model.na)
                self.density_consumption[b,z] = np.bincount(rows,weights=(-wt*c*score).ravel(),minlength=model.na)
                yl = np.asarray(model.base[z])*np.exp(model.mu-TRUNC*model.sd)
                yh = np.asarray(model.base[z])*np.exp(model.mu+TRUNC*model.sd)
                tail_pdf = np.exp(-.5*TRUNC**2)/(np.sqrt(2*np.pi)*model.sd)
                cl = _level(A[:,None]+yl,xp,cp)
                ch = _level(A[:,None]+yh,xp,cp)
                flux_c = (ch*tail_pdf/yh-cl*tail_pdf/yl)@model.q
                flux_u = (tail_pdf/(yh*ch)-tail_pdf/(yl*cl))@model.q
                self.endpoint_consumption[b,z],self.endpoint_euler[b,z] = flux_c,flux_u
                self.density_consumption[b,z] += flux_c
                self.density_euler[b,z] += flux_u
            self.M.append(rowM)
            self.N.append(rowN)
        self.build_seconds = time.perf_counter()-started

    def _apply(self, matrices, values):
        return np.asarray([[matrices[b][z]@values[b,z] for z in range(self.model.nz)]
                           for b in range(self.model.nb)])

    def _P(self, values):
        return np.einsum("zw,bwa->bza",self.model.P,values)

    def Wx(self, values):
        return self.beta*self.R**2*self._P(self.low+self._apply(self.M,values))

    def update(self, values):
        W = self.Wx(values)
        return W/(self.u2+W)

    def solve(self,tol=1e-11,maxit=40,verbose=True):
        model = self.model
        value = np.asarray([[np.r_[np.diff(model.c_pts[b,z])/np.diff(model.x_pts[b,z]),
                                     (model.c_pts[b,z,-1]-model.c_pts[b,z,-2])/(model.x_pts[b,z,-1]-model.x_pts[b,z,-2])]
                             for z in range(model.nz)] for b in range(model.nb)])
        value = np.clip(value,1e-8,1.0)
        history=[]
        started=time.perf_counter()
        for it in range(maxit+1):
            proposed=self.update(value)
            residual=proposed-value
            maximum=float(np.max(np.abs(residual)))
            history.append(maximum)
            if verbose:
                print(f"[Cx] n={self.nodes} iteration={it} residual={maximum:.3g}",flush=True)
            if maximum <= tol:
                self.cx=value
                return dict(iterations=it,residual=maximum,residual_history=history,
                            minimum=float(value.min()),maximum=float(value.max()),
                            seconds=time.perf_counter()-started,method="safeguarded_newton_krylov")
            if it == maxit:
                break
            W=self.Wx(value)
            factor=self.u2/(self.u2+W)**2*self.beta*self.R**2
            def apply(v):
                shaped=v.reshape(self.shape)
                return (shaped-factor*self._P(self._apply(self.M,shaped))).ravel()
            operator=LinearOperator((value.size,value.size),matvec=apply,dtype=float)
            step,info=gmres(operator,residual.ravel(),rtol=1e-9,atol=tol*.01,restart=60,maxiter=30)
            if info:
                raise RuntimeError(f"Cx GMRES did not converge: {info}")
            step=step.reshape(self.shape)
            accepted=False
            for power in range(12):
                trial=value+(.5**power)*step
                if np.all(np.isfinite(trial)) and trial.min()>0 and trial.max()<=1+1e-12:
                    gap=float(np.max(np.abs(self.update(trial)-trial)))
                    if gap < maximum:
                        value=trial
                        accepted=True
                        break
            if not accepted:
                value=proposed
        raise RuntimeError(f"Cx fixed point failed: residual {history[-1]}")

    def diagnostics(self,values=None):
        if values is None:
            values=self.cx
        D=np.asarray(self.model.D)
        if D.shape != self.shape or not np.isclose(D.sum(),1.,atol=1e-10,rtol=0):
            raise ValueError("Beginning distribution does not match policy/model grid")
        aggregate_recursive=float(np.sum(D*(self.low_mass+self._apply(self.N,values))))
        aggregate_pl=float(np.sum(D*self.pl_slope))
        aggregate_density=float(np.sum(D*self.density_consumption))
        W_recursive=self.Wx(values)
        W_pl=self.beta*self.R**2*self._P(self.pl_u2)
        W_density=self.beta*self.R**2*self._P(self.density_euler)
        implied=W_pl/(self.u2+W_pl)
        implied_density=W_density/(self.u2+W_density)
        rel=np.abs(W_density-W_pl)/np.maximum(np.abs(W_pl),1e-12)
        return dict(sd_xi=float(self.model.sd),n_a=int(self.model.na),nodes=self.nodes,
                    interpolation="linear",Cx_interpolation="linear between level-policy cash knots",
                    Cx_upper_boundary="constant last recursive Cx value",
                    C1_recursive=aggregate_recursive,C1_represented_PL=aggregate_pl,
                    C1_density=aggregate_density,
                    relative_C1_recursive_vs_PL=(aggregate_recursive-aggregate_pl)/abs(aggregate_pl),
                    relative_C1_density_vs_PL=(aggregate_density-aggregate_pl)/abs(aggregate_pl),
                    max_Wx_density_vs_PL_absolute=float(np.max(np.abs(W_density-W_pl))),
                    max_Wx_density_vs_PL_relative=float(np.max(rel)),
                    max_Wx_recursive_vs_density_relative=float(np.max(np.abs(W_recursive-W_density)/np.maximum(np.abs(W_density),1e-12))),
                    max_Cx_recursive_vs_level_Euler_implied=float(np.max(np.abs(values-implied))),
                    max_Cx_recursive_vs_Euler_density_implied=float(np.max(np.abs(values-implied_density))),
                    max_Euler_implied_Cx_density_vs_PL=float(np.max(np.abs(implied-implied_density))),
                    C1_Euler_density_implied=float(np.sum(D*(self.low_mass+self._apply(self.N,implied_density)))),
                    max_fixed_point_residual=float(np.max(np.abs(self.update(values)-values))),
                    maximum_endpoint_consumption_correction=float(np.max(np.abs(self.endpoint_consumption))),
                    maximum_endpoint_Euler_correction=float(np.max(np.abs(self.endpoint_euler))),
                    build_seconds=self.build_seconds,
                    interpretation=("Recursive linearly interpolated Cx approximates the smooth Euler derivative; "
                                    "PL and density columns differentiate the represented linear level policy. "
                                    "Their finite-grid agreement is measured, not assumed."))
