# `NoiseModel`, the household problem with a piecewise-linear policy and continuous normal income noise. `impact(δ)` gives aggregate consumption after a one-time transfer δ (the exact nonlinear response); `derivatives()` gives C1, C2, C3.
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr

from integration import integrate_policy, lottery_matrix, impact_derivatives


class NoiseModel:
    def __init__(self, inputs, sigma, nodes=12):
        for name in ("a", "beta", "beta_weights", "P", "pz", "eps", "q", "base"):
            setattr(self, name, np.asarray(inputs[name], dtype=float).copy())
        self.r = float(inputs["r"])
        self.transfer = float(inputs["transfer"])
        self.annual_gdp = float(inputs["annual_gdp"])
        self.sd = float(sigma)
        self.mu = -.5 * self.sd**2
        self.na, self.nb, self.nz, self.nk = len(self.a), len(self.beta), self.P.shape[0], len(self.q)
        self.nodes = int(nodes)
        self.interpolation = "linear"
        self.calibration = inputs.get("calibration", "main estimated-arrival baseline")
        self.input_fingerprint = inputs.get("fingerprint", inputs.get("input_fingerprint", ""))
        self.support_mass = float(ndtr(8.) - ndtr(-8.))
        self.diagnostics = {}

    def set_policy(self, c):
        c = np.asarray(c, dtype=float).reshape(self.nb, self.nz, self.na)
        xp = c + self.a[None, None, :]
        if not np.isfinite(c).all() or np.any(c <= 0) or np.any(np.diff(xp, axis=-1) <= 0):
            raise ValueError("Invalid linear EGM policy")
        self.c_pts = c.copy()
        self.x_pts = xp

    def egm_map(self, c, nodes=None):
        self.set_policy(c)
        A = (1 + self.r) * self.a + self.transfer
        expected = np.empty_like(self.c_pts)
        for b in range(self.nb):
            for z in range(self.nz):
                expected[b, z] = integrate_policy(A, self.base[z], self.q,
                    self.x_pts[b, z], self.c_pts[b, z], self.mu, self.sd,
                    nodes=self.nodes if nodes is None else int(nodes), compute_c=False)["mu"]
        expected = np.einsum("zw,bwa->bza", self.P, expected)
        return 1 / (self.beta[:, None, None] * (1 + self.r) * expected)

    def solve_policy(self, warm=None, tol=1e-11, maxit=3000, memory=10):
        started = time.perf_counter()
        if warm is None:
            warm = .05 * ((1 + self.r) * self.a[None, None, :] + self.transfer + 1)
            warm = np.broadcast_to(warm, (self.nb, self.nz, self.na)).copy()
        current = np.asarray(warm).reshape(self.nb, self.nz, self.na).copy()
        history_x, history_f, residuals = [], [], []
        previous_safe = None
        for iteration in range(maxit):
            mapped = self.egm_map(current)
            f = mapped - current
            residual = float(np.max(np.abs(f)))
            if not np.isfinite(residual):
                raise RuntimeError("Nonfinite linear EGM residual")
            if residuals and residual > max(20 * residuals[-1], 1e-5) and previous_safe is not None:
                current = previous_safe.copy()
                history_x.clear(); history_f.clear()
                continue
            residuals.append(residual)
            if iteration % 20 == 0 or residual <= tol:
                print(f"[PE sigma={self.sd:g} na={self.na}] policy {iteration}: {residual:.4g}", flush=True)
            if residual <= tol:
                self.set_policy(current)
                checked = float(np.max(np.abs(self.egm_map(current) - current)))
                self.set_policy(current)
                if checked > tol:
                    raise RuntimeError("EGM verification failed")
                self.diagnostics["policy"] = dict(iterations=iteration + 1,
                    residual=checked, tolerance=tol, nodes_per_interval=self.nodes,
                    seconds=time.perf_counter() - started, residual_history=residuals,
                    method="safeguarded Anderson acceleration of the linear EGM map")
                return self.diagnostics["policy"]
            history_x.append(current.ravel().copy())
            history_f.append(f.ravel().copy())
            if len(history_x) > memory + 1:
                history_x.pop(0); history_f.pop(0)
            proposal = mapped.copy()
            if len(history_x) >= 2:
                dx = np.column_stack([history_x[j+1] - history_x[j] for j in range(len(history_x)-1)])
                df = np.column_stack([history_f[j+1] - history_f[j] for j in range(len(history_f)-1)])
                scale = np.linalg.norm(df, axis=0)
                keep = scale > 1e-16
                if np.any(keep):
                    ds = df[:, keep] / scale[keep]
                    gram = ds.T @ ds
                    gamma = np.linalg.solve(gram + 1e-10 * np.eye(gram.shape[0]), ds.T @ f.ravel()) / scale[keep]
                    proposal = (mapped.ravel() - (dx[:, keep] + df[:, keep]) @ gamma).reshape(current.shape)
            weight = 1.
            for _ in range(30):
                trial = weight * proposal + (1 - weight) * mapped
                try:
                    self.set_policy(trial)
                    break
                except ValueError:
                    weight *= .5
            else:
                raise RuntimeError("Could not construct a valid linear EGM update")
            previous_safe = mapped.copy()
            current = trial
        raise RuntimeError(f"EGM did not converge after {maxit} iterations")

    def verify_quadrature(self, refined_nodes=None):
        refined_nodes = self.nodes * 2 if refined_nodes is None else int(refined_nodes)
        before = self.c_pts.copy()
        mapped = self.egm_map(before, nodes=refined_nodes)
        self.set_policy(before)
        check = dict(nodes=refined_nodes, maximum_map_residual=float(np.max(np.abs(mapped-before))))
        self.diagnostics["quadrature"] = check
        return check

    def solve_distribution(self, tolerance=1e-14, *, method="forward",
                           maxit=100000, check_every=10):
        if method not in ("forward", "direct"):
            raise ValueError("Distribution method must be 'forward' or 'direct'")
        if not np.isfinite(tolerance) or tolerance <= 0 or maxit < 1 or check_every < 1:
            raise ValueError("Positive tolerance and iteration controls required")
        started = time.perf_counter()
        A = (1 + self.r) * self.a + self.transfer
        self.lotteries = {}
        self.D = np.zeros_like(self.c_pts)
        self.Dend = np.zeros_like(self.D)
        residuals, column_gaps, minimum, iterations = [], [], [], []
        construction_seconds = solver_seconds = 0.
        persistent = sp.kron(sp.csr_matrix(self.P.T), sp.eye(self.na), format="csr")
        for b in range(self.nb):
            construction_started = time.perf_counter()
            blocks = []
            for z in range(self.nz):
                L = lottery_matrix(A, self.base[z], self.q, self.x_pts[b, z],
                    self.c_pts[b, z], self.a, self.mu, self.sd)
                L = sp.csr_matrix(L)
                gap = float(np.max(np.abs(np.asarray(L.sum(axis=0)).ravel()-self.support_mass)))
                column_gaps.append(gap)
                if gap > 2e-10:
                    raise RuntimeError(f"Lottery mass error {gap}")
                self.lotteries[b, z] = L
                blocks.append(L)
            Q = (persistent @ sp.block_diag(blocks, format="csr")) / self.support_mass
            construction_seconds += time.perf_counter() - construction_started
            solver_started = time.perf_counter()
            if method == "direct":
                N = Q.shape[0]
                system = (sp.eye(N, format="csr") - Q).tolil()
                system[0, :] = np.ones(N)
                rhs = np.zeros(N); rhs[0] = 1
                d = np.asarray(spsolve(system.tocsc(), rhs))
                iterations.append(0)
            else:
                d = np.repeat(self.pz / self.na, self.na)
                for iteration in range(1, maxit + 1):
                    updated = Q @ d
                    if iteration % check_every == 0 or iteration == maxit:
                        converged = np.max(np.abs(updated - d)) < tolerance
                        d = updated
                        if converged:
                            break
                    else:
                        d = updated
                else:
                    raise RuntimeError(f"Stationary forward iteration did not converge in {maxit} updates")
                iterations.append(iteration)
            minimum.append(float(d.min()))
            if not np.isfinite(d).all() or d.min() < -1e-9:
                raise RuntimeError("Invalid stationary distribution")
            d = np.maximum(d, 0); d /= d.sum()
            residual = float(np.max(np.abs(Q @ d - d)))
            residuals.append(residual)
            if residual > tolerance:
                raise RuntimeError(f"Stationary residual {residual} exceeds tolerance")
            solver_seconds += time.perf_counter() - solver_started
            self.D[b] = self.beta_weights[b] * d.reshape(self.nz, self.na)
            for z in range(self.nz):
                self.Dend[b, z] = self.lotteries[b, z] @ self.D[b, z]
        description = ("stationary forward iteration" if method == "forward"
                       else "stationary sparse linear system")
        self.diagnostics["distribution"] = dict(method=description + "; exact integrated Young lotteries",
            residual=max(residuals), lottery_column_mass_gap=max(column_gaps),
            minimum_unclipped_mass=min(minimum), total_mass=float(self.D.sum()),
            beta_masses=self.D.sum(axis=(1,2)).tolist(), seconds=time.perf_counter()-started,
            tolerance=tolerance, iterations_by_beta=iterations,
            check_every=check_every if method == "forward" else None,
            construction_seconds=construction_seconds, solver_seconds=solver_seconds)
        return self.diagnostics["distribution"]

    def impact(self, delta=0.):
        A = (1 + self.r) * self.a + self.transfer + float(delta)
        total = 0.
        for b in range(self.nb):
            for z in range(self.nz):
                values = integrate_policy(A, self.base[z], self.q, self.x_pts[b, z],
                    self.c_pts[b, z], self.mu, self.sd, nodes=self.nodes, compute_mu=False)["c"]
                total += self.D[b, z] @ values
        return float(total)

    def derivatives(self, delta=0., only_C2=False):
        A = (1 + self.r) * self.a + self.transfer
        total = dict(C2=0.) if only_C2 else dict(C1=0., C2=0., C3=0., **{"lambda":0.})
        parts = []
        for b in range(self.nb):
            for z in range(self.nz):
                result = impact_derivatives(A, self.base[z], self.q,
                    self.x_pts[b,z], self.c_pts[b,z], self.D[b,z],
                    self.mu, self.sd, delta=float(delta), only_C2=only_C2)
                for key in total:
                    total[key] += float(result[key])
                parts.append({"beta_index":b,"z_index":z,**{k:float(v) for k,v in result.items() if np.ndim(v)==0}})
        return dict(delta=float(delta), **total, components=parts)

    def save(self, case):
        case = Path(case); case.mkdir(parents=True, exist_ok=True)
        arrays = {name:getattr(self,name) for name in
            ("a","beta","beta_weights","P","pz","eps","q","base","c_pts","x_pts","D","Dend")}
        np.savez_compressed(case / "model.npz", **arrays)
        metadata = dict(sigma=self.sd,mu=self.mu,r=self.r,transfer=self.transfer,
            annual_gdp=self.annual_gdp,na=self.na,nodes=self.nodes,interpolation=self.interpolation,
            boundary="continuous exact a'=0; no finite positive-saving snap",
            calibration=self.calibration,input_fingerprint=self.input_fingerprint,
            diagnostics=self.diagnostics)
        (case/"model_metadata.json").write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding="utf-8")

    @classmethod
    def load(cls, case):
        case = Path(case)
        meta = json.loads((case/"model_metadata.json").read_text(encoding="utf-8"))
        with np.load(case/"model.npz") as data:
            inputs = {name:data[name] for name in ("a","beta","beta_weights","P","pz","eps","q","base")}
            inputs.update({k:meta[k] for k in ("r","transfer","annual_gdp","calibration")})
            inputs["fingerprint"] = meta["input_fingerprint"]
            model = cls(inputs, meta["sigma"], nodes=meta["nodes"])
            for name in ("c_pts","x_pts","D","Dend"):
                setattr(model,name,data[name].copy())
        model.diagnostics = meta["diagnostics"]
        return model
