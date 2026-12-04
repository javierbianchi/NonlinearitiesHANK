# Faster solver routines (EGM map, policy Jacobian, warm-started distribution) for those large cases.
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,json,hashlib
import numpy as np
import scipy.sparse as sp
from household_model import NoiseModel
from integration_compiled import CompiledIncomeIntegration
from integration import policy_intervals,quadrature_on_intervals
ORIGINAL_EGM=NoiseModel.egm_map

def fast_egm_map(self,c,nodes=None):
 self.set_policy(c)
 used_nodes=self.nodes if nodes is None else int(nodes)
 if not hasattr(self,'_compiled_integrators'):self._compiled_integrators={}
 key=used_nodes
 if key not in self._compiled_integrators:
  table={}
  for b in range(self.nb):
   for z in range(self.nz):
    backend=CompiledIncomeIntegration();backend._rule(self.mu,self.sd,used_nodes);table[b,z]=backend
  self._compiled_integrators[key]=table
 A=(1+self.r)*self.a+self.transfer
 expected=np.empty_like(self.c_pts)
 def one(pair):
  b,z=pair
  out=self._compiled_integrators[key][b,z].expectation(A,self.base[z],self.q,self.x_pts[b,z],self.c_pts[b,z],self.mu,self.sd,nodes=used_nodes,eis=1.,context={'model':self},compute_mu=True,compute_c=False)
  return b,z,out['mu']
 with ThreadPoolExecutor(max_workers=getattr(self,"state_workers",4)) as pool:
  for b,z,mu in pool.map(one,[(b,z) for b in range(self.nb) for z in range(self.nz)]):expected[b,z]=mu
 return 1/(self.beta[:,None,None]*(1+self.r)*np.einsum('zw,bwa->bza',self.P,expected))

def chunked_policy_jacobian_matrices(model,nodes=None,chunk_size=128):
 if model.sd<=0 or getattr(model,'interpolation',None)!='linear':raise ValueError('Expected positive noise and linear policies')
 nodes=model.nodes if nodes is None else int(nodes)
 A=(1+model.r)*model.a+model.transfer
 matrices=[];started=time.perf_counter()
 for b in range(model.nb):
  row=[]
  for z in range(model.nz):
   xp,cp=model.x_pts[b,z],model.c_pts[b,z];chunks=[]
   for start in range(0,len(A),chunk_size):
    part=A[start:start+chunk_size]
    pieces=policy_intervals(part,model.base[z],xp,cp,model.mu,model.sd)
    quad=quadrature_on_intervals(pieces,model.mu,model.sd,nodes=nodes)
    ip=np.asarray(quad['interval'],dtype=int);source=np.asarray(pieces['source'],dtype=int)[ip];atom=np.asarray(pieces['atom'],dtype=int)[ip]
    y=np.asarray(pieces['base'])[ip,None]*np.exp(quad['xi']);x=part[source,None]+y;slope=np.asarray(pieces['slope'])[ip,None]
    cons=np.asarray(pieces['c_ref'])[ip,None]+slope*(part[source,None]-np.asarray(pieces['x_ref'])[ip,None]+y)
    if not np.isfinite(cons).all() or np.any(cons<=0):raise ValueError('Invalid consumption in chunked original Jacobian')
    wt=quad['weight']*model.q[atom,None]*(1-slope)/cons**2
    rows=np.broadcast_to(source[:,None],x.shape).ravel();xx,ww=x.ravel(),wt.ravel();keep=xx>=xp[0];rows,xx,ww=rows[keep],xx[keep],ww[keep]
    index=np.clip(np.searchsorted(xp,xx,side='right')-1,0,model.na-2);fraction=(xx-xp[index])/(xp[index+1]-xp[index])
    matrix=sp.coo_matrix((np.r_[ww*(1-fraction),ww*fraction],(np.r_[rows,rows],np.r_[index,index+1])),shape=(len(part),model.na)).tocsr();matrix.eliminate_zeros();chunks.append(matrix)
   matrix=sp.vstack(chunks,format='csr');row.append(matrix)
   print(f'[chunked original Jacobian] beta={b} state={z} nnz={matrix.nnz} seconds={time.perf_counter()-started:.2f}',flush=True)
  matrices.append(row)
 return matrices

def save_iteration(stage,current,mapped,iteration,residual,nodes):
 stage=Path(stage)
 tmp=stage/'newton_checkpoint.tmp.npz'
 np.savez_compressed(tmp,c_pts=current,mapped=mapped,iteration=iteration,residual=residual,nodes=nodes)
 tmp.replace(stage/'newton_checkpoint.npz')
 (stage/'newton_checkpoint.json').write_text(json.dumps(dict(iteration=iteration,residual=residual,nodes=nodes,recorded_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),c_pts_sha256=hashlib.sha256(np.ascontiguousarray(current).tobytes()).hexdigest()),indent=2))

from scipy.sparse.linalg import spsolve
from integration import lottery_matrix

def warm_solve_distribution(self, tolerance=1e-14, *, method="forward",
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
        print(f"[distribution] beta_index={b} start", flush=True)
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
            if hasattr(self, "_distribution_warm_start"):
                d = np.asarray(self._distribution_warm_start[b], dtype=float).reshape(-1).copy()
                if not np.isfinite(d).all() or np.min(d)<0 or d.sum()<=0:
                    raise ValueError("Invalid warm stationary distribution")
                d /= d.sum()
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
        print(f"[distribution] beta_index={b} done iterations={iterations[-1]} residual={residual:.4g} seconds={time.perf_counter()-started:.1f}", flush=True)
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
