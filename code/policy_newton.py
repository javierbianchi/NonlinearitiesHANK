# Newton solver for the policy fixed point (fast convergence after a warm start).
from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator,gmres,splu

from integration import policy_intervals,quadrature_on_intervals


def policy_jacobian_matrices(model,nodes=None):
    if model.sd<=0 or getattr(model,"interpolation",None)!="linear":
        raise ValueError("This Newton helper requires positive continuous noise and linear policies")
    nodes=model.nodes if nodes is None else int(nodes)
    A=(1+model.r)*model.a+model.transfer
    matrices=[]
    for b in range(model.nb):
        row=[]
        for z in range(model.nz):
            xp,cp=model.x_pts[b,z],model.c_pts[b,z]
            pieces=policy_intervals(A,model.base[z],xp,cp,model.mu,model.sd)
            quad=quadrature_on_intervals(pieces,model.mu,model.sd,nodes=nodes)
            ip=np.asarray(quad["interval"],dtype=int)
            source=np.asarray(pieces["source"],dtype=int)[ip]
            atom=np.asarray(pieces["atom"],dtype=int)[ip]
            y=np.asarray(pieces["base"])[ip,None]*np.exp(quad["xi"])
            x=A[source,None]+y
            slope=np.asarray(pieces["slope"])[ip,None]
            c=np.asarray(pieces["c_ref"])[ip,None]+slope*(
                A[source,None]-np.asarray(pieces["x_ref"])[ip,None]+y)
            if not np.isfinite(c).all() or np.any(c<=0):
                raise ValueError("Nonpositive consumption in linear policy Jacobian")
            wt=quad["weight"]*model.q[atom,None]*(1-slope)/c**2
            rows=np.broadcast_to(source[:,None],x.shape).ravel()
            xx,ww=x.ravel(),wt.ravel()
            keep=xx>=xp[0]
            rows,xx,ww=rows[keep],xx[keep],ww[keep]
            index=np.clip(np.searchsorted(xp,xx,side="right")-1,0,model.na-2)
            fraction=(xx-xp[index])/(xp[index+1]-xp[index])
            matrix=sp.coo_matrix((np.r_[ww*(1-fraction),ww*fraction],
                (np.r_[rows,rows],np.r_[index,index+1])),
                shape=(model.na,model.na)).tocsr()
            matrix.eliminate_zeros()
            row.append(matrix)
        matrices.append(row)
    return matrices


def _newton_step(model,matrices,mapped,residual,tol):
    answer=np.empty_like(mapped)
    reports=[]
    R=1+model.r
    for b in range(model.nb):
        scale=model.beta[b]*R*mapped[b]**2
        size=model.nz*model.na
        def matvec(v):
            v=np.asarray(v).reshape(model.nz,model.na)
            integrated=np.array([matrices[b][z]@v[z] for z in range(model.nz)])
            return (v-scale*(model.P@integrated)).ravel()
        operator=LinearOperator((size,size),matvec=matvec,dtype=float)
        blocks=[]
        try:
            for z in range(model.nz):
                block=sp.eye(model.na,format="csc")-sp.diags(scale[z]*model.P[z,z])@matrices[b][z]
                blocks.append(splu(block.tocsc()))
            def precondition(v):
                v=np.asarray(v).reshape(model.nz,model.na)
                return np.array([blocks[z].solve(v[z]) for z in range(model.nz)]).ravel()
            preconditioner=LinearOperator((size,size),matvec=precondition,dtype=float)
        except RuntimeError:
            preconditioner=None
        iterations=[0]
        def callback(_):
            iterations[0]+=1
        step,info=gmres(operator,residual[b].ravel(),M=preconditioner,
                        rtol=1e-9,atol=tol*.001,restart=80,maxiter=80,
                        callback=callback,callback_type="pr_norm")
        linear_error=float(np.max(np.abs(matvec(step)-residual[b].ravel())))
        rhs=float(np.max(np.abs(residual[b])))
        if info and linear_error>max(tol*.01,rhs*1e-5):
            raise RuntimeError(f"Policy Newton GMRES failed: beta={b}, info={info}, error={linear_error}")
        answer[b]=step.reshape(model.nz,model.na)
        reports.append(dict(beta_index=b,info=int(info),iterations=iterations[0],maximum_linear_residual=linear_error))
    return answer,reports


def solve_policy_newton(model,warm=None,tol=1e-11,maxit=50,rebuild_every=3,verbose=True):
    started=time.perf_counter()
    shape=(model.nb,model.nz,model.na)
    if warm is None:
        warm=getattr(model,"c_pts",None)
    if warm is None:
        warm=np.broadcast_to(.05*((1+model.r)*model.a[None,None,:]+model.transfer+1),shape)
    current=np.asarray(warm,dtype=float).reshape(shape).copy()
    mapped=model.egm_map(current)
    maps,builds=1,0
    matrices=None
    residual_history=[]
    steps=[]
    for iteration in range(maxit+1):
        residual=mapped-current
        maximum=float(np.max(np.abs(residual)))
        if not np.isfinite(maximum):
            raise RuntimeError("Nonfinite PL-EGM residual")
        residual_history.append(maximum)
        if hasattr(model,"_save_iteration"):
            model._save_iteration(current,mapped,iteration,maximum,model.nodes)
        if verbose:
            print(f"[Newton sigma={model.sd:g} na={model.na}] {iteration}: residual={maximum:.12g}, seconds={time.perf_counter()-started:.2f}",flush=True)
        if maximum<=tol:
            checked=float(np.max(np.abs(model.egm_map(current)-current)));maps+=1
            model.set_policy(current)
            if checked>tol:
                raise RuntimeError(f"Independent final PL-EGM residual {checked} exceeds {tol}")
            result=dict(method="safeguarded Newton-Krylov on the continuous piecewise-linear EGM map",
                        iterations=iteration,maps=maps,matrix_builds=builds,residual=checked,
                        tolerance=tol,nodes_per_interval=model.nodes,
                        residual_history=residual_history,newton_steps=steps,
                        seconds=time.perf_counter()-started,interpolation="linear")
            model.diagnostics["policy"]=result
            return result
        if iteration==maxit:
            break
        if matrices is None or iteration%rebuild_every==0:
            model.set_policy(current)
            build_started=time.perf_counter()
            matrices=policy_jacobian_matrices(model)
            builds+=1
            if verbose:
                print(f"[Newton] derivative matrices {time.perf_counter()-build_started:.2f}s",flush=True)
        step,linear=_newton_step(model,matrices,mapped,residual,tol)
        accepted=False
        for power in range(16):
            weight=.5**power
            trial=current+weight*step
            try:
                trial_map=model.egm_map(trial);maps+=1
            except ValueError:
                continue
            trial_error=float(np.max(np.abs(trial_map-trial)))
            if np.isfinite(trial_error) and (trial_error<maximum*(1-1e-4*weight) or trial_error<=tol):
                current,mapped=trial,trial_map
                steps.append(dict(iteration=iteration,weight=weight,new_residual=trial_error,linear_solves=linear))
                accepted=True
                if trial_error>.7*maximum:
                    matrices=None
                break
        if not accepted:
            if matrices is not None and iteration%rebuild_every!=0:
                model.set_policy(current)
                matrices=policy_jacobian_matrices(model);builds+=1
                step,linear=_newton_step(model,matrices,mapped,residual,tol)
                for power in range(16):
                    weight=.5**power
                    trial=current+weight*step
                    try:
                        trial_map=model.egm_map(trial);maps+=1
                    except ValueError:
                        continue
                    error=float(np.max(np.abs(trial_map-trial)))
                    if np.isfinite(error) and error<maximum:
                        current,mapped=trial,trial_map
                        steps.append(dict(iteration=iteration,weight=weight,new_residual=error,linear_solves=linear,rebuild_retry=True))
                        accepted=True
                        break
            if not accepted:
                model.set_policy(current)
                raise RuntimeError(f"Safeguarded linear Newton step failed at residual {maximum}")
    model.set_policy(current)
    raise RuntimeError(f"PL-EGM Newton failed after {maxit} iterations; residual {residual_history[-1]}")
