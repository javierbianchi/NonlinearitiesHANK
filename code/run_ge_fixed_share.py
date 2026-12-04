# GE with the constrained set fixed at its steady state (Figure 6).
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '1')
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import integration as I
from integration_compiled import CompiledIncomeIntegration, _mass
from household_jacobian import PAPER_JACOBIAN, load_jacobians
from household_model import NoiseModel
from transition_paths import GEAdapter, HouseholdPath
from run_ge_paper import one_shock, parameters

WORK = Path(__file__).resolve().parents[1]


@njit(cache=True)
def _fixed_set_kernel(A, base, q, xp, cp, grid, mu, sd, A_ss, base_ss, xbar_ss, D):
    na = len(A); nk = len(base); npieces = len(xp)
    C = np.zeros(na); Lam = np.zeros(na); forced = np.zeros(na)
    Dend = np.zeros(len(grid)); source_mass = np.zeros(na)
    lo0 = mu-8*sd; hi0 = mu+8*sd
    for i in range(na):
        gap_ss = xbar_ss-A_ss[i]
        for k in range(nk):
            cut = lo0
            if gap_ss > 0:
                cut = min(max(math.log(gap_ss/base_ss[k]), lo0), hi0)
            if cut > lo0:
                mass = _mass((lo0-mu)/sd, (cut-mu)/sd)
                first_moment = base[k]*math.exp(mu+.5*sd*sd)*_mass((lo0-mu-sd*sd)/sd, (cut-mu-sd*sd)/sd)
                C[i] += q[k]*(mass*(A[i]-grid[0])+first_moment)
                Lam[i] += q[k]*mass
                forced[i] += q[k]*mass
                source_mass[i] += q[k]*mass
                Dend[0] += q[k]*mass*D[i]
            lo = cut; hi = hi0
            if hi <= lo:
                continue
            first = np.searchsorted(xp, A[i]+base[k]*math.exp(lo), side='right')
            last = np.searchsorted(xp, A[i]+base[k]*math.exp(hi), side='left')
            for piece in range(first, last+1):
                left = lo; right = hi
                if piece > 0:
                    gap = xp[piece-1]-A[i]
                    if gap > 0:
                        left = max(left, math.log(gap/base[k]))
                if piece < npieces:
                    gap = xp[piece]-A[i]
                    if gap <= 0:
                        continue
                    right = min(right, math.log(gap/base[k]))
                if right <= left:
                    continue
                if piece == 0:
                    slope = 1.; xref = grid[0]; cref = 0.
                else:
                    j = min(piece-1, npieces-2)
                    slope = (cp[j+1]-cp[j])/(xp[j+1]-xp[j])
                    kk = npieces-1 if piece == npieces else j
                    xref = xp[kk]; cref = cp[kk]
                mass = _mass((left-mu)/sd, (right-mu)/sd)
                first_moment = base[k]*math.exp(mu+.5*sd*sd)*_mass((left-mu-sd*sd)/sd, (right-mu-sd*sd)/sd)
                source_mass[i] += q[k]*mass
                C[i] += q[k]*(mass*(cref+slope*(A[i]-xref))+slope*first_moment)
                if piece == 0:
                    Lam[i] += q[k]*mass
                    cell = 0; lower_weight = mass
                elif piece == npieces:
                    cell = len(grid)-2; lower_weight = 0.
                else:
                    cell = piece-1
                    expected_a = mass*(xref-cref+(1-slope)*(A[i]-xref))+(1-slope)*first_moment
                    lower_weight = (grid[cell+1]*mass-expected_a)/(grid[cell+1]-grid[cell])
                    lower_weight = min(max(lower_weight, 0.), mass)
                Dend[cell] += q[k]*lower_weight*D[i]
                Dend[cell+1] += q[k]*(mass-lower_weight)*D[i]
    return C, Lam, forced, Dend, source_mass


class FixedConstrainedSetHousehold(HouseholdPath):

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.fix_set = True
        self.forced_share = None
        self._A_ss = np.ascontiguousarray((1+self.m.r)*self.m.a+self.m.transfer, float)

    def t0_state(self, policy, D, r, transfer, labor_scale, b, z, fix=True):
        m = self.m; grid = np.ascontiguousarray(m.a, float)
        base_ss = np.ascontiguousarray(self._state(m.base, b, z), float)
        q = np.ascontiguousarray(self._state(m.q, b, z), float)
        A = np.ascontiguousarray((1+float(r[b, z]))*grid+float(transfer[b, z]))
        xbar = float(self.ss_policy.x[b, z, 0]) if fix else -np.inf
        return _fixed_set_kernel(A, base_ss*float(labor_scale[b, z]), q,
            np.ascontiguousarray(policy.x[b, z], float), np.ascontiguousarray(policy.c[b, z], float), grid,
            float(m.mu), float(m.sd), self._A_ss, base_ss, xbar, np.ascontiguousarray(D[b, z], float))

    def _forward_direct(self, policy, D, r, transfer, labor_scale, date, targeting=None):
        if date != 0 or not self.fix_set:
            return super()._forward_direct(policy, D, r, transfer, labor_scale, date, targeting)
        if targeting is not None or self._context_paths:
            raise NotImplementedError('Fixed constrained set: uniform transfer, exogenous-labor closure only')
        m = self.m; support = float(I._normal_mass(-I.TRUNC, I.TRUNC))
        reports = {'c': np.zeros(self.shape), 'lambda': np.zeros(self.shape)}
        Dend = np.empty(self.shape); gap = 0.; forced = 0.
        for b in range(m.nb):
            for z in range(m.nz):
                C, Lam, F, end, mass = self.t0_state(policy, D, r, transfer, labor_scale, b, z)
                reports['c'][b, z] = C; reports['lambda'][b, z] = Lam; Dend[b, z] = end
                gap = max(gap, float(np.max(np.abs(mass-support))))
                forced += float(D[b, z]@F)
        if gap > 2e-10:
            raise RuntimeError(f'Fixed-set lottery mass error {gap}')
        self.forced_share = forced
        return reports, Dend, gap


def kernel_checks(model, workers):
    compiled = CompiledIncomeIntegration()
    out = {}
    with FixedConstrainedSetHousehold(model, T=4, income_adapter=compiled, workers=1) as hh:
        m = model; ss = hh.ss_policy
        shape = (m.nb, m.nz)
        r = np.full(shape, m.r); tr = np.full(shape, m.transfer+.04); ls = np.full(shape, 1.013)
        worst = dict(c=0., lam=0., Dend=0.)
        for b in range(m.nb):
            for z in range(m.nz):
                C, Lam, F, end, _ = hh.t0_state(ss, hh.D_ss, r, tr, ls, b, z, fix=False)
                A = (1+m.r)*m.a+m.transfer+.04
                ref, ref_end, _ = compiled.forward(A, hh._state(m.base, b, z)*1.013, m.q, ss.x[b, z], ss.c[b, z],
                    m.a, m.mu, m.sd, hh.D_ss[b, z], nodes=hh.nodes, eis=hh.eis,
                    context=hh._context(b, z, 0, m.r, m.transfer+.04, 1.013))
                worst['c'] = max(worst['c'], float(np.max(np.abs(C-ref['c']))))
                worst['lam'] = max(worst['lam'], float(np.max(np.abs(Lam-ref['lambda']))))
                worst['Dend'] = max(worst['Dend'], float(np.max(np.abs(end-ref_end))))
        out['restriction_off_vs_compiled'] = worst
        r = np.full(shape, m.r); tr = np.full(shape, m.transfer); ls = np.ones(shape)
        reports, Dend, _ = hh._forward_direct(ss, hh.D_ss, r, tr, ls, 0)
        steady, lots, _ = hh.steady_operators()
        Dss = np.array([[lots[b, z]@hh.D_ss[b, z] for z in range(m.nz)] for b in range(m.nb)])
        out['restriction_on_steady_state'] = dict(
            C_gap=float(abs(np.sum(hh.D_ss*reports['c'])-np.sum(hh.D_ss*steady['c']))),
            Lambda_gap=float(abs(np.sum(hh.D_ss*reports['lambda'])-np.sum(hh.D_ss*steady['lambda']))),
            Dend_gap=float(np.max(np.abs(Dend-Dss))),
            forced_share=float(hh.forced_share),
            steady_state_constrained_share=float(np.sum(hh.D_ss*steady['lambda'])))
    w = out['restriction_off_vs_compiled']; s = out['restriction_on_steady_state']
    if max(w.values()) > 1e-12 or max(s['C_gap'], s['Lambda_gap'], s['Dend_gap']) > 1e-12:
        raise RuntimeError(f'Fixed-set kernel check failed: {out}')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-root', type=Path, default=WORK/'results',
                        help='results folder holding the model case, Jacobian and GE cases')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--size', type=float, default=.01, help='transfer, share of annual GDP')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--tolerance', type=float, default=1e-8)
    args = parser.parse_args()
    root = args.data_root.resolve()
    out = (args.out or root/'ge_fixed_share').resolve(); out.mkdir(parents=True, exist_ok=True)
    case = root/'na800/sd0.005'
    review = root/'paper_review'
    saved_case = review/'revised_results/GE/cases/ge1_baseline'/('transfer_'+format(args.size, '.12g'))
    jacobian = PAPER_JACOBIAN
    plan = json.loads((review/'ge_scenario_plan.json').read_text())
    spec = next(s for s in plan['scenarios'] if s['id'] == 'ge1_baseline')
    T = 200; started = time.perf_counter()

    model = NoiseModel.load(case)
    summary = dict(description="GE baseline transfer of 1% of annual GDP with the constrained set fixed at t=0.", data_root=str(root), model_case=str(case),
                   saved_nonlinear_case=str(saved_case), size_share_annual_gdp=args.size, T=T,
                   model_sha256=hashlib.sha256((case/'model.npz').read_bytes()).hexdigest())
    summary['kernel_checks'] = kernel_checks(model, args.workers)
    print('[checks] kernel', json.dumps(summary['kernel_checks']), flush=True)

    with np.load(saved_case/'paths.npz') as f:
        saved = {k: f[k].copy() for k in f.files}
    saved_meta = json.loads((saved_case/'metadata.json').read_text())

    compiled = CompiledIncomeIntegration()
    with HouseholdPath(model, T=T, income_adapter=compiled, workers=args.workers) as hh:
        params = parameters(spec, model)
        if any(params[k] != saved_meta['parameters'][k] for k in params if k in saved_meta['parameters']):
            raise RuntimeError(f"Parameters differ from the saved baseline: {params} vs {saved_meta['parameters']}")
        ordinary = GEAdapter(hh, params)
        replay = hh.run(r=saved['nl__r'], transfer=saved['nl__Tr'], labor_scale=saved['nl__labor_scale'],
                        eps_beta=saved['nl__eps_beta'])
        replay_gap = float(np.max(np.abs(replay['C']-saved['nl__C'])))
        shock = one_shock(T, 'fiscal', 4*ordinary.Y_ss*args.size)
        linear = ordinary.linear_solution(shock, load_jacobians(jacobian))
        lin = linear['path_deviations']
        linear_gap = max(float(np.max(np.abs(lin[k]-saved['lin__'+k]))) for k in ('Y', 'C', 'r_ante', 'pi'))
        ss = {'Y': ordinary.Y_ss, 'C': ordinary.C_ss, 'N': ordinary.Y_ss, 'B': ordinary.B_ss, 'r_ante': ordinary.r_ss,
              'i': ordinary.r_ss, 'pi': 0., 'Lambda': float(np.sum(hh.D_ss*hh.steady_operators()[0]['lambda']))}
    summary['replay_nonlinear_C_max_gap'] = replay_gap
    summary['linear_vs_saved_max_gap'] = linear_gap
    print(f'[checks] replay C gap {replay_gap:.3g}, linear gap {linear_gap:.3g}', flush=True)
    if replay_gap > 1e-10 or linear_gap > 1e-10:
        raise RuntimeError('Saved baseline is not reproduced; wrong data root or model case?')

    with FixedConstrainedSetHousehold(model, T=T, income_adapter=CompiledIncomeIntegration(),
                                      workers=args.workers) as fixed_hh:
        fixed = GEAdapter(fixed_hh, params)
        solution = None
        for broyden in (True, False):
            try:
                solution = fixed.solve(shock, jacobians=linear['jacobian'], initial_guess=saved['U'],
                                       tol=args.tolerance, maxit=60, broyden=broyden)
                break
            except RuntimeError as error:
                print(f'[GE] broyden={broyden} failed: {error}', flush=True)
        if solution is None:
            raise RuntimeError('Fixed-set GE did not converge')
        forced_share = float(fixed_hh.forced_share)
    fix = solution['paths']

    frame = {'quarter': np.arange(T)}
    for key in ('Y', 'C', 'N', 'r_ante', 'pi', 'i', 'B', 'Lambda'):
        frame[key+'_lin'] = np.asarray(lin[key])
        frame[key+'_nl'] = np.asarray(saved['nl__'+key])-ss[key]
        frame[key+'_fix'] = np.asarray(fix[key])-ss[key]
    frame = pd.DataFrame(frame)
    frame.to_csv(out/'ge1_baseline_fixed_share_irf_1pct.csv', index=False)
    np.savez_compressed(out/'paths.npz', U=solution['U'],
                        **{'fix__'+k: v for k, v in fix.items() if isinstance(v, np.ndarray) and v.shape == (T,)})

    y0 = {tag: float(frame['Y_'+tag].iloc[0]) for tag in ('lin', 'nl', 'fix')}
    y4 = {tag: float(frame['Y_'+tag].iloc[:4].sum()) for tag in ('lin', 'nl', 'fix')}
    summary.update(
        forced_share_t0=forced_share, steady_state_constrained_share=ss['Lambda'],
        impact_output=y0, first_year_output_sum=y4,
        impact_ratio_lin_over_nl=y0['lin']/y0['nl'], impact_ratio_fix_over_nl=y0['fix']/y0['nl'],
        impact_gap_share_explained_by_fixed_set=(y0['fix']-y0['nl'])/(y0['lin']-y0['nl']),
        first_year_gap_share_explained_by_fixed_set=(y4['fix']-y4['nl'])/(y4['lin']-y4['nl']),
        real_rate_impact_annualized_pct={tag: float(400*frame['r_ante_'+tag].iloc[0]) for tag in ('lin', 'nl', 'fix')},
        inflation_impact_annualized_pct={tag: float(400*frame['pi_'+tag].iloc[0]) for tag in ('lin', 'nl', 'fix')},
        maximum_target_residual=float(solution['residual']),
        maximum_goods_market_residual=float(np.max(np.abs(fix['goods_mkt']))),
        nonlinear_method=solution['method'], iterations=int(solution['iterations']),
        residual_evaluations=int(solution['residual_evaluations']), seconds=time.perf_counter()-started)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: summary[k] for k in ('forced_share_t0', 'impact_output', 'impact_ratio_lin_over_nl',
        'impact_ratio_fix_over_nl', 'impact_gap_share_explained_by_fixed_set', 'maximum_target_residual',
        'iterations', 'seconds')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
