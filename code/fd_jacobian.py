# Finite-difference household Jacobian, by the fake-news method.
from __future__ import annotations

import hashlib
import time

import numpy as np

from transition_paths import HouseholdPath, PiecewisePolicy


INPUTS = ('r', 'transfer', 'labor_scale', 'eps_beta')
OUTPUTS = ('C', 'A', 'lambda')


def make_compiled_household(model, T=200, *, workers=1, nodes=None):
    from integration_compiled import CompiledIncomeIntegration
    return HouseholdPath(model, T, workers=workers, nodes=nodes,
                               income_adapter=CompiledIncomeIntegration())


def _hash_arrays(model):
    return {name: hashlib.sha256(np.ascontiguousarray(getattr(model, name)).tobytes()).hexdigest()
            for name in ('a', 'base', 'q', 'P', 'beta', 'c_pts', 'x_pts', 'D', 'Dend')}


def _validate_baseline(hh):
    from transition_paths import IncomeIntegration
    m = hh.m
    if not isinstance(hh.adapter, IncomeIntegration):
        raise ValueError('This isolated FD benchmark requires the affine fixed-labor adapter')
    if hh.eis != 1 or hh.delta != 0 or hh.asset_offset != 0:
        raise ValueError('This benchmark requires log utility, zero mortality and zero asset offset')
    if getattr(m, 'labor', False) or hasattr(m, 'joint_P') or hasattr(m, 'beta_transition'):
        raise ValueError('This benchmark requires fixed labor and permanent discount types')
    if m.sd <= 0 or np.any(np.asarray(m.base) <= 0) or np.asarray(m.beta).ndim != 1:
        raise ValueError('Positive continuous noise/income and one-dimensional permanent beta are required')
    if np.asarray(m.q).ndim != 1:
        raise ValueError('This baseline benchmark requires the shared original-atom probability vector')
    if hh._context_paths:
        raise ValueError('Supply a household with no additional context paths')
    if not np.array_equal(hh.ss_policy.c, m.c_pts) or not np.array_equal(hh.ss_policy.x, m.x_pts):
        raise ValueError('Household stationary policy must equal the saved baseline policy')
    if not np.array_equal(hh.D_ss, m.D):
        raise ValueError('Household stationary distribution must equal the saved baseline distribution')


def _levels(hh, policy, r, transfer, labor_scale):
    if hasattr(hh.adapter, 'forward'):
        reports, dend, gap = hh._forward_direct(policy, hh.D_ss, r, transfer, labor_scale, -1)
    else:
        reports, lots, gap = hh._operators(policy, r, transfer, labor_scale, -1)
        dend = np.array([[lots[b, z] @ hh.D_ss[b, z]
                          for z in range(hh.m.nz)] for b in range(hh.m.nb)])
    return reports, dend, float(gap)


def build_fd_news(model_or_household, T=200, inputs=INPUTS, *, step=1e-5,
                  scheme='forward', workers=1, nodes=None, verbose=False,
                  mass_tolerance=2e-8):
    started = time.perf_counter()
    own_hh = not isinstance(model_or_household, HouseholdPath)
    hh = make_compiled_household(model_or_household, T, workers=workers, nodes=nodes) if own_hh else model_or_household
    try:
        _validate_baseline(hh)
        m = hh.m
        horizon = int(T)
        if horizon < 1:
            raise ValueError('Positive finite-difference news horizon required')
        inputs = tuple(inputs)
        if not inputs or any(name not in INPUTS for name in inputs) or len(set(inputs)) != len(inputs):
            raise ValueError(f'Input names must be distinct members of {INPUTS}')
        scheme = {'one_sided': 'forward', 'one-sided': 'forward', 'central': 'centered'}.get(scheme, scheme)
        if scheme not in ('forward', 'centered'):
            raise ValueError('scheme must be forward/one_sided or centered')
        steps = {name: float(step[name] if hasattr(step, 'keys') else step) for name in inputs}
        if any(not np.isfinite(h) or h <= 0 for h in steps.values()):
            raise ValueError('Every finite-difference step must be positive and finite')
        if not np.isfinite(mass_tolerance) or mass_tolerance <= 0:
            raise ValueError('mass_tolerance must be positive and finite')
        before = _hash_arrays(m)
        shape = hh.shape
        state_shape = (m.nb, m.nz)
        r0 = np.full(state_shape, m.r)
        tr0 = np.full(state_shape, m.transfer)
        om0 = np.ones(state_shape)
        eps0 = np.zeros(state_shape)
        ss = hh.ss_policy
        baseline_started = time.perf_counter()
        ghost = hh.backward_step(ss, r0, tr0, om0, eps0, date=-1)
        report0, dend0, base_mass_gap = _levels(hh, ss, r0, tr0, om0)
        baseline_seconds = time.perf_counter() - baseline_started
        baseline_residual = float(np.max(np.abs(ghost.c - ss.c)))
        news = {out: {} for out in OUTPUTS}
        dist = {}
        timings = {}
        mass_errors = {}
        maximum_lottery_gap = base_mass_gap
        map_calls = 1
        local_forward_calls = 1
        signs = (1.,) if scheme == 'forward' else (1., -1.)

        def recentered(policy, rr, tt, om, eps):
            mapped = hh.backward_step(policy, rr, tt, om, eps, date=-1)
            cc = ss.c + (mapped.c - ghost.c)
            xx = cc + m.a
            if np.any(cc <= 0) or not np.isfinite(cc).all() or np.any(np.diff(xx, axis=2) <= 0):
                raise ValueError('Invalid recentered policy; reduce the finite-difference step')
            return PiecewisePolicy(cc, xx)

        for name in inputs:
            input_started = time.perf_counter()
            h = steps[name]
            if h >= (1+m.r if name == 'r' else 1.) and scheme == 'centered':
                raise ValueError(f'Centered step makes the {name} input infeasible')
            branch_policies = {sign: ss for sign in signs}
            nd = np.empty((int(np.prod(shape)), horizon))
            nv = {out: np.empty(horizon) for out in OUTPUTS}
            for s in range(horizon):
                values = {}
                for sign in signs:
                    shock = sign * h
                    rr, tt, om, eps = r0, tr0, om0, eps0
                    if name == 'eps_beta' and s == 0:
                        eps = eps0 + shock
                        branch_policies[sign] = recentered(ss, rr, tt, om, eps)
                        map_calls += 1
                    elif s == 1 and name != 'eps_beta':
                        rr = r0 + shock if name == 'r' else r0
                        tt = tr0 + shock if name == 'transfer' else tr0
                        om = om0 + shock if name == 'labor_scale' else om0
                        branch_policies[sign] = recentered(ss, rr, tt, om, eps0)
                        map_calls += 1
                    elif s > 0:
                        branch_policies[sign] = recentered(branch_policies[sign], r0, tr0, om0, eps0)
                        map_calls += 1
                    rr = r0 + shock if s == 0 and name == 'r' else r0
                    tt = tr0 + shock if s == 0 and name == 'transfer' else tr0
                    om = om0 + shock if s == 0 and name == 'labor_scale' else om0
                    report, dend, gap = _levels(hh, branch_policies[sign], rr, tt, om)
                    values[sign] = (report, dend)
                    maximum_lottery_gap = max(maximum_lottery_gap, gap)
                    local_forward_calls += 1
                plus, dend_plus = values[1.]
                minus, dend_minus = (report0, dend0) if scheme == 'forward' else values[-1.]
                denominator = h if scheme == 'forward' else 2*h
                nv['C'][s] = float(np.sum(hh.D_ss * (plus['c'] - minus['c']))) / denominator
                nv['lambda'][s] = float(np.sum(hh.D_ss * (plus['lambda'] - minus['lambda']))) / denominator
                dend_derivative = (dend_plus - dend_minus) / denominator
                nv['A'][s] = float(np.sum(dend_derivative * m.a)) / m.support_mass
                nd[:, s] = hh.exog_forward(hh.survival * dend_derivative / m.support_mass).ravel()
            for out in OUTPUTS:
                news[out][name] = nv[out]
            dist[name] = nd
            mass_errors[name] = float(np.max(np.abs(nd.sum(axis=0))))
            if mass_errors[name] > mass_tolerance:
                raise RuntimeError(f'FD signed-news mass error {mass_errors[name]:.12g} for {name} '
                                   f'exceeds {mass_tolerance:g}; increase the step')
            timings[name] = time.perf_counter() - input_started
            if verbose:
                print(f'[local FD fake news] {scheme} {name} h={h:g}: {timings[name]:.3f}s', flush=True)
        unchanged = before == _hash_arrays(m)
        if not unchanged:
            raise RuntimeError('FD benchmark changed saved source-model arrays')
        metadata = dict(
            method='recentered local-backward ABRS finite-difference fake news',
            scheme=scheme, steps=steps, T=horizon, n_a=int(m.na), sigma=float(m.sd),
            nodes=hh.nodes, state_workers=hh.workers, dtype='float64', inputs=list(inputs),
            source_model_arrays_unchanged=unchanged, source_array_hashes=before,
            baseline_ghost_map_residual=baseline_residual,
            baseline_ghost_seconds=baseline_seconds,
            ghost_reused=True,
            ghost_recentering='Every backward map: saved_c + (perturbed_map - zero_shock_saved_policy_map)',
            current_cash_and_policy_reports='One-period nonlinear compiled operator at saved D; differences of conditional levels before aggregation',
            nonlinear_transition_paths_solved=0,
            backward_map_evaluations=map_calls,
            local_forward_evaluations=local_forward_calls,
            seconds_by_input=timings,
            maximum_lottery_mass_gap=maximum_lottery_gap,
            news_distribution_mass_errors=mass_errors,
            signed_distribution_mass_adjusted=False,
            signed_distribution_mass_tolerance=float(mass_tolerance),
            seconds=time.perf_counter()-started,
        )
        return dict(news=news, dist=dist, metadata=metadata)
    finally:
        if own_hh:
            hh.close()
