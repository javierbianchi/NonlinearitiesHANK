# The numerical core. It integrates the policy over the normal income noise interval by interval, builds the Young lottery matrix for the distribution, and gives the exact derivatives of the impact response. Almost every other file imports it.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import log_ndtr, ndtr, roots_legendre

TRUNC = 8.0
_RULES = {}


def _normal_mass(lo, hi):
    lo, hi = np.broadcast_arrays(np.asarray(lo, float), np.asarray(hi, float))
    reflect = lo >= 0
    left, right = np.where(reflect, -hi, lo), np.where(reflect, -lo, hi)
    return np.maximum(ndtr(right)-ndtr(left), 0.)


def _log_normal_mass(lo, hi):
    lo, hi = np.broadcast_arrays(np.asarray(lo, float), np.asarray(hi, float))
    upper = np.where(lo >= 0, log_ndtr(-lo), log_ndtr(hi))
    lower = np.where(lo >= 0, log_ndtr(-hi), log_ndtr(lo))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = upper + np.log(-np.expm1(np.minimum(lower-upper, 0.)))
    return np.where(hi > lo, result, -np.inf)


def _inputs(A, base, q, xp, cp):
    A, base, q, xp, cp = [np.asarray(x, dtype=float) for x in (A, base, q, xp, cp)]
    if any(x.ndim != 1 for x in (A, base, q, xp, cp)):
        raise ValueError("A, base, q, xp and cp must be one-dimensional")
    if len(xp) < 2 or xp.shape != cp.shape or base.shape != q.shape:
        raise ValueError("Incompatible policy/component arrays")
    if any(not np.isfinite(x).all() for x in (A, base, q, xp, cp)):
        raise ValueError("Nonfinite input")
    if np.any(np.diff(xp) <= 0) or np.any(base <= 0) or np.any(q < 0):
        raise ValueError("Nonincreasing cash knots or invalid income components")
    if abs(xp[0]-cp[0]) > 8*np.finfo(float).eps*max(1., abs(xp[0])):
        raise ValueError("The first policy knot must have exact zero minimum saving")
    return A, base, q, xp, cp


def _policy_coefficients(x, xp, cp):
    slopes = np.diff(cp)/np.diff(xp)
    piece = np.searchsorted(xp, x, side="right")
    index = np.clip(piece-1, 0, len(xp)-2)
    slope = slopes[index]
    ref_index = np.where(piece == len(xp), len(xp)-1, index)
    x_ref, c_ref = xp[ref_index], cp[ref_index]
    lower = piece == 0
    return np.where(lower, 1., slope), np.where(lower, 0., x_ref), np.where(lower, 0., c_ref)


def _eval_policy(x, xp, cp):
    slope, x_ref, c_ref = _policy_coefficients(x, xp, cp)
    return c_ref + slope*(x-x_ref)


def policy_intervals(A, base, xp, cp, mu, sd, extra_knots=None):
    A, base, _, xp, cp = _inputs(A, base, np.ones_like(base), xp, cp)
    if not np.isfinite(mu) or not np.isfinite(sd) or sd <= 0:
        raise ValueError("policy_intervals requires positive finite noise sd")
    breaks = xp if extra_knots is None else np.unique(np.r_[xp, extra_knots])
    cond_A, cond_base = np.repeat(A, len(base)), np.tile(base, len(A))
    lo, hi = mu-TRUNC*sd, mu+TRUNC*sd
    ylo, yhi = cond_base*np.exp(lo), cond_base*np.exp(hi)
    first = np.searchsorted(breaks, cond_A+ylo, side="right")
    last = np.searchsorted(breaks, cond_A+yhi, side="left")
    counts = np.maximum(last-first+1, 0)
    pair = np.repeat(np.arange(len(cond_A)), counts)
    start = np.cumsum(counts)-counts
    segment = np.repeat(first, counts)+np.arange(len(pair))-np.repeat(start, counts)
    left_cash = np.where(segment > 0, breaks[np.clip(segment-1, 0, len(breaks)-1)], -np.inf)
    right_cash = np.where(segment < len(breaks), breaks[np.clip(segment, 0, len(breaks)-1)], np.inf)
    left = np.maximum(ylo[pair], left_cash-cond_A[pair])
    right = np.minimum(yhi[pair], right_cash-cond_A[pair])
    keep = right > left
    pair, left, right = pair[keep], left[keep], right[keep]
    log_left, log_right = np.log(left/cond_base[pair]), np.log(right/cond_base[pair])
    keep = log_right > log_left
    pair, left, right, log_left, log_right = [x[keep] for x in (pair, left, right, log_left, log_right)]
    midpoint = cond_A[pair] + .5*(left+right)
    slope, x_ref, c_ref = _policy_coefficients(midpoint, xp, cp)
    return dict(source=pair//len(base), atom=pair % len(base),
                A=cond_A[pair], base=cond_base[pair],
                log_left=log_left, log_right=log_right,
                slope=slope, x_ref=x_ref, c_ref=c_ref,
                n_source=len(A), n_atoms=len(base))


def quadrature_on_intervals(intervals, mu, sd, nodes=12, max_standard_width=2.):
    if int(nodes) != nodes or nodes < 1 or max_standard_width <= 0:
        raise ValueError("Invalid quadrature resolution")
    if nodes not in _RULES:
        _RULES[nodes] = roots_legendre(nodes)
    gx, gw = _RULES[nodes]
    lo, hi = intervals["log_left"], intervals["log_right"]
    count = np.maximum(np.ceil((hi-lo)/(max_standard_width*sd)).astype(int), 1)
    which = np.repeat(np.arange(len(lo)), count)
    first = np.cumsum(count)-count
    part = np.arange(len(which))-np.repeat(first, count)
    width = (hi[which]-lo[which])/count[which]
    left, right = lo[which]+part*width, lo[which]+(part+1)*width
    half, mid = .5*(right-left), .5*(left+right)
    xi = mid[:, None]+half[:, None]*gx
    weight = half[:, None]*gw*np.exp(-.5*((xi-mu)/sd)**2)/(sd*np.sqrt(2*np.pi))
    mass = _normal_mass((left-mu)/sd, (right-mu)/sd)
    raw = weight.sum(axis=1)
    weight *= np.divide(mass, raw, out=np.zeros_like(mass), where=raw > 0)[:, None]
    return dict(interval=which, xi=xi, weight=weight)


def _moments(intervals, mu, sd):
    lo, hi = (intervals["log_left"]-mu)/sd, (intervals["log_right"]-mu)/sd
    log_mass = _log_normal_mass(lo, hi)
    log_first = np.log(intervals["base"])+mu+.5*sd**2+_log_normal_mass(lo-sd, hi-sd)
    mass = np.exp(log_mass)
    with np.errstate(invalid="ignore"):
        mean_y = np.exp(log_first-log_mass)
    zero = ~np.isfinite(log_mass)
    if zero.any():
        mid = intervals["base"]*np.exp(.5*(intervals["log_left"]+intervals["log_right"]))
        mean_y = np.where(zero, mid, mean_y)
    return mass, np.exp(log_first), mean_y


def _conditional_consumption(intervals, mu, sd):
    mass, _, mean_y = _moments(intervals, mu, sd)
    conditional = intervals["c_ref"] + intervals["slope"]*(intervals["A"]-intervals["x_ref"]+mean_y)
    return mass*conditional


def integrate_policy(A, base, q, xp, cp, mu, sd, nodes=12, compute_mu=True, compute_c=True):
    A, base, q, xp, cp = _inputs(A, base, q, xp, cp)
    if sd == 0:
        x = A[:, None]+base[None, :]*np.exp(mu)
        c = _eval_policy(x, xp, cp)
        if compute_mu and np.any(c <= 0):
            raise ValueError("Nonpositive consumption in Euler expectation")
        output = {}
        if compute_c:
            output["c"] = c@q
        if compute_mu:
            output["mu"] = (1/c)@q
        return output
    intervals = policy_intervals(A, base, xp, cp, mu, sd)
    output = {}
    if compute_c:
        comp_weight = q[intervals["atom"]]
        c_integral = _conditional_consumption(intervals, mu, sd)
        output["c"] = np.bincount(intervals["source"], weights=comp_weight*c_integral, minlength=len(A))
    if not compute_mu:
        return output
    quadrature = quadrature_on_intervals(intervals, mu, sd, nodes)
    j = quadrature["interval"]
    y = intervals["base"][j, None]*np.exp(quadrature["xi"])
    c = intervals["c_ref"][j, None] + intervals["slope"][j, None]*(
        (intervals["A"]-intervals["x_ref"])[j, None]+y)
    if np.any(c <= 0):
        raise ValueError("Nonpositive consumption in Euler expectation")
    inverse_integral = np.sum(quadrature["weight"]/c, axis=1)
    weighted_inverse = inverse_integral*q[intervals["atom"][j]]
    output["mu"] = np.bincount(intervals["source"][j], weights=weighted_inverse, minlength=len(A))
    return output


def _transport_breaks(xp, cp, asset_grid):
    slopes = np.diff(cp)/np.diff(xp)
    extra = []
    for j, slope in enumerate(slopes):
        alpha = 1-slope
        if alpha == 0:
            continue
        ap_left, ap_right = xp[j]-cp[j], xp[j+1]-cp[j+1]
        low, high = sorted((ap_left, ap_right))
        targets = asset_grid[(asset_grid > low) & (asset_grid < high)]
        if targets.size:
            extra.append(xp[j]+(targets-ap_left)/alpha)
    alpha = 1-slopes[-1]
    if alpha != 0:
        ap_last = xp[-1]-cp[-1]
        targets = asset_grid[asset_grid > ap_last] if alpha > 0 else asset_grid[asset_grid < ap_last]
        if targets.size:
            extra.append(xp[-1]+(targets-ap_last)/alpha)
    return np.concatenate(extra) if extra else np.empty(0)


def lottery_matrix(A, base, q, xp, cp, asset_grid, mu, sd):
    A, base, q, xp, cp = _inputs(A, base, q, xp, cp)
    asset_grid = np.asarray(asset_grid, float)
    if asset_grid.ndim != 1 or len(asset_grid) < 2 or asset_grid[0] != 0 or np.any(np.diff(asset_grid) <= 0):
        raise ValueError("asset_grid must increase strictly from exact zero")
    if sd == 0:
        x = A[:, None]+base[None, :]*np.exp(mu)
        ap = np.clip(x-_eval_policy(x, xp, cp), asset_grid[0], asset_grid[-1])
        index = np.clip(np.searchsorted(asset_grid, ap, side="right")-1, 0, len(asset_grid)-2)
        lower = (asset_grid[index+1]-ap)/(asset_grid[index+1]-asset_grid[index])
        source = np.broadcast_to(np.arange(len(A))[:, None], ap.shape).ravel()
        weight = np.broadcast_to(q, ap.shape).ravel()
        return coo_matrix((np.r_[(weight*lower.ravel()), weight*(1-lower.ravel())],
                           (np.r_[index.ravel(), index.ravel()+1], np.r_[source, source])),
                          shape=(len(asset_grid), len(A))).tocsr()
    extra = _transport_breaks(xp, cp, asset_grid)
    intervals = policy_intervals(A, base, xp, cp, mu, sd, extra_knots=extra)
    mass, _, mean_y = _moments(intervals, mu, sd)
    ap_ref = intervals["x_ref"]-intervals["c_ref"]
    alpha = 1-intervals["slope"]
    ap_mean = ap_ref+alpha*(intervals["A"]-intervals["x_ref"]+mean_y)
    ap_mid = ap_ref+alpha*(intervals["A"]-intervals["x_ref"]+
                         intervals["base"]*np.exp(.5*(intervals["log_left"]+intervals["log_right"])))
    index = np.clip(np.searchsorted(asset_grid, ap_mid, side="right")-1, 0, len(asset_grid)-2)
    lower = (asset_grid[index+1]-ap_mean)/(asset_grid[index+1]-asset_grid[index])
    lower = np.clip(lower, 0., 1.)
    lower = np.where(ap_mid <= asset_grid[0], 1., np.where(ap_mid >= asset_grid[-1], 0., lower))
    weight = mass*q[intervals["atom"]]
    source = intervals["source"]
    return coo_matrix((np.r_[weight*lower, weight*(1-lower)],
                       (np.r_[index, index+1], np.r_[source, source])),
                      shape=(len(asset_grid), len(A))).tocsr()


def _sparse_impact_jump_sums(A, base, q, xp, cp, weightsD, mu, sd):
    slopes = np.diff(cp)/np.diff(xp)
    jumps = np.diff(np.r_[1., slopes, slopes[-1]])
    cond_A, cond_base = np.repeat(A, len(base)), np.tile(base, len(A))
    cond_weight = np.repeat(weightsD, len(base))*np.tile(q, len(A))
    low = np.nextafter(cond_A+cond_base*np.exp(mu-TRUNC*sd), -np.inf)
    high = np.nextafter(cond_A+cond_base*np.exp(mu+TRUNC*sd), np.inf)
    first = np.searchsorted(xp, low, side="left")
    last = np.searchsorted(xp, high, side="right")
    counts = np.maximum(last-first, 0)
    pair = np.repeat(np.arange(len(cond_A)), counts)
    start = np.cumsum(counts)-counts
    knot = np.repeat(first, counts)+np.arange(len(pair))-np.repeat(start, counts)
    keep = jumps[knot] != 0
    pair, knot = pair[keep], knot[keep]
    gap = xp[knot]-cond_A[pair]
    safe = np.maximum(gap, np.finfo(float).tiny)
    log_income = np.log(safe/cond_base[pair])
    v = (log_income-mu)/sd
    interior = (gap > 0) & (v > -TRUNC) & (v < TRUNC)
    pair, knot, safe, log_income, v = [x[interior] for x in (pair, knot, safe, log_income, v)]
    g = np.exp(-.5*v**2)/(sd*np.sqrt(2*np.pi)*safe)
    gp = -g/safe*(1+(log_income-mu)/sd**2)
    term2 = jumps[knot]*cond_weight[pair]*g
    term3 = -jumps[knot]*cond_weight[pair]*gp
    borrowing = knot == 0
    return dict(C2_borrowing=float(term2[borrowing].sum()),
                C2_interior=float(term2[~borrowing].sum()),
                C3_borrowing=float(term3[borrowing].sum()),
                C3_interior=float(term3[~borrowing].sum()),
                candidate_count=int(counts.sum()), active_count=int(len(knot)))


def impact_derivatives(A, base, q, xp, cp, weightsD, mu, sd, delta=0., only_C2=False):
    A, base, q, xp, cp = _inputs(A, base, q, xp, cp)
    weightsD = np.asarray(weightsD, float)
    if weightsD.shape != A.shape or np.any(weightsD < 0) or sd <= 0:
        raise ValueError("Impact derivatives require nonnegative source weights and sd>0")
    A = A+float(delta)
    jump_terms = _sparse_impact_jump_sums(A, base, q, xp, cp, weightsD, mu, sd)
    C2_borrowing, C2_interior = jump_terms["C2_borrowing"], jump_terms["C2_interior"]
    C3_borrowing, C3_interior = jump_terms["C3_borrowing"], jump_terms["C3_interior"]
    if only_C2:
        return dict(C2=C2_borrowing+C2_interior,
                    C2_borrowing=C2_borrowing, C2_interior=C2_interior)
    intervals = policy_intervals(A, base, xp, cp, mu, sd)
    mass, _, _ = _moments(intervals, mu, sd)
    weights = weightsD[intervals["source"]]*q[intervals["atom"]]
    C = float(weights@_conditional_consumption(intervals, mu, sd))
    C1 = float(weights@(mass*intervals["slope"]))
    cond_A, cond_base = np.repeat(A, len(base)), np.tile(base, len(A))
    cond_weight = np.repeat(weightsD, len(base))*np.tile(q, len(A))
    gap = xp[0]-cond_A
    v = (np.log(np.maximum(gap, np.finfo(float).tiny)/cond_base)-mu)/sd
    probability = _normal_mass(-TRUNC, np.clip(v, -TRUNC, TRUNC))
    probability = np.where(gap > 0, probability, 0.)
    constrained = float(cond_weight@probability)
    return dict(C=C, C1=C1, C2=C2_borrowing+C2_interior, C3=C3_borrowing+C3_interior,
                C2_borrowing=C2_borrowing, C2_interior=C2_interior,
                C3_borrowing=C3_borrowing, C3_interior=C3_interior, **{"lambda": constrained},
                constrained_share=constrained,
                support_mass=float(_normal_mass(-TRUNC, TRUNC)))


def _density_ratios(y, xi, mu, sd):
    t = (xi-mu)/sd**2
    first = -(t+1)/y
    first_prime = (t+1-1/sd**2)/y**2
    first_second = (1/sd**2-2*(t+1-1/sd**2))/y**3
    return first, first**2+first_prime, first**3+3*first*first_prime+first_second


def density_derivatives(A, base, q, xp, cp, weightsD, mu, sd, delta=0., nodes=64):
    A, base, q, xp, cp = _inputs(A, base, q, xp, cp)
    weightsD = np.asarray(weightsD, float)
    if weightsD.shape != A.shape or np.any(weightsD < 0) or sd <= 0:
        raise ValueError("Density derivatives require nonnegative source weights and sd>0")
    A = A+float(delta)
    cond_A, cond_base = np.repeat(A, len(base)), np.tile(base, len(A))
    cond_weight = np.repeat(weightsD, len(base))*np.tile(q, len(A))
    reference_slope, reference_x, reference_c = _policy_coefficients(
        cond_A+cond_base*np.exp(mu), xp, cp)
    intervals = policy_intervals(A, base, xp, cp, mu, sd)
    quadrature = quadrature_on_intervals(intervals, mu, sd, nodes)
    j = quadrature["interval"]
    pair = intervals["source"][j]*len(base)+intervals["atom"][j]
    y = intervals["base"][j, None]*np.exp(quadrature["xi"])
    constant = (intervals["c_ref"][j]-reference_c[pair]
                -reference_slope[pair]*(intervals["x_ref"][j]-reference_x[pair]))
    slope_difference = intervals["slope"][j]-reference_slope[pair]
    residual = constant[:, None]+slope_difference[:, None]*(
        (intervals["A"]-intervals["x_ref"])[j, None]+y)
    weighted_residual = quadrature["weight"]*residual
    ratios = _density_ratios(y, quadrature["xi"], mu, sd)
    integrals = [float(cond_weight[pair]@np.sum(weighted_residual*ratio, axis=1))
                 for ratio in ratios]
    flux = np.zeros(3)
    for sign, xi in ((-1., mu-TRUNC*sd), (1., mu+TRUNC*sd)):
        y_end = cond_base*np.exp(xi)
        x_end = cond_A+y_end
        end_slope, end_x, end_c = _policy_coefficients(x_end, xp, cp)
        residual_end = (end_c-reference_c-reference_slope*(end_x-reference_x)
                        +(end_slope-reference_slope)*(cond_A-end_x+y_end))
        residual_prime = end_slope-reference_slope
        h = np.exp(-.5*((xi-mu)/sd)**2)/(sd*np.sqrt(2*np.pi)*y_end)
        ratio1, ratio2, _ = _density_ratios(y_end, xi, mu, sd)
        h1, h2 = h*ratio1, h*ratio2
        flux += sign*np.array([
            cond_weight@(residual_end*h),
            cond_weight@(residual_prime*h-residual_end*h1),
            cond_weight@(-residual_prime*h1+residual_end*h2)])
    affine_first = float(cond_weight@reference_slope)*float(_normal_mass(-TRUNC, TRUNC))
    return dict(C1=affine_first+flux[0]-integrals[0],
                C2=flux[1]+integrals[1], C3=flux[2]-integrals[2],
                reference_C1=affine_first, flux1=float(flux[0]), flux2=float(flux[1]),
                flux3=float(flux[2]), integral_h1=integrals[0], integral_h2=integrals[1],
                integral_h3=integrals[2], nodes=int(nodes),
                affine_reference_subtracted=True, support_endpoint_fluxes_included=True)


def validate_model_density(modelcase, outpath):
    from household_model import NoiseModel

    started = time.perf_counter()
    case, outpath = Path(modelcase).resolve(), Path(outpath)
    sources = (case/"model.npz", case/"model_metadata.json")
    source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    model = NoiseModel.load(case)
    tracked = ("a", "base", "q", "c_pts", "x_pts", "D", "Dend")
    before = {name: hashlib.sha256(np.ascontiguousarray(getattr(model, name)).tobytes()).hexdigest()
              for name in tracked}
    A = (1+model.r)*model.a+model.transfer
    analytic = {name: 0. for name in ("C1", "C2", "C3")}
    densities = {n: {name: 0. for name in ("C1", "C2", "C3", "flux1", "flux2", "flux3")}
                 for n in (64, 128)}
    for b in range(model.nb):
        for z in range(model.nz):
            args = (A, model.base[z], model.q, model.x_pts[b, z], model.c_pts[b, z],
                    model.D[b, z], model.mu, model.sd)
            exact = impact_derivatives(*args)
            for key in analytic:
                analytic[key] += exact[key]
            for nodes in densities:
                density = density_derivatives(*args, nodes=nodes)
                for key in densities[nodes]:
                    densities[nodes][key] += density[key]
    checks = {}
    absolute_floor = {"C1": 1e-10, "C2": 1e-8, "C3": 1e-6}
    relative_tolerance = {"C1": 1e-6, "C2": 1e-6, "C3": 1e-5}
    for key in analytic:
        gap64 = abs(densities[64][key]-analytic[key])
        gap128 = abs(densities[128][key]-analytic[key])
        refinement = abs(densities[128][key]-densities[64][key])
        tolerance = absolute_floor[key]+relative_tolerance[key]*abs(analytic[key])
        checks[key] = dict(analytic_all_jumps=analytic[key], density64=densities[64][key],
            density128=densities[128][key], absolute_gap64=gap64, absolute_gap128=gap128,
            relative_gap128=gap128/max(abs(analytic[key]), 1e-14),
            nodes64_to128_absolute_gap=refinement, absolute_tolerance=tolerance,
            passed=bool(gap64 <= tolerance and gap128 <= tolerance and refinement <= tolerance))
    unchanged = all(before[name] == hashlib.sha256(
        np.ascontiguousarray(getattr(model, name)).tobytes()).hexdigest() for name in tracked)
    sources_unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == old
                            for p, old in source_hashes.items())
    report = dict(model_case=str(case), sd=float(model.sd), n_a=int(model.na),
        method="all policy slope jumps versus independent differentiated-density integrals",
        density_nodes=[64, 128], max_standard_subinterval_width=2.,
        affine_reference_subtracted=True, support_endpoint_fluxes_included=True,
        original_income_atoms=int(model.nk), support="unnormalized mean +/-8sd",
        checks=checks, density_totals=densities, source_hashes=source_hashes,
        model_arrays_unchanged=unchanged, model_files_unchanged=sources_unchanged,
        all_passed=unchanged and sources_unchanged and all(v["passed"] for v in checks.values()),
        seconds=time.perf_counter()-started)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    if not report["all_passed"]:
        raise RuntimeError(f"Model density validation failed; see {outpath}")
    return report
