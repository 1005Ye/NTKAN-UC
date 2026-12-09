"""Finite commitment repair with exact per-unit temporal decoding.

The per-unit DP minimizes changed status bits (legacy mode) or Bernoulli
negative log likelihood (logit mode), subject to minimum up/down time,
initial dwell and the daily transition budget. The multi-unit capacity repair
is a heuristic: it does not certify dispatch, ramping, PTDF or economic optimality.
Use the accompanying hard-constrained dispatch benchmark for those checks.
"""
import time
import numpy as np
from reachability import reachable_power_bounds, audit_reachability, audit_bounds


def _bernoulli_costs(logits, shape):
    """Per-hour costs for states 0/1, without sigmoid saturation or log(0)."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != shape or not np.isfinite(logits).all():
        raise ValueError("logits must be finite and have the same shape as the target")
    return np.stack((np.logaddexp(0., logits), np.logaddexp(0., -logits)), axis=-1)


def project_unit(target, min_up, min_down, max_switches=1, initial_status=0,
                 initial_elapsed=None, forced=None, *, logits=None):
    """Exact temporal projection via (status, capped dwell, transitions) DP.

    The day-start transition is counted. Minimum durations extending beyond H
    are truncated at H, matching independent finite-horizon UC labels. If the
    previous dwell is omitted, its minimum duration is already satisfied.
    forced maps zero-based hours to required binary states. Returns None if no
    temporally feasible path exists. With logits, minimize the Bernoulli NLL of
    the original network output; otherwise minimize Hamming distance to target.
    Objective ties use fewer online hours and then the lexicographic path.
    """
    target = np.asarray(target)
    if target.ndim != 1 or not np.isin(target, (0, 1)).all():
        raise ValueError("Unit target must be a binary time sequence")
    costs = None if logits is None else _bernoulli_costs(logits, target.shape)
    up, down = max(1, int(min_up)), max(1, int(min_down))
    minimum = (down, up)
    initial_status = int(initial_status)
    if initial_status not in (0, 1):
        raise ValueError("Initial status must be 0 or 1")
    elapsed = minimum[initial_status] if initial_elapsed is None else int(initial_elapsed)
    if elapsed < 0:
        raise ValueError("Initial elapsed duration cannot be negative")
    max_switches = len(target) if max_switches is None else int(max_switches)
    if max_switches < 0:
        raise ValueError("max_switches must be nonnegative")
    forced = forced or {}
    # The paper's one-transition budget admits at most H+1 paths. Enumerate
    # those directly; this is the exact DP solution with fewer Python states.
    if max_switches <= 1:
        candidates = [np.full(len(target), initial_status, dtype=np.int8)]
        if max_switches:
            earliest = max(0, minimum[initial_status] - elapsed)
            for hour in range(earliest, len(target)):
                row = candidates[0].copy()
                row[hour:] = 1 - initial_status
                candidates.append(row)
        candidates = [row for row in candidates if all(row[t] == status for t, status in forced.items())]
        if not candidates:
            return None
        def score(row):
            objective = (np.count_nonzero(row != target) if costs is None else
                         float(costs[np.arange(len(row)), row].sum()))
            return objective, int(row.sum()), tuple(row)
        return min(candidates, key=score)
    # Values are (Hamming edits or NLL, online periods, path).
    states = {(initial_status, min(elapsed, minimum[initial_status]), 0): (0, 0, ())}
    for hour, desired in enumerate(target):
        following = {}
        for (previous, dwell, switches), value in states.items():
            for current in (0, 1):
                if hour in forced and current != forced[hour]:
                    continue
                changed = current != previous
                if changed and (dwell < minimum[previous] or switches >= max_switches):
                    continue
                key = (current, 1 if changed else min(dwell + 1, minimum[current]), switches + changed)
                cost = int(current != desired) if costs is None else costs[hour, current]
                candidate = (value[0] + cost, value[1] + current, value[2] + (current,))
                if key not in following or candidate < following[key]:
                    following[key] = candidate
        states = following
        if not states:
            return None
    return np.asarray(min(states.values())[2], dtype=np.int8)


def _parameters(params, generators, initial_status=None, initial_up=None, initial_down=None):
    pmax = np.asarray(params["Pmax"], dtype=float).reshape(generators)
    pmin = np.asarray(params["Pmin"], dtype=float).reshape(generators)
    up = np.asarray(params["min_up"], dtype=int).reshape(generators)
    down = np.asarray(params["min_down"], dtype=int).reshape(generators)
    if not np.isfinite(pmax).all() or not np.isfinite(pmin).all() or (pmin < 0).any() or (pmax < pmin).any():
        raise ValueError("Require finite 0 <= Pmin <= Pmax")
    if (up < 1).any() or (down < 1).any():
        raise ValueError("Minimum up/down durations must be positive integers")
    initial = np.zeros(generators, dtype=np.int8) if initial_status is None else np.asarray(initial_status, dtype=np.int8).reshape(generators)
    if not np.isin(initial, (0, 1)).all():
        raise ValueError("Initial status must be binary")
    elapsed_up = up if initial_up is None else np.asarray(initial_up, dtype=int).reshape(generators)
    elapsed_down = down if initial_down is None else np.asarray(initial_down, dtype=int).reshape(generators)
    elapsed = np.where(initial, elapsed_up, elapsed_down)
    return pmin, pmax, up, down, initial, elapsed


def audit_commitment(schedule, load, params, reserve_margin=1.05, max_switches=1,
                     initial_status=None, initial_up=None, initial_down=None, tolerance=1e-6):
    u = np.asarray(schedule, dtype=np.int8)
    load = np.asarray(load, dtype=float)
    pmin, pmax, up, down, initial, elapsed = _parameters(params, len(u), initial_status, initial_up, initial_down)
    shortage = np.maximum(reserve_margin * load - pmax @ u, 0)
    overgen = np.maximum(pmin @ u - load, 0)
    min_up_bad, min_down_bad, switch_bad = 0, 0, 0
    budget = u.shape[1] if max_switches is None else max_switches
    for g, row in enumerate(u):
        previous, dwell, switches = int(initial[g]), int(elapsed[g]), 0
        for status in row:
            if status != previous:
                if previous and dwell < up[g]:
                    min_up_bad += 1
                if not previous and dwell < down[g]:
                    min_down_bad += 1
                switches += 1
                dwell = 1
            else:
                dwell += 1
            previous = int(status)
        switch_bad += switches > budget
    result = {
        "ReserveShortageHours": int((shortage > tolerance).sum()),
        "MaxReserveShortageMW": float(shortage.max(initial=0)),
        "MinimumOvergenerationHours": int((overgen > tolerance).sum()),
        "MaxMinimumOvergenerationMW": float(overgen.max(initial=0)),
        "MinUpViolations": int(min_up_bad), "MinDownViolations": int(min_down_bad),
        "SwitchBudgetViolations": int(switch_bad),
        "UnavailableOnlineBits": int(u[pmax <= tolerance].sum()),
    }
    result["CommitmentChecksPassed"] = not any(result[k] for k in (
        "ReserveShortageHours", "MinimumOvergenerationHours", "MinUpViolations", "MinDownViolations",
        "SwitchBudgetViolations", "UnavailableOnlineBits"))
    return result


def _repair_reachable(fixed, load, params, initial, power, elapsed, up, down,
                      reserve_margin, max_switches, available, cost_b, logits,
                      costs, limit, tolerance):
    """Single-unit greedy path changes under capacity and reachable-power checks.

    With budget <=1, all legal transition hours are candidates. This matters:
    a shortage at hour t may need an earlier start or a later future shutdown,
    even when the unit is already online at t. Larger budgets use a bounded
    pool of all-hour forced temporal projections, not exhaustive joint search.
    """
    fixed=fixed.copy(); generators,hours=fixed.shape
    pmax=np.asarray(params['Pmax'],dtype=float).reshape(generators)
    pmin=np.asarray(params['Pmin'],dtype=float).reshape(generators)
    norm=np.maximum(load,1.)
    unit_scale=np.maximum(pmax,1.)
    required=reserve_margin*load
    capacity=pmax@fixed; minimum=pmin@fixed
    lower,upper=reachable_power_bounds(fixed,params,initial_status=initial,initial_power=power)
    lower_total=lower.sum(axis=0); upper_total=upper.sum(axis=0)
    local=np.maximum(lower-upper,0.).sum(axis=1)/unit_scale
    unit_params=[{name:np.asarray(params[name],dtype=float).reshape(generators)[g:g+1]
                  for name in ('Pmin','Pmax','RampUp','RampDown','StartRamp','ShutRamp')}
                 for g in range(generators)]
    bounds_cache=[{} for _ in range(generators)]
    candidate_rows=[]
    if max_switches is not None and max_switches<=1:
        for g in range(generators):
            rows=[np.full(hours,initial[g],dtype=np.int8)]
            if max_switches:
                remaining=max(0,(up[g] if initial[g] else down[g])-elapsed[g])
                for hour in range(remaining,hours):
                    row=rows[0].copy(); row[hour:]=1-initial[g]; rows.append(row)
            candidate_rows.append([row for row in rows if available[g] or not row.any()])

    def measure(capacity, minimum, lo, hi, conflicts):
        return float(((np.maximum(required-capacity,0.)+np.maximum(minimum-load,0.)+
                       np.maximum(load-hi,0.)+np.maximum(lo-load,0.))/norm).sum()+conflicts)

    iterations=0
    reason='iteration_limit'
    for _ in range(limit):
        interval_audit=audit_bounds(lower,upper,load,tolerance)
        if (np.max(required-capacity,initial=0.)<=tolerance and
                np.max(minimum-load,initial=0.)<=tolerance and interval_audit['ReachabilityPassed']):
            reason='commitment_and_reachability_checks_passed'; break
        current=measure(capacity,minimum,lower_total,upper_total,local.sum())
        best=None
        for g in range(generators):
            if candidate_rows:
                rows=candidate_rows[g]
            else:
                unique={}
                for hour in range(hours):
                    for state in (0,1):
                        if state and not available[g]: continue
                        row=project_unit(fixed[g],up[g],down[g],max_switches,initial[g],elapsed[g],
                                         {hour:state},logits=None if logits is None else logits[g])
                        if row is not None and (available[g] or not row.any()): unique[row.tobytes()]=row
                rows=list(unique.values())
            for row in rows:
                if np.array_equal(row,fixed[g]): continue
                key=row.tobytes()
                if key not in bounds_cache[g]:
                    lo,hi=reachable_power_bounds(row[None],unit_params[g],
                         initial_status=initial[g:g+1],initial_power=power[g:g+1])
                    bounds_cache[g][key]=(lo[0],hi[0])
                lo,hi=bounds_cache[g][key]
                delta=row.astype(float)-fixed[g]
                new_capacity=capacity+pmax[g]*delta
                new_minimum=minimum+pmin[g]*delta
                new_lower=lower_total+lo-lower[g]
                new_upper=upper_total+hi-upper[g]
                new_conflict=float(np.maximum(lo-hi,0.).sum()/unit_scale[g])
                candidate=measure(new_capacity,new_minimum,new_lower,new_upper,
                                  local.sum()-local[g]+new_conflict)
                if current-candidate<=1e-12: continue
                preference=() if costs is None else (float(
                    (costs[g,np.arange(hours),row]-costs[g,np.arange(hours),fixed[g]]).sum()),)
                score=(round(candidate,12),*preference,float(cost_b[g]*pmin[g]*delta.sum()),
                       int(np.count_nonzero(delta)),g,tuple(row))
                if best is None or score<best[0]:
                    best=(score,g,row,lo,hi,new_capacity,new_minimum,new_lower,new_upper,new_conflict)
        if best is None:
            reason='no_improving_single_unit_candidate'; break
        _,g,row,lo,hi,capacity,minimum,lower_total,upper_total,conflict=best
        fixed[g]=row; lower[g]=lo; upper[g]=hi; local[g]=conflict
        iterations+=1
    return fixed,iterations,reason


def repair_schedule(raw, load, params, reserve_margin=1.05, max_switches=1,
                    initial_status=None, initial_up=None, initial_down=None,
                    max_iterations=None, tolerance=1e-6, *, logits=None,
                    return_decoded=False, initial_power=None, check_reachability=False):
    """Return (repaired_schedule, diagnostics), without hiding heuristic failure.

    A candidate flips one unit at the worst deficient/excess hour then uses DP
    to retain temporal feasibility. Accept only strict reduction of the summed
    normalized capacity/min-output violation. Among equally effective candidates,
    prefer lower b*Pmin online cost proxy, then fewer edits, then generator ID.
    Supplying original logits replaces Hamming projection with minimum NLL
    temporal decoding and uses NLL change before the cost proxy for ties in
    capacity violation. No label or dispatch result enters the decoder.
    return_decoded=True additionally returns the schedule immediately after
    temporal decoding, before the coupled capacity heuristic: (fixed, info, decoded).
    Full dispatch economics is evaluated separately, never inferred here.
    check_reachability enables additional necessary fixed-U power/ramp checks
    using observed initial_power; it does not certify coupled/network dispatch.
    """
    started = time.perf_counter()
    source = np.asarray(raw)
    load = np.asarray(load, dtype=float)
    if source.ndim != 2 or not np.isin(source, (0, 1)).all() or load.shape != (source.shape[1],):
        raise ValueError("raw must be binary [generator,hour], load must be [hour]")
    if not np.isfinite(load).all() or (load < 0).any() or reserve_margin < 1:
        raise ValueError("Load must be finite/nonnegative and reserve_margin >= 1")
    raw = source.astype(np.int8, copy=True)
    generators, hours = raw.shape
    costs = None if logits is None else _bernoulli_costs(logits, raw.shape)
    if logits is not None:
        logits = np.asarray(logits, dtype=np.float64)
    pmin, pmax, up, down, initial, elapsed = _parameters(params, generators, initial_status, initial_up, initial_down)
    available = pmax > tolerance
    cost_b = np.asarray(params.get("cost_b", np.zeros(generators)), dtype=float).reshape(generators)
    if not np.isfinite(cost_b).all():
        raise ValueError("cost_b must be finite")
    kwargs = dict(reserve_margin=reserve_margin, max_switches=max_switches,
                  initial_status=initial_status, initial_up=initial_up, initial_down=initial_down,
                  tolerance=tolerance)
    original_audit = audit_commitment(raw, load, params, **kwargs)
    reachability_audits={}
    if check_reachability:
        if initial_power is None: initial_power=params.get('initial_power')
        if initial_power is None: raise ValueError('Known initial_power is required for reachability')
        initial_power=np.asarray(initial_power,dtype=float).reshape(generators)
        reachability_audits['Raw']=audit_reachability(raw,load,params,initial_status=initial,
                                                    initial_power=initial_power,tolerance=tolerance)
    fixed = raw.copy()
    projection_failures = []
    for g in range(generators):
        projected = project_unit(raw[g], up[g], down[g], max_switches, initial[g], elapsed[g],
                                 None if available[g] else {t: 0 for t in range(hours)},
                                 logits=None if logits is None else logits[g])
        if projected is None:
            projection_failures.append(g + 1)
        else:
            fixed[g] = projected
    decoded = fixed.copy()
    decoded_audit = audit_commitment(decoded, load, params, **kwargs)
    if check_reachability:
        reachability_audits['Decoded']=audit_reachability(decoded,load,params,initial_status=initial,
                                                        initial_power=initial_power,tolerance=tolerance)
    norm = np.maximum(load, 1.0)
    required = reserve_margin * load
    capacity, minimum = pmax @ fixed, pmin @ fixed
    def violation(capacity, minimum):
        return float((np.maximum(required - capacity, 0) / norm + np.maximum(minimum - load, 0) / norm).sum())
    limit = max(1, generators * 4) if max_iterations is None else int(max_iterations)
    if limit < 0:
        raise ValueError("max_iterations cannot be negative")
    iterations = 0
    # Other units' candidate projections stay valid until their row changes.
    # Cache at most two forced states per hour per unit; clear the changed unit.
    candidate_cache = [{} for _ in range(generators)]
    reason = "projection_infeasible" if projection_failures else "iteration_limit"
    if not projection_failures and check_reachability:
        fixed,iterations,reason=_repair_reachable(fixed,load,params,initial,initial_power,elapsed,
            up,down,reserve_margin,max_switches,available,cost_b,logits,costs,limit,tolerance)
    if not projection_failures and not check_reachability:
        for _ in range(limit):
            deficit, excess = np.maximum(required - capacity, 0), np.maximum(minimum - load, 0)
            if deficit.max(initial=0) <= tolerance and excess.max(initial=0) <= tolerance:
                reason = "commitment_checks_passed"
                break
            current_violation = violation(capacity, minimum)
            # Both offending directions are considered to permit a useful tradeoff.
            targets = []
            if deficit.max(initial=0) > tolerance:
                targets.append((int(np.argmax(deficit / norm)), 1))
            if excess.max(initial=0) > tolerance:
                targets.append((int(np.argmax(excess / norm)), 0))
            best = None
            for hour, forced_state in targets:
                for g in range(generators):
                    if (forced_state and not available[g]) or fixed[g, hour] == forced_state:
                        continue
                    key = (hour, forced_state)
                    if key not in candidate_cache[g]:
                        candidate_cache[g][key] = project_unit(
                            fixed[g], up[g], down[g], max_switches, initial[g], elapsed[g], {hour: forced_state},
                            logits=None if logits is None else logits[g])
                    row = candidate_cache[g][key]
                    if row is None:
                        continue
                    delta = row.astype(float) - fixed[g]
                    candidate_capacity = capacity + pmax[g] * delta
                    candidate_minimum = minimum + pmin[g] * delta
                    candidate_violation = violation(candidate_capacity, candidate_minimum)
                    if current_violation - candidate_violation <= 1e-12:
                        continue
                    proxy_cost_delta = float(cost_b[g] * pmin[g] * delta.sum())
                    preference = () if costs is None else (float(
                        (costs[g, np.arange(hours), row] - costs[g, np.arange(hours), fixed[g]]).sum()),)
                    score = (round(candidate_violation, 12), *preference, proxy_cost_delta,
                             int(np.count_nonzero(delta)), g, hour)
                    if best is None or score < best[0]:
                        best = (score, g, row, candidate_capacity, candidate_minimum)
            if best is None:
                reason = "no_improving_single_unit_candidate"
                break
            _, g, replacement, capacity, minimum = best
            fixed[g] = replacement
            candidate_cache[g].clear()
            iterations += 1
    final_audit = audit_commitment(fixed, load, params, **kwargs)
    success = bool(final_audit["CommitmentChecksPassed"] and not projection_failures)
    if check_reachability:
        reachability_audits['Repaired']=audit_reachability(fixed,load,params,initial_status=initial,
                                                         initial_power=initial_power,tolerance=tolerance)
        success=bool(success and reachability_audits['Repaired']['ReachabilityPassed'])
    if success:
        reason = "commitment_and_reachability_checks_passed" if check_reachability else "commitment_checks_passed"
    diagnostics = {
        "success": success, "SuccessScope": "commitment_capacity_and_temporal_checks_only",
        "DispatchValidated": False, "Reason": reason, "Iterations": iterations,
        "ProjectionFailureGenerators": ";".join(map(str, projection_failures)),
        "DecoderMode": "hamming" if logits is None else "probability",
        "TemporalChangedBits": int((decoded != raw).sum()),
        "CapacityChangedBits": int((fixed != decoded).sum()),
        "ChangedBits": int((fixed != raw).sum()), "TotalBits": int(raw.size),
        "RepairSeconds": time.perf_counter() - started,
        **{"Raw_" + k: v for k, v in original_audit.items()},
        **{"Decoded_" + k: v for k, v in decoded_audit.items()},
        **{"Repaired_" + k: v for k, v in final_audit.items()},
    }
    diagnostics['ReachabilityEnabled']=bool(check_reachability)
    if check_reachability:
        diagnostics['SuccessScope']='commitment_and_reachable_power_necessary_checks_only'
        diagnostics.update({stage+'_'+key:value for stage,audit in reachability_audits.items()
                            for key,value in audit.items()})
    if costs is not None:
        for name, schedule in (("Raw", raw), ("Decoded", decoded), ("Repaired", fixed)):
            diagnostics[name + "_BernoulliNLL"] = float(np.take_along_axis(
                costs, schedule[..., None], axis=-1).sum())
    if return_decoded:
        return fixed, diagnostics, decoded
    return fixed, diagnostics
