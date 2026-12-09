"""Necessary fixed-commitment power checks, without dispatch optimization.

Forward/backward interval propagation is exact for each independent generator's
bounded ramp chain. Summed hourly intervals are only NECESSARY for the coupled
power-balance problem; they omit network constraints and inter-hour aggregate
coupling. No demand label, optimizer or learned power proxy is used.
"""
import numpy as np


def reachable_power_bounds(schedule, params, *, initial_status=None, initial_power=None):
    """Return [G,H] marginal lower/upper bounds for a fixed binary schedule.

    A lower > upper indicates an impossible per-unit chain. In that case these
    arrays describe propagated inconsistent bounds, not achievable powers.
    Startup/shutdown and the initial-to-first-hour ramp use the same equations
    as solve_uc_day.m. There is no terminal power requirement.
    """
    u=np.asarray(schedule,dtype=np.float64)
    if u.ndim!=2 or not np.isin(u,(0.,1.)).all() or not u.shape[1]:
        raise ValueError('Expected binary schedule [generator,hour] with at least one hour')
    generators,hours=u.shape
    vectors={name:np.asarray(params[name],dtype=np.float64).reshape(generators)
             for name in ('Pmin','Pmax','RampUp','RampDown','StartRamp','ShutRamp')}
    if any(not np.isfinite(v).all() or (v<0).any() for v in vectors.values()):
        raise ValueError('Output/ramp limits must be finite and nonnegative')
    if (vectors['Pmin']>vectors['Pmax']).any(): raise ValueError('Pmin exceeds Pmax')
    if initial_status is None: initial_status=params.get('initial_status',np.zeros(generators))
    if initial_power is None: initial_power=params.get('initial_power')
    if initial_power is None:
        raise ValueError('Known initial_power is required for reachable-power checks')
    u0=np.asarray(initial_status,dtype=np.float64).reshape(generators)
    p0=np.asarray(initial_power,dtype=np.float64).reshape(generators)
    if not np.isin(u0,(0.,1.)).all() or not np.isfinite(p0).all() or (p0<0).any():
        raise ValueError('Require binary initial status and finite nonnegative initial power')
    previous=np.column_stack((u0,u[:,:-1]))
    startup=np.maximum(u-previous,0.)
    shutdown=np.maximum(previous-u,0.)
    up=vectors['RampUp'][:,None]*previous+vectors['StartRamp'][:,None]*startup
    down=vectors['RampDown'][:,None]*u+vectors['ShutRamp'][:,None]*shutdown
    lower=vectors['Pmin'][:,None]*u
    upper=vectors['Pmax'][:,None]*u
    # Prefix information, beginning at the observed power rather than zero.
    for hour in range(hours):
        prior_lower=p0 if hour==0 else lower[:,hour-1]
        prior_upper=p0 if hour==0 else upper[:,hour-1]
        lower[:,hour]=np.maximum(lower[:,hour],prior_lower-down[:,hour])
        upper[:,hour]=np.minimum(upper[:,hour],prior_upper+up[:,hour])
    # Suffix information: future shutdowns can restrict power before shutdown.
    for hour in range(hours-2,-1,-1):
        lower[:,hour]=np.maximum(lower[:,hour],lower[:,hour+1]-up[:,hour+1])
        upper[:,hour]=np.minimum(upper[:,hour],upper[:,hour+1]+down[:,hour+1])
    return lower,upper


def audit_bounds(lower, upper, load, tolerance=1e-6):
    demand=np.asarray(load,dtype=np.float64)
    if lower.shape!=upper.shape or demand.shape!=(lower.shape[1],):
        raise ValueError('Bounds and load dimensions differ')
    if not np.isfinite(demand).all() or (demand<0).any():
        raise ValueError('Demand must be finite and nonnegative')
    deficit=np.maximum(demand-upper.sum(axis=0),0.)
    excess=np.maximum(lower.sum(axis=0)-demand,0.)
    conflict=np.maximum(lower-upper,0.)
    result=dict(ReachableUpperDeficitHours=int((deficit>tolerance).sum()),
                MaxReachableUpperDeficitMW=float(deficit.max(initial=0.)),
                ReachableLowerExcessHours=int((excess>tolerance).sum()),
                MaxReachableLowerExcessMW=float(excess.max(initial=0.)),
                ReachableLocalConflictUnitHours=int((conflict>tolerance).sum()),
                MaxReachableLocalConflictMW=float(conflict.max(initial=0.)))
    result['ReachabilityPassed']=not any(result[key] for key in
        ('ReachableUpperDeficitHours','ReachableLowerExcessHours','ReachableLocalConflictUnitHours'))
    return result


def audit_reachability(schedule, load, params, *, initial_status=None, initial_power=None,
                       tolerance=1e-6):
    lower,upper=reachable_power_bounds(schedule,params,initial_status=initial_status,
                                      initial_power=initial_power)
    return audit_bounds(lower,upper,load,tolerance)
