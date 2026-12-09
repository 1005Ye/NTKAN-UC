"""Read the two original layouts and keep day identities explicit."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


INITIAL_KEYS = ('initial_status', 'initial_power', 'initial_up_time', 'initial_down_time')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def computation_source_hashes():
    """Hash algorithm code; editor-entry settings are already recorded as config."""
    root=Path(__file__).resolve().parent
    names=('train.py','data.py','models.py','uc_physics.py','repair.py','evaluation.py',
           'training_diagnostics.py','reachability.py','hard_feedback.py')
    return {name:digest(root/name) for name in names}


def matrix(path, dtype=np.float64):
    frame = pd.read_csv(path)
    if str(frame.columns[0]).lower() in ('day', 'index') or str(frame.columns[0]).startswith('Unnamed'):
        frame = frame.iloc[:, 1:]
    return frame.to_numpy(dtype=dtype)


@dataclass
class UCDataset:
    directory: Path
    system: str
    loads: np.ndarray
    states: np.ndarray
    days: np.ndarray
    params: dict
    reserve: float
    hashes: dict
    initial: dict[str, np.ndarray]
    initial_policy: str = 'fixed_v1'

    @property
    def generators(self):
        return self.states.shape[1]

    def initial_for(self, indices):
        """Select observed boundary conditions by sample index, never by labels."""
        return {key: values[indices].copy() for key, values in self.initial.items()}


def _validate_initial(initial, pmin, pmax, source):
    if any(not np.isfinite(initial[key]).all() for key in INITIAL_KEYS):
        raise ValueError(f'{source}: initial conditions must be finite')
    status, power = initial['initial_status'], initial['initial_power']
    if not np.isin(status, (0, 1)).all():
        raise ValueError(f'{source}: initial_status must be binary')
    if np.any(power < pmin * status - 1e-5) or np.any(power > pmax * status + 1e-5):
        raise ValueError(f'{source}: initial_power must satisfy committed generator bounds')
    for key in ('initial_up_time', 'initial_down_time'):
        value = initial[key]
        if np.any(value < 0) or np.any(value != np.floor(value)):
            raise ValueError(f'{source}: {key} must contain nonnegative integer hours')


def read_initial_conditions(directory, days, params):
    """Read explicit Day/Generator boundaries, or broadcast the static seed.

    A full-year day table may accompany test-only label columns. Join using
    actual day identifiers, not row order. No initial state/power is inferred
    from current or future targets; the daily file is prepared upstream.
    """
    generators = len(params['Pmax'])
    static = {key: np.asarray(params[key], dtype=np.float64) for key in INITIAL_KEYS}
    if any(value.shape != (generators,) for value in static.values()):
        raise ValueError('initial_conditions.csv must contain one row per generator')
    _validate_initial(static, params['Pmin'], params['Pmax'], 'initial_conditions.csv')
    path = Path(directory) / 'initial_conditions_by_day.csv'
    if not path.exists():
        return ({key: np.broadcast_to(value, (len(days), generators)).copy()
                 for key, value in static.items()}, 'fixed_v1')
    frame = pd.read_csv(path)
    required = ['Day', 'Generator', *INITIAL_KEYS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    identities = frame[['Day', 'Generator']].to_numpy(dtype=np.float64)
    if (not np.isfinite(identities).all() or np.any(identities != np.floor(identities))
            or np.any(identities[:, 0] < 1) or np.any(identities[:, 1] < 1)
            or np.any(identities[:, 1] > generators)):
        raise ValueError(f'{path.name}: Day must be positive integer and Generator must be 1..{generators}')
    frame[['Day', 'Generator']] = identities.astype(np.int64)
    if frame.duplicated(['Day', 'Generator']).any():
        raise ValueError(f'{path.name}: duplicate Day/Generator rows')
    initial = {key: frame[key].to_numpy(dtype=np.float64) for key in INITIAL_KEYS}
    generator_index = frame['Generator'].to_numpy(dtype=np.int64) - 1
    _validate_initial(initial, params['Pmin'][generator_index], params['Pmax'][generator_index], path.name)
    indexed = frame.set_index(['Day', 'Generator'])
    selected = pd.MultiIndex.from_product([days, np.arange(1, generators + 1)],
                                         names=['Day', 'Generator'])
    absent = selected.difference(indexed.index)
    if len(absent):
        raise ValueError(f'{path.name}: missing Day/Generator rows, first missing {absent[0]}')
    aligned = indexed.reindex(selected)
    # Keep observed MW precision for dispatch/export; model inputs convert to float32.
    return ({key: aligned[key].to_numpy(dtype=np.float64).reshape(len(days), generators)
             for key in INITIAL_KEYS}, 'daily_observed_v1')


def read_reserve(directory, loads, explicit=None, fallback=1.05, first_day=1):
    """Read a multiplier, with explicit CLI > scenario metadata > label config.

    The existing 118 reserve_profile.csv stores multipliers, not MW. A new MW
    profile must explicitly declare options.reserve_profile_units='MW' in
    label_config.json (or ReserveProfileUnits in scenario_meta.csv).
    """
    directory = Path(directory)
    if explicit is not None:
        value = float(explicit)
    else:
        path = directory/'label_config.json'
        options = json.loads(path.read_text(encoding='utf-8-sig')).get('options', {}) if path.exists() else {}
        meta = {}
        if (directory/'scenario_meta.csv').exists():
            frame = pd.read_csv(directory/'scenario_meta.csv')
            names = {str(c).lower(): c for c in frame.columns}
            if 'key' in names and 'value' in names:
                meta = {str(k).lower(): v for k, v in zip(frame[names['key']], frame[names['value']])}
            elif len(frame):
                meta = {str(k).lower(): v for k,v in frame.iloc[0].to_dict().items()}
        value = next((meta[k] for k in ('reservemultiplier','reserve_multiplier') if k in meta), None)
        if value is None:
            value = options.get('reserve_margin')
        if value is None and (directory/'reserve_profile.csv').exists():
            profile = matrix(directory/'reserve_profile.csv')
            units = str(meta.get('reserveprofileunits', meta.get('reserve_profile_units',
                        options.get('reserve_profile_units', 'multiplier')))).lower()
            # Label-only OOD exports can retain a full-year load/reserve matrix.
            if profile.shape[1] != len(loads) and first_day > 1 and profile.shape[1] >= first_day-1+len(loads):
                profile = profile[:, first_day-1:first_day-1+len(loads)]
            if profile.shape != loads.T.shape:
                raise ValueError('reserve_profile.csv must match selected hourly/day load columns')
            if units == 'mw':
                if (loads <= 0).any():
                    raise ValueError('Converting an MW reserve profile requires strictly positive load')
                ratios = profile.T / loads
            elif units in ('multiplier', 'ratio'):
                ratios = profile
            else:
                raise ValueError('reserve_profile_units must be multiplier or MW')
            if not np.isfinite(ratios).all() or np.max(ratios)-np.min(ratios) > 1e-4:
                raise ValueError('This model requires a constant reserve multiplier per scenario')
            value = float(np.mean(ratios))
        value = float(fallback if value is None else value)
    if not np.isfinite(value) or value < 1:
        raise ValueError('Reserve multiplier must be finite and at least 1')
    return value


def load_data(directory, system, first_day=1, reserve=None, fallback_dir=None, fallback_reserve=1.05):
    directory = Path(directory)
    fallback_dir = Path(fallback_dir) if fallback_dir else directory
    auxiliary = {}
    def auxiliary_path(name):
        path = directory/name
        if not path.exists():
            path=fallback_dir/name
            auxiliary[str(path.resolve())]=digest(path)
        return path
    gen = pd.read_csv(directory / 'gen.csv')
    price = pd.read_csv(auxiliary_path('price.csv'))
    mapping = ({'Pmin':'MinProd','Pmax':'MaxProd','RampUp':'RampUp',
                'RampDown':'RampDw','min_up':'MinTU','min_down':'MinTD'}
               if str(system) == '118' else
               {'Pmin':'pmin','Pmax':'pmax','RampUp':'rup','RampDown':'rdown',
                'min_up':'tgon','min_down':'tgoff'})
    # Some 118 exports use RampDown, while the supplied release uses RampDw.
    if str(system) == '118' and 'RampDw' not in gen and 'RampDown' in gen:
        mapping['RampDown'] = 'RampDown'
    # Preserve physical input precision for dispatch/export; training uses float32.
    params = {key:gen[col].to_numpy(dtype=np.float64) for key,col in mapping.items()}
    for key in ('min_up', 'min_down'):
        params[key] = np.maximum(1, np.rint(params[key])).astype(np.int64)
    for key, aliases, ramp in [('StartRamp',('StartRamp','StartUpRamp'),'RampUp'),
                                ('ShutRamp',('ShutRamp','ShutDownRamp'),'RampDown')]:
        found = next((c for c in aliases if c in gen), None)
        params[key] = gen[found].to_numpy(np.float64) if found else np.maximum(params['Pmin'],params[ramp])
    params['cost_b'] = price['b'].to_numpy(np.float64)
    params['initial_status'] = np.zeros(len(gen), dtype=np.float64)
    params['initial_power'] = np.zeros(len(gen), dtype=np.float64)
    params['initial_up_time'] = params['min_up'].copy()
    params['initial_down_time'] = params['min_down'].copy()
    if (directory / 'initial_conditions.csv').exists():
        initial = pd.read_csv(directory / 'initial_conditions.csv')
        for key in INITIAL_KEYS:
            params[key] = initial[key].to_numpy(dtype=np.float64)
    if (directory / 'total_load_24.csv').exists():
        load = matrix(directory / 'total_load_24.csv')
        if load.shape[0] != 24:
            raise ValueError('total_load_24.csv must have 24 rows, one column per day')
        loads = load.T.copy()
    else:
        bus = pd.read_csv(auxiliary_path('bus.csv'))
        values = matrix(directory / 'all_busloads.csv')
        if values.shape[0] != len(bus) * 24:
            raise ValueError('all_busloads.csv must be bus-major, 24 consecutive hours per bus')
        loads = values.reshape(len(bus),24,-1).sum(axis=0).T.copy()
    state = matrix(directory / 'state.csv', dtype=np.float32)
    if state.shape[0] == len(gen)*24 and state.shape[1] != len(loads):
        # Existing 118 OOD: all_busloads has 365 days, state has days 293..365.
        # Never relabel test-only columns as day 1 for model fitting.
        begin = first_day - 1
        if first_day > 1 and len(loads) >= begin + state.shape[1]:
            loads = loads[begin:begin + state.shape[1]].copy()
    if state.shape != (len(gen)*24,len(loads)):
        raise ValueError(f'state.csv shape {state.shape}, expected {(len(gen)*24,len(loads))}')
    states = state.T.reshape(-1,24,len(gen)).transpose(0,2,1).copy()
    if not np.isfinite(loads).all() or not np.isin(states,(0,1)).all():
        raise ValueError('Load must be finite and state labels binary')
    if np.any(params['Pmin'] < 0) or np.any(params['Pmax'] < params['Pmin']):
        raise ValueError('Generator bounds must satisfy 0 <= Pmin <= Pmax')
    if len(price) != len(gen):
        raise ValueError('price and gen must use the same generator order')
    days = np.arange(first_day, first_day + len(loads))
    initial, initial_policy = read_initial_conditions(directory, days, params)
    reserve = read_reserve(directory, loads, explicit=reserve, fallback=fallback_reserve, first_day=first_day)
    hashes = {p.name:digest(p) for p in sorted(directory.glob('*.csv'))}
    if (directory/'label_config.json').exists():
        hashes['label_config.json'] = digest(directory/'label_config.json')
    hashes.update(auxiliary)
    return UCDataset(directory,str(system),loads,states,days,params,float(reserve),hashes,
                     initial,initial_policy)


class FeatureEncoder:
    """Train-only normalization; optional explicit supply-side context."""
    def __init__(self, mean, std, base_pmax, mode='load', include_initial=False):
        self.mean = np.asarray(mean,dtype=np.float32)
        self.std = np.asarray(std,dtype=np.float32)
        self.base_pmax = np.asarray(base_pmax,dtype=np.float32)
        self.mode = mode
        self.include_initial = bool(include_initial)

    @classmethod
    def fit(cls, datasets, train_end, mode):
        values = np.concatenate([d.loads[d.days <= train_end] for d in datasets])
        std = values.std(axis=0)
        std[std < 1e-6] = 1
        return cls(values.mean(axis=0),std,datasets[0].params['Pmax'],mode,
                   include_initial=any(d.initial_policy == 'daily_observed_v1' for d in datasets))

    def transform(self, data):
        x = (data.loads-self.mean)/self.std
        if self.mode == 'conditioned':
            scale = np.maximum(self.base_pmax,1.)
            context = np.concatenate([data.params['Pmin']/scale,
                                      data.params['Pmax']/scale,
                                      (data.params['Pmax']>0).astype(np.float32),
                                      [data.reserve]])
            x = np.concatenate([x,np.broadcast_to(context,(len(x),len(context)))],axis=1)
        if self.include_initial:
            initial = data.initial
            u0 = initial['initial_status']
            initial_features = np.concatenate([
                u0,
                initial['initial_power'] / np.maximum(self.base_pmax, 1.),
                np.minimum(initial['initial_up_time'] / data.params['min_up'], 1.) * u0,
                np.minimum(initial['initial_down_time'] / data.params['min_down'], 1.) * (1. - u0),
            ], axis=1)
            x = np.concatenate([x, initial_features], axis=1)
        return x.astype(np.float32)

    def as_dict(self):
        return dict(mean=self.mean.tolist(),std=self.std.tolist(),
                    base_pmax=self.base_pmax.tolist(),mode=self.mode,
                    include_initial=self.include_initial)

    @classmethod
    def from_dict(cls, obj):
        return cls(**obj)


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
