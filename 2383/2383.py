from pathlib import Path
import sys
import types
SYSTEM = '2383'
MODE = 'check'
TEACHER_CHECKPOINT = ''
MODEL_CHECKPOINT = ''
RUN_TAG = 'main_seed2026'
SEED = 2026
CONFIG = {'epochs': 100, 'hidden': 256, 'learning_rate': 0.0005, 'fit_end': 234, 'validation_end': 292, 'guard_ratio': 0.02, 'hard_capacity_weight': 20.0, 'switch_ce_weight': 0.2, 'warmup': 10, 'ramp': 25, 'feedback_every': 5, 'ntk_update_every': 10, 'trace_ema': 0.9, 'selection': 'top3 necessary_bad_days_BCE_epoch; full_raw_failures_BCE_epoch_final', 'physics_scale': 0.0001, 'local_residual': 'ZeroInit4to256', 'architecture': 'local_residual', 'capacity_scale': 1.0, 'power_loss_weight': 1.0, 'batch_size': 8}
ROOT = Path(__file__).resolve().parent
_package = types.ModuleType('_ntkan_2383')
_package.__path__ = []
sys.modules['_ntkan_2383'] = _package
def _module(name, source):
    key = '_ntkan_2383' + '.' + name
    item = types.ModuleType(key)
    item.__file__ = __file__
    item.__package__ = '_ntkan_2383'
    sys.modules[key] = item
    exec(compile(source, __file__ + ':' + name, 'exec'), item.__dict__)
    return item
_module('models', r'''
import math
from typing import Iterable, Tuple
import torch
from torch import nn
import torch.nn.functional as F

class KANLinear(nn.Module):

    def __init__(self, in_features: int, out_features: int, grid_size: int=5, spline_order: int=3, scale_noise: float=0.1) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.scale_noise = scale_noise
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        grid_range = (-1.0, 1.0)
        step = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * step + grid_range[0]).expand(in_features, -1).contiguous()
        self.register_buffer('grid', grid)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))
        with torch.no_grad():
            noise = (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5) * self.scale_noise / self.grid_size
            x_eval = self.grid.T[self.spline_order:-self.spline_order]
            self.spline_weight.copy_(self.curve2coeff(x_eval, noise))

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for order in range(1, self.spline_order + 1):
            bases = (x - grid[:, :-(order + 1)]) / (grid[:, order:-1] - grid[:, :-(order + 1)]) * bases[:, :, :-1] + (grid[:, order + 1:] - x) / (grid[:, order + 1:] - grid[:, 1:-order]) * bases[:, :, 1:]
        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        matrix_a = self.b_splines(x).transpose(0, 1)
        matrix_b = y.transpose(0, 1)
        solution = torch.linalg.lstsq(matrix_a, matrix_b).solution
        return solution.permute(2, 0, 1).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(F.silu(x), self.base_weight)
        scaled = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        spline = F.linear(self.b_splines(x).reshape(x.size(0), -1), scaled.reshape(self.out_features, -1))
        return base + spline

class TeacherKAN(nn.Module):

    def __init__(self, layer_sizes: Iterable[int]) -> None:
        super().__init__()
        sizes = list(layer_sizes)
        self.layers = nn.ModuleList((KANLinear(in_size, out_size) for in_size, out_size in zip(sizes[:-1], sizes[1:])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

class DualHeadStudent(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, num_gen: int, hours: int):
        super().__init__()
        self.num_gen = num_gen
        self.hours = hours
        output_dim = num_gen * hours
        self.backbone = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
        self.status_head = nn.Linear(hidden_dim, output_dim)
        self.dispatch_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return (self.status_head(features), self.dispatch_head(features))
''')

_module('data', r'''
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
INITIAL_KEYS = ('initial_status', 'initial_power', 'initial_up_time', 'initial_down_time')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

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
        return {key: values[indices].copy() for key, values in self.initial.items()}

def _validate_initial(initial, pmin, pmax, source):
    if any((not np.isfinite(initial[key]).all() for key in INITIAL_KEYS)):
        raise ValueError(f'{source}: initial conditions must be finite')
    status, power = (initial['initial_status'], initial['initial_power'])
    if not np.isin(status, (0, 1)).all():
        raise ValueError(f'{source}: initial_status must be binary')
    if np.any(power < pmin * status - 1e-05) or np.any(power > pmax * status + 1e-05):
        raise ValueError(f'{source}: initial_power must satisfy committed generator bounds')
    for key in ('initial_up_time', 'initial_down_time'):
        value = initial[key]
        if np.any(value < 0) or np.any(value != np.floor(value)):
            raise ValueError(f'{source}: {key} must contain nonnegative integer hours')

def read_initial_conditions(directory, days, params):
    generators = len(params['Pmax'])
    static = {key: np.asarray(params[key], dtype=np.float64) for key in INITIAL_KEYS}
    if any((value.shape != (generators,) for value in static.values())):
        raise ValueError('initial_conditions.csv must contain one row per generator')
    _validate_initial(static, params['Pmin'], params['Pmax'], 'initial_conditions.csv')
    path = Path(directory) / 'initial_conditions_by_day.csv'
    if not path.exists():
        return ({key: np.broadcast_to(value, (len(days), generators)).copy() for key, value in static.items()}, 'fixed_v1')
    frame = pd.read_csv(path)
    required = ['Day', 'Generator', *INITIAL_KEYS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
    identities = frame[['Day', 'Generator']].to_numpy(dtype=np.float64)
    if not np.isfinite(identities).all() or np.any(identities != np.floor(identities)) or np.any(identities[:, 0] < 1) or np.any(identities[:, 1] < 1) or np.any(identities[:, 1] > generators):
        raise ValueError(f'{path.name}: Day must be positive integer and Generator must be 1..{generators}')
    frame[['Day', 'Generator']] = identities.astype(np.int64)
    if frame.duplicated(['Day', 'Generator']).any():
        raise ValueError(f'{path.name}: duplicate Day/Generator rows')
    initial = {key: frame[key].to_numpy(dtype=np.float64) for key in INITIAL_KEYS}
    generator_index = frame['Generator'].to_numpy(dtype=np.int64) - 1
    _validate_initial(initial, params['Pmin'][generator_index], params['Pmax'][generator_index], path.name)
    indexed = frame.set_index(['Day', 'Generator'])
    selected = pd.MultiIndex.from_product([days, np.arange(1, generators + 1)], names=['Day', 'Generator'])
    absent = selected.difference(indexed.index)
    if len(absent):
        raise ValueError(f'{path.name}: missing Day/Generator rows, first missing {absent[0]}')
    aligned = indexed.reindex(selected)
    return ({key: aligned[key].to_numpy(dtype=np.float64).reshape(len(days), generators) for key in INITIAL_KEYS}, 'daily_observed_v1')

def read_reserve(directory, loads, explicit=None, fallback=1.05, first_day=1):
    directory = Path(directory)
    if explicit is not None:
        value = float(explicit)
    else:
        path = directory / 'label_config.json'
        options = json.loads(path.read_text(encoding='utf-8-sig')).get('options', {}) if path.exists() else {}
        meta = {}
        if (directory / 'scenario_meta.csv').exists():
            frame = pd.read_csv(directory / 'scenario_meta.csv')
            names = {str(c).lower(): c for c in frame.columns}
            if 'key' in names and 'value' in names:
                meta = {str(k).lower(): v for k, v in zip(frame[names['key']], frame[names['value']])}
            elif len(frame):
                meta = {str(k).lower(): v for k, v in frame.iloc[0].to_dict().items()}
        value = next((meta[k] for k in ('reservemultiplier', 'reserve_multiplier') if k in meta), None)
        if value is None:
            value = options.get('reserve_margin')
        if value is None and (directory / 'reserve_profile.csv').exists():
            profile = matrix(directory / 'reserve_profile.csv')
            units = str(meta.get('reserveprofileunits', meta.get('reserve_profile_units', options.get('reserve_profile_units', 'multiplier')))).lower()
            if profile.shape[1] != len(loads) and first_day > 1 and (profile.shape[1] >= first_day - 1 + len(loads)):
                profile = profile[:, first_day - 1:first_day - 1 + len(loads)]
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
            if not np.isfinite(ratios).all() or np.max(ratios) - np.min(ratios) > 0.0001:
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
        path = directory / name
        if not path.exists():
            path = fallback_dir / name
            auxiliary[str(path.resolve())] = digest(path)
        return path
    gen = pd.read_csv(directory / 'gen.csv')
    price = pd.read_csv(auxiliary_path('price.csv'))
    mapping = {'Pmin': 'MinProd', 'Pmax': 'MaxProd', 'RampUp': 'RampUp', 'RampDown': 'RampDw', 'min_up': 'MinTU', 'min_down': 'MinTD'} if str(system) == '118' else {'Pmin': 'pmin', 'Pmax': 'pmax', 'RampUp': 'rup', 'RampDown': 'rdown', 'min_up': 'tgon', 'min_down': 'tgoff'}
    if str(system) == '118' and 'RampDw' not in gen and ('RampDown' in gen):
        mapping['RampDown'] = 'RampDown'
    params = {key: gen[col].to_numpy(dtype=np.float64) for key, col in mapping.items()}
    for key in ('min_up', 'min_down'):
        params[key] = np.maximum(1, np.rint(params[key])).astype(np.int64)
    for key, aliases, ramp in [('StartRamp', ('StartRamp', 'StartUpRamp'), 'RampUp'), ('ShutRamp', ('ShutRamp', 'ShutDownRamp'), 'RampDown')]:
        found = next((c for c in aliases if c in gen), None)
        params[key] = gen[found].to_numpy(np.float64) if found else np.maximum(params['Pmin'], params[ramp])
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
        loads = values.reshape(len(bus), 24, -1).sum(axis=0).T.copy()
    state = matrix(directory / 'state.csv', dtype=np.float32)
    if state.shape[0] == len(gen) * 24 and state.shape[1] != len(loads):
        begin = first_day - 1
        if first_day > 1 and len(loads) >= begin + state.shape[1]:
            loads = loads[begin:begin + state.shape[1]].copy()
    if state.shape != (len(gen) * 24, len(loads)):
        raise ValueError(f'state.csv shape {state.shape}, expected {(len(gen) * 24, len(loads))}')
    states = state.T.reshape(-1, 24, len(gen)).transpose(0, 2, 1).copy()
    if not np.isfinite(loads).all() or not np.isin(states, (0, 1)).all():
        raise ValueError('Load must be finite and state labels binary')
    if np.any(params['Pmin'] < 0) or np.any(params['Pmax'] < params['Pmin']):
        raise ValueError('Generator bounds must satisfy 0 <= Pmin <= Pmax')
    if len(price) != len(gen):
        raise ValueError('price and gen must use the same generator order')
    days = np.arange(first_day, first_day + len(loads))
    initial, initial_policy = read_initial_conditions(directory, days, params)
    reserve = read_reserve(directory, loads, explicit=reserve, fallback=fallback_reserve, first_day=first_day)
    hashes = {p.name: digest(p) for p in sorted(directory.glob('*.csv'))}
    if (directory / 'label_config.json').exists():
        hashes['label_config.json'] = digest(directory / 'label_config.json')
    hashes.update(auxiliary)
    return UCDataset(directory, str(system), loads, states, days, params, float(reserve), hashes, initial, initial_policy)

class FeatureEncoder:

    def __init__(self, mean, std, base_pmax, mode='load', include_initial=False):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.base_pmax = np.asarray(base_pmax, dtype=np.float32)
        self.mode = mode
        self.include_initial = bool(include_initial)

    @classmethod
    def fit(cls, datasets, train_end, mode):
        values = np.concatenate([d.loads[d.days <= train_end] for d in datasets])
        std = values.std(axis=0)
        std[std < 1e-06] = 1
        return cls(values.mean(axis=0), std, datasets[0].params['Pmax'], mode, include_initial=any((d.initial_policy == 'daily_observed_v1' for d in datasets)))

    def transform(self, data):
        x = (data.loads - self.mean) / self.std
        if self.mode == 'conditioned':
            scale = np.maximum(self.base_pmax, 1.0)
            context = np.concatenate([data.params['Pmin'] / scale, data.params['Pmax'] / scale, (data.params['Pmax'] > 0).astype(np.float32), [data.reserve]])
            x = np.concatenate([x, np.broadcast_to(context, (len(x), len(context)))], axis=1)
        if self.include_initial:
            initial = data.initial
            u0 = initial['initial_status']
            initial_features = np.concatenate([u0, initial['initial_power'] / np.maximum(self.base_pmax, 1.0), np.minimum(initial['initial_up_time'] / data.params['min_up'], 1.0) * u0, np.minimum(initial['initial_down_time'] / data.params['min_down'], 1.0) * (1.0 - u0)], axis=1)
            x = np.concatenate([x, initial_features], axis=1)
        return x.astype(np.float32)

    def as_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist(), base_pmax=self.base_pmax.tolist(), mode=self.mode, include_initial=self.include_initial)

    @classmethod
    def from_dict(cls, obj):
        return cls(**obj)

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
''')

_module('development_data', r'''
import json
from pathlib import Path
import numpy as np
import pandas as pd
from _ntkan_2383.data import UCDataset, INITIAL_KEYS, _validate_initial, digest

def load_development_data(directory, system):
    directory = Path(directory)
    gen = pd.read_csv(directory / 'gen.csv')
    price = pd.read_csv(directory / 'price.csv')
    mapping = {'Pmin': 'MinProd', 'Pmax': 'MaxProd', 'RampUp': 'RampUp', 'RampDown': 'RampDw', 'min_up': 'MinTU', 'min_down': 'MinTD'} if str(system) == '118' else {'Pmin': 'pmin', 'Pmax': 'pmax', 'RampUp': 'rup', 'RampDown': 'rdown', 'min_up': 'tgon', 'min_down': 'tgoff'}
    if str(system) == '118' and 'RampDw' not in gen:
        mapping['RampDown'] = 'RampDown'
    params = {key: gen[col].to_numpy(np.float64) for key, col in mapping.items()}
    for key in ('min_up', 'min_down'):
        params[key] = np.maximum(1, np.rint(params[key])).astype(np.int64)
    for key, aliases, ramp in [('StartRamp', ('StartRamp', 'StartUpRamp'), 'RampUp'), ('ShutRamp', ('ShutRamp', 'ShutDownRamp'), 'RampDown')]:
        found = next((c for c in aliases if c in gen), None)
        params[key] = gen[found].to_numpy(np.float64) if found else np.maximum(params['Pmin'], params[ramp])
    params['cost_b'] = price['b'].to_numpy(np.float64)
    static = pd.read_csv(directory / 'initial_conditions.csv')
    for key in INITIAL_KEYS:
        params[key] = static[key].to_numpy(np.float64)
    _validate_initial({k: params[k] for k in INITIAL_KEYS}, params['Pmin'], params['Pmax'], 'static initial')
    generators = len(gen)
    days = np.arange(1, 293)
    columns = [f'Day{i}' for i in days]
    loads = pd.read_csv(directory / 'total_load_24.csv', usecols=columns)[columns].to_numpy(np.float64).T.copy()
    state = pd.read_csv(directory / 'state.csv', usecols=columns)[columns].to_numpy(np.float32)
    if state.shape != (generators * 24, 292) or loads.shape != (292, 24):
        raise ValueError('Development matrix dimensions do not match day1..292')
    states = state.T.reshape(292, 24, generators).transpose(0, 2, 1).copy()
    frame = pd.read_csv(directory / 'initial_conditions_by_day.csv', nrows=292 * generators)
    frame = frame.sort_values(['Day', 'Generator'])
    expected = np.asarray([(d, g) for d in days for g in range(1, generators + 1)])
    if not np.array_equal(frame[['Day', 'Generator']].to_numpy(), expected):
        raise ValueError('Initial-state rows must cover day1..292 in chronological export order')
    initial = {key: frame[key].to_numpy(np.float64).reshape(292, generators) for key in INITIAL_KEYS}
    _validate_initial(initial, params['Pmin'], params['Pmax'], 'development daily initial')
    if not np.isfinite(loads).all() or not np.isin(states, (0, 1)).all():
        raise ValueError('Invalid development loads/states')
    if len(price) != generators or np.any(params['Pmax'] < params['Pmin']):
        raise ValueError('Generator parameter mismatch')
    config = json.loads((directory / 'label_config.json').read_text())
    reserve = float(config['options']['reserve_margin'])
    if (directory / 'reserve_profile.csv').exists() or (directory / 'scenario_meta.json').exists():
        raise ValueError('This frozen-development parser expects the audited constant-reserve datasets')
    hashes = {p.name: digest(p) for p in sorted(directory.glob('*.csv'))}
    hashes['label_config.json'] = digest(directory / 'label_config.json')
    return UCDataset(directory, str(system), loads, states, days, params, reserve, hashes, initial, 'daily_observed_v1')
''')

_module('evaluation', r'''
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

def binary_metrics(truth, prediction):
    y = np.asarray(truth)
    p = np.asarray(prediction)
    if y.shape != p.shape or not np.isin(y, (0, 1)).all() or (not np.isin(p, (0, 1)).all()):
        raise ValueError('Truth and prediction must be equally shaped binary arrays')
    y, p = (y.astype(bool), p.astype(bool))
    tp, tn = (int((y & p).sum()), int((~y & ~p).sum()))
    fp, fn = (int((~y & p).sum()), int((y & ~p).sum()))
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = (div(tp, tp + fp), div(tp, tp + fn))
    return {'N': int(y.size), 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn, 'Accuracy': div(tp + tn, y.size), 'Precision': precision, 'Recall': recall, 'F1': div(2 * tp, 2 * tp + fp + fn), 'OffPrecision': div(tn, tn + fn), 'OffRecall': div(tn, tn + fp), 'OffF1': div(2 * tn, 2 * tn + fp + fn), 'BalancedAccuracy': 0.5 * (recall + div(tn, tn + fp)), 'TrueOnlineRate': div(tp + fn, y.size), 'PredictedOnlineRate': div(tp + fp, y.size)}

def raw_probability_bce(truth, probability):
    y, q = (np.asarray(truth), np.asarray(probability, dtype=np.float64))
    if y.shape != q.shape or not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError('Probabilities must match truth, be finite, and lie in [0,1]')
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)))

def transition_events(status, initial_status=None):
    u = np.asarray(status, dtype=np.int8)
    if u.ndim != 3:
        raise ValueError('status must have shape [day,generator,hour]')
    if initial_status is None:
        initial = np.zeros(u.shape[:2], dtype=np.int8)
    else:
        initial = np.broadcast_to(np.asarray(initial_status, dtype=np.int8), u.shape[:2])
    delta = np.diff(u, axis=2, prepend=initial[..., None])
    return (delta == 1, delta == -1)

def event_metrics(truth, prediction, initial_status=None):
    ys, yd = transition_events(truth, initial_status)
    ps, pd = transition_events(prediction, initial_status)
    result = {}
    for label, actual, predicted in (('Startup', ys, ps), ('Shutdown', yd, pd), ('Event', np.stack((ys, yd)), np.stack((ps, pd)))):
        counts = binary_metrics(actual, predicted)
        for name in ('TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'):
            result[label + name] = counts[name]
    return result

def majority_template(training_truth, test_days=1):
    train = np.asarray(training_truth)
    if train.ndim != 3 or len(train) == 0 or (not np.isin(train, (0, 1)).all()):
        raise ValueError('training_truth must be nonempty binary [day,generator,hour]')
    template = (train.mean(axis=0) >= 0.5).astype(np.int8)
    return np.repeat(template[None], test_days, axis=0)

def export_predictions(values, days, path):
    values = np.asarray(values)
    if values.ndim != 3 or len(days) != len(values):
        raise ValueError('values must be [day,generator,hour] with one Day per sample')
    _, generators, hours = values.shape
    columns = [f'Gen{g + 1}_h{h + 1}' for h in range(hours) for g in range(generators)]
    frame = pd.DataFrame(values.transpose(0, 2, 1).reshape(len(values), -1), columns=columns)
    frame.insert(0, 'Day', days)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path

def _array_hash(values):
    array = np.ascontiguousarray(values)
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()

def evaluate_predictions(truth, raw, fixed, prob, days, output_dir, scenario='base', initial_status=None):
    binary_arrays = [np.asarray(v) for v in (truth, raw, fixed)]
    if any((not np.isin(v, (0, 1)).all() for v in binary_arrays)):
        raise ValueError('Truth/raw/repaired must be binary; pass probabilities separately')
    truth, raw, fixed = [v.astype(np.int8) for v in binary_arrays]
    prob = np.asarray(prob, dtype=np.float64)
    if truth.ndim != 3 or len(truth) == 0 or len(days) != len(truth):
        raise ValueError('Expected nonempty [day,generator,hour] arrays and matching days')
    if len(np.unique(days)) != len(days):
        raise ValueError('Day identifiers must be unique within a scenario')
    for arr in (raw, fixed, prob):
        if arr.shape != truth.shape:
            raise ValueError('All arrays must share [day,generator,hour] shape')
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    label_hash = _array_hash(truth)
    day_rows, generator_rows, summaries = ([], [], [])
    for stage, prediction in (('raw', raw), ('repaired', fixed)):
        common = {'Scenario': scenario, 'Stage': stage, 'Aggregation': 'global_binary_counts', 'PositiveLabel': 1, 'BCEStage': 'raw_probability', 'InitialEventStatus': 'all_off' if initial_status is None else 'provided', 'LabelArraySHA256': label_hash, 'PredictionArraySHA256': _array_hash(prediction)}
        row = {**common, **binary_metrics(truth, prediction), **event_metrics(truth, prediction, initial_status), 'BCE': raw_probability_bce(truth, prob), 'Days': len(days)}
        summaries.append(row)
        initial = None if initial_status is None else np.broadcast_to(initial_status, truth.shape[:2])
        for index, day in enumerate(days):
            day_rows.append({'Scenario': scenario, 'Stage': stage, 'Day': day, **binary_metrics(truth[index], prediction[index]), **event_metrics(truth[index:index + 1], prediction[index:index + 1], None if initial is None else initial[index:index + 1]), 'BCE': raw_probability_bce(truth[index], prob[index]), 'BCEStage': 'raw_probability'})
        for generator in range(truth.shape[1]):
            generator_rows.append({'Scenario': scenario, 'Stage': stage, 'Generator': generator + 1, **binary_metrics(truth[:, generator], prediction[:, generator]), **event_metrics(truth[:, generator:generator + 1], prediction[:, generator:generator + 1], None if initial is None else initial[:, generator:generator + 1]), 'BCE': raw_probability_bce(truth[:, generator], prob[:, generator]), 'BCEStage': 'raw_probability'})
    validate_metric_rows(pd.DataFrame(summaries))
    pd.DataFrame(summaries).to_csv(directory / 'metrics_summary.csv', index=False)
    pd.DataFrame(day_rows).to_csv(directory / 'metrics_by_day.csv', index=False)
    pd.DataFrame(generator_rows).to_csv(directory / 'generator_metrics.csv', index=False)
    for name, values in (('raw', raw), ('repaired', fixed), ('probability', prob), ('truth', truth)):
        export_predictions(values, days, directory / 'predictions' / f'{name}.csv')
    return {row['Stage']: row for row in summaries}

def validate_metric_rows(frame):
    for row in frame.to_dict('records'):
        p, r = (float(row['Precision']), float(row['Recall']))
        expected = 2 * p * r / (p + r) if p + r else 0.0
        if not np.isclose(float(row['F1']), expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"Inconsistent Precision/Recall/F1: {row.get('Scenario')}/{row.get('Stage')}")
        if all((key in row for key in ('TP', 'TN', 'FP', 'FN', 'N'))):
            n = sum((int(row[k]) for k in ('TP', 'TN', 'FP', 'FN')))
            if n != int(row['N']) or not np.isclose(row['Accuracy'], (row['TP'] + row['TN']) / n):
                raise ValueError('Confusion counts do not match N/Accuracy')

def aggregate_scenarios(summary_paths, output_path):
    frame = pd.concat([pd.read_csv(path) for path in summary_paths], ignore_index=True)
    required = ['Scenario', 'Stage', 'Accuracy', 'Precision', 'Recall', 'F1', 'BCE', 'BCEStage']
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing named metric fields: {sorted(missing)}')
    if frame.duplicated(['Scenario', 'Stage']).any():
        raise ValueError('Duplicate Scenario/Stage key; aggregate different seeds separately')
    validate_metric_rows(frame)
    frame = frame.sort_values(['Scenario', 'Stage']).reset_index(drop=True)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
''')

_module('reachability', r'''
import numpy as np

def reachable_power_bounds(schedule, params, *, initial_status=None, initial_power=None):
    u = np.asarray(schedule, dtype=np.float64)
    if u.ndim != 2 or not np.isin(u, (0.0, 1.0)).all() or (not u.shape[1]):
        raise ValueError('Expected binary schedule [generator,hour] with at least one hour')
    generators, hours = u.shape
    vectors = {name: np.asarray(params[name], dtype=np.float64).reshape(generators) for name in ('Pmin', 'Pmax', 'RampUp', 'RampDown', 'StartRamp', 'ShutRamp')}
    if any((not np.isfinite(v).all() or (v < 0).any() for v in vectors.values())):
        raise ValueError('Output/ramp limits must be finite and nonnegative')
    if (vectors['Pmin'] > vectors['Pmax']).any():
        raise ValueError('Pmin exceeds Pmax')
    if initial_status is None:
        initial_status = params.get('initial_status', np.zeros(generators))
    if initial_power is None:
        initial_power = params.get('initial_power')
    if initial_power is None:
        raise ValueError('Known initial_power is required for reachable-power checks')
    u0 = np.asarray(initial_status, dtype=np.float64).reshape(generators)
    p0 = np.asarray(initial_power, dtype=np.float64).reshape(generators)
    if not np.isin(u0, (0.0, 1.0)).all() or not np.isfinite(p0).all() or (p0 < 0).any():
        raise ValueError('Require binary initial status and finite nonnegative initial power')
    previous = np.column_stack((u0, u[:, :-1]))
    startup = np.maximum(u - previous, 0.0)
    shutdown = np.maximum(previous - u, 0.0)
    up = vectors['RampUp'][:, None] * previous + vectors['StartRamp'][:, None] * startup
    down = vectors['RampDown'][:, None] * u + vectors['ShutRamp'][:, None] * shutdown
    lower = vectors['Pmin'][:, None] * u
    upper = vectors['Pmax'][:, None] * u
    for hour in range(hours):
        prior_lower = p0 if hour == 0 else lower[:, hour - 1]
        prior_upper = p0 if hour == 0 else upper[:, hour - 1]
        lower[:, hour] = np.maximum(lower[:, hour], prior_lower - down[:, hour])
        upper[:, hour] = np.minimum(upper[:, hour], prior_upper + up[:, hour])
    for hour in range(hours - 2, -1, -1):
        lower[:, hour] = np.maximum(lower[:, hour], lower[:, hour + 1] - up[:, hour + 1])
        upper[:, hour] = np.minimum(upper[:, hour], upper[:, hour + 1] + down[:, hour + 1])
    return (lower, upper)

def audit_bounds(lower, upper, load, tolerance=1e-06):
    demand = np.asarray(load, dtype=np.float64)
    if lower.shape != upper.shape or demand.shape != (lower.shape[1],):
        raise ValueError('Bounds and load dimensions differ')
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError('Demand must be finite and nonnegative')
    deficit = np.maximum(demand - upper.sum(axis=0), 0.0)
    excess = np.maximum(lower.sum(axis=0) - demand, 0.0)
    conflict = np.maximum(lower - upper, 0.0)
    result = dict(ReachableUpperDeficitHours=int((deficit > tolerance).sum()), MaxReachableUpperDeficitMW=float(deficit.max(initial=0.0)), ReachableLowerExcessHours=int((excess > tolerance).sum()), MaxReachableLowerExcessMW=float(excess.max(initial=0.0)), ReachableLocalConflictUnitHours=int((conflict > tolerance).sum()), MaxReachableLocalConflictMW=float(conflict.max(initial=0.0)))
    result['ReachabilityPassed'] = not any((result[key] for key in ('ReachableUpperDeficitHours', 'ReachableLowerExcessHours', 'ReachableLocalConflictUnitHours')))
    return result

def audit_reachability(schedule, load, params, *, initial_status=None, initial_power=None, tolerance=1e-06):
    lower, upper = reachable_power_bounds(schedule, params, initial_status=initial_status, initial_power=initial_power)
    return audit_bounds(lower, upper, load, tolerance)
''')

_module('repair', r'''
import time
import numpy as np
from _ntkan_2383.reachability import reachable_power_bounds, audit_reachability, audit_bounds

def _bernoulli_costs(logits, shape):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != shape or not np.isfinite(logits).all():
        raise ValueError('logits must be finite and have the same shape as the target')
    return np.stack((np.logaddexp(0.0, logits), np.logaddexp(0.0, -logits)), axis=-1)

def project_unit(target, min_up, min_down, max_switches=1, initial_status=0, initial_elapsed=None, forced=None, *, logits=None):
    target = np.asarray(target)
    if target.ndim != 1 or not np.isin(target, (0, 1)).all():
        raise ValueError('Unit target must be a binary time sequence')
    costs = None if logits is None else _bernoulli_costs(logits, target.shape)
    up, down = (max(1, int(min_up)), max(1, int(min_down)))
    minimum = (down, up)
    initial_status = int(initial_status)
    if initial_status not in (0, 1):
        raise ValueError('Initial status must be 0 or 1')
    elapsed = minimum[initial_status] if initial_elapsed is None else int(initial_elapsed)
    if elapsed < 0:
        raise ValueError('Initial elapsed duration cannot be negative')
    max_switches = len(target) if max_switches is None else int(max_switches)
    if max_switches < 0:
        raise ValueError('max_switches must be nonnegative')
    forced = forced or {}
    if max_switches <= 1:
        candidates = [np.full(len(target), initial_status, dtype=np.int8)]
        if max_switches:
            earliest = max(0, minimum[initial_status] - elapsed)
            for hour in range(earliest, len(target)):
                row = candidates[0].copy()
                row[hour:] = 1 - initial_status
                candidates.append(row)
        candidates = [row for row in candidates if all((row[t] == status for t, status in forced.items()))]
        if not candidates:
            return None

        def score(row):
            objective = np.count_nonzero(row != target) if costs is None else float(costs[np.arange(len(row)), row].sum())
            return (objective, int(row.sum()), tuple(row))
        return min(candidates, key=score)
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
    pmax = np.asarray(params['Pmax'], dtype=float).reshape(generators)
    pmin = np.asarray(params['Pmin'], dtype=float).reshape(generators)
    up = np.asarray(params['min_up'], dtype=int).reshape(generators)
    down = np.asarray(params['min_down'], dtype=int).reshape(generators)
    if not np.isfinite(pmax).all() or not np.isfinite(pmin).all() or (pmin < 0).any() or (pmax < pmin).any():
        raise ValueError('Require finite 0 <= Pmin <= Pmax')
    if (up < 1).any() or (down < 1).any():
        raise ValueError('Minimum up/down durations must be positive integers')
    initial = np.zeros(generators, dtype=np.int8) if initial_status is None else np.asarray(initial_status, dtype=np.int8).reshape(generators)
    if not np.isin(initial, (0, 1)).all():
        raise ValueError('Initial status must be binary')
    elapsed_up = up if initial_up is None else np.asarray(initial_up, dtype=int).reshape(generators)
    elapsed_down = down if initial_down is None else np.asarray(initial_down, dtype=int).reshape(generators)
    elapsed = np.where(initial, elapsed_up, elapsed_down)
    return (pmin, pmax, up, down, initial, elapsed)

def audit_commitment(schedule, load, params, reserve_margin=1.05, max_switches=1, initial_status=None, initial_up=None, initial_down=None, tolerance=1e-06):
    u = np.asarray(schedule, dtype=np.int8)
    load = np.asarray(load, dtype=float)
    pmin, pmax, up, down, initial, elapsed = _parameters(params, len(u), initial_status, initial_up, initial_down)
    shortage = np.maximum(reserve_margin * load - pmax @ u, 0)
    overgen = np.maximum(pmin @ u - load, 0)
    min_up_bad, min_down_bad, switch_bad = (0, 0, 0)
    budget = u.shape[1] if max_switches is None else max_switches
    for g, row in enumerate(u):
        previous, dwell, switches = (int(initial[g]), int(elapsed[g]), 0)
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
    result = {'ReserveShortageHours': int((shortage > tolerance).sum()), 'MaxReserveShortageMW': float(shortage.max(initial=0)), 'MinimumOvergenerationHours': int((overgen > tolerance).sum()), 'MaxMinimumOvergenerationMW': float(overgen.max(initial=0)), 'MinUpViolations': int(min_up_bad), 'MinDownViolations': int(min_down_bad), 'SwitchBudgetViolations': int(switch_bad), 'UnavailableOnlineBits': int(u[pmax <= tolerance].sum())}
    result['CommitmentChecksPassed'] = not any((result[k] for k in ('ReserveShortageHours', 'MinimumOvergenerationHours', 'MinUpViolations', 'MinDownViolations', 'SwitchBudgetViolations', 'UnavailableOnlineBits')))
    return result

def _repair_reachable(fixed, load, params, initial, power, elapsed, up, down, reserve_margin, max_switches, available, cost_b, logits, costs, limit, tolerance):
    fixed = fixed.copy()
    generators, hours = fixed.shape
    pmax = np.asarray(params['Pmax'], dtype=float).reshape(generators)
    pmin = np.asarray(params['Pmin'], dtype=float).reshape(generators)
    norm = np.maximum(load, 1.0)
    unit_scale = np.maximum(pmax, 1.0)
    required = reserve_margin * load
    capacity = pmax @ fixed
    minimum = pmin @ fixed
    lower, upper = reachable_power_bounds(fixed, params, initial_status=initial, initial_power=power)
    lower_total = lower.sum(axis=0)
    upper_total = upper.sum(axis=0)
    local = np.maximum(lower - upper, 0.0).sum(axis=1) / unit_scale
    unit_params = [{name: np.asarray(params[name], dtype=float).reshape(generators)[g:g + 1] for name in ('Pmin', 'Pmax', 'RampUp', 'RampDown', 'StartRamp', 'ShutRamp')} for g in range(generators)]
    bounds_cache = [{} for _ in range(generators)]
    candidate_rows = []
    if max_switches is not None and max_switches <= 1:
        for g in range(generators):
            rows = [np.full(hours, initial[g], dtype=np.int8)]
            if max_switches:
                remaining = max(0, (up[g] if initial[g] else down[g]) - elapsed[g])
                for hour in range(remaining, hours):
                    row = rows[0].copy()
                    row[hour:] = 1 - initial[g]
                    rows.append(row)
            candidate_rows.append([row for row in rows if available[g] or not row.any()])

    def measure(capacity, minimum, lo, hi, conflicts):
        return float(((np.maximum(required - capacity, 0.0) + np.maximum(minimum - load, 0.0) + np.maximum(load - hi, 0.0) + np.maximum(lo - load, 0.0)) / norm).sum() + conflicts)
    iterations = 0
    reason = 'iteration_limit'
    for _ in range(limit):
        interval_audit = audit_bounds(lower, upper, load, tolerance)
        if np.max(required - capacity, initial=0.0) <= tolerance and np.max(minimum - load, initial=0.0) <= tolerance and interval_audit['ReachabilityPassed']:
            reason = 'commitment_and_reachability_checks_passed'
            break
        current = measure(capacity, minimum, lower_total, upper_total, local.sum())
        best = None
        for g in range(generators):
            if candidate_rows:
                rows = candidate_rows[g]
            else:
                unique = {}
                for hour in range(hours):
                    for state in (0, 1):
                        if state and (not available[g]):
                            continue
                        row = project_unit(fixed[g], up[g], down[g], max_switches, initial[g], elapsed[g], {hour: state}, logits=None if logits is None else logits[g])
                        if row is not None and (available[g] or not row.any()):
                            unique[row.tobytes()] = row
                rows = list(unique.values())
            for row in rows:
                if np.array_equal(row, fixed[g]):
                    continue
                key = row.tobytes()
                if key not in bounds_cache[g]:
                    lo, hi = reachable_power_bounds(row[None], unit_params[g], initial_status=initial[g:g + 1], initial_power=power[g:g + 1])
                    bounds_cache[g][key] = (lo[0], hi[0])
                lo, hi = bounds_cache[g][key]
                delta = row.astype(float) - fixed[g]
                new_capacity = capacity + pmax[g] * delta
                new_minimum = minimum + pmin[g] * delta
                new_lower = lower_total + lo - lower[g]
                new_upper = upper_total + hi - upper[g]
                new_conflict = float(np.maximum(lo - hi, 0.0).sum() / unit_scale[g])
                candidate = measure(new_capacity, new_minimum, new_lower, new_upper, local.sum() - local[g] + new_conflict)
                if current - candidate <= 1e-12:
                    continue
                preference = () if costs is None else (float((costs[g, np.arange(hours), row] - costs[g, np.arange(hours), fixed[g]]).sum()),)
                score = (round(candidate, 12), *preference, float(cost_b[g] * pmin[g] * delta.sum()), int(np.count_nonzero(delta)), g, tuple(row))
                if best is None or score < best[0]:
                    best = (score, g, row, lo, hi, new_capacity, new_minimum, new_lower, new_upper, new_conflict)
        if best is None:
            reason = 'no_improving_single_unit_candidate'
            break
        _, g, row, lo, hi, capacity, minimum, lower_total, upper_total, conflict = best
        fixed[g] = row
        lower[g] = lo
        upper[g] = hi
        local[g] = conflict
        iterations += 1
    return (fixed, iterations, reason)

def repair_schedule(raw, load, params, reserve_margin=1.05, max_switches=1, initial_status=None, initial_up=None, initial_down=None, max_iterations=None, tolerance=1e-06, *, logits=None, return_decoded=False, initial_power=None, check_reachability=False):
    started = time.perf_counter()
    source = np.asarray(raw)
    load = np.asarray(load, dtype=float)
    if source.ndim != 2 or not np.isin(source, (0, 1)).all() or load.shape != (source.shape[1],):
        raise ValueError('raw must be binary [generator,hour], load must be [hour]')
    if not np.isfinite(load).all() or (load < 0).any() or reserve_margin < 1:
        raise ValueError('Load must be finite/nonnegative and reserve_margin >= 1')
    raw = source.astype(np.int8, copy=True)
    generators, hours = raw.shape
    costs = None if logits is None else _bernoulli_costs(logits, raw.shape)
    if logits is not None:
        logits = np.asarray(logits, dtype=np.float64)
    pmin, pmax, up, down, initial, elapsed = _parameters(params, generators, initial_status, initial_up, initial_down)
    available = pmax > tolerance
    cost_b = np.asarray(params.get('cost_b', np.zeros(generators)), dtype=float).reshape(generators)
    if not np.isfinite(cost_b).all():
        raise ValueError('cost_b must be finite')
    kwargs = dict(reserve_margin=reserve_margin, max_switches=max_switches, initial_status=initial_status, initial_up=initial_up, initial_down=initial_down, tolerance=tolerance)
    original_audit = audit_commitment(raw, load, params, **kwargs)
    reachability_audits = {}
    if check_reachability:
        if initial_power is None:
            initial_power = params.get('initial_power')
        if initial_power is None:
            raise ValueError('Known initial_power is required for reachability')
        initial_power = np.asarray(initial_power, dtype=float).reshape(generators)
        reachability_audits['Raw'] = audit_reachability(raw, load, params, initial_status=initial, initial_power=initial_power, tolerance=tolerance)
    fixed = raw.copy()
    projection_failures = []
    for g in range(generators):
        projected = project_unit(raw[g], up[g], down[g], max_switches, initial[g], elapsed[g], None if available[g] else {t: 0 for t in range(hours)}, logits=None if logits is None else logits[g])
        if projected is None:
            projection_failures.append(g + 1)
        else:
            fixed[g] = projected
    decoded = fixed.copy()
    decoded_audit = audit_commitment(decoded, load, params, **kwargs)
    if check_reachability:
        reachability_audits['Decoded'] = audit_reachability(decoded, load, params, initial_status=initial, initial_power=initial_power, tolerance=tolerance)
    norm = np.maximum(load, 1.0)
    required = reserve_margin * load
    capacity, minimum = (pmax @ fixed, pmin @ fixed)

    def violation(capacity, minimum):
        return float((np.maximum(required - capacity, 0) / norm + np.maximum(minimum - load, 0) / norm).sum())
    limit = max(1, generators * 4) if max_iterations is None else int(max_iterations)
    if limit < 0:
        raise ValueError('max_iterations cannot be negative')
    iterations = 0
    candidate_cache = [{} for _ in range(generators)]
    reason = 'projection_infeasible' if projection_failures else 'iteration_limit'
    if not projection_failures and check_reachability:
        fixed, iterations, reason = _repair_reachable(fixed, load, params, initial, initial_power, elapsed, up, down, reserve_margin, max_switches, available, cost_b, logits, costs, limit, tolerance)
    if not projection_failures and (not check_reachability):
        for _ in range(limit):
            deficit, excess = (np.maximum(required - capacity, 0), np.maximum(minimum - load, 0))
            if deficit.max(initial=0) <= tolerance and excess.max(initial=0) <= tolerance:
                reason = 'commitment_checks_passed'
                break
            current_violation = violation(capacity, minimum)
            targets = []
            if deficit.max(initial=0) > tolerance:
                targets.append((int(np.argmax(deficit / norm)), 1))
            if excess.max(initial=0) > tolerance:
                targets.append((int(np.argmax(excess / norm)), 0))
            best = None
            for hour, forced_state in targets:
                for g in range(generators):
                    if forced_state and (not available[g]) or fixed[g, hour] == forced_state:
                        continue
                    key = (hour, forced_state)
                    if key not in candidate_cache[g]:
                        candidate_cache[g][key] = project_unit(fixed[g], up[g], down[g], max_switches, initial[g], elapsed[g], {hour: forced_state}, logits=None if logits is None else logits[g])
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
                    preference = () if costs is None else (float((costs[g, np.arange(hours), row] - costs[g, np.arange(hours), fixed[g]]).sum()),)
                    score = (round(candidate_violation, 12), *preference, proxy_cost_delta, int(np.count_nonzero(delta)), g, hour)
                    if best is None or score < best[0]:
                        best = (score, g, row, candidate_capacity, candidate_minimum)
            if best is None:
                reason = 'no_improving_single_unit_candidate'
                break
            _, g, replacement, capacity, minimum = best
            fixed[g] = replacement
            candidate_cache[g].clear()
            iterations += 1
    final_audit = audit_commitment(fixed, load, params, **kwargs)
    success = bool(final_audit['CommitmentChecksPassed'] and (not projection_failures))
    if check_reachability:
        reachability_audits['Repaired'] = audit_reachability(fixed, load, params, initial_status=initial, initial_power=initial_power, tolerance=tolerance)
        success = bool(success and reachability_audits['Repaired']['ReachabilityPassed'])
    if success:
        reason = 'commitment_and_reachability_checks_passed' if check_reachability else 'commitment_checks_passed'
    diagnostics = {'success': success, 'SuccessScope': 'commitment_capacity_and_temporal_checks_only', 'DispatchValidated': False, 'Reason': reason, 'Iterations': iterations, 'ProjectionFailureGenerators': ';'.join(map(str, projection_failures)), 'DecoderMode': 'hamming' if logits is None else 'probability', 'TemporalChangedBits': int((decoded != raw).sum()), 'CapacityChangedBits': int((fixed != decoded).sum()), 'ChangedBits': int((fixed != raw).sum()), 'TotalBits': int(raw.size), 'RepairSeconds': time.perf_counter() - started, **{'Raw_' + k: v for k, v in original_audit.items()}, **{'Decoded_' + k: v for k, v in decoded_audit.items()}, **{'Repaired_' + k: v for k, v in final_audit.items()}}
    diagnostics['ReachabilityEnabled'] = bool(check_reachability)
    if check_reachability:
        diagnostics['SuccessScope'] = 'commitment_and_reachable_power_necessary_checks_only'
        diagnostics.update({stage + '_' + key: value for stage, audit in reachability_audits.items() for key, value in audit.items()})
    if costs is not None:
        for name, schedule in (('Raw', raw), ('Decoded', decoded), ('Repaired', fixed)):
            diagnostics[name + '_BernoulliNLL'] = float(np.take_along_axis(costs, schedule[..., None], axis=-1).sum())
    if return_decoded:
        return (fixed, diagnostics, decoded)
    return (fixed, diagnostics)
''')

_module('uc_physics', r'''
from __future__ import annotations
import math
from typing import Iterable, Mapping
import torch
from torch import nn
from torch.nn import functional as F

def normalized_residual(value: torch.Tensor) -> torch.Tensor:
    return value.reshape(-1) / math.sqrt(max(value.numel(), 1))

class PhysicsLoss(nn.Module):

    def __init__(self, params: Mapping[str, torch.Tensor], reserve_margin: float=1.05, max_switches: int | None=1, initial_status=0, initial_power=0, initial_up_time=None, initial_down_time=None, include_initial_switch: bool=True):
        super().__init__()
        self.reserve_margin = float(reserve_margin)
        self.max_switches = None if max_switches is None or max_switches < 0 else max_switches
        self.include_initial_switch = include_initial_switch
        required = ('Pmin', 'Pmax', 'RampUp', 'RampDown', 'StartRamp', 'ShutRamp', 'min_up', 'min_down')
        for name in required:
            value = torch.as_tensor(params[name], dtype=torch.float32).flatten()
            self.register_buffer(name, value)
        self.generators = self.Pmax.numel()
        if any((getattr(self, k).numel() != self.generators for k in required)):
            raise ValueError('UC parameter vectors must have equal length')
        if torch.any(self.Pmin < 0) or torch.any(self.Pmax < self.Pmin):
            raise ValueError('Require 0 <= Pmin <= Pmax')
        for name in ('min_up', 'min_down'):
            duration = getattr(self, name)
            if torch.any(duration < 1) or not torch.equal(duration, duration.round()):
                raise ValueError(f'{name} must contain positive integer hours')
        for name in ('RampUp', 'RampDown', 'StartRamp', 'ShutRamp'):
            if torch.any(getattr(self, name) < 0):
                raise ValueError(f'{name} must be nonnegative')
        for name, value in (('initial_status', initial_status), ('initial_power', initial_power)):
            tensor = torch.as_tensor(value, dtype=torch.float32).flatten()
            if tensor.numel() == 1:
                tensor = tensor.expand(self.generators).clone()
            if tensor.numel() != self.generators:
                raise ValueError(f'{name} must be scalar or one value per unit')
            self.register_buffer(name, tensor)
        if torch.any((self.initial_status != 0) & (self.initial_status != 1)):
            raise ValueError('initial_status must be binary')
        for name, value, duration in (('initial_up_time', initial_up_time, self.min_up), ('initial_down_time', initial_down_time, self.min_down)):
            tensor = duration.clone() if value is None else torch.as_tensor(value, dtype=torch.float32).flatten()
            if tensor.numel() == 1:
                tensor = tensor.expand(self.generators).clone()
            if tensor.numel() != self.generators or torch.any(tensor < 0):
                raise ValueError(f'{name} must be nonnegative hours per unit')
            self.register_buffer(name, tensor)

    def proxy_power(self, u: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        pmin, pmax = (self.Pmin[None, :, None], self.Pmax[None, :, None])
        return u * (pmin + alpha * (pmax - pmin))

    @staticmethod
    def _duration_violation(status, transition, durations):
        hours = status.shape[-1]
        result = []
        for duration in torch.unique(durations).tolist():
            mask = durations == duration
            selected = status[:, mask, :]
            changes = transition[:, mask, :]
            prefix = F.pad(selected.cumsum(-1), (1, 0))
            start = torch.arange(hours, device=status.device)
            end = (start + int(duration)).clamp(max=hours)
            span = (end - start).to(status.dtype)
            window = prefix[..., end] - prefix[..., start]
            result.append(F.relu(changes - window / span).reshape(-1))
        return torch.cat(result)

    def forward(self, u: torch.Tensor, alpha: torch.Tensor | None, load: torch.Tensor, *, initial=None) -> dict[str, torch.Tensor]:
        if u.ndim != 3 or u.shape[1] != self.generators or load.shape != (u.shape[0], u.shape[2]):
            raise ValueError('Expected u[B,G,H] and load[B,H]')
        history = {}
        for name in ('initial_status', 'initial_power', 'initial_up_time', 'initial_down_time'):
            value = getattr(self, name) if initial is None else initial.get(name, getattr(self, name))
            value = torch.as_tensor(value, dtype=u.dtype, device=u.device)
            if value.shape == (self.generators,):
                value = value.unsqueeze(0).expand(u.shape[0], -1)
            if value.shape != u.shape[:2]:
                raise ValueError(f'{name} must have shape [G] or [B,G] matching u')
            history[name] = value
        initial_status = history['initial_status']
        previous = torch.cat((initial_status[..., None], u[..., :-1]), dim=-1)
        startup, shutdown = (F.relu(u - previous), F.relu(previous - u))
        demand_scale = load.detach().abs().clamp_min(1.0)
        upper = (u * self.Pmax[None, :, None]).sum(1)
        lower = (u * self.Pmin[None, :, None]).sum(1)
        result = {'reserve': normalized_residual(F.relu(self.reserve_margin * load - upper) / demand_scale), 'overgen': normalized_residual(F.relu(lower - load) / demand_scale)}
        up = self._duration_violation(u, startup, self.min_up)
        down = self._duration_violation(1 - u, shutdown, self.min_down)
        hour = torch.arange(u.shape[-1], device=u.device)[None, None, :]
        up_remaining = (self.min_up[None, :] - history['initial_up_time']).clamp_min(0)
        down_remaining = (self.min_down[None, :] - history['initial_down_time']).clamp_min(0)
        up_mask = (hour < up_remaining[..., None]) & (initial_status[..., None] > 0)
        down_mask = (hour < down_remaining[..., None]) & (initial_status[..., None] == 0)
        if bool(up_mask.any()):
            up = torch.cat((up, (1 - u)[up_mask]))
        if bool(down_mask.any()):
            down = torch.cat((down, u[down_mask]))
        result['minup'] = normalized_residual(up)
        result['mindown'] = normalized_residual(down)
        if self.max_switches is not None:
            begin = 0 if self.include_initial_switch else 1
            transitions = (startup + shutdown)[..., begin:].sum(-1)
            result['switch'] = normalized_residual(F.relu(transitions - self.max_switches))
        unavailable = self.Pmax <= 0
        if bool(unavailable.any()):
            result['availability'] = normalized_residual(u[:, unavailable, :])
        if alpha is not None:
            if alpha.shape != u.shape:
                raise ValueError('alpha must have the same shape as u')
            p = self.proxy_power(u, alpha)
            result['balance'] = normalized_residual((p.sum(1) - load) / demand_scale)
            p_previous = torch.cat((history['initial_power'][..., None], p[..., :-1]), dim=-1)
            change = p - p_previous
            up_limit = self.RampUp[None, :, None] * previous + self.StartRamp[None, :, None] * startup
            down_limit = self.RampDown[None, :, None] * u + self.ShutRamp[None, :, None] * shutdown
            scale = self.Pmax[None, :, None].clamp_min(1.0)
            violations = torch.cat((F.relu(change - up_limit) / scale, F.relu(-change - down_limit) / scale), dim=-1)
            result['ramp'] = normalized_residual(violations)
        return result

def residual_ntk_trace(residual: torch.Tensor, parameters: Iterable[torch.Tensor], probes: int=1, generator: torch.Generator | None=None, probe_vectors: torch.Tensor | None=None) -> torch.Tensor:
    values = residual.reshape(-1)
    parameters = [p for p in parameters if p.requires_grad]
    if probes < 1:
        raise ValueError('probes must be positive')
    if not bool(torch.isfinite(values).all()):
        raise FloatingPointError('Non-finite residual supplied to NTK trace')
    zero = values.new_zeros(())
    if not values.requires_grad or not parameters or values.numel() == 0:
        return zero
    if probe_vectors is not None:
        if probe_vectors.ndim != 2 or probe_vectors.shape[1] != values.numel():
            raise ValueError('probe_vectors must have shape [M,residual.numel()]')
        probes = probe_vectors.shape[0]
    estimates = []
    for probe in range(probes):
        if probe_vectors is None:
            signs = torch.randint(0, 2, (values.numel(),), generator=generator, device='cpu', dtype=torch.int64)
            vector = (2 * signs - 1).to(device=values.device, dtype=values.dtype)
        else:
            vector = probe_vectors[probe].to(device=values.device, dtype=values.dtype)
        grads = torch.autograd.grad(values, parameters, grad_outputs=vector, retain_graph=True, create_graph=False, allow_unused=True)
        squared_norm = sum((g.detach().square().sum() for g in grads if g is not None), zero)
        if not bool(torch.isfinite(squared_norm)):
            raise FloatingPointError('Non-finite empirical NTK trace')
        estimates.append(squared_norm)
    return torch.stack(estimates).mean().detach()

def squared_loss_gradient_norm(residual, parameters):
    if not residual.requires_grad:
        return residual.new_zeros(())
    grads = torch.autograd.grad(residual.square().sum(), parameters, retain_graph=True, create_graph=False, allow_unused=True)
    norm = sum((g.detach().square().sum() for g in grads if g is not None), residual.new_zeros(()))
    return norm.sqrt()

class AdaptiveWeights:

    def __init__(self, mode='ntk', probes=1, update_every=10, ema=0.9, minimum=0.05, maximum=500.0, seed=2026, floor=1e-12, fixed_weights: Mapping[str, float] | None=None, trace_ema=0.9, trace_epsilon=1e-12):
        if mode not in {'ntk', 'ntk_ema', 'gradient', 'fixed'}:
            raise ValueError('mode must be ntk, ntk_ema, gradient, or fixed')
        if update_every < 1 or probes < 1 or (not 0 <= ema < 1) or (not 0 < minimum <= maximum):
            raise ValueError('Invalid weighting hyperparameters')
        if not 0 <= trace_ema < 1 or not math.isfinite(trace_epsilon) or trace_epsilon <= 0:
            raise ValueError('Require 0 <= trace_ema < 1 and finite trace_epsilon > 0')
        self.mode, self.probes, self.update_every = (mode, probes, update_every)
        self.ema, self.minimum, self.maximum, self.floor = (ema, minimum, maximum, floor)
        self.trace_ema, self.trace_epsilon = (float(trace_ema), float(trace_epsilon))
        self.task_trace_ema: float | None = None
        self.physical_trace_ema: dict[str, float] = {}
        self.fixed_weights = dict(fixed_weights or {})
        self.weights: dict[str, float] = {}
        self.step = 0
        self.generator = torch.Generator(device='cpu').manual_seed(seed)
        self.last_records: list[dict] = []
        self.history: list[dict] = []

    def compute(self, task_residual, physical_residuals, shared_parameters):
        parameters = [p for p in shared_parameters if p.requires_grad]
        if not parameters and self.mode != 'fixed':
            raise ValueError('No trainable shared parameters for adaptive weights')
        for name in physical_residuals:
            self.weights.setdefault(name, float(self.fixed_weights.get(name, 1.0)))
        refresh = self.step % self.update_every == 0
        records = []
        reference = None
        task_trace_updated = False
        task_residual_active = bool(task_residual.detach().ne(0).any()) if self.mode == 'ntk_ema' and refresh else True
        if refresh and self.mode != 'fixed' and physical_residuals:
            reference = self._stat(task_residual, parameters)
            if not bool(torch.isfinite(reference)):
                raise FloatingPointError('Non-finite task weighting statistic')
            if self.mode == 'ntk_ema' and bool(reference > self.floor) and task_residual_active:
                self.task_trace_ema = self._smooth_trace(self.task_trace_ema, float(reference))
                task_trace_updated = True
        for name, residual in physical_residuals.items():
            if not bool(torch.isfinite(residual).all()):
                raise FloatingPointError(f'Non-finite physical residual: {name}')
            statistic, inactive = (None, False)
            target, trace_updated, weight_updated = (None, False, False)
            inactive_reason = ''
            if reference is not None:
                statistic = self._stat(residual, parameters)
                if not bool(torch.isfinite(statistic)):
                    raise FloatingPointError(f'Non-finite weighting statistic: {name}')
                inactive = bool(statistic <= self.floor or reference <= self.floor)
                if inactive:
                    inactive_reason = 'task_stat_near_zero' if bool(reference <= self.floor) else 'physical_stat_near_zero'
                if self.mode == 'ntk_ema':
                    if not task_residual_active:
                        inactive, inactive_reason = (True, 'task_residual_zero')
                    elif not bool(residual.detach().ne(0).any()):
                        inactive, inactive_reason = (True, 'physical_residual_zero')
                if not inactive:
                    if self.mode == 'ntk_ema':
                        self.physical_trace_ema[name] = self._smooth_trace(self.physical_trace_ema.get(name), float(statistic))
                        trace_updated = True
                        ratio = self.task_trace_ema / (self.physical_trace_ema[name] + self.trace_epsilon)
                    else:
                        ratio = float(reference / statistic)
                    target = max(self.minimum, min(self.maximum, ratio))
                    self.weights[name] = self.ema * self.weights[name] + (1 - self.ema) * target
                    weight_updated = True
            records.append({'step': self.step, 'term': name, 'mode': self.mode, 'refreshed': bool(reference is not None), 'task_stat': float(reference) if reference is not None else None, 'physical_stat': float(statistic) if statistic is not None else None, 'weight': self.weights[name], 'inactive': inactive, 'inactive_reason': inactive_reason, 'task_trace_ema': self.task_trace_ema if self.mode == 'ntk_ema' else None, 'physical_trace_ema': self.physical_trace_ema.get(name) if self.mode == 'ntk_ema' else None, 'task_trace_updated': task_trace_updated, 'physical_trace_updated': trace_updated, 'target_weight': target, 'weight_updated': weight_updated, 'raw_loss': float(residual.detach().square().sum())})
        self.last_records = records
        if refresh:
            self.history.extend(records)
        self.step += 1
        return {name: task_residual.new_tensor(self.weights[name]).detach() for name in physical_residuals}

    def _stat(self, residual, parameters):
        if self.mode in ('ntk', 'ntk_ema'):
            return residual_ntk_trace(residual, parameters, self.probes, self.generator)
        return squared_loss_gradient_norm(residual, parameters)

    def _smooth_trace(self, previous, current):
        return current if previous is None else self.trace_ema * previous + (1 - self.trace_ema) * current

    def state_dict(self):
        state = {'step': self.step, 'weights': dict(self.weights), 'probe_rng': self.generator.get_state()}
        if self.mode == 'ntk_ema':
            state['trace_state'] = dict(mode=self.mode, beta=self.trace_ema, epsilon=self.trace_epsilon, task=self.task_trace_ema, physical=dict(self.physical_trace_ema))
        return state

    def load_state_dict(self, state):
        trace = state.get('trace_state')
        if self.mode == 'ntk_ema':
            if trace is None or trace.get('mode') != self.mode:
                raise ValueError('ntk_ema state requires its saved trace EMA history')
            if trace['beta'] != self.trace_ema or trace['epsilon'] != self.trace_epsilon:
                raise ValueError('Trace smoothing configuration differs from saved state')
            self.task_trace_ema = None if trace['task'] is None else float(trace['task'])
            self.physical_trace_ema = {k: float(v) for k, v in trace['physical'].items()}
        elif trace is not None:
            raise ValueError('Cannot load smoothed NTK history into a different weighting mode')
        self.step = int(state['step'])
        self.weights = {k: float(v) for k, v in state['weights'].items()}
        self.generator.set_state(state['probe_rng'].cpu())
''')

_module('structured_model', r'''
from __future__ import annotations
import torch
from torch import nn
from _ntkan_2383.models import DualHeadStudent

class StructuredDualHeadStudent(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_gen, hours, params):
        super().__init__()
        self.num_gen, self.hours = (int(num_gen), int(hours))
        if self.num_gen < 1 or self.hours < 1:
            raise ValueError('Require positive generator count and horizon')
        original = DualHeadStudent(input_dim, hidden_dim, num_gen, hours)
        self.backbone, self.dispatch_head = (original.backbone, original.dispatch_head)
        self.switch_head = nn.Linear(hidden_dim, self.num_gen * (self.hours + 1))
        for name in ('Pmax', 'min_up', 'min_down'):
            value = torch.as_tensor(params[name], dtype=torch.float32).reshape(-1)
            if value.numel() != self.num_gen or not bool(torch.isfinite(value).all()):
                raise ValueError(f'{name} must contain one finite value per generator')
            if name == 'Pmax':
                if bool((value < 0).any()):
                    raise ValueError('Pmax must be nonnegative')
            elif bool((value < 1).any()) or not torch.equal(value, value.round()):
                raise ValueError(f'{name} must contain positive integer hours')
            self.register_buffer(name, value)

    def _history(self, initial, batch, device, dtype):
        values = {}
        for key in ('initial_status', 'initial_up_time', 'initial_down_time'):
            value = torch.as_tensor(initial[key], device=device, dtype=dtype)
            if value.shape == (self.num_gen,):
                value = value[None].expand(batch, -1)
            if value.shape != (batch, self.num_gen):
                raise ValueError(f'{key} must have shape [G] or [B,G]')
            if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
                raise ValueError(f'{key} must be finite and nonnegative')
            if key == 'initial_status':
                if not bool(((value == 0) | (value == 1)).all()):
                    raise ValueError('initial_status must be binary')
            elif not torch.equal(value, value.round()):
                raise ValueError(f'{key} must contain integer elapsed hours')
            values[key] = value.detach()
        return values

    def status_from_scores(self, scores, initial):
        if scores.ndim != 3 or scores.shape[1:] != (self.num_gen, self.hours + 1):
            raise ValueError('Expected transition scores [B,G,H+1]')
        history = self._history(initial, len(scores), scores.device, scores.dtype)
        status = history['initial_status']
        elapsed = torch.where(status.bool(), history['initial_up_time'], history['initial_down_time'])
        required = torch.where(status.bool(), self.min_up[None], self.min_down[None]).to(scores)
        remaining = (required - elapsed).clamp_min(0)
        hours = torch.arange(self.hours + 1, device=scores.device)
        legal = (hours[None, None] >= remaining[..., None]) | (hours[None, None] == self.hours)
        sentinel = torch.finfo(scores.dtype).min / 4
        masked = scores.masked_fill(~legal, sentinel)
        log_prefix = torch.logcumsumexp(masked, -1)[..., :-1]
        log_suffix = torch.logcumsumexp(masked.flip(-1), -1).flip(-1)[..., 1:]
        transition_log_odds = log_prefix - log_suffix
        logits = (1 - 2 * status[..., None]) * transition_log_odds
        logits = logits.clamp(-20.0, 20.0)
        available = self.Pmax > 1e-06
        if bool((~available[None] & status.bool() & (remaining > 0)).any()):
            raise ValueError('Unavailable online unit has an inconsistent outstanding up-time obligation')
        logits = torch.where(available[None, :, None], logits, logits.new_full((), -20.0))
        return dict(logits=logits.reshape(len(scores), -1), switch_logits=masked, switch_probabilities=torch.softmax(masked, -1), status_probabilities=torch.sigmoid(logits), legal_transition_mask=legal)

    def forward_details(self, x, initial):
        features = self.backbone(x)
        scores = self.switch_head(features).reshape(-1, self.num_gen, self.hours + 1)
        output = self.status_from_scores(scores, initial)
        output['dispatch'] = self.dispatch_head(features)
        return output

    def forward(self, x, initial):
        output = self.forward_details(x, initial)
        return (output['logits'], output['dispatch'])
StructuredStudent = StructuredDualHeadStudent
''')

_module('local_model', r'''
import torch
from torch import nn
from torch.nn import functional as F
from _ntkan_2383.structured_model import StructuredDualHeadStudent

class LocalResidualBackbone(nn.Module):

    def __init__(self, global_mlp, hidden_dim, num_gen, hours):
        super().__init__()
        self.global_mlp = global_mlp
        self.num_gen, self.hours = (int(num_gen), int(hours))
        self.local_projection = nn.Parameter(torch.zeros(hidden_dim, 4))

    def local_context(self, x):
        if x.ndim != 2 or x.shape[1] != self.hours + 4 * self.num_gen:
            raise ValueError('Expected unchanged horizon+four initial-state blocks')
        return x[:, self.hours:].reshape(len(x), 4, self.num_gen).transpose(1, 2)

    def forward(self, x):
        return (self.global_mlp(x), F.linear(self.local_context(x), self.local_projection))

class LocalResidualStudent(StructuredDualHeadStudent):

    def __init__(self, input_dim, hidden_dim, num_gen, hours, params):
        if input_dim != hours + 4 * num_gen:
            raise ValueError('Require unchanged load+daily-initial input')
        super().__init__(input_dim, hidden_dim, num_gen, hours, params)
        self.hidden_dim = hidden_dim
        rng = torch.get_rng_state().clone()
        self.backbone = LocalResidualBackbone(self.backbone, hidden_dim, num_gen, hours)
        assert torch.equal(rng, torch.get_rng_state())

    def forward_details(self, x, initial):
        global_features, local = self.backbone(x)
        scores = self.switch_head(global_features).reshape(-1, self.num_gen, self.hours + 1)
        weight = self.switch_head.weight.reshape(self.num_gen, self.hours + 1, self.hidden_dim)
        scores = scores + torch.einsum('bgh,gkh->bgk', local, weight)
        output = self.status_from_scores(scores, initial)
        power = self.dispatch_head(global_features).reshape(-1, self.num_gen, self.hours)
        weight = self.dispatch_head.weight.reshape(self.num_gen, self.hours, self.hidden_dim)
        power = power + torch.einsum('bgh,gkh->bgk', local, weight)
        output['dispatch'] = power.reshape(len(x), -1)
        return output
''')

_module('objective', r'''
def physical_objectives(smooth, hard, config, ramp):
    smooth_scale = config['physics_scale'] * ramp
    capacity_scale = config['capacity_scale'] * ramp
    return (smooth_scale * smooth, capacity_scale * config['hard_capacity_weight'] * hard)
''')

_module('shortlist', r'''
def shortlist_after(current, score, k=3):
    score = (int(score[0]), float(score[1]), int(score[2]))
    if len(current) == k and score >= current[-1]:
        return (current, False, None)
    ranked = sorted([*current, score])
    evicted = ranked.pop() if len(ranked) > k else None
    return (ranked, True, evicted)
''')

_module('power_labels', r'''
import numpy as np
import pandas as pd
from _ntkan_2383.data import digest

def load_fit_power(data, fit_indices):
    indices = np.asarray(fit_indices, dtype=np.int64)
    days = data.days[indices]
    if days.tolist() != list(range(1, 235)):
        raise ValueError('Power supervision accepts exactly fitting days1..234')
    path = data.directory / 'power.csv'
    columns = [f'Day{d}' for d in days]
    frame = pd.read_csv(path, usecols=columns)[columns]
    if frame.shape != (data.generators * 24, 234):
        raise ValueError('Fit power layout differs')
    power = frame.to_numpy(np.float64).T.reshape(234, 24, data.generators).transpose(0, 2, 1).copy()
    truth = data.states[indices]
    lo = data.params['Pmin'][None, :, None]
    hi = data.params['Pmax'][None, :, None]
    if not np.isfinite(power).all() or np.any(power < lo * truth - 0.0001) or np.any(power > hi * truth + 0.0001):
        raise ValueError('Fit power labels violate committed output bounds')
    if np.max(np.abs(power.sum(1) - data.loads[indices])) > 0.0001:
        raise ValueError('Fit power labels and loads do not balance')
    fingerprint = digest(path)
    if fingerprint != data.hashes['power.csv']:
        raise ValueError('Frozen power identity changed')
    return (power, dict(path=str(path), sha256=fingerprint, ParsedDays=days.tolist(), Units='MW', TensorOrder='day,generator,hour; sourceCSV rows generator-fast/hour-major', Normalization='max(Pmax,1MW), known generator constant; no fitted target statistics', ValidationPowerRead=False, FinalPowerRead=False))
''')

_module('power_supervision', r'''
import torch

def add_power_loss(base_loss, power_loss, weight):
    return base_loss if weight == 0 else base_loss + weight * power_loss

def conditional_power_loss(alpha, truth, power_target, pmin, pmax):
    lower = torch.as_tensor(pmin, dtype=alpha.dtype, device=alpha.device)[None, :, None]
    upper = torch.as_tensor(pmax, dtype=alpha.dtype, device=alpha.device)[None, :, None]
    active = (truth > 0.5) & (upper > lower)
    conditional = truth * (lower + alpha * (upper - lower))
    error = (conditional - power_target) / upper.clamp_min(1.0)
    count = active.sum()
    loss = (error.square() * active).sum() / count.clamp_min(1)
    return (loss, count)
''')

_module('capacity_training', r'''
from dataclasses import dataclass, field
import numpy as np
import torch

def hard_capacity_losses(probability, load, pmin, pmax, reserve=1.05, guard_ratio=0.02, tolerance=1e-06):
    if probability.ndim != 3:
        raise ValueError('probability must have shape [batch, generators, hours]')
    if not 0 <= guard_ratio < 1:
        raise ValueError('guard_ratio must be in [0, 1)')
    device, dtype = (probability.device, probability.dtype)
    demand64 = torch.as_tensor(load, device=device, dtype=torch.float64)
    lower64 = torch.as_tensor(pmin, device=device, dtype=torch.float64)
    upper64 = torch.as_tensor(pmax, device=device, dtype=torch.float64)
    if demand64.shape != (probability.shape[0], probability.shape[2]):
        raise ValueError('load must have shape [batch, hours]')
    if lower64.shape != (probability.shape[1],) or upper64.shape != lower64.shape:
        raise ValueError('pmin and pmax must have one value per generator')
    if bool((demand64 <= 0).any()):
        raise ValueError('load must be positive for normalized capacity losses')
    binary = (probability >= 0.5).to(dtype)
    commitment = probability + (binary - probability).detach()
    demand = demand64.to(dtype)
    lower, upper = (lower64.to(dtype), upper64.to(dtype))
    available = torch.einsum('g,bgh->bh', upper, commitment)
    minimum = torch.einsum('g,bgh->bh', lower, commitment)
    reserve_deficit = torch.relu(((reserve + guard_ratio) * demand - available) / demand)
    minimum_excess = torch.relu((minimum - (1 - guard_ratio) * demand) / demand)
    losses = {'reserve': reserve_deficit.amax(dim=1).mean(), 'overgen': minimum_excess.amax(dim=1).mean()}
    with torch.no_grad():
        hard = binary.to(torch.float64)
        shortage = torch.relu(reserve * demand64 - torch.einsum('g,bgh->bh', upper64, hard))
        overgeneration = torch.relu(torch.einsum('g,bgh->bh', lower64, hard) - demand64)
        reserve_hours = shortage > tolerance
        overgen_hours = overgeneration > tolerance
        reserve_days = reserve_hours.any(dim=1)
        overgen_days = overgen_hours.any(dim=1)
        audit = {'reserve_day_violations': reserve_days, 'overgen_day_violations': overgen_days, 'reserve_day_rate': reserve_days.double().mean(), 'overgen_day_rate': overgen_days.double().mean(), 'reserve_hour_rate': reserve_hours.double().mean(), 'overgen_hour_rate': overgen_hours.double().mean(), 'max_reserve_shortage_mw': shortage.amax(), 'max_minimum_overgeneration_mw': overgeneration.amax()}
    return (losses, audit)

@dataclass
class FitCapacityFeedback:
    fit_end: int = 234
    target_rate: float = 0.05
    max_gain: float = 20.0
    enabled: bool = True
    gains: dict = field(default_factory=lambda: {'reserve': 1.0, 'overgen': 1.0})
    updates: int = 0

    def __post_init__(self):
        if self.fit_end < 1 or not 0 < self.target_rate <= 1 or self.max_gain < 1:
            raise ValueError('invalid fit_end, target_rate or max_gain')

    def update(self, day_ids, audit):
        if torch.is_tensor(day_ids):
            day_ids = day_ids.detach().cpu().numpy()
        days = np.asarray(day_ids)
        if days.ndim != 1 or not days.size or (not np.isfinite(days).all()) or np.any(days != np.floor(days)) or np.any(days < 1) or np.any(days > self.fit_end):
            raise ValueError(f'feedback accepts fitting days 1..{self.fit_end} only')
        rates = {}
        for name in ('reserve', 'overgen'):
            mask = torch.as_tensor(audit[f'{name}_day_violations'])
            if mask.ndim != 1 or len(mask) != len(days) or mask.dtype != torch.bool:
                raise ValueError('feedback requires one boolean violation flag per fitting day')
            rates[name] = float(mask.double().mean())
        if not self.enabled:
            return dict(self.gains)
        for name, rate in rates.items():
            self.gains[name] = min(self.max_gain, self.gains[name] + rate / self.target_rate)
        self.updates += 1
        return dict(self.gains)
''')

_module('settings', r'''
from pathlib import Path
PROJECT = Path(__file__).resolve().parent
BASE_PROJECT = PROJECT
TEACHER_CHECKPOINT = ''
''')

_module('runner', r'''
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from _ntkan_2383.data import FeatureEncoder, load_data, digest, write_json
from _ntkan_2383.development_data import load_development_data
from _ntkan_2383.models import TeacherKAN
from _ntkan_2383.structured_model import StructuredStudent
from _ntkan_2383.uc_physics import PhysicsLoss, AdaptiveWeights
from _ntkan_2383.repair import audit_commitment
from _ntkan_2383.evaluation import binary_metrics, raw_probability_bce, export_predictions
from _ntkan_2383.settings import PROJECT, BASE_PROJECT, TEACHER_CHECKPOINT
from _ntkan_2383.local_model import LocalResidualStudent
from _ntkan_2383.objective import physical_objectives
from _ntkan_2383.shortlist import shortlist_after
from _ntkan_2383.power_labels import load_fit_power
from _ntkan_2383.power_supervision import conditional_power_loss, add_power_loss

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)

def source_hashes():
    return {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}

def audit_rows(data, indices, probability):
    raw = (probability >= 0.5).astype(np.int8)
    rows = []
    for i, u in zip(indices, raw):
        init = data.initial_for(i)
        result = audit_commitment(u, data.loads[i], data.params, reserve_margin=data.reserve, max_switches=1, initial_status=init['initial_status'], initial_up=init['initial_up_time'], initial_down=init['initial_down_time'], tolerance=1e-06)
        rows.append(dict(Day=int(data.days[i]), **result))
    return rows

@torch.no_grad()
def predict(model, x, data, indices, batch_size=32):
    model.eval()
    probability, dispatch = ([], [])
    for start in range(0, len(indices), batch_size):
        ix = indices[start:start + batch_size]
        logits, power = model(x[ix], data.initial_for(ix))
        probability.append(logits.sigmoid().reshape(-1, data.generators, 24).cpu().numpy())
        dispatch.append(power.sigmoid().reshape(-1, data.generators, 24).cpu().numpy())
    return (np.concatenate(probability), np.concatenate(dispatch))

def metrics(data, indices, probability, rows):
    truth = data.states[indices]
    result = binary_metrics(truth, probability >= 0.5)
    result = {name: result[name] for name in ('Accuracy', 'Precision', 'Recall', 'F1')}
    result['BCE'] = raw_probability_bce(truth, probability)
    result['days'] = len(indices)
    result['raw_bad_days'] = sum((not r['CommitmentChecksPassed'] for r in rows))
    result['raw_violation_day_rate'] = result['raw_bad_days'] / len(indices)
    return result

def switch_targets(states, initial):
    previous = np.concatenate((initial['initial_status'][..., None], states[..., :-1]), axis=-1)
    changed = states != previous
    if np.any(changed.sum(-1) > 1):
        raise ValueError('Single-transition head requires <=1 transition in each training target')
    return np.where(changed.any(-1), changed.argmax(-1), states.shape[-1])

def teacher_checkpoint(system, seed):
    return Path(TEACHER_CHECKPOINT).expanduser()

def task_residual(logits, truth, teacher_logits):
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
    hard = (0.5 * bce / logits.numel() + 1e-12).sqrt().flatten()
    kd = math.sqrt(0.5 / logits.numel()) * (torch.sigmoid(logits / 2) - torch.sigmoid(teacher_logits / 2))
    return torch.cat((hard, kd.flatten()))

def train_one(system, seed, condition, run_tag, config):
    from _ntkan_2383.capacity_training import hard_capacity_losses, FitCapacityFeedback
    assert condition == 'ntk_feedback'
    config = dict(config)
    destination = PROJECT / 'runs' / run_tag / system / f'seed_{seed}' / condition
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'summary.json').is_file():
        saved = json.loads((destination / 'run_manifest.json').read_text())
        if saved['config'] != config or saved['source_hashes'] != source_hashes():
            raise ValueError('Completed result has a different recipe/source; use a new RUN_TAG')
        print(f'Skipping completed {destination}', flush=True)
        return
    if any(destination.iterdir()):
        raise FileExistsError(f'Partial run exists; inspect it and choose a new RUN_TAG: {destination}')
    seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_development_data(BASE_PROJECT / 'data', system)
    fit = np.flatnonzero(data.days <= config['fit_end'])
    val = np.flatnonzero((data.days > config['fit_end']) & (data.days <= config['validation_end']))
    encoder = FeatureEncoder.fit([data], config['fit_end'], 'load')
    x = torch.as_tensor(encoder.transform(data)[:config['validation_end']], device=device)
    y = torch.as_tensor(data.states[fit].reshape(len(fit), -1), dtype=torch.float32, device=device)
    loads = torch.as_tensor(data.loads[fit], dtype=torch.float32, device=device)
    target = torch.as_tensor(switch_targets(data.states[fit], data.initial_for(fit)), device=device)
    fit_power, power_source = load_fit_power(data, fit)
    power_target = torch.as_tensor(fit_power, dtype=torch.float32, device=device)
    del fit_power
    label_rows = audit_rows(data, fit, data.states[fit])
    if not all((row['CommitmentChecksPassed'] for row in label_rows)):
        raise ValueError('Fitting labels fail the unchanged commitment audit')
    teacher_path = teacher_checkpoint(system, seed)
    checkpoint = torch.load(teacher_path, map_location=device, weights_only=True)
    if checkpoint['encoder'] != encoder.as_dict():
        raise ValueError('Frozen teacher encoder differs')
    teacher_hashes = checkpoint['dataset_hashes']
    if len(teacher_hashes) == 1 and isinstance(next(iter(teacher_hashes.values())), dict):
        teacher_hashes = next(iter(teacher_hashes.values()))
    for name in ('gen.csv', 'price.csv', 'state.csv', 'power.csv', 'total_load_24.csv', 'initial_conditions.csv', 'initial_conditions_by_day.csv'):
        if teacher_hashes.get(name) != data.hashes[name]:
            raise ValueError('Teacher dataset differs: ' + name)
    tc = checkpoint['config']
    if tc['train_end'] - tc['validation_days'] != config['fit_end']:
        raise ValueError('Frozen teacher fitting period differs')
    teacher = TeacherKAN([x.shape[1], tc['teacher_hidden'], tc['teacher_hidden'], data.generators * 24]).to(device)
    teacher.load_state_dict(checkpoint['model_state'])
    teacher.eval()
    with torch.no_grad():
        teacher_logits = torch.cat([teacher(x[fit[i:i + 8]]) for i in range(0, len(fit), 8)])
    del teacher
    seed_all(seed + 1)
    model_class = LocalResidualStudent if config['architecture'] == 'local_residual' else StructuredStudent
    model = model_class(x.shape[1], config['hidden'], data.generators, 24, data.params).to(device)
    init_hash = hashlib.sha256(b''.join((v.detach().cpu().numpy().tobytes() for v in model.state_dict().values()))).hexdigest()
    seed_all(seed + 100)
    physics = PhysicsLoss({k: torch.as_tensor(v) for k, v in data.params.items()}, reserve_margin=data.reserve, max_switches=1, initial_status=data.params['initial_status'], initial_power=data.params['initial_power'], initial_up_time=data.params['initial_up_time'], initial_down_time=data.params['initial_down_time']).to(device)
    balance = AdaptiveWeights(mode='ntk_ema', update_every=config['ntk_update_every'], seed=seed, trace_ema=config['trace_ema'])
    feedback = FitCapacityFeedback(enabled=True, fit_end=config['fit_end'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['epochs'], eta_min=1e-05)
    pmax = torch.as_tensor(data.params['Pmax'], dtype=torch.float64, device=device)
    pmin = torch.as_tensor(data.params['Pmin'], dtype=torch.float64, device=device)
    manifest = dict(system=system, seed=seed, condition=condition, config=config, source_hashes=source_hashes(), dataset_hashes=data.hashes, encoder=encoder.as_dict(), teacher_path=str(teacher_path), teacher_sha256=digest(teacher_path), initial_model_sha256=init_hash, fit_days=data.days[fit].tolist(), validation_days=data.days[val].tolist(), holdout_values_parsed=False, raw_definition='direct structured-head sigmoid >= 0.5; no repair', selection='top3 lexicographic validation necessary bad days, BCE, epoch; later full raw dispatch selection', tolerance_mw=1e-06, ntk_scope='true smooth residuals only; STE outside NTK', power_supervision_source=power_source, power_supervision='label-U conditional power; online and adjustable mask; Pmax-normalized MSE', ntk_task_reference='unchanged original BCE+KD only; excludes power supervision', torch_version=str(torch.__version__), device=str(device))
    write_json(destination / 'run_manifest.json', manifest)
    pd.DataFrame(label_rows).to_csv(destination / 'fit_label_audit.csv', index=False)
    batch_size = config['batch_size']
    rng = np.random.default_rng(seed)
    top = []
    (destination / 'checkpoints').mkdir()
    logs, weight_rows = ([], [])
    order_hash = hashlib.sha256()
    started = time.perf_counter()
    for epoch in range(config['epochs']):
        if epoch % config['feedback_every'] == 0:
            fit_prob, _ = predict(model, x, data, fit)
            fit_rows = audit_rows(data, fit, fit_prob)
            feedback.update(data.days[fit], {'reserve_day_violations': torch.tensor([r['ReserveShortageHours'] > 0 for r in fit_rows]), 'overgen_day_violations': torch.tensor([r['MinimumOvergenerationHours'] > 0 for r in fit_rows])})
        model.train()
        scale = max(0.0, min(1.0, (epoch - config['warmup'] + 1) / config['ramp']))
        order = rng.permutation(len(fit))
        order_hash.update(np.asarray([epoch, *order], dtype='<i8').tobytes())
        batches = list(np.array_split(order, max(1, math.ceil(len(order) / batch_size))))
        sums = dict(loss=0.0, task_loss=0.0, smooth_weighted=0.0, capacity_weighted=0.0, hard_reserve=0.0, hard_overgen=0.0, switch_ce=0.0, power_loss=0.0, power_weighted=0.0)
        for local in batches:
            idx = fit[local]
            optimizer.zero_grad(set_to_none=True)
            details = model.forward_details(x[idx], data.initial_for(idx))
            logits, dispatch = (details['logits'], details['dispatch'])
            task = task_residual(logits, y[local], teacher_logits[local])
            probability = logits.sigmoid().reshape(-1, data.generators, 24)
            residuals = physics(probability, dispatch.sigmoid().reshape_as(probability), loads[local], initial=data.initial_for(idx)) if scale else {}
            weights = balance.compute(task, residuals, model.backbone.parameters()) if residuals else {}
            smooth = sum((weights[k] * r.square().sum() for k, r in residuals.items()))
            cap, _ = hard_capacity_losses(probability, data.loads[idx], pmin, pmax, reserve=data.reserve, guard_ratio=config['guard_ratio'])
            ce = F.cross_entropy(details['switch_logits'].reshape(-1, 25), target[local].flatten())
            hard = feedback.gains['reserve'] * cap['reserve'] + feedback.gains['overgen'] * cap['overgen']
            task_loss = task.square().sum()
            smooth_weighted, capacity_weighted = physical_objectives(smooth, hard, config, scale)
            power_loss, _ = conditional_power_loss(dispatch.sigmoid().reshape_as(probability), y[local].reshape_as(probability), power_target[local], pmin, pmax)
            power_weighted = config['power_loss_weight'] * power_loss
            base_loss = task_loss + config['switch_ce_weight'] * ce + smooth_weighted + capacity_weighted
            loss = add_power_loss(base_loss, power_loss, config['power_loss_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite objective, epoch {epoch + 1}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            for key, value in dict(loss=loss, task_loss=task_loss, smooth_weighted=smooth_weighted, capacity_weighted=capacity_weighted, hard_reserve=cap['reserve'], hard_overgen=cap['overgen'], switch_ce=ce, power_loss=power_loss, power_weighted=power_weighted).items():
                sums[key] += float(value.detach() if torch.is_tensor(value) else value) * len(local) / len(fit)
            if residuals and (balance.step - 1) % config['ntk_update_every'] == 0:
                weight_rows.extend((dict(r, epoch=epoch + 1) for r in balance.last_records))
        scheduler.step()
        val_prob, _ = predict(model, x, data, val)
        rows = audit_rows(data, val, val_prob)
        m = metrics(data, val, val_prob, rows)
        row = dict(epoch=epoch + 1, **sums, **m, last_fit_scan_bad_days=sum((not r['CommitmentChecksPassed'] for r in fit_rows)), last_fit_scan_epoch=epoch - epoch % config['feedback_every'] + 1, reserve_gain=feedback.gains['reserve'], overgen_gain=feedback.gains['overgen'])
        logs.append(row)
        score = (int(m['raw_bad_days']), float(m['BCE']), epoch + 1)
        top, admitted, evicted = shortlist_after(top, score, 3)
        if admitted:
            checkpoint_path = destination / 'checkpoints' / f'epoch_{epoch + 1:03d}.pt'
            torch.save(dict(model_state=model.state_dict(), config=config, epoch=epoch + 1, encoder=encoder.as_dict(), system=system, seed=seed, condition=condition, source_hashes=manifest['source_hashes'], teacher_sha256=manifest['teacher_sha256'], dataset_hashes=data.hashes, validation=m), checkpoint_path)
            if evicted is not None:
                (destination / 'checkpoints' / f'epoch_{evicted[2]:03d}.pt').unlink()
            write_json(destination / 'screening_progress.json', dict(top3=top, latest_epoch=epoch + 1))
        pd.DataFrame([row]).to_csv(destination / 'training.csv', mode='a', header=epoch == 0, index=False)
        if epoch % 10 == 0 or epoch + 1 == config['epochs']:
            print(f"{system} {condition} epoch {epoch + 1}/{config['epochs']}: val {m['raw_bad_days']}/{len(val)} bad; BCE={m['BCE']:.5f}; shortlist_best={top[0]}", flush=True)
    pd.DataFrame(weight_rows).to_csv(destination / 'ntk_trace_weights.csv', index=False)
    write_json(destination / 'pairing_provenance.json', dict(initial_model_sha256=init_hash, teacher_sha256=manifest['teacher_sha256'], data_order_sha256=order_hash.hexdigest(), completed_epochs=config['epochs'], selection=manifest['selection']))
    records = []
    for rank, score in enumerate(top, 1):
        epoch = score[2]
        checkpoint_path = destination / 'checkpoints' / f'epoch_{epoch:03d}.pt'
        selected = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(selected['model_state'])
        prob, alpha = predict(model, x, data, val)
        rows = audit_rows(data, val, prob)
        result = metrics(data, val, prob, rows)
        assert int(result['raw_bad_days']) == score[0]
        assert abs(result['BCE'] - score[1]) < 1e-12
        folder = destination / 'candidates' / f'epoch_{epoch:03d}'
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(folder / 'raw_audit_by_day.csv', index=False)
        export_predictions(prob, data.days[val], folder / 'predictions/probabilities.csv')
        export_predictions((prob >= 0.5).astype(np.int8), data.days[val], folder / 'predictions/raw.csv')
        export_predictions(alpha, data.days[val], folder / 'predictions/dispatch_fraction.csv')
        record = dict(System=system, Seed=seed, Condition=condition, CapacityScale=config['capacity_scale'], PowerLossWeight=config['power_loss_weight'], Architecture=config['architecture'], ScreeningRank=rank, Epoch=epoch, Metrics=result, RunPath=str(destination), CheckpointPath=str(checkpoint_path), CheckpointSHA256=digest(checkpoint_path), CandidatePath=str(folder), ManifestSHA256=digest(destination / 'run_manifest.json'), ProbabilityPath=str(folder / 'predictions/probabilities.csv'), ProbabilitySHA256=digest(folder / 'predictions/probabilities.csv'), RawPath=str(folder / 'predictions/raw.csv'), RawSHA256=digest(folder / 'predictions/raw.csv'), AlphaPath=str(folder / 'predictions/dispatch_fraction.csv'), AlphaSHA256=digest(folder / 'predictions/dispatch_fraction.csv'), AlphaDtype='float32', ProbabilityDtype='float32', EvaluatedDays=data.days[val].tolist(), FullRawDispatchEvaluated=False, IsFinalSelectedModel=False)
        write_json(folder / 'summary.json', record)
        records.append(record)
    assert len(records) == 3
    write_json(destination / 'shortlist_locked.json', dict(records=records, source_hashes=manifest['source_hashes'], selection=manifest['selection'], holdout_used=False, no_pruning=True))
    result = dict(system=system, seed=seed, condition=condition, completed_epochs=config['epochs'], shortlist_count=3, stage='screening_shortlist_not_full_dispatch_selection', holdout_used=False, screening_best=records[0]['Metrics'], training_seconds=time.perf_counter() - started)
    write_json(destination / 'summary.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result
''')
def main():
    import numpy as np
    import torch
    dmod = sys.modules['_ntkan_2383.data']
    lmod = sys.modules['_ntkan_2383.local_model']
    run = sys.modules['_ntkan_2383.runner']
    if MODE == 'train':
        if not TEACHER_CHECKPOINT or not Path(TEACHER_CHECKPOINT).is_file():
            raise FileNotFoundError('Set TEACHER_CHECKPOINT to your local frozen KAN teacher file.')
        sys.modules['_ntkan_2383.settings'].TEACHER_CHECKPOINT = TEACHER_CHECKPOINT
        run.TEACHER_CHECKPOINT = TEACHER_CHECKPOINT
        run.train_one(SYSTEM, SEED, 'ntk_feedback', RUN_TAG, CONFIG)
        return
    data = dmod.load_data(ROOT / 'data', SYSTEM)
    encoder = dmod.FeatureEncoder.fit([data], 234, 'load')
    model = lmod.LocalResidualStudent(24 + 4 * data.generators, CONFIG['hidden'], data.generators, 24, data.params)
    model.eval()
    if MODE == 'check':
        with torch.no_grad():
            output = model(torch.as_tensor(encoder.transform(data)[:1]), data.initial_for([0]))
        print(SYSTEM, data.states.shape, tuple(output[0].shape), tuple(output[1].shape))
    elif MODE == 'predict':
        if not MODEL_CHECKPOINT or not Path(MODEL_CHECKPOINT).is_file():
            raise FileNotFoundError('Set MODEL_CHECKPOINT to your local trained main model file.')
        cp = torch.load(MODEL_CHECKPOINT, map_location='cpu', weights_only=True)
        model.load_state_dict(cp['model_state'])
        encoder = dmod.FeatureEncoder.from_dict(cp['encoder'])
        probability, power = run.predict(model, torch.as_tensor(encoder.transform(data)), data, np.arange(292, 365), batch_size=1)
        target = ROOT / 'predictions'
        target.mkdir(exist_ok=True)
        export = sys.modules['_ntkan_2383.evaluation'].export_predictions
        export(probability, np.arange(293, 366), target / 'probability.csv')
        export((probability >= 0.5).astype(np.int8), np.arange(293, 366), target / 'raw.csv')
        export(power, np.arange(293, 366), target / 'power_fraction.csv')
    else:
        raise ValueError('MODE must be check, train, or predict')
if __name__ == '__main__':
    main()
