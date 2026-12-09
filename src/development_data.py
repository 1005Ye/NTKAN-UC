"""Development-only parser: never load day293..365 values into arrays.

Whole-file SHA256 is retained solely to identify the frozen teacher's dataset.
It is not a statistic or model input. All parsed daily values stop at day292.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import UCDataset, INITIAL_KEYS, _validate_initial, digest


def load_development_data(directory, system):
    directory = Path(directory)
    gen = pd.read_csv(directory/'gen.csv')
    price = pd.read_csv(directory/'price.csv')
    mapping = ({'Pmin':'MinProd','Pmax':'MaxProd','RampUp':'RampUp',
        'RampDown':'RampDw','min_up':'MinTU','min_down':'MinTD'} if str(system)=='118' else
        {'Pmin':'pmin','Pmax':'pmax','RampUp':'rup','RampDown':'rdown','min_up':'tgon','min_down':'tgoff'})
    if str(system)=='118' and 'RampDw' not in gen:
        mapping['RampDown']='RampDown'
    params = {key:gen[col].to_numpy(np.float64) for key,col in mapping.items()}
    for key in ('min_up','min_down'):
        params[key]=np.maximum(1,np.rint(params[key])).astype(np.int64)
    for key,aliases,ramp in [('StartRamp',('StartRamp','StartUpRamp'),'RampUp'),
            ('ShutRamp',('ShutRamp','ShutDownRamp'),'RampDown')]:
        found=next((c for c in aliases if c in gen),None)
        params[key]=gen[found].to_numpy(np.float64) if found else np.maximum(params['Pmin'],params[ramp])
    params['cost_b']=price['b'].to_numpy(np.float64)
    static=pd.read_csv(directory/'initial_conditions.csv')
    for key in INITIAL_KEYS:
        params[key]=static[key].to_numpy(np.float64)
    _validate_initial({k:params[k] for k in INITIAL_KEYS},params['Pmin'],params['Pmax'],'static initial')
    generators=len(gen)
    days=np.arange(1,293)
    columns=[f'Day{i}' for i in days]
    loads=pd.read_csv(directory/'total_load_24.csv',usecols=columns)[columns].to_numpy(np.float64).T.copy()
    state=pd.read_csv(directory/'state.csv',usecols=columns)[columns].to_numpy(np.float32)
    if state.shape!=(generators*24,292) or loads.shape!=(292,24):
        raise ValueError('Development matrix dimensions do not match day1..292')
    states=state.T.reshape(292,24,generators).transpose(0,2,1).copy()
    frame=pd.read_csv(directory/'initial_conditions_by_day.csv',nrows=292*generators)
    frame=frame.sort_values(['Day','Generator'])
    expected=np.asarray([(d,g) for d in days for g in range(1,generators+1)])
    if not np.array_equal(frame[['Day','Generator']].to_numpy(),expected):
        raise ValueError('Initial-state rows must cover day1..292 in chronological export order')
    initial={key:frame[key].to_numpy(np.float64).reshape(292,generators) for key in INITIAL_KEYS}
    _validate_initial(initial,params['Pmin'],params['Pmax'],'development daily initial')
    if not np.isfinite(loads).all() or not np.isin(states,(0,1)).all():
        raise ValueError('Invalid development loads/states')
    if len(price)!=generators or np.any(params['Pmax']<params['Pmin']):
        raise ValueError('Generator parameter mismatch')
    config=json.loads((directory/'label_config.json').read_text())
    reserve=float(config['options']['reserve_margin'])
    if (directory/'reserve_profile.csv').exists() or (directory/'scenario_meta.json').exists():
        raise ValueError('This frozen-development parser expects the audited constant-reserve datasets')
    hashes={p.name:digest(p) for p in sorted(directory.glob('*.csv'))}
    hashes['label_config.json']=digest(directory/'label_config.json')
    return UCDataset(directory,str(system),loads,states,days,params,reserve,hashes,initial,'daily_observed_v1')
