"""Load only fit-day MW targets; this reader never parses validation/final P."""
import numpy as np
import pandas as pd
from data import digest


def load_fit_power(data,fit_indices):
    indices=np.asarray(fit_indices,dtype=np.int64)
    days=data.days[indices]
    if days.tolist()!=list(range(1,235)):
        raise ValueError('Power supervision accepts exactly fitting days1..234')
    path=data.directory/'power.csv';columns=[f'Day{d}' for d in days]
    frame=pd.read_csv(path,usecols=columns)[columns]
    if frame.shape!=(data.generators*24,234):raise ValueError('Fit power layout differs')
    power=frame.to_numpy(np.float64).T.reshape(234,24,data.generators).transpose(0,2,1).copy()
    truth=data.states[indices];lo=data.params['Pmin'][None,:,None];hi=data.params['Pmax'][None,:,None]
    if not np.isfinite(power).all() or np.any(power<lo*truth-1e-4) or np.any(power>hi*truth+1e-4):
        raise ValueError('Fit power labels violate committed output bounds')
    if np.max(np.abs(power.sum(1)-data.loads[indices]))>1e-4:
        raise ValueError('Fit power labels and loads do not balance')
    fingerprint=digest(path)
    if fingerprint!=data.hashes['power.csv']:raise ValueError('Frozen power identity changed')
    return power,dict(path=str(path),sha256=fingerprint,ParsedDays=days.tolist(),Units='MW',
        TensorOrder='day,generator,hour; sourceCSV rows generator-fast/hour-major',
        Normalization='max(Pmax,1MW), known generator constant; no fitted target statistics',
        ValidationPowerRead=False,FinalPowerRead=False)
