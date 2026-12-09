"""Click Run after dispatch; use only actually completed daily rows."""
from release_utils import ROOT
import json,pandas as pd
RUN_TAG='frozen_seed2026'
def main():
    records=[]
    for system in ['118','2383']:
        file=ROOT/f'runs/{RUN_TAG}/dispatch/{system}/by_day.csv'
        if not file.exists():raise FileNotFoundError(f'Run MATLAB dispatch first: {file}')
        d=pd.read_csv(file);assert d.Day.tolist()==list(range(293,366))
        raw=int(d.RawStrictFeasible.sum());final=int(d.FinalStrictFeasible.sum());cold=float(d.ColdCost.sum())
        cost=float(d.FinalCost.sum()) if final==73 else None
        records.append(dict(System=system,Days=73,RawFeasibleDays=raw,RawViolationRatePct=(73-raw)/73*100,FinalFeasibleDays=final,FinalFeasibilityPct=final/73*100,ColdTotalCost=cold,MethodTotalCost=cost,CostDifference=None if cost is None else cost-cold,CostDifferencePct=None if cost is None else (cost/cold-1)*100))
    out=ROOT/f'runs/{RUN_TAG}/summary.csv';pd.DataFrame(records).to_csv(out,index=False);print(pd.DataFrame(records).to_string(index=False))
if __name__=='__main__':main()
