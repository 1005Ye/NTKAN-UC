"""Click Run: export the bundled frozen student predictions and v2 trajectories."""
from release_utils import ROOT,selected,sha
from types import SimpleNamespace
import json,time
import numpy as np,pandas as pd,torch
from scipy.io import savemat
from data import load_data,FeatureEncoder
from local_model import LocalResidualStudent
from repair import repair_schedule,audit_commitment
from reachability import audit_reachability
from evaluation import binary_metrics,raw_probability_bce,export_predictions
SYSTEMS=['118','2383']
DAYS=list(range(293,366))
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
RUN_TAG='frozen_seed2026'
def main():
    torch.set_num_threads(4);torch.manual_seed(2026);np.random.seed(2026)
    for system in SYSTEMS:
        meta=selected(system);path=ROOT/meta['Checkpoint'];assert sha(path)==meta['CheckpointSHA256']
        cp=torch.load(path,map_location='cpu',weights_only=True);d=load_data(ROOT/f'datasets/{system}/labels',system)
        assert cp['dataset_hashes']==d.hashes
        enc=FeatureEncoder.from_dict(cp['encoder']);net=LocalResidualStudent(24+4*d.generators,256,d.generators,24,d.params).to(DEVICE)
        net.load_state_dict(cp['model_state']);net.eval();prob=[];raws=[];repaired=[];alphas=[]
        out=ROOT/f'runs/{RUN_TAG}/predictions/{system}';out.mkdir(parents=True,exist_ok=True)
        for day in DAYS:
            i=day-1;init=d.initial_for([i]);view=SimpleNamespace(loads=d.loads[i:i+1],params=d.params,reserve=d.reserve,initial=init)
            with torch.inference_mode():logits,power=net(torch.as_tensor(enc.transform(view),device=DEVICE),init)
            q=logits.sigmoid().reshape(d.generators,24).cpu().numpy();alpha=power.sigmoid().reshape(d.generators,24).cpu().numpy();raw=(q>=.5).astype(np.float64)
            iv={k:v[0] for k,v in init.items()};clipped=np.clip(q.astype(float),1e-12,1-1e-12)
            v2,info=repair_schedule(raw,d.loads[i],d.params,reserve_margin=1.05,max_switches=1,max_iterations=None,tolerance=1e-6,check_reachability=True,
                initial_status=iv['initial_status'],initial_up=iv['initial_up_time'],initial_down=iv['initial_down_time'],initial_power=iv['initial_power'],logits=np.log(clipped)-np.log1p(-clipped))
            a=audit_commitment(v2,d.loads[i],d.params,reserve_margin=1.05,max_switches=1,tolerance=1e-6,initial_status=iv['initial_status'],initial_up=iv['initial_up_time'],initial_down=iv['initial_down_time'])
            b=audit_reachability(v2,d.loads[i],d.params,initial_status=iv['initial_status'],initial_power=iv['initial_power'],tolerance=1e-6)
            savemat(out/f'day_{day:03d}.mat',dict(System=system,Day=day,q=q,alpha=alpha,input_raw=raw,input_v2=np.asarray(v2,float),v2_passed=bool(a['CommitmentChecksPassed'] and b['ReachabilityPassed']),demand=d.loads[i],**iv))
            prob.append(q);alphas.append(alpha);raws.append(raw);repaired.append(v2)
        for name,values in [('probability',prob),('alpha',alphas),('raw',raws),('v2',repaired)]:export_predictions(np.stack(values),np.array(DAYS),out/f'{name}.csv')
        truth=d.states[np.array(DAYS)-1];m=binary_metrics(truth,np.stack(raws));m={k:m[k] for k in ['Accuracy','Precision','Recall','F1']};m['BCE']=raw_probability_bce(truth,np.stack(prob))
        (out/'classification.json').write_text(json.dumps(dict(System=system,Epoch=cp['epoch'],Days=DAYS,Metrics=m,FullDispatchAudited=False),indent=2));print(system,m)
if __name__=='__main__':main()
