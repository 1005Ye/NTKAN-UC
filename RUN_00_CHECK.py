"""Click Run: validate bundled datasets/checkpoints and unpack exact PTDF CSVs."""
from release_utils import ROOT,prepare_network,sha,selected
import json,numpy as np,pandas as pd,torch
from data import load_data,FeatureEncoder
from local_model import LocalResidualStudent
def main():
    prepare_network();reports=[]
    identity=json.loads((ROOT/'provenance/dataset_identity.json').read_text())
    for system,g in [('118',54),('2383',327)]:
        for name,h in identity[system]['Files'].items():assert sha(ROOT/f'datasets/{system}/labels/{name}')==h
        model=selected(system);path=ROOT/model['Checkpoint'];assert sha(path)==model['CheckpointSHA256']
        d=load_data(ROOT/f'datasets/{system}/labels',system)
        assert d.states.shape==(365,g,24) and d.loads.shape==(365,24)
        assert d.initial_policy=='daily_observed_v1' and d.reserve==1.05
        cp=torch.load(path,map_location='cpu',weights_only=True);assert cp['dataset_hashes']==d.hashes
        enc=FeatureEncoder.from_dict(cp['encoder']);assert enc.as_dict()==FeatureEncoder.fit([d],234,'load').as_dict()
        net=LocalResidualStudent(24+4*g,256,g,24,d.params);net.load_state_dict(cp['model_state']);net.eval()
        with torch.inference_mode():u,p=net(torch.as_tensor(enc.transform(d)[:1]),d.initial_for([0]))
        assert u.shape==p.shape==(1,g*24) and torch.isfinite(u).all() and torch.isfinite(p).all()
        reports.append(dict(System=system,Epoch=cp['epoch'],Days=365,Generators=g,DatasetIdentityPassed=True,ForwardPassed=True))
    out=ROOT/'runs/check';out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(reports,indent=2))
    print(json.dumps(reports,indent=2))
if __name__=='__main__':main()
