"""Click Run: retrain the final student recipe using bundled frozen KAN teachers."""
from release_utils import ROOT,selected
from runner import train_one
SYSTEMS=['118','2383']
CONDITIONS=['fixed','ntk_feedback']
SEED=2026
RUN_TAG='reproduction_seed2026'
def main():
    for system in SYSTEMS:
        config=dict(selected(system)['Config']);config['batch_size']=8
        for condition in CONDITIONS:train_one(system,SEED,condition,RUN_TAG,config)
    print('Training complete. This produces validation Top3 candidates, not new final selected models.')
if __name__=='__main__':main()
