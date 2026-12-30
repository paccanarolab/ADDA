"""Run locations and completed-run discovery; incomplete runs are never reused."""
from datetime import datetime
import json
from config import RESULTS, COMPETITOR_RESULTS, PAIR_WEIGHT
from src.reproducibility import fingerprints

def model_root(model,lam=PAIR_WEIGHT):
    if model=="ADDA":
        return RESULTS/'runs' if lam==PAIR_WEIGHT else RESULTS/'ablation'/f'lambda_{lam:g}'
    return COMPETITOR_RESULTS/model

def run_root(model,seed,lam=PAIR_WEIGHT):
    return model_root(model,lam)/f'seed_{seed}'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')

def completed_path(model,split,seed,lam=PAIR_WEIGHT):
    base=model_root(model,lam)/f'seed_{seed}'
    candidates=sorted(base.glob(f'*/{split}/test_predictions.csv'),reverse=True)
    for p in candidates:
        folder=p.parent
        required=('metrics.json','config.json','checkpoint.pt','history.csv')
        if not all((folder/f).is_file() for f in required) or not (folder.parent/'summary.csv').is_file():
            continue
        meta=json.loads((folder/'config.json').read_text())
        if meta.get('data_hashes')!=fingerprints(split):
            raise ValueError(f'Completed run has mismatched data hashes: {folder}')
        return p
    raise FileNotFoundError(f'No completed {model} {split} seed {seed} lambda {lam:g}')

def done(model,split,seed,lam=PAIR_WEIGHT):
    try: completed_path(model,split,seed,lam)
    except FileNotFoundError: return False
    return True
