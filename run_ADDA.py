"""Train ADDA or regenerate its final paper outputs. Defaults: all 3 seeds, both splits."""
import argparse
from pathlib import Path
from config import RESULTS, PAPER_SEEDS, SPLIT_NAMES, PAIR_WEIGHT

WEIGHTS=(0.,.25,.5,.75,1.,1.5,2.)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    task=p.add_mutually_exclusive_group()
    task.add_argument('--check',action='store_true',help='Verify source and paper splits, structures and Morgan fingerprints.')
    task.add_argument('--prepare',action='store_true',help='Generate or reuse exact ESM-C 600M embeddings.')
    task.add_argument('--report-only',action='store_true')
    task.add_argument('--dry-run',action='store_true',help='Real forward/backward on one batch per requested split, no checkpoints.')
    p.add_argument('--seed',type=int,choices=PAPER_SEEDS)
    p.add_argument('--split',choices=(*SPLIT_NAMES,'both'),default='both')
    p.add_argument('--lambda-sweep',action='store_true',help='Optional supplementary ablation; 0.75 reuses the main run.')
    p.add_argument('--reuse-embeddings',type=Path)
    p.add_argument('--source-proteins',type=Path)
    p.add_argument('--no-symlinks',action='store_true')
    p.add_argument('--cpu',action='store_true',help='Debug only; default requires CUDA.')
    p.add_argument('--force',action='store_true',help='New timestamped run even if a completed run exists.')
    a=p.parse_args()
    from src.reproducibility import verify_release
    verify_release(structures=a.check)
    if a.check:return
    if a.prepare:
        from src.embeddings import prepare
        prepare(a);return
    from src.reporting import report_if_ready, lambda_report
    from src.runs import done
    seeds=(a.seed,) if a.seed is not None else PAPER_SEEDS
    names=SPLIT_NAMES if a.split=='both' else (a.split,)
    weights=WEIGHTS if a.lambda_sweep else (PAIR_WEIGHT,)
    if not a.report_only:
        from src.embeddings import validate
        validate()
        from src.adda_training import train
        from types import SimpleNamespace
        for lam in weights:
            for seed in seeds:
                for name in names:
                    if not a.dry_run and not a.force and done('ADDA',name,seed,lam):
                        print(f'Skip completed ADDA {name} seed={seed} lambda={lam:g}');continue
                    print(f'=== ADDA {name} seed={seed} lambda={lam:g} ===',flush=True)
                    train(SimpleNamespace(seed=seed,split=name,lam=lam,dry_run=a.dry_run,cpu=a.cpu))
        if a.dry_run:return
    out=RESULTS/'paper'/('all_seeds' if a.seed is None else f'seed_{a.seed}')
    report_if_ready(['ADDA'],seeds,out,required=a.report_only and not a.lambda_sweep)
    if a.lambda_sweep:
        missing=[(s,k,l) for s in SPLIT_NAMES for k in seeds for l in weights if not done('ADDA',s,k,l)]
        if missing:
            if a.report_only:raise FileNotFoundError(f'Incomplete lambda sweep: {missing}')
            print(f'Lambda report pending: {missing}')
        else:lambda_report(weights,seeds,out/'ablation')
    # Independent seed invocations can also produce the full report once all runs finish.
    if a.seed is not None and all(done('ADDA',s,k) for s in SPLIT_NAMES for k in PAPER_SEEDS):
        report_if_ready(['ADDA'],PAPER_SEEDS,RESULTS/'paper'/'all_seeds')

if __name__=='__main__':main()
