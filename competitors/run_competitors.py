"""Run GraphDTA, AttentionDTA and TSEDTA; report the matched four-model benchmark."""
# Support python competitors/run_competitors.py from root AND running inside competitors/.
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import argparse
import json
import os
import subprocess
from types import SimpleNamespace
from config import COMPETITORS, COMPETITOR_RESULTS, PAPER_SEEDS, SPLIT_NAMES
from src.reproducibility import verify_release

def get_tsedta_name():
    manifest=COMPETITORS/'embeddings'/'TSEDTA'/'manifest.json'
    if not manifest.exists():return 'TSEDTA_encoder_adapter'
    meta=json.loads(manifest.read_text())
    return 'TSEDTA' if meta['encoder_mode']=='upstream_return_hidden' else 'TSEDTA_encoder_adapter'

def check():
    from competitors.source_integrity import verify_attentiondta,verify_tsedta
    verify_attentiondta(COMPETITORS/'AttentionDTA_TCBB')
    verify_tsedta(COMPETITORS/'TSEDTA')
    print('Both archived competitor sources verified.')

def tsedta(a):
    # Distinct fair-esm environment, never import ESM-C here.
    from competitors import _tsedta as impl
    upstream=COMPETITORS/'TSEDTA'
    data,parts=impl.protocol()
    tok,drugs,proteins,dt,pt=impl.inputs(data,parts,upstream)
    a.allow_paper_encoder=True  # exactly the disclosed adapter used in existing paper runs
    if a.prepare:
        impl.prepare(a,upstream,data,parts,tok,drugs,proteins,dt,pt);return
    if a.dry_run:
        impl.train(a,upstream,data,parts,tok,drugs,proteins,dt,pt);return
    # Prepare automatically if the current cache is not complete. Existing manifest
    # mismatches are rejected; never accept legacy split-specific embeddings silently.
    cache=impl.CACHE
    if not (cache/'manifest.json').is_file() or not (cache/'drug_ST.pt').is_file() or any(
        not (cache/'targets_ESM'/f'{k}.pt').is_file() for k in proteins):
        impl.prepare(a,upstream,data,parts,tok,drugs,proteins,dt,pt)
    impl.train(a,upstream,data,parts,tok,drugs,proteins,dt,pt)

def subprocess_tsedta(a):
    cmd=[str(Path(a.tsedta_python).resolve()),'-u',str(Path(__file__).resolve()),'--model','TSEDTA','--split',a.split,
         '--st-dir',str(a.st_dir.resolve())]
    if a.seed is not None:cmd+=['--seed',str(a.seed)]
    if a.vocab:cmd+=['--vocab',str(a.vocab.resolve())]
    if a.weights:cmd+=['--weights',str(a.weights.resolve())]
    for key in ('prepare','dry_run','cpu','force'):
        if getattr(a,key):cmd+=['--'+key.replace('_','-')]
    print('Launching TSEDTA in its separate environment.',flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)

def other_train(a,model):
    from src.runs import done
    seeds=(a.seed,) if a.seed is not None else PAPER_SEEDS
    names=SPLIT_NAMES if a.split=='both' else (a.split,)
    for seed in seeds:
        for split in names:
            if not a.dry_run and not a.force and done(model,split,seed):
                print(f'Skip completed {model} {split} seed={seed}');continue
            print(f'=== {model} {split} seed={seed} ===',flush=True)
            job=SimpleNamespace(seed=seed,split=split,dry_run=a.dry_run,cpu=a.cpu)
            if model=='GraphDTA':
                from competitors._graphdta import train
                train(job)
            else:
                if a.cpu:raise ValueError('Archived AttentionDTA source requires CUDA.')
                from competitors._attentiondta import train
                vars(job).update(upstream=COMPETITORS/'AttentionDTA_TCBB',epochs=200,patience=15,
                    batch_size=128,lr=5e-5,weight_decay=1e-4,workers=0,smiles_length=132,protein_length=1200)
                train(job)

def report(a,required=False):
    from src.reporting import report_if_ready
    from src.runs import done
    seeds=(a.seed,) if a.seed is not None else PAPER_SEEDS
    tag='all_seeds' if a.seed is None else f'seed_{a.seed}'
    tname=get_tsedta_name()
    comp={'all':['GraphDTA','AttentionDTA',tname],'GraphDTA':['GraphDTA'],
          'AttentionDTA':['AttentionDTA'],'TSEDTA':[tname]}[a.model]
    for model in comp:
        report_if_ready([model],seeds,COMPETITOR_RESULTS/model/'paper'/tag,required=required and a.model!='all')
    # The canonical comparison is generated only if all four models completed the same cohorts.
    models=['GraphDTA','AttentionDTA',tname,'ADDA']
    report_if_ready(models,seeds,COMPETITOR_RESULTS/'paper'/tag,required=required and a.model=='all')
    if a.seed is not None and all(done(m,s,k) for m in models for s in SPLIT_NAMES for k in PAPER_SEEDS):
        report_if_ready(models,PAPER_SEEDS,COMPETITOR_RESULTS/'paper'/'all_seeds')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    task=p.add_mutually_exclusive_group()
    task.add_argument('--check',action='store_true')
    task.add_argument('--prepare',action='store_true',help='Prepare TSEDTA embedding cache only.')
    task.add_argument('--report-only',action='store_true')
    task.add_argument('--dry-run',action='store_true')
    p.add_argument('--model',choices=('all','GraphDTA','AttentionDTA','TSEDTA'),default='all')
    p.add_argument('--seed',type=int,choices=PAPER_SEEDS)
    p.add_argument('--split',choices=(*SPLIT_NAMES,'both'),default='both')
    p.add_argument('--tsedta-python',type=Path,help='Path to the existing separate fair-esm Python executable.')
    p.add_argument('--st-dir',type=Path,default=COMPETITORS/'TSEDTA'/'honda'/'smiles_transformer')
    p.add_argument('--vocab',type=Path);p.add_argument('--weights',type=Path)
    p.add_argument('--cpu',action='store_true',help='Debug only; AttentionDTA requires CUDA.')
    p.add_argument('--force',action='store_true')
    a=p.parse_args()
    verify_release(structures=False);check()
    if a.check:return
    if a.report_only:report(a,required=True);return
    if a.prepare:
        if a.model not in ('all','TSEDTA'):p.error('--prepare is only for TSEDTA')
        if a.tsedta_python:subprocess_tsedta(a)
        else:tsedta(a)
        return
    if a.model=='all' and not a.tsedta_python:
        p.error('For all competitors pass --tsedta-python <existing fair-esm python>, or run each competitor separately.')
    if a.model in ('all','GraphDTA'):other_train(a,'GraphDTA')
    if a.model in ('all','AttentionDTA'):other_train(a,'AttentionDTA')
    if a.model in ('all','TSEDTA'):
        if a.tsedta_python:subprocess_tsedta(a)
        else:tsedta(a)
    if not a.dry_run:report(a)

if __name__=='__main__':main()
