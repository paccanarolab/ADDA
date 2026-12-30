"""Prepare/reuse the exact per-residue ESM-C 600M inputs for ADDA."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from config import EMBEDDINGS, PROCESSED, PROTEIN_EMB_DIM, MAX_PROTEIN_LENGTH

def sequences():
    p=pd.read_csv(PROCESSED/'proteins.csv')
    return {int(k):str(v) for k,v in zip(p.protein_id,p.protein_sequence)}

def identity():
    return {"encoder":"esmc_600m","dimension":PROTEIN_EMB_DIM,"residue_only":True,
            "sequence_sha256":{str(k):hashlib.sha256(s.encode()).hexdigest() for k,s in sequences().items()}}

def valid(path,seq):
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    if a.shape!=(len(seq),PROTEIN_EMB_DIM) or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError(f'Bad ESM-C embedding {path}: {a.shape}, {a.dtype}')

def validate():
    path=EMBEDDINGS/'manifest.json'
    if not path.is_file() or json.loads(path.read_text())!=identity():
        raise ValueError("ESM-C cache missing or unverified; run --prepare (or --prepare --reuse-embeddings ... --source-proteins ...).")
    for key,seq in sequences().items():
        p=EMBEDDINGS/f'{key}.npy'
        if not p.is_file():raise FileNotFoundError(f'Missing {p}; run --prepare')
        valid(p,seq)
    print(f'ESM-C cache verified for {len(sequences())} sequences.',flush=True)

def prepare(args):
    from src.reproducibility import verify_files
    verify_files()
    EMBEDDINGS.mkdir(parents=True,exist_ok=True)
    m=EMBEDDINGS/'manifest.json'
    if m.exists():
        if json.loads(m.read_text())!=identity():raise ValueError('Cache belongs to another sequence set. Archive it, then rerun.')
    elif any(EMBEDDINGS.glob('*.npy')):
        raise ValueError('Untracked local .npy files. Move them to a separate folder, then use --reuse-embeddings with their source proteins.csv.')
    else:
        m.write_text(json.dumps(identity(),indent=2))
    current=sequences()
    if args.reuse_embeddings:
        if not args.source_proteins:raise ValueError('--source-proteins is required when reusing embeddings.')
        old=pd.read_csv(args.source_proteins)
        if not old.protein_id.is_unique:raise ValueError('Duplicate source protein IDs.')
        source=dict(zip(old.protein_id,old.protein_sequence))
        n=0
        for key,seq in current.items():
            src=args.reuse_embeddings/f'{key}.npy'; dst=EMBEDDINGS/f'{key}.npy'
            if dst.exists() or not src.exists() or source.get(key)!=seq:continue
            valid(src,seq); shutil.copyfile(src,dst);n+=1
        print(f'Reused {n} trusted ESM-C embeddings with exact protein ID and sequence matches.')
    missing=[]
    for key,seq in current.items():
        p=EMBEDDINGS/f'{key}.npy'
        if p.exists():valid(p,seq)
        else:missing.append((key,seq))
    if not missing:
        validate();return
    import torch
    from tqdm import tqdm
    if args.no_symlinks:
        import huggingface_hub.file_download as hf_download
        if not hasattr(hf_download,'are_symlinks_supported'):
            raise RuntimeError('Enable Windows Developer Mode or use compatible huggingface_hub.')
        hf_download.are_symlinks_supported=lambda *a,**k:False
    from esm.models.esmc import ESMC
    if not torch.cuda.is_available() and not args.cpu:raise RuntimeError('CUDA unavailable in ESM-C environment')
    device='cpu' if args.cpu else 'cuda:0'
    model=ESMC.from_pretrained('esmc_600m').to(device).eval()
    if not all(0<len(s)<=MAX_PROTEIN_LENGTH for _,s in missing):raise ValueError('Invalid sequence length')
    with torch.no_grad():
        for start in tqdm(range(0,len(missing),4),desc='ESM-C 600M'):
            chunk=missing[start:start+4]
            seqs=[s for _,s in chunk]
            out=model(model._tokenize(seqs).to(device)).embeddings
            for i,(key,seq) in enumerate(chunk):
                a=out[i,1:len(seq)+1].float().cpu().numpy()
                tmp=EMBEDDINGS/f'{key}.tmp.npy'
                np.save(tmp,a);valid(tmp,seq);tmp.replace(EMBEDDINGS/f'{key}.npy')
    validate()
