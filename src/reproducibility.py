"""Check the immutable supplied data and exact source/paper split membership."""
import hashlib
import json
from config import DATA, ROOT, PARTITIONS, SPLIT_NAMES

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def manifest():
    return json.loads((DATA/'release_manifest.json').read_text(encoding='utf-8'))

def verify_files():
    for name, expected in manifest()['sha256'].items():
        p=ROOT/name
        if not p.is_file() or sha(p)!=expected:
            raise ValueError(f'Final release file missing or modified: {p}')
    
def check_reference_data(split, counts):
    expected=manifest()['paper_counts'][split]
    if list(counts)!=expected:
        raise ValueError(f'{split}: {counts} != {expected}')
    print(f'{split}: train/val/test pairs {list(counts)} (verified)',flush=True)

def fingerprints(split):
    m=manifest()['sha256']
    keys=[f'data/processed/{n}.csv' for n in ('affinities','drugs','proteins','enantiomer_pairs')]
    keys += [f'data/splits/{split}.json', f'data/splits/paper/{split}.json']
    return {k: m[k] for k in keys}

def verify_release(verbose=True, structures=False):
    import numpy as np
    import pandas as pd
    from src.dataset import AffinityData
    from src.splits import resolve_split, source_split
    verify_files()
    data=AffinityData()
    m=manifest()
    found=dict(measurements=len(data.raw),interactions=len(data.affinities),pairs=len(data.pairs),drugs=len(data.smiles),proteins=len(data.sequences))
    if found!=m['counts']:
        raise ValueError(f'Data counts: {found} != {m["counts"]}')
    keys=['pair_id','protein_id','drug_id_x','drug_id_Px']
    declared=pd.read_csv(DATA/'processed/enantiomer_pairs.csv')[keys].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(declared,data.pairs[keys].sort_values(keys).reset_index(drop=True))
    for split in SPLIT_NAMES:
        source=source_split(data,split)
        parts=resolve_split(data,split)
        got=[len(source[p])//2 for p in PARTITIONS]
        if got!=m['source_counts'][split]:raise ValueError(f'{split} source counts {got}')
        check_reference_data(split,[len(parts[p])//2 for p in PARTITIONS])
        if verbose: print(f'  source: {got} (all rows accounted for)')
    # The audit's labels correspond to the float32 values used in training.
    rows=data.rows(np.arange(len(data.affinities)))
    i,j=np.asarray(rows.pair_row_indices).T
    y=rows.y.astype(np.float64)
    delta=abs(y[i]-y[j])
    dist=[int((delta==0).sum()),int(((delta>0)&(delta<1)).sum()),int((delta>=1).sum())]
    if dist!=[241,5080,1947]:
        raise ValueError(f'Float32 label group counts changed: {dist}')
    if structures:
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdFingerprintGenerator
        gen=rdFingerprintGenerator.GetMorganGenerator(radius=3,fpSize=2048,includeChirality=True)
        fps={}
        for key,smiles in data.smiles.items():
            mol=Chem.MolFromSmiles(smiles)
            if mol is None:raise ValueError(f'Invalid molecule: {key}')
            fps[key]=gen.GetFingerprint(mol)
        expected={'warm':[44,2,1],'cold_protein':[30,4,4]}
        for name in SPLIT_NAMES:
            clashes=[]
            for part in resolve_split(data,name).values():
                r=data.rows(part)
                clashes.append(sum(fps[r.drug_ids[a]]==fps[r.drug_ids[b]] for a,b in r.pair_row_indices))
            if clashes!=expected[name]: raise ValueError(f'{name} fingerprint collisions: {clashes} != {expected[name]} (RDKit {rdBase.rdkitVersion})')
            print(f'{name} identical Morgan r3 pairs: {clashes}')
    if verbose: print(f'Data: {found}; delta category counts: {dist}; PASS',flush=True)
    return data
