"""Generate and validate the shared warm and cold-protein splits."""
import json

import numpy as np

from config import PARTITIONS, SPLITS


def source_split(data, name):
    path = SPLITS / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; generate the dataset and splits with prepare_data.py.")
    spec = json.loads(path.read_text())
    if name == "cold_protein":
        protein_sets = [set(spec[part]) for part in PARTITIONS]
        if sum(map(len, protein_sets)) != len(set.union(*protein_sets)):
            raise ValueError("Protein leakage across cold-protein partitions.")
        indices = {part: np.flatnonzero(data.affinities.protein_id.isin(spec[part]))
                   for part in PARTITIONS}
    else:
        indices = {part: np.asarray(spec[part], dtype=int) for part in PARTITIONS}
    all_rows = np.concatenate(list(indices.values()))
    if not np.array_equal(np.sort(all_rows), np.arange(len(data.affinities))):
        raise ValueError("Split has overlap, missing rows or invalid indices.")
    for part, rows in indices.items():
        if not len(rows):
            raise ValueError(f"Empty {name}/{part}.")
        data.rows(rows)  # Check pair completeness.
    return indices


def generate_split(data, name, seed):
    rng = np.random.default_rng(seed)
    df = data.affinities
    if name == "cold_protein":
        groups = df.protein_id
    else:
        from rdkit import Chem
        flat = {i: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False)
                for i, s in data.smiles.items()}
        import pandas as pd
        groups = pd.Series(list(zip(df.drug_id.map(flat), df.protein_id)))
    keys = groups.unique()
    rng.shuffle(keys)
    n_train, n_val = round(0.7 * len(keys)), round(0.1 * len(keys))
    parts = np.split(keys, [n_train, n_train + n_val])
    spec = {"type": name, "seed": seed}
    for part, values in zip(PARTITIONS, parts):
        spec[part] = (values.tolist() if name == "cold_protein"
                      else np.flatnonzero(groups.isin(set(values))).tolist())
    path = SPLITS / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(spec, indent=2))
    source_split(data, name)

def paper_indices(data, name):
    """Keep the source training set. Filter complete validation and test pairs by training IDs."""
    if name not in ("warm", "cold_protein"):
        raise ValueError(name)
    original = source_split(data, name)
    def observations(indices):
        rows = data.rows(indices)
        drugs, targets = rows.drug_ids, rows.prot_ids
        for a, b in rows.pair_row_indices:
            yield (int(drugs[a]), int(drugs[b])), int(targets[a]), (indices[a], indices[b])

    train = list(observations(original["train"]))
    known = {pair for pair, _, _ in train}
    proteins = {target for _, target, _ in train}
    used = {(pair, target) for pair, target, _ in train}
    if len(used) != len(train):
        raise ValueError("Duplicate training observation")
    paper = {"train": original["train"]}
    for part in ("val", "test"):
        keep = []
        for pair, target, indices in observations(original[part]):
            if (pair, target) in used:
                raise ValueError("Duplicate pair and protein across partitions")
            used.add((pair, target))
            if pair in known and (target in proteins) == (name == "warm"):
                keep.extend(indices)
        if not keep:
            raise ValueError(f"No eligible observations in {name}/{part}")
        paper[part] = np.array(sorted(keep), dtype=np.int64)
        data.rows(paper[part])
    return paper


def resolve_split(data, name):
    """Cross-check saved paper indices against the source partition and training IDs."""
    ids = paper_indices(data,name)
    path = SPLITS / "paper" / f"{name}.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if stored != {k: v.tolist() for k,v in ids.items()}:
            raise ValueError(f"Paper split differs from training-ID rules: {path}")
    return ids


def save_paper_split(data, name):
    indices = resolve_split(data, name)
    path = SPLITS / "paper" / f"{name}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps({k:v.tolist() for k,v in indices.items()}))
    return indices
