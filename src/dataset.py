"""One canonical interaction table and one pair definition for every model."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import PROCESSED


def pair_table(affinities, drugs):
    """Return one row per chemical enantiomer pair and protein."""
    stereo = drugs.dropna(subset=["mirror_smiles"]).copy()
    stereo["pair_id"] = [min(a, b) for a, b in zip(stereo.canonical_smiles, stereo.mirror_smiles)]
    active = stereo[stereo.drug_id.isin(affinities.drug_id)]
    mirrors = active.set_index("canonical_smiles").mirror_smiles
    if not active.mirror_smiles.map(mirrors).eq(active.canonical_smiles).all():
        raise ValueError("Mirror mapping is not reciprocal.")
    rows = affinities.merge(stereo[["drug_id", "pair_id"]], on="drug_id")
    keys = ["pair_id", "protein_id"]
    groups = rows.groupby(keys)["drug_id"]
    if not groups.size().eq(2).all() or len(rows) != len(affinities):
        raise ValueError("The active dataset must contain complete enantiomer pairs only.")
    return groups.agg(drug_id_x="min", drug_id_Px="max").reset_index()


def assay_means(raw):
    means = raw.dropna(subset=["assay_id"]).groupby(
        ["protein_id", "drug_id", "assay_id"])["affinity"].mean()
    return {key: values.droplevel([0, 1])
            for key, values in means.groupby(level=[0, 1])}




@dataclass
class PairRows:
    frame: pd.DataFrame
    pair_row_indices: list

    @property
    def y(self):
        return self.frame.affinity.to_numpy(np.float32)

    @property
    def drug_ids(self):
        return self.frame.drug_id.to_numpy(np.int64)

    @property
    def prot_ids(self):
        return self.frame.protein_id.to_numpy(np.int64)

    def __len__(self):
        return len(self.frame)


class AffinityData:
    def __init__(self, folder=PROCESSED):
        drugs = pd.read_csv(folder / "drugs.csv")
        proteins = pd.read_csv(folder / "proteins.csv")
        self.raw = pd.read_csv(folder / "affinities.csv", dtype={"assay_id": "string"})
        self.smiles = drugs.set_index("drug_id").smiles.to_dict()
        self.sequences = proteins.set_index("protein_id").protein_sequence.to_dict()
        if not drugs.drug_id.is_unique or not proteins.protein_id.is_unique:
            raise ValueError("Duplicate drug or protein IDs.")
        if not drugs.canonical_smiles.is_unique:
            raise ValueError("Consolidate duplicate chemical structures before training.")
        if not np.isfinite(self.raw.affinity).all():
            raise ValueError("Non-finite affinity.")
        # Stable interaction ordering shared by split generation and training.
        self.affinities = self.raw.groupby(["drug_id", "protein_id"], as_index=False)["affinity"].mean()
        self.affinities = self.affinities.sort_values(
            ["drug_id", "protein_id"], kind="mergesort").reset_index(drop=True)
        if not self.affinities.drug_id.isin(self.smiles).all():
            raise ValueError("Missing drug IDs.")
        if not self.affinities.protein_id.isin(self.sequences).all():
            raise ValueError("Missing protein IDs.")
        if "affinity_nM" in self.raw:
            if (self.raw.affinity_nM <= 0).any() or not np.allclose(
                self.raw.affinity, 9 - np.log10(self.raw.affinity_nM), atol=1e-6):
                raise ValueError("Affinity must be pKi = 9 - log10(Ki in nM).")
        self.pairs = pair_table(self.affinities, drugs)
        self.assays = assay_means(self.raw)

    def rows(self, indices, same_assay_only=False):
        frame = self.affinities.iloc[indices].reset_index(drop=True)
        lookup = {(int(r.protein_id), int(r.drug_id)): i
                  for i, r in enumerate(frame.itertuples())}
        pairs = []
        for r in self.pairs.itertuples():
            a = lookup.get((r.protein_id, r.drug_id_x))
            b = lookup.get((r.protein_id, r.drug_id_Px))
            if (a is None) != (b is None):
                raise ValueError("A split separates the two members of an enantiomer pair.")
            if a is not None:
                pairs.append((a, b))
        pairs.sort()
        if 2 * len(pairs) != len(frame):
            raise ValueError("Unpaired rows in split.")
        if same_assay_only:
            return self.shared_rows(frame, pairs)
        return PairRows(frame, pairs)

    def shared_rows(self, frame, pairs):
        """Use only shared-assay values; keep the original partition assignments."""
        keep = []
        for i, j in pairs:
            p = int(frame.at[i, "protein_id"])
            a = self.assays.get((p, int(frame.at[i, "drug_id"])))
            b = self.assays.get((p, int(frame.at[j, "drug_id"])))
            if a is None or b is None:
                continue
            shared = a.index.intersection(b.index)
            if len(shared):
                frame.loc[[i, j], "affinity"] = [a.loc[shared].mean(), b.loc[shared].mean()]
                keep.extend([i, j])
        frame = frame.iloc[keep].reset_index(drop=True)
        return PairRows(frame, [(i, i + 1) for i in range(0, len(frame), 2)])
