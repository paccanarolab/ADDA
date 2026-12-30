"""Fixed binary Morgan fingerprints and ESM-C input loading."""
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from config import EMBEDDINGS, PROTEIN_EMB_DIM

BITS = 2048
RADIUS = 3


def build_inputs(data, include_chirality=True):
    from torch_geometric.data import Data
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=RADIUS, fpSize=BITS, includeChirality=include_chirality)
    drugs = {}
    for i, smiles in data.smiles.items():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f'Invalid SMILES for drug {i}: {smiles}')
        fp = generator.GetFingerprintAsNumPy(mol).astype(np.float32)
        # Data is only a container for the existing PyG collator; no graph edges.
        drugs[i] = Data(x=torch.from_numpy(fp).unsqueeze(0))
    proteins = {i: np.load(EMBEDDINGS / f'{i}.npy', mmap_mode='r')
                for i in data.sequences}
    for i, seq in data.sequences.items():
        if proteins[i].shape != (len(seq), PROTEIN_EMB_DIM):
            raise ValueError(f'Protein embedding shape mismatch: {i}')
    return drugs, proteins
