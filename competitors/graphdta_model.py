"""GraphDTA GAT, without stereochemical features.

Architecture: https://github.com/thinng/GraphDTA/blob/master/models/gat.py
Input convention: https://github.com/thinng/GraphDTA/blob/master/create_data.py
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, global_max_pool
from rdkit import Chem

MAX_LENGTH = 1000
ATOM_TYPES = (
    "C N O S F Si P Cl Br Mg Na Ca Fe As Al I B V K Tl Yb Sb Sn Ag "
    "Pd Co Se Ti Zn H Li Ge Cu Au Ni Cd In Mn Zr Cr Pt Hg Pb Unknown"
).split()
PROTEIN_VOCAB = {aa: i + 1 for i, aa in enumerate("ABCDEFGHIKLMNOPQRSTUVWXYZ")}


def one_hot(value, choices):
    if value not in choices:
        value = choices[-1]
    return [float(value == c) for c in choices]


def atom_features(atom):
    # Original GraphDTA: 78 features, normalized for each atom.
    valence = (atom.GetValence(Chem.ValenceType.IMPLICIT)
               if hasattr(atom, "GetValence") else atom.GetImplicitValence())
    x = (
        one_hot(atom.GetSymbol(), ATOM_TYPES)
        + one_hot(atom.GetDegree(), list(range(11)))
        + one_hot(atom.GetTotalNumHs(), list(range(11)))
        + one_hot(valence, list(range(11)))
        + [float(atom.GetIsAromatic())]
    )
    x = np.asarray(x, dtype=np.float32)
    return x / x.sum()


def molecule_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")
    x = torch.tensor(np.array([atom_features(a) for a in mol.GetAtoms()]))
    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges += [(i, j), (j, i)]
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous()
    return x, edge_index


def build_graphs(smiles):
    # Original GraphDTA contains no stereochemistry features.
    # Canonical non-isomeric SMILES also makes enantiomer atom ordering identical.
    graphs, keys, cache = {}, {}, {}
    for drug_id, smi in smiles.items():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid training drug: {drug_id}")
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        if key not in cache:
            cache[key] = molecule_graph(key)
        graphs[drug_id] = cache[key]
        keys[drug_id] = key
    return graphs, keys


def encode_protein(sequence):
    sequence = str(sequence).strip().upper()
    sequence = sequence[:MAX_LENGTH]
    tokens = torch.zeros(MAX_LENGTH, dtype=torch.long)
    tokens[:len(sequence)] = torch.tensor(
        [PROTEIN_VOCAB.get(aa, PROTEIN_VOCAB["X"]) for aa in sequence]
    )
    return tokens


class GraphDTA(nn.Module):
    def __init__(self):
        super().__init__()
        n_features = 78
        self.gat1 = GATConv(n_features, n_features, heads=10, dropout=0.2)
        self.gat2 = GATConv(n_features * 10, 128, dropout=0.2)
        self.graph_fc = nn.Linear(128, 128)
        self.embedding = nn.Embedding(26, 128)
        # Preserve the official CNN layout (B, sequence length, embedding dim).
        self.conv = nn.Conv1d(MAX_LENGTH, 32, kernel_size=8)
        self.protein_fc = nn.Linear(32 * (128 - 8 + 1), 128)
        self.fc1 = nn.Linear(256, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.out = nn.Linear(256, 1)
        self.dropout = nn.Dropout(0.2)

    def forward(self, data):
        x = self.dropout(data.x)
        x = F.elu(self.gat1(x, data.edge_index))
        x = self.dropout(x)
        x = F.relu(self.gat2(x, data.edge_index))
        x = F.relu(self.graph_fc(global_max_pool(x, data.batch)))
        p = self.embedding(data.target)
        p = F.relu(self.conv(p)).flatten(1)
        p = self.protein_fc(p)
        z = torch.cat([x, p], dim=1)
        z = self.dropout(F.relu(self.fc1(z)))
        z = self.dropout(F.relu(self.fc2(z)))
        return self.out(z).squeeze(-1)


