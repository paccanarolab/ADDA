"""Shared data loaders and training operations for Morgan ADDA and GraphDTA."""
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from config import SEED, PROTEIN_EMB_DIM
from .metrics import get_rmse


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, rows, graphs, proteins):
        self.rows = rows
        self.graphs, self.proteins = graphs, proteins
        self.ids, self.pids, self.y = rows.drug_ids, rows.prot_ids, rows.y
        self.pairs = rows.pair_row_indices

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        i, j = self.pairs[index]
        p = self.proteins[self.pids[i]]
        g1, g2 = self.graphs[self.ids[i]], self.graphs[self.ids[j]]
        return p, g1, g2, torch.tensor([self.y[i], self.y[j]])


def collate_esm(batch):
    from torch_geometric.data import Batch
    proteins, left, right, y = zip(*batch)
    lengths = [len(p) for p in proteins]
    p = torch.zeros(len(batch), max(lengths), PROTEIN_EMB_DIM)
    mask = torch.ones(p.shape[:2], dtype=torch.bool)
    for i, seq in enumerate(proteins):
        p[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = False
    return (p, mask, Batch.from_data_list(left), Batch.from_data_list(right)), torch.stack(y)


def make_loaders(partitions, inputs,
                 batch_size, workers, seed=SEED):

    dataset_class = PairDataset

    datasets = {
        part: dataset_class(rows, *inputs)
        for part, rows in partitions.items()
    }

    kwargs = dict(
        collate_fn=collate_esm,
        num_workers=workers,
        pin_memory=torch.cuda.is_available()
    )

    loaders = {
        part: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            **kwargs
        )
        for part, ds in datasets.items()
    }

    loaders["sampled"] = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **kwargs
    )

    return loaders

def forward_pair(model, inputs, name, training):
    if name != 'adda':
        raise ValueError(f'Not a paired model: {name}')
    left, right, delta = model(*inputs)
    return torch.stack([left, right], dim=1), delta


def affinity_loss(pred, delta, y, lam):
    """L_reg + lambda L_pair. Both columns are measured affinities."""
    reg = F.mse_loss(pred.float(), y.float())
    pair = F.mse_loss(delta.float(), (y[:, 0] - y[:, 1]).float())
    return reg + lam * pair, reg, pair


def train_epoch(model, loader, optimizer, scaler, args, device):
    model.train()
    total = np.zeros(3)
    count = 0

    for inputs, y in loader:
        inputs = tuple(v.to(device, non_blocking=True) for v in inputs)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            pred, delta = forward_pair(model, inputs, args.model, training=True)

        loss, reg, pair = affinity_loss(pred, delta, y, args.lam)

        scaler.scale(loss).backward()

        if args.gradient_clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.gradient_clip
            )

        scaler.step(optimizer)
        scaler.update()

        n = y.shape[0]

        total += n * np.array([
            loss.item(),
            reg.item(),
            pair.item()
        ])

        count += n

    return total / count


@torch.no_grad()
def predict(model, loader, name, device):
    """FP32 inference, one output per row in the original partition order."""
    model.eval()
    scores = []
    for inputs, _ in loader:
        inputs = tuple(v.to(device, non_blocking=True) for v in inputs)
        pred, delta = forward_pair(model, inputs, name, training=False)
        if not torch.isfinite(pred).all():
            raise ValueError("Non-finite predictions.")
        if name == "adda" and not torch.allclose(
                pred[:, 0] - pred[:, 1], delta, atol=2e-5, rtol=1e-5):
            raise ValueError("ADDA signed difference identity failed.")
        scores.append(pred.float().cpu().numpy())
    values = np.concatenate(scores)
    pred = np.empty(len(loader.dataset.y), dtype=np.float32)
    pred[np.asarray(loader.dataset.pairs).ravel()] = values.ravel()
    return pred


