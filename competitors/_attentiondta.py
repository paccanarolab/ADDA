"""Train upstream AttentionDTA on ADDA's fixed BindingDB splits.

Uses the local AttentionDTA_TCBB source files without modifying its source.
Architecture and training defaults follow AttentionDTA_main.py.
"""
import argparse
import hashlib
import runpy
import sys
from contextlib import redirect_stdout, redirect_stderr
from src.runs import run_root
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import SPLIT_NAMES, ROOT
from src.dataset import AffinityData
from src.splits import resolve_split
from src.training import seed_everything
from src.experiment import Tee, fingerprints
from src.metrics import regression_metrics, get_rmse
from src.plots import selected_plots, summary_plots
from src.experiment import json_save, pair_frame
from src.reproducibility import check_reference_data
from competitors.source_integrity import verify_attentiondta


def encode_inputs(data, upstream, args):
    """Use the original vocabulary and tokenizer; never truncate an input."""
    if max(map(len, data.smiles.values())) > args.smiles_length:
        raise ValueError("SMILES length limit would truncate a molecule.")
    if max(map(len, data.sequences.values())) > args.protein_length:
        raise ValueError("Protein length limit would truncate a sequence.")

    drugs = {
        i: upstream["label_smiles"](
            smiles, upstream["CHARISOSMISET"], args.smiles_length
        )
        for i, smiles in data.smiles.items()
    }
    proteins = {
        i: upstream["label_sequence"](
            sequence, upstream["CHARPROTSET"], args.protein_length
        )
        for i, sequence in data.sequences.items()
    }
    return drugs, proteins


def make_loaders(parts, inputs, args):
    """Each training example is one interaction, not one enantiomer pair."""
    drugs, proteins = inputs
    datasets = {}
    for part, rows in parts.items():
        datasets[part] = TensorDataset(
            torch.from_numpy(np.stack([drugs[i] for i in rows.drug_ids])),
            torch.from_numpy(np.stack([proteins[i] for i in rows.prot_ids])),
            torch.as_tensor(rows.y, dtype=torch.float32),
        )

    kwargs = dict(batch_size=args.batch_size, num_workers=args.workers,
                  pin_memory=True)
    loaders = {
        part: DataLoader(ds, shuffle=False, **kwargs)
        for part, ds in datasets.items()
    }
    loaders["sampled"] = DataLoader(
        datasets["train"], shuffle=True,
        generator=torch.Generator().manual_seed(args.seed), **kwargs
    )
    return loaders


def check_tokens(parts, drugs):
    """Verify that every existing pair retains different token sequences."""
    pairs = {
        tuple(sorted((int(rows.drug_ids[i]), int(rows.drug_ids[j]))))
        for rows in parts.values()
        for i, j in rows.pair_row_indices
    }
    collisions = [(x, px) for x, px in sorted(pairs)
                  if np.array_equal(drugs[x], drugs[px])]
    if collisions:
        raise ValueError(f"Indistinguishable enantiomer tokens: {collisions[:10]}")
    print(f"All {len(pairs)} chemical pairs have distinct token sequences.")


def build(model_class, args, device, n_train):
    """Keep upstream architecture and initialization, including padding rows."""
    model = model_class(
        drug_MAX_LENGH=args.smiles_length,
        protein_MAX_LENGH=args.protein_length,
    ).to(device)

    # Upstream applies Xavier to all multidimensional parameters.
    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform_(param)

    weights, biases = [], []
    for name, param in model.named_parameters():
        (biases if "bias" in name else weights).append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": weights, "weight_decay": args.weight_decay},
            {"params": biases, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    # Preserve the upstream floor division, not ceil(len(train)/batch_size).
    step_size = n_train // args.batch_size
    if step_size < 1:
        raise ValueError("Training partition smaller than one full batch.")
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer, base_lr=args.lr, max_lr=10 * args.lr,
        step_size_up=step_size, cycle_momentum=False,
    )
    return model, optimizer, scheduler


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total, count = 0.0, 0
    for drug, protein, y in loader:
        drug, protein, y = (v.to(device) for v in (drug, protein, y))
        optimizer.zero_grad()
        pred = model(drug, protein).reshape(-1)
        if pred.shape != y.shape:
            raise ValueError("Prediction and target shapes differ.")
        loss = nn.functional.mse_loss(pred, y)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


@torch.no_grad()
def predict(model, loader, device):
    """Return predictions in the original interaction order."""
    model.eval()
    scores = []
    for drug, protein, y in loader:
        pred = model(drug.to(device), protein.to(device)).reshape(-1)
        if pred.shape != y.shape or not torch.isfinite(pred).all():
            raise ValueError("Invalid predictions.")
        scores.append(pred.cpu().numpy())
    return np.concatenate(scores)


def dry_run(model, optimizer, scheduler, loaders, parts, device):
    """Test a full training batch and real paired validation inputs."""
    rows = parts["val"]
    i, j = rows.pair_row_indices[0]
    ds = loaders["val"].dataset
    drug, protein, _ = zip(ds[i], ds[j])
    drug = torch.stack(drug).to(device)
    protein = torch.stack(protein).to(device)
    assert torch.equal(protein[0], protein[1])
    assert not torch.equal(drug[0], drug[1])

    model.eval()
    with torch.no_grad():
        pred = model(drug, protein).reshape(-1)
        if pred.shape != (2,) or not torch.isfinite(pred).all():
            raise ValueError("Invalid paired forward pass.")
    print("Paired forward pass OK; predictions:", pred.cpu().tolist())

    batch = next(iter(loaders["sampled"]))
    before = model.out.weight.detach().clone()
    loss = train_epoch(model, [batch], optimizer, scheduler, device)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite model parameters after optimizer step.")
    if torch.equal(before, model.out.weight.detach()):
        raise ValueError("Output weights did not change during the dry run.")
    val_batch = next(iter(loaders["val"]))
    predict(model, [val_batch], device)
    print(f"Backward, optimizer, scheduler and validation checks OK: MSE={loss:.6f}")


def fit(model, optimizer, scheduler, loaders, parts, args, folder, device):
    """Select the checkpoint using validation affinity MSE only."""
    best_mse = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders["sampled"], optimizer, scheduler, device)
        val = parts["val"]
        pred = predict(model, loaders["val"], device)
        rmse = get_rmse(val.y, pred)
        i, j = np.asarray(val.pair_row_indices).T
        delta_rmse = get_rmse(val.y[i] - val.y[j], pred[i] - pred[j])

        history.append(dict(
            epoch=epoch, train_loss=loss, L_reg=loss,
            val_rmse=rmse, val_pair_delta_rmse=delta_rmse,
            lr=optimizer.param_groups[0]["lr"],
        ))
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(f"Epoch {epoch:03d} | Train MSE {loss:.4f}"
              f" | Val RMSE {rmse:.4f} | Val delta RMSE {delta_rmse:.4f}",
              flush=True)

        if rmse ** 2 < best_mse:
            best_mse, best_epoch = rmse ** 2, epoch
            torch.save({
                "state_dict": model.state_dict(),
                "best_epoch": best_epoch,
                "model": "attentiondta",
            }, folder / "checkpoint.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}.")
            break

    if best_epoch == 0:
        raise RuntimeError("No finite validation checkpoint.")
    checkpoint = torch.load(folder / "checkpoint.pt", map_location=device,
                            weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    return best_epoch, epoch


def evaluate(model, parts, loaders, folder, device):
    """Use exactly the same affinity and pairwise metrics as ADDA."""
    train = parts["train"]
    seen = {(int(train.drug_ids[i]), int(train.drug_ids[j]))
            for i, j in train.pair_row_indices}
    metrics, frames = {}, {}
    for part, rows in parts.items():
        pred = predict(model, loaders[part], device)
        rows.frame.assign(prediction=pred).to_csv(
            folder / f"{part}_predictions.csv", index=False
        )
        frames[part] = pair_frame(rows, pred, seen)
        frames[part].to_csv(folder / f"{part}_pairs.csv", index=False)
        metrics[part] = regression_metrics(rows.y, pred, rows.pair_row_indices)

    json_save(folder / "metrics.json", metrics)
    selected_plots(frames["test"], pd.read_csv(folder / "history.csv"),
                   folder / "figures")

    test = metrics["test"]
    summary = {f"test_{k}": test[k] for k in ("rmse", "ci", "r2", "rm2")}
    summary.update({k: v for k, v in test.items() if k.startswith("pair_")})
    summary.update(train_rmse=metrics["train"]["rmse"],
                   val_rmse=metrics["val"]["rmse"])
    return summary


def train(args):
    # Upstream attention allocates its scale tensor with .cuda().
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU using CUDA_VISIBLE_DEVICES=0.")
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    upstream = args.upstream.resolve()
    model_path, tokenizer_path = upstream / "model.py", upstream / "dataset.py"
    if not model_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError(f"AttentionDTA source files not found in {upstream}")

    verify_attentiondta(upstream)
    model_class = runpy.run_path(str(model_path))["AttentionDTA"]
    tokenizer = runpy.run_path(str(tokenizer_path))
    data = AffinityData()
    inputs = encode_inputs(data, tokenizer, args)
    names = SPLIT_NAMES if args.split == "both" else (args.split,)
    partitions = {}
    for name in names:
        parts = {k: data.rows(v, False)
                 for k, v in resolve_split(data, name).items()}
        if any(not len(rows) for rows in parts.values()):
            raise ValueError(f"Empty partition in {name}.")
        check_reference_data(name, tuple(len(parts[p].pair_row_indices) for p in ("train", "val", "test")))
        partitions[name] = parts
        print(name, {k: len(rows.pair_row_indices) for k, rows in parts.items()},
              flush=True)
        check_tokens(parts, inputs[0])

    if args.dry_run:
        for name, parts in partitions.items():
            seed_everything(args.seed)
            loaders = make_loaders(parts, inputs, args)
            model, optimizer, scheduler = build(
                model_class, args, device, len(parts["train"])
            )
            print(f"Dry run: {name} | {len(loaders['sampled'])} batches/epoch")
            dry_run(model, optimizer, scheduler, loaders, parts, device)
            del model, optimizer, scheduler, loaders
        return

    root = run_root("AttentionDTA", args.seed)
    root.mkdir(parents=True)
    json_save(root / "config.json", dict(
        vars(args), upstream=str(upstream), assay_mode="all_assays",
        optimizer="AdamW", max_lr=10 * args.lr, bias_weight_decay=0,
        scheduler="CyclicLR", initialization="upstream_xavier_uniform",
        precision="fp32", checkpoint_selection="validation_affinity_mse",
        data_hashes={name: fingerprints(name) for name in names},
        source_hashes={
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (model_path, tokenizer_path, Path(__file__).resolve(),
                         ROOT / "src/metrics.py")
        },
    ))
    print("Results:", root, flush=True)
    summary = []
    with (root / "train.log").open("w") as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        for name, parts in partitions.items():
            seed_everything(args.seed)
            folder = root / name
            folder.mkdir()
            # No test loader is used until the checkpoint has been selected.
            loaders = make_loaders(
                {k: v for k, v in parts.items() if k != "test"}, inputs, args
            )
            model, optimizer, scheduler = build(
                model_class, args, device, len(parts["train"])
            )
            n_parameters = sum(p.numel() for p in model.parameters())
            print(f"=== AttentionDTA | {name} | {n_parameters:,} parameters"
                  f" | {len(loaders['sampled'])} batches/epoch ===", flush=True)
            json_save(folder / "config.json", dict(
                vars(args), split=name, n_parameters=n_parameters,
                data_hashes=fingerprints(name), torch_version=str(torch.__version__),
                cycle_step_size_up=len(parts["train"]) // args.batch_size,
            ))
            best, epochs = fit(model, optimizer, scheduler, loaders, parts,
                               args, folder, device)
            del optimizer, scheduler, loaders
            loaders = make_loaders(parts, inputs, args)
            result = evaluate(model, parts, loaders, folder, device)
            summary.append(dict(
                model="attentiondta", regime="all_pairs", split=name,
                seed=args.seed, best_epoch=best, epochs_run=epochs,
                n_parameters=n_parameters, **{"lambda": 0.0}, **result
            ))
            pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
            print(f"{name} | Test RMSE {result['test_rmse']:.4f}"
                  f" | Test delta RMSE {result['pair_delta_rmse']:.4f}", flush=True)
            del model, loaders
        summary_plots(pd.DataFrame(summary), root / "figures")
    print("Finished:", root)


