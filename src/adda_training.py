"""ADDA C2 on the two paper splits."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from rdkit import rdBase
from config import ADDA_PARAMS, ADDA_TRAINING, PAIR_WEIGHT, SPLIT_NAMES
from models.adda import ADDAModel
from models.encoders.morgan import BITS, RADIUS, build_inputs
from src.dataset import AffinityData
from src.splits import resolve_split
from src.experiment import Tee, fingerprints, json_save, pair_frame
from src.reproducibility import check_reference_data
from src.training import seed_everything, make_loaders, train_epoch, predict
from src.metrics import get_rmse, regression_metrics
from src.runs import run_root
from src.plots import selected_plots


def fit(model, loaders, args, folder, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not args.fp32_train)
    best, best_epoch = float('inf'), 0
    history = []
    for epoch in range(args.epochs + 1):
        if epoch:
            loss, reg, pair = train_epoch(model, loaders['sampled'], optimizer, scaler, args, device)
            if not np.isfinite([loss, reg, pair]).all():
                raise RuntimeError('Nonfinite loss')
        else:
            # Diagnostic only; keep training RNG unchanged and don't select epoch zero.
            loss = reg = pair = float('nan')
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else []):
            val_rows = loaders['val'].dataset.rows
            pred = predict(model, loaders['val'], 'adda', device)
            i,j = np.asarray(val_rows.pair_row_indices).T
            y = val_rows.y
            val = dict(rmse=get_rmse(y,pred), pair_delta_rmse=get_rmse(y[i]-y[j],pred[i]-pred[j]))
        if not np.isfinite([val['rmse'], val['pair_delta_rmse']]).all():
            raise RuntimeError('Nonfinite validation metrics')
        row = dict(epoch=epoch, train_loss=loss, L_reg=reg, L_pair=pair,
                   **{f'val_{k}': v for k, v in val.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)
        print(f"Epoch {epoch:03d} | L {loss:.4f} | Val RMSE {val['rmse']:.4f} | "
              f"Val delta RMSE {val['pair_delta_rmse']:.4f}", flush=True)
        if epoch == 0:
            continue
        if val['rmse'] < best:
            best, best_epoch = val['rmse'], epoch
            torch.save({'state_dict': model.state_dict(), 'best_epoch': epoch,
                        'selection': 'validation_absolute_affinity_rmse'}, folder / 'checkpoint.pt')
        elif epoch - best_epoch >= args.patience:
            print(f'Early stopping: {epoch}; best affinity epoch: {best_epoch}', flush=True)
            break
    model.load_state_dict(torch.load(folder / 'checkpoint.pt', map_location=device,
                                     weights_only=True)['state_dict'])
    return best_epoch, epoch


@torch.no_grad()
def check_model(model, loader, device):
    model.eval()
    inputs, _ = next(iter(loader))
    p, mask, a, b = (x.to(device) for x in inputs)
    l, r, d = model(p, mask, a, b)
    rr, ll, dd = model(p, mask, b, a)
    torch.testing.assert_close(l, ll, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(r, rr, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(d, -dd, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(l-r, d, atol=2e-5, rtol=1e-5)
    _, _, zero = model(p, mask, a, a)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-7, rtol=0.)
    print("Exchange and identical-input checks passed.")


def train(cli):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() and not cli.cpu:
        raise RuntimeError("CUDA not available; use the working CUDA environment or --cpu for debugging.")
    device = torch.device("cpu" if cli.cpu else "cuda:0")
    data = AffinityData()
    inputs = build_inputs(data)
    root = run_root("ADDA", cli.seed, lam=cli.lam)
    summary = []
    for name in SPLIT_NAMES if cli.split == "both" else [cli.split]:
        rows = {k:data.rows(ids) for k,ids in resolve_split(data,name).items()}
        check_reference_data(name, tuple(len(rows[p])//2 for p in ("train","val","test")))
        args = SimpleNamespace(**ADDA_TRAINING, seed=cli.seed, model="adda",
                               split=name, lam=cli.lam, workers=0)
        seed_everything(cli.seed)
        model = ADDAModel(float(rows["train"].y.mean()), self_attn=0,
                          cross_attn=0, protein_heads=2).to(device)
        loaders = make_loaders(rows, inputs, args.batch_size, args.workers, cli.seed)
        with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
            check_model(model, loaders["val"], device)
        if cli.dry_run:
            # Test backward/Adam on one real training batch, without saving predictions.
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.fp32_train)
            losses = train_epoch(model, [next(iter(loaders["sampled"]))], optimizer, scaler, args, device)
            if not np.isfinite(losses).all():
                raise RuntimeError("Nonfinite dry-run loss")
            print("Forward/backward and optimizer checks passed.")
            continue
        folder = root / name
        folder.mkdir(parents=True)
        print("Results:",folder)
        json_save(folder/"config.json",dict(training=vars(args),params=ADDA_PARAMS,
            radius=RADIUS,bits=BITS,chirality=True,protein_heads=2,self_attn=0,cross_attn=0,
            device=str(device),torch_version=str(torch.__version__),rdkit=rdBase.rdkitVersion,
            data_hashes=fingerprints(name)))
        with (folder/"train.log").open("w") as log, redirect_stdout(Tee(sys.stdout,log)), redirect_stderr(Tee(sys.stderr,log)):
            best,epochs = fit(model,loaders,args,folder,device)
        metrics = {}
        tr = rows["train"]
        ids=tr.drug_ids
        seen = {(int(ids[i]),int(ids[j])) for i,j in tr.pair_row_indices}
        for part,r in rows.items():
            pred = predict(model,loaders[part],"adda",device)
            r.frame.assign(prediction=pred).to_csv(folder/f"{part}_predictions.csv",index=False)
            pairs = pair_frame(r,pred,seen)
            pairs.to_csv(folder/f"{part}_pairs.csv",index=False)
            metrics[part] = regression_metrics(r.y,pred,r.pair_row_indices)
            if part == "test":
                selected_plots(pairs,pd.read_csv(folder/"history.csv"),folder/"figures")
        json_save(folder/"metrics.json",metrics)
        summary.append(dict(seed=cli.seed,split=name,best_epoch=best,epochs_run=epochs,
                            val_rmse=metrics["val"]["rmse"],**metrics["test"]))
        pd.DataFrame(summary).to_csv(root/"summary.csv",index=False)
        print(name,"test RMSE",metrics["test"]["rmse"])


