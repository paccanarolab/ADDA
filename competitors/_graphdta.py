"""Preserved GraphDTA GAT, optimizer and checkpoint selection."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
import sys
from config import SPLIT_NAMES
from src.dataset import AffinityData
from src.splits import resolve_split
from src.metrics import get_rmse, regression_metrics
from src.training import seed_everything
from src.experiment import json_save, Tee, fingerprints, pair_frame
from src.runs import run_root
from competitors.graphdta_model import GraphDTA
from types import SimpleNamespace

class GraphDTADataset(Dataset):
    """One individual drug–protein affinity per training example."""

    def __init__(self, rows, graphs, proteins):
        self.ids, self.pids, self.y = rows.drug_ids, rows.prot_ids, rows.y
        self.graphs, self.proteins = graphs, proteins

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        from torch_geometric.data import Data
        x, edges = self.graphs[self.ids[index]]
        p = self.proteins[self.pids[index]]
        return Data(x=x, edge_index=edges, target=p.unsqueeze(0),
                    y=torch.tensor([self.y[index]], dtype=torch.float32))


def build_graphdta_inputs(data):
    from competitors.graphdta_model import build_graphs, encode_protein
    graphs, _ = build_graphs(data.smiles)
    proteins = {i: encode_protein(seq) for i, seq in data.sequences.items()}
    return graphs, proteins



def make_loaders(parts, inputs, args):
    ds={p:GraphDTADataset(r,*inputs) for p,r in parts.items()}
    kw=dict(batch_size=args.batch_size,num_workers=0,collate_fn=Batch.from_data_list,
            pin_memory=torch.cuda.is_available())
    ld={p:DataLoader(d,shuffle=False,**kw) for p,d in ds.items()}
    ld['sampled']=DataLoader(ds['train'],shuffle=True,generator=torch.Generator().manual_seed(args.seed),**kw)
    return ld

@torch.no_grad()
def predict(model,loader,name,device):
    model.eval()
    p=np.concatenate([model(b.to(device)).cpu().numpy() for b in loader])
    if not np.isfinite(p).all(): raise ValueError("Nonfinite GraphDTA predictions")
    return p

def train_graphdta_epoch(model, loader, optimizer, device):
    """Original GraphDTA: plain FP32 MSE, no pair loss or gradient clipping."""
    model.train()
    total = 0.0
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = F.mse_loss(model(batch), batch.y.view(-1))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch.y)
    return total / len(loader.dataset)


def fit_graphdta(model, loaders, args, out, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    val = loaders["val"].dataset
    best_rmse, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = train_graphdta_epoch(model, loaders["sampled"], optimizer, device)
        pred = predict(model, loaders["val"], args.model, device)
        rmse = get_rmse(val.y, pred)
        history.append(dict(epoch=epoch, train_loss=loss, val_rmse=rmse))
        print(f"Epoch {epoch:03d} | Train MSE {loss:.4f} | Val RMSE {rmse:.4f}", flush=True)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if rmse < best_rmse:
            best_rmse, best_epoch = rmse, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "best_epoch": best_epoch,
                        "model": args.model, "seed": args.seed,
                        "self_attention": getattr(args, "self_attn", None),
                        "cross_attention": getattr(args, "cross_attn", None),
                        "lambda": args.lam}, out / "checkpoint.pt")
        elif args.patience is not None and epoch - best_epoch >= args.patience:
            print(f"Early stopping at {epoch}. Best epoch: {best_epoch}")
            break
    if best_state is None:
        raise RuntimeError("No finite validation RMSE.")
    model.load_state_dict(best_state)
    return best_epoch, epoch

def train(cli):
    if not torch.cuda.is_available() and not cli.cpu:
        raise RuntimeError("CUDA unavailable")
    args=SimpleNamespace(seed=cli.seed,model="graphdta",split=cli.split,
          epochs=1000,batch_size=512,lr=5e-4,patience=None,weight_decay=0.,
          lam=0.,fp32_train=True,same_assay_only=False,workers=0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    seed_everything(cli.seed)
    device=torch.device("cpu" if cli.cpu else "cuda:0")
    data=AffinityData()
    parts={k:data.rows(v) for k,v in resolve_split(data,cli.split).items()}
    model=GraphDTA().to(device)
    inputs=build_graphdta_inputs(data)
    loaders=make_loaders(parts,inputs,args)
    if cli.dry_run:
        opt=torch.optim.Adam(model.parameters(),lr=args.lr)
        b=next(iter(loaders['sampled'])).to(device)
        loss=F.mse_loss(model(b),b.y.view(-1))
        if not torch.isfinite(loss):raise RuntimeError("Nonfinite GraphDTA dry-run loss")
        opt.zero_grad();loss.backward();opt.step()
        print("GraphDTA forward/backward/optimizer checks passed.");return
    root=run_root("GraphDTA",cli.seed)
    folder=root/cli.split
    folder.mkdir(parents=True)
    json_save(folder/'config.json',dict(vars(args),device=str(device),torch_version=str(torch.__version__),
                  data_hashes=fingerprints(cli.split),checkpoint_selection="validation_affinity_rmse"))
    with (folder/'train.log').open('w') as log, redirect_stdout(Tee(sys.stdout,log)), redirect_stderr(Tee(sys.stderr,log)):
        best,epochs=fit_graphdta(model,loaders,args,folder,device)
        metrics={}
        seen={(int(parts['train'].drug_ids[i]),int(parts['train'].drug_ids[j])) for i,j in parts['train'].pair_row_indices}
        for part,r in parts.items():
            pred=predict(model,loaders[part],args.model,device)
            r.frame.assign(prediction=pred).to_csv(folder/f'{part}_predictions.csv',index=False)
            pairs=pair_frame(r,pred,seen)
            pairs.to_csv(folder/f'{part}_pairs.csv',index=False)
            # Original GraphDTA is stereochemistry blind; paper reports affinity only.
            metrics[part]=regression_metrics(r.y,pred,[])
        json_save(folder/'metrics.json',metrics)
        pd.DataFrame([dict(seed=cli.seed,split=cli.split,best_epoch=best,epochs_run=epochs,**metrics['test'])]).to_csv(root/'summary.csv',index=False)
        print(metrics['test'],flush=True)
