"""Run the published TSEDTA predictor on ADDA's fixed paper protocol.

No source file from TSEDTA or ADDA is rewritten. See README_TSEDTA.md.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import pandas as pd

from config import ROOT, COMPETITORS, SPLIT_NAMES, PAPER_SEEDS
from src.dataset import AffinityData
from src.splits import resolve_split
from src.reproducibility import check_reference_data
from src.experiment import fingerprints, json_save, pair_frame
from src.metrics import regression_metrics, get_rmse, get_cindex, get_rm2
from src.runs import run_root, done

# Table 3 of TSEDTA (BindingDB), not the example Davis settings.
DRUG_LEN, PROTEIN_LEN = 100, 1000
BATCH, ACCUM, EPOCHS, LR = 32, 8, 600, 0.001
CACHE = COMPETITORS / "embeddings" / "TSEDTA"
SOURCE_FILES = ("main.py", "process_data.py", "preprocess_drug.py", "preprocess_protein.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes(upstream):
    from competitors.source_integrity import verify_tsedta
    verify_tsedta(upstream)
    return {n: sha(upstream / n) for n in SOURCE_FILES}


def protocol():
    data = AffinityData()
    parts = {}
    for split in SPLIT_NAMES:
        parts[split] = {k: data.rows(v) for k, v in resolve_split(data, split).items()}
        check_reference_data(split, tuple(len(parts[split][p]) // 2 for p in ("train", "val", "test")))
    return data, parts


def inputs(data, parts, upstream):
    # Use the exact upstream tokenizers, NOT RDKit fingerprints or our ESM-C.
    tok = runpy.run_path(str(upstream / "process_data.py"))
    frames = pd.concat([r.frame for p in parts.values() for r in p.values()])
    d_ids = sorted(set(map(int, frames.drug_id)))
    p_ids = sorted(set(map(int, frames.protein_id)))
    drugs = {str(i): str(data.smiles[i]) for i in d_ids}
    proteins = {str(i): str(data.sequences[i]) for i in p_ids}
    d_tokens = {i: tok["encode_smiles_sequence"](s, tok["vocab_ST"], DRUG_LEN) for i, s in drugs.items()}
    p_tokens = {i: tok["encode_protein_sequence"](s, tok["vocab_esm"], PROTEIN_LEN) for i, s in proteins.items()}
    if any(not any(x) for x in d_tokens.values()) or any(not any(x) for x in p_tokens.values()):
        raise ValueError("Empty token sequence; cannot reproduce this input.")
    return tok, drugs, proteins, d_tokens, p_tokens


def audit(parts, tok, drugs, proteins, dt, pt, embeddings=None):
    result = []
    for split, partitions in parts.items():
        for part, r in partitions.items():
            i, j = np.asarray(r.pair_row_indices).T
            pairs = [(str(a), str(b)) for a, b in zip(r.drug_ids[i], r.drug_ids[j])]
            raw_equal = [dt[a] == dt[b] for a, b in pairs]
            row = dict(split=split, partition=part, pair_count=len(pairs),
                       identical_raw_token_pairs=sum(raw_equal),
                       unique_drugs=len(set(r.drug_ids)), unique_proteins=len(set(r.prot_ids)))
            if embeddings is not None:
                equal = [bool(embeddings[a].equal(embeddings[b])) for a,b in pairs]
                row["identical_ST_pairs"] = sum(equal)
                row["identical_both_inputs_pairs"] = sum(a and b for a,b in zip(raw_equal,equal))
            result.append(row)
    print(pd.DataFrame(result).to_string(index=False))
    print("Unique active drugs:",len(drugs),"proteins:",len(proteins))
    print("Truncated drug sequences:",sum(len(tok["tokenize_smiles"](s))>DRUG_LEN for s in drugs.values()))
    print("Truncated protein sequences:",sum(len(s)>PROTEIN_LEN for s in proteins.values()))
    return pd.DataFrame(result)


def identity(upstream, drugs, proteins):
    text = json.dumps([drugs, proteins], sort_keys=True).encode()
    return dict(input_sha256=hashlib.sha256(text).hexdigest(),
                drug_len=DRUG_LEN, protein_len=PROTEIN_LEN, sources=source_hashes(upstream))


def st_dependency(args, upstream):
    """Import the dependency supplied by the user; inspect its hidden-output interface."""
    import torch
    st = args.st_dir.resolve()
    required = [st / f for f in ("pretrain_trfm.py","build_vocab.py")]
    vocab = args.vocab.resolve() if args.vocab else st / "vocab.pkl"
    weights = args.weights.resolve() if args.weights else st / "trfm_12_23000.pkl"
    for p in (*required, vocab, weights):
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}. Copy the previously used Honda dependency and weights as described in README.md.")
    # The original Honda package uses bare imports from its own directory.
    if st.name != "smiles_transformer":
        raise ValueError("--st-dir must point to the smiles_transformer package directory.")
    sys.path.insert(0, str(st.parent))
    sys.path.insert(0, str(st))
    dep = runpy.run_path(str(upstream / "preprocess_drug.py"))
    cls = dep["SMILESTransformer"]
    # The original TSEDTA preprocessing supplies WordVocab to unpickle official vocab.
    from smiles_transformer.pretrain_trfm import TrfmSeq2seq
    if "return_hidden" in inspect.signature(TrfmSeq2seq.forward).parameters:
        mode = "upstream_return_hidden"
    elif args.allow_paper_encoder:
        mode = "paper_encoder_adapter"
        print("WARNING: original Honda dependency lacks return_hidden; "
              "using the final encoder state as described in TSEDTA Methods. "
              "This is a disclosed reproduction, not verified byte-equivalent to the authors' private modification.")
    else:
        raise RuntimeError(
            "The installed Honda TrfmSeq2seq.forward has no return_hidden argument, "
            "which the TSEDTA GitHub preprocessing requires. Obtain the authors' exact "
            "modified dependency from their Zenodo archive/contact them. "
            "If you accept a documented paper-method reproduction, rerun with "
            "--allow-paper-encoder. No embeddings were generated.")
    meta = dict(encoder_mode=mode, vocabulary_sha256=sha(vocab), weights_sha256=sha(weights),
                dependency_sources={p.name:sha(p) for p in sorted(st.glob("*.py"))})
    return cls, vocab, weights, meta


def cache_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def prepare(args, upstream, data, parts, tok, drugs, proteins, dt, pt):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(8)
    if not torch.cuda.is_available() and not args.cpu:
        raise RuntimeError("CUDA unavailable. Activate your CUDA environment before preparing embeddings.")
    cls, vocab, weights, meta = st_dependency(args, upstream)
    expected = {**identity(upstream, drugs, proteins), **meta}
    cache = CACHE
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != expected:
        raise RuntimeError(f"Different embedding configuration in {cache}. Archive the directory before changing it.")
    if not manifest.exists():
        # Refuse unrelated, untracked partial caches.
        if any(cache.iterdir()):
            raise RuntimeError(f"Untracked cache in {cache}. Archive it before preparing.")
        json_save(manifest, expected)
    drug_file = cache / "drug_ST.pt"
    target_dir = cache / "targets_ESM"
    target_dir.mkdir(exist_ok=True)
    if not drug_file.exists():
        encoder = cls(str(vocab), str(weights), model_dim=256, num_layers=4)
        embeddings = {}
        # Exactly the upstream per-molecule tokenization, float16, padding after encoding.
        for n,(key, smiles) in enumerate(drugs.items(),1):
            with torch.no_grad():
                if meta["encoder_mode"] == "upstream_return_hidden":
                    out = encoder([smiles])
                else:
                    src = encoder.indices_to_tensor(encoder.smiles_to_indices([smiles]))
                    model = encoder.model
                    out = model.pe(model.embed(src))
                    for layer in model.trfm.encoder.layers:
                        out = layer(out, None)
                    if model.trfm.encoder.norm is not None:
                        out = model.trfm.encoder.norm(out)
                out = out.squeeze(1)
                if out.ndim != 2 or out.shape[1] != 256:
                    raise ValueError(f"Expected per-token SMILES transformer embeddings (L,256), got {tuple(out.shape)}")
                out = out[:DRUG_LEN]
                out = F.pad(out, (0,0,0,DRUG_LEN-len(out)), value=0).half().cpu()
                if not torch.isfinite(out).all():
                    raise ValueError(f"Nonfinite drug embedding: {key}")
                embeddings[key] = out
            if n % 250 == 0 or n==len(drugs):
                print(f"SMILES Transformer {n}/{len(drugs)}",flush=True)
        temp = drug_file.with_suffix(".tmp")
        torch.save(embeddings,temp)
        temp.replace(drug_file)
        del encoder, embeddings
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    missing = [k for k in proteins if not (target_dir/f"{k}.pt").exists()]
    if missing:
        esm_class = runpy.run_path(str(upstream / "preprocess_protein.py"))["ESM"]
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        esm = esm_class(device=device)
        for n,key in enumerate(missing,1):
            # TSEDTA truncates the protein before ESM2, then pads the layer-33 output.
            out = esm((key, proteins[key][:PROTEIN_LEN]))
            if out.ndim != 2 or out.shape[1] != 1280:
                raise ValueError(f"Bad ESM2 shape for {key}: {tuple(out.shape)}")
            out = out[:PROTEIN_LEN]
            out = F.pad(out, (0,0,0,PROTEIN_LEN-len(out)), value=0).half().cpu()
            if not torch.isfinite(out).all():
                raise ValueError(f"Nonfinite protein embedding: {key}")
            temp = target_dir/f"{key}.tmp"
            torch.save(out,temp)
            temp.replace(target_dir/f"{key}.pt")
            if n % 10 == 0 or n==len(missing):
                print(f"ESM-2 {n}/{len(missing)}",flush=True)
        del esm
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    de, pe, _ = load_cache(upstream, drugs, proteins)
    audit(parts,tok,drugs,proteins,dt,pt,de).to_csv(cache/"stereo_audit.csv",index=False)
    print("Embedding cache complete:", cache, flush=True)


def load_cache(upstream, drugs, proteins):
    import torch
    m = CACHE / "manifest.json"
    if not m.exists():
        raise FileNotFoundError("Run run_competitors.py --model TSEDTA --prepare first.")
    meta = json.loads(m.read_text())
    if any(meta.get(k)!=v for k,v in identity(upstream,drugs,proteins).items()):
        raise ValueError("Embeddings do not match this data/source/length configuration.")
    de = cache_load(CACHE/"drug_ST.pt")
    pe = {k:cache_load(CACHE/"targets_ESM"/f"{k}.pt") for k in proteins}
    for dic, keys, shape in ((de,drugs,(DRUG_LEN,256)),(pe,proteins,(PROTEIN_LEN,1280))):
        if set(dic) != set(keys):
            raise ValueError("Embedding IDs differ from active data.")
        for key, value in dic.items():
            if tuple(value.shape)!=shape or value.dtype!=torch.float16 or not torch.isfinite(value).all():
                raise ValueError(f"Invalid embedding {key}: {value.shape}, {value.dtype}")
    return de,pe,meta


def original_predictor(upstream, device):
    """Execute unmodified definitions only; do not execute the Davis task at module import."""
    import ast
    import random
    import math
    import torch
    from torch import nn
    path = upstream / "main.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"),filename=str(path))
    wanted = {"Transformer","Encoder","EncoderLayer","PoswiseFeedForwardNet","MultiHeadAttention",
              "PositionalEncoding","ScaledDotProductAttention","get_attn_pad_mask",
              "seed_torch","seed_worker","EarlyStopping"}
    nodes = [n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
    if {n.name for n in nodes} != wanted:
        raise ValueError("Unexpected upstream architecture; use the supplied TSEDTA source.")
    # These are the published BindingDB hyperparameters; all original layer definitions are unchanged.
    ns = dict(torch=torch, nn=nn, np=np, math=math, os=os, random=random,
              device=device, dropout=.1, d_model=128, d_ff=512, d_k=32, d_v=32,
              n_layers=1, n_heads=4, ST_size=256, ESM_size=1280)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),"exec"),ns)
    return ns


def loaders(rows, dt, pt, de, pe, seed):
    import torch
    from torch.utils.data import DataLoader, TensorDataset, Dataset
    class Inputs(Dataset):
        def __init__(self,r):
            self.keys = [(str(d),str(p)) for d,p in zip(r.drug_ids,r.prot_ids)]
            self.labels = torch.from_numpy(r.y)
        def __len__(self): return len(self.keys)
        def __getitem__(self,i):
            d,p=self.keys[i]
            return dt[d], de[d], pt[p], pe[p], self.labels[i]
    # Cache frozen embeddings in RAM. Equivalent tensors to original Dataset;
    # zero workers avoids duplicating ~1.5 GB of tensors on Windows.
    return {k:DataLoader(Inputs(r),batch_size=BATCH,shuffle=False,
                        num_workers=0,pin_memory=torch.cuda.is_available(),
                        generator=torch.Generator().manual_seed(seed))
            for k,r in rows.items()}


def batch_forward(model, batch, device):
    d,de,p,pe,y = batch
    d,p=d.to(device),p.to(device)
    de,pe=de.to(device).float(),pe.to(device).float()
    y=y.to(device).reshape(-1)
    # Original squeeze() breaks for singleton batches. No such batch occurs on
    # the paper splits. Fail loudly rather than silently drop an observation.
    if len(y)==1:
        raise ValueError("Upstream TSEDTA cannot handle a singleton batch; do not drop rows.")
    pred=model(d,p,de,pe)[0].reshape(-1)
    if pred.shape!=y.shape: raise ValueError("Prediction/label shape mismatch")
    return pred,y


def evaluate(model, loader, device):
    import torch
    model.eval()
    preds, labels, losses = [],[],[]
    with torch.no_grad():
        for batch in loader:
            p,y=batch_forward(model,batch,device)
            preds.append(p.cpu().numpy())
            labels.append(y.cpu().numpy())
            losses.append(torch.nn.functional.mse_loss(p,y).item())
    p,y=np.concatenate(preds),np.concatenate(labels)
    if not np.isfinite(p).all(): raise RuntimeError("Nonfinite predictions.")
    return p,y,float(np.mean(losses))


def fit(ns, loaders, rows, seed, folder, device, dry_run=False):
    import torch
    from torch.utils.data import DataLoader
    ns["seed_torch"](seed)
    model=ns["Transformer"]().to(device)
    if dry_run:
        # Test actual train/backward and evaluation with the original 32-row batch.
        batch=next(iter(loaders["train"]))
        p,y=batch_forward(model,batch,device)
        loss=torch.nn.functional.mse_loss(p,y)
        loss.backward()
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite smoke-test loss")
        print("Forward/backward OK; loss",loss.item(),flush=True)
        return None
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,"min",patience=15,factor=.5,min_lr=1e-5)
    stop=ns["EarlyStopping"](patience=30,verbose=False)
    train_loader=DataLoader(loaders["train"].dataset,batch_size=BATCH,shuffle=True,num_workers=0,
                            pin_memory=torch.cuda.is_available(),
                            generator=torch.Generator().manual_seed(seed))
    history=[]
    best=float("inf"); best_epoch=0
    for epoch in range(1,EPOCHS+1):
        start=time.time()
        model.train(); total=[]; tr_pred=[]; tr_y=[]
        opt.zero_grad()
        for step,batch in enumerate(train_loader,1):
            p,y=batch_forward(model,batch,device)
            loss=torch.nn.functional.mse_loss(p,y)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
            # Preserve author's unscaled gradient accumulation (no division by ACCUM).
            loss.backward()
            total.append(loss.item()); tr_pred.extend(p.detach().cpu().tolist()); tr_y.extend(y.cpu().tolist())
            if step%ACCUM==0 or step==len(train_loader):
                opt.step();opt.zero_grad()
        val_pred,val_y,val_loss=evaluate(model,loaders["val"],device)
        scheduler.step(val_loss)
        stop(val_loss)
        if val_loss<best:
            best,best_epoch=val_loss,epoch
            torch.save(dict(model_state_dict=model.state_dict(),optimizer_state_dict=opt.state_dict(),
                            epoch=epoch,loss=val_loss),folder/"checkpoint.pt")
        history.append(dict(epoch=epoch,train_loss=np.mean(total),L_reg=np.mean(total),
                            val_loss=val_loss,val_rmse=get_rmse(val_y,val_pred),
                            train_ci=get_cindex(tr_y,tr_pred),val_ci=get_cindex(val_y,val_pred),
                            train_rm2=get_rm2(tr_y,tr_pred),val_rm2=get_rm2(val_y,val_pred),
                            lr=opt.param_groups[0]["lr"],seconds=time.time()-start))
        pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
        print(f"Epoch {epoch:03d}/{EPOCHS} | Train MSE {np.mean(total):.4f} | Val RMSE {history[-1]['val_rmse']:.4f} | Val batch MSE {val_loss:.4f} | {history[-1]['seconds']:.1f}s",flush=True)
        if stop.early_stop: break
    if best_epoch==0: raise RuntimeError("No valid checkpoint.")
    model.load_state_dict(torch.load(folder/"checkpoint.pt",map_location=device,weights_only=True)["model_state_dict"])
    return model,best_epoch,epoch,pd.DataFrame(history)


def train(args,upstream,data,parts,tok,drugs,proteins,dt,pt):
    import torch
    from src.plots import selected_plots
    from src.experiment import Tee
    from contextlib import redirect_stdout,redirect_stderr
    if not torch.cuda.is_available() and not args.cpu:
        raise RuntimeError("CUDA unavailable. Activate a CUDA-enabled Python environment (or --cpu for debugging).")
    device=torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(8)
    de,pe,meta=load_cache(upstream,drugs,proteins)
    if meta["encoder_mode"]!="upstream_return_hidden" and not args.allow_paper_encoder:
        raise RuntimeError("This cache was generated using the paper-encoder adapter. Explicitly pass --allow-paper-encoder to train.")
    # Distinguish adapted reproduction from author dependency, never mix results.
    name="TSEDTA" if meta["encoder_mode"]=="upstream_return_hidden" else "TSEDTA_encoder_adapter"
    dt={k:torch.tensor(v,dtype=torch.long) for k,v in dt.items()}
    pt={k:torch.tensor(v,dtype=torch.long) for k,v in pt.items()}
    ns=original_predictor(upstream,device)
    for seed in ((args.seed,) if args.seed is not None else PAPER_SEEDS):
        root=run_root(name,seed)
        summary=[]
        for split in (SPLIT_NAMES if args.split=="both" else (args.split,)):
            if not args.dry_run and not args.force and done(name,split,seed):
                print(f"Skip completed {name} {split} seed={seed}",flush=True)
                continue
            rows=parts[split]
            loader=loaders(rows,dt,pt,de,pe,seed)
            folder=root/split
            if args.dry_run:
                fit(ns,loader,rows,seed,folder,device,True)
                continue
            folder.mkdir(parents=True)
            json_save(folder/"config.json",dict(model=name,split=split,seed=seed,
                       data_hashes=fingerprints(split), embedding_manifest=meta,
                       batch_size=BATCH,accumulation_steps=ACCUM,epochs=EPOCHS,lr=LR,
                       optimizer="Adam",loss="MSE",checkpoint_selection="upstream_mean_validation_batch_MSE",
                       pretrained_frozen=True,device=str(device),torch_version=str(torch.__version__),
                       scheduler=dict(name="ReduceLROnPlateau",patience=15,factor=.5,min_lr=1e-5),
                       early_stop_patience=30))
            with (folder/"train.log").open("w") as log, redirect_stdout(Tee(sys.stdout,log)), redirect_stderr(Tee(sys.stderr,log)):
                model,best,epochs,history=fit(ns,loader,rows,seed,folder,device)
                metrics={}
                tr=rows["train"]
                seen={(int(tr.drug_ids[i]),int(tr.drug_ids[j])) for i,j in tr.pair_row_indices}
                for part,r in rows.items():
                    pred,y,_=evaluate(model,loader[part],device)
                    if not np.array_equal(y,r.y): raise RuntimeError("Prediction order mismatch")
                    r.frame.assign(prediction=pred).to_csv(folder/f"{part}_predictions.csv",index=False)
                    pairs=pair_frame(r,pred,seen)
                    pairs.to_csv(folder/f"{part}_pairs.csv",index=False)
                    metrics[part]=regression_metrics(r.y,pred,r.pair_row_indices)
                    if part=="test":
                        selected_plots(pairs,history,folder/"figures")
                        # ADDA's plotting helper marks minimum global RMSE. TSEDTA
                        # actually selects the minimum mean validation-batch MSE.
                        # Replace only its convergence panel with the correct marker.
                        from src.plots import save
                        import matplotlib.pyplot as plt
                        fig,ax=plt.subplots(figsize=(5,4))
                        ax.plot(history.epoch,np.sqrt(history.train_loss),label="Train batch RMSE")
                        ax.plot(history.epoch,np.sqrt(history.val_loss),label="Validation batch RMSE")
                        ax.axvline(best,linestyle="--",color="gray",label="Selected checkpoint")
                        ax.set(xlabel="Epoch",ylabel="Square root of mean batch MSE (pKi)")
                        ax.legend(frameon=False,fontsize=8)
                        save(fig,folder/"figures","convergence")
                json_save(folder/"metrics.json",metrics)
                summary.append(dict(seed=seed,split=split,best_epoch=best,epochs_run=epochs,
                                    val_rmse=metrics["val"]["rmse"],**metrics["test"]))
                pd.DataFrame(summary).to_csv(root/"summary.csv",index=False)
                print(split,metrics["test"],flush=True)
            del model,loader
        if not args.dry_run: print("Finished:",root,flush=True)


