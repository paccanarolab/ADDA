"""Build ADDA paper tables and calibration from ID-matched test predictions.

The default comparison requires all three seeds of all four methods. Use
--models TSEDTA for a standalone report, or --seed 42 for a draft only.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS, COMPETITOR_RESULTS, PAIR_WEIGHT, PAPER_SEEDS, SPLIT_NAMES
from src.dataset import AffinityData
from src.splits import resolve_split
from src.metrics import regression_metrics
from src.reproducibility import check_reference_data, verify_release
from src.runs import completed_path, done

MODELS=("GraphDTA","AttentionDTA","TSEDTA","ADDA")
ALL_MODELS=(*MODELS,"TSEDTA_encoder_adapter")
KEYS=["drug_id","protein_id"]
METRICS=("rmse","r2","ci","pair_delta_rmse","pair_delta_pearson_r",
         "pair_null_mae","pair_weak_sign_acc","pair_strong_sign_acc")
COLORS={"ADDA":"#00847E","AttentionDTA":"#BB531D","TSEDTA":"#5067A0",
        "TSEDTA_encoder_adapter":"#5067A0"}
MARK={"ADDA":"o","AttentionDTA":"s","TSEDTA":"^","TSEDTA_encoder_adapter":"^"}
LABELS={"warm":"Warm start","cold_protein":"Protein cold start"}
OUTCOMES=("both_and_difference","difference_only","affinities_only","neither")
OUTLABELS=("Both affinities and difference","Difference only","Both affinities only","Neither criterion")


def display(model):
    return {"ADDA":"ADDA ($\\lambda=0.75$)","TSEDTA_encoder_adapter":"TSEDTA"}.get(model,model)


def prediction(model,split,seed,expected,lam=PAIR_WEIGHT):
    path=completed_path(model,split,seed,lam)
    f=pd.read_csv(path).set_index(KEYS)
    if not f.index.is_unique or len(f)!=len(expected) or not expected.index.isin(f.index).all():
        raise ValueError(f"Test identifiers do not match the finalized split: {path}")
    f=f.loc[expected.index]
    if not np.allclose(f.affinity,expected.affinity,rtol=0,atol=1e-6):
        raise ValueError(f"Test labels differ: {path}")
    y=f.prediction.to_numpy(float)
    if not np.isfinite(y).all():raise ValueError(f"Nonfinite predictions: {path}")
    return y,path


def write_tex(stats,joint,models,seeds,out):
    # Data and figure are also supplied as CSV/PDF, not only LaTeX.
    def cell(value,sd,bold=False,pct=False):
        if not np.isfinite(value): return "--"
        factor=100 if pct else 1
        s=f"{value*factor:.3f}"
        if bold: s=r"\textbf{"+s+"}"
        if len(seeds)>1 and np.isfinite(sd):
            return r"\shortstack[c]{"+s+r"\\{\scriptsize$\pm "+f"{sd*factor:.3f}"+r"$}}"
        return s
    rows=[r"\begin{table*}[t]",r"\centering",r"\caption{Binding affinity and stereoselectivity prediction. Values are mean $\pm$ sample standard deviation across independent runs.}" if len(seeds)>1 else r"\caption{Binding affinity and stereoselectivity prediction (single-run draft).}",
          r"\label{tab:adda-affinity}",r"\footnotesize",r"\setlength{\tabcolsep}{2pt}",
          r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}",r"\toprule",
          r"& \multicolumn{3}{c}{Binding affinity} & \multicolumn{2}{c}{Signed difference} & \multicolumn{3}{c}{Stereoselectivity by $\delta$} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}",
          r"& \multicolumn{3}{c}{$y$} & \multicolumn{2}{c}{$\Delta y$} & $\delta=0$ & $0<\delta<1$ & $\delta\geq1$ \\",
          r"Method & RMSE$\downarrow$ & $R^2\uparrow$ & CI$\uparrow$ & RMSE$\downarrow$ & $r\uparrow$ & MAE$\downarrow$ & Acc. (\%)$\uparrow$ & Acc. (\%)$\uparrow$ \\",r"\midrule"]
    for split in SPLIT_NAMES:
        rows.append(r"\multicolumn{9}{@{}l}{\textit{"+LABELS[split]+r"}}\\")
        block=stats[stats.split==split].set_index("model")
        best={}
        for k in METRICS:
            v=block[k+"_mean"]
            best[k]=v.min() if k in {"rmse","pair_delta_rmse","pair_null_mae"} else v.max()
        for model in models:
            r=block.loc[model]
            fields=[cell(r[k+"_mean"],r[k+"_std"],np.isfinite(r[k+"_mean"]) and r[k+"_mean"]==best[k],
                         k in {"pair_weak_sign_acc","pair_strong_sign_acc"}) for k in METRICS]
            rows.append(" & ".join([display(model),*fields])+r" \\")
        if split!=SPLIT_NAMES[-1]: rows.append(r"\midrule")
    rows.extend([r"\bottomrule",r"\end{tabular*}",r"\end{table*}"])
    if "TSEDTA_encoder_adapter" in models:
        rows.insert(-1, r"\par\smallskip\footnotesize TSEDTA uses the documented SMILES Transformer hidden-state adapter.")
    (out/"table2.tex").write_text("\n".join(rows)+"\n",encoding="utf8")
    pmods=[m for m in models if m!="GraphDTA"]
    if not pmods: return
    n=len(pmods)
    rows=[r"\begin{table*}[t]",r"\centering",r"\caption{Joint accuracy of individual affinities and their signed difference. Both affinity errors and the difference error are compared with a tolerance of 0.5 pKi units. Predictions are averaged across the included runs before evaluation.}",r"\label{tab:adda-joint}",
          r"\footnotesize",r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l"+"c"*(2*n)+r"@{}}",r"\toprule",
          r"& \multicolumn{"+str(n)+r"}{c}{Warm start} & \multicolumn{"+str(n)+r"}{c}{Protein cold start} \\",
          r"\cmidrule(lr){2-"+str(n+1)+r"}\cmidrule(l){"+str(n+2)+"-"+str(2*n+1)+"}",
          "Criterion & "+" & ".join([display(m) for _ in SPLIT_NAMES for m in pmods])+r" \\",r"\midrule"]
    j=joint.set_index(["split","model"])
    for key,label in zip(OUTCOMES,OUTLABELS):
        els=[label]
        for split in SPLIT_NAMES:
            vals=[int(j.loc[(split,m),key]) for m in pmods]
            best=min(vals) if key=="neither" else max(vals) if key=="both_and_difference" else None
            for m,count in zip(pmods,vals):
                total=int(j.loc[(split,m),"total"])
                s=f"{count} ({100*count/total:.2f}\\%)"
                els.append(r"\textbf{"+s+"}" if count==best else s)
        rows.append(" & ".join(els)+r" \\")
    rows.append("Total & "+" & ".join(str(int(j.loc[(s,m),"total"])) for s in SPLIT_NAMES for m in pmods)+r" \\")
    rows.extend([r"\bottomrule",r"\end{tabular*}",r"\end{table*}"])
    (out/"table_S6.tex").write_text("\n".join(rows)+"\n",encoding="utf8")


def calibration(points,out):
    """Journal-style small multiples; all panels use a common numerical scale."""
    if points.empty:return
    from matplotlib.ticker import MultipleLocator, FuncFormatter
    from matplotlib.lines import Line2D
    from matplotlib import font_manager
    names={f.name for f in font_manager.fontManager.ttflist}
    font=next((f for f in ('Arial','Liberation Sans','Helvetica','DejaVu Sans') if f in names),'sans-serif')
    plt.rcParams.update({'font.family':font,'font.size':8,'axes.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
        'pdf.fonttype':42,'mathtext.fontset':'stixsans','xtick.major.size':3,
        'ytick.major.size':3,'xtick.minor.size':1.8,'ytick.minor.size':1.8,
        'axes.edgecolor':'#343434','xtick.color':'#333333','ytick.color':'#333333'})
    models=[m for m in ('ADDA','AttentionDTA','TSEDTA','TSEDTA_encoder_adapter') if m in set(points.model)]
    n=len(models)
    limit=max(1.5,float(np.ceil(max(points.predicted.abs().max(),points.measured.abs().max())*2)/2))
    step=1 if limit<=3 else max(1,round(limit/2))
    fig,axs=plt.subplots(2,n,figsize=(max(4.0,2.35*n),5.05),sharex=True,sharey=True,squeeze=False)
    fig.subplots_adjust(left=.108 if n>1 else .22,right=.988,bottom=.105,top=.852,wspace=.12,hspace=.36)
    for idx,split in enumerate(SPLIT_NAMES):
        for j,m in enumerate(models):
            ax=axs[idx,j];q=points[(points.split==split)&(points.model==m)].sort_values('bin')
            ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal')
            for axis in (ax.xaxis,ax.yaxis):
                axis.set_major_locator(MultipleLocator(step))
                axis.set_minor_locator(MultipleLocator(step/2))
                axis.set_major_formatter(FuncFormatter(lambda x,p:f"{x:g}".replace("-","−")))
            ax.set_axisbelow(True);ax.grid(color='#e4e4e4',lw=.48)
            ax.axhline(0,color='#b7b7b7',lw=.63);ax.axvline(0,color='#b7b7b7',lw=.63)
            ax.plot([-limit,limit],[-limit,limit],color='#777777',ls=(0,(3.6,2.5)),lw=.8)
            ax.plot(q.predicted,q.measured,marker=MARK[m],ms=3.5 if m.startswith('TSEDTA') else 4,
                    lw=1.18,color=COLORS[m],markeredgecolor='white',markeredgewidth=.42,zorder=4)
            ax.tick_params(labelleft=(j==0),labelbottom=(idx==1),pad=3)
            ax.set_title('TSEDTA' if m.startswith('TSEDTA') else m,fontsize=9.2,pad=5)
    fig.canvas.draw()
    for idx,split in enumerate(SPLIT_NAMES):
        bb=axs[idx,0].get_position();y=bb.y1+.075
        fig.text(bb.x0,y,'ab'[idx],fontsize=12,fontweight='bold',va='center')
        fig.text(bb.x0+(.055 if n==1 else .032),y,LABELS[split],fontsize=10.2,fontweight='bold',va='center')
    fig.text(.035,.494,r'Mean measured difference ($\Delta y$)',rotation=90,va='center',ha='center',fontsize=9.2)
    fig.text(.548,.025,r'Mean predicted difference ($\Delta\hat{y}$)',ha='center',va='center',fontsize=9.2)
    fig.legend(handles=[Line2D([0],[0],color='#777777',ls=(0,(3.6,2.5)),lw=.8,label='Perfect calibration')],
        loc='upper right',bbox_to_anchor=(.985,.954),frameon=False,fontsize=8,handlelength=2.6,borderaxespad=0)
    for ext in ('pdf','png'):fig.savefig(out/f'pair_calibration.{ext}',dpi=300,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)


def build_report(models,seeds,out):
    if len(set(models))!=len(models) or ({'TSEDTA','TSEDTA_encoder_adapter'}<=set(models)):
        raise ValueError("Duplicate or mixed TSEDTA modes")
    data=verify_release(verbose=False)
    scores=[];joint=[];points=[];pred_rows=[];sources=[]
    for split in SPLIT_NAMES:
        parts=resolve_split(data,split)
        check_reference_data(split,tuple(len(parts[p])//2 for p in ("train","val","test")))
        r=data.rows(parts["test"])
        expected=r.frame.set_index(KEYS)
        y=r.y.astype(np.float64)
        i,j=np.asarray(r.pair_row_indices).T
        for model in models:
            preds=[]
            for seed in seeds:
                pred,path=prediction(model,split,seed,expected)
                preds.append(pred)
                scores.append(dict(split=split,model=model,seed=seed,
                                   **regression_metrics(y,pred,r.pair_row_indices if model!="GraphDTA" else [])))
                sources.append(dict(split=split,model=model,seed=seed,path=str(path)))
            if model=="GraphDTA":continue
            pred=np.mean(preds,axis=0); e=pred-y
            dt=y[i]-y[j];dp=pred[i]-pred[j]
            both=np.maximum(abs(e[i]),abs(e[j]))<=.5
            diff=abs(e[i]-e[j])<=.5
            joint.append(dict(split=split,model=model,total=len(i),
                both_and_difference=int(sum(both&diff)),difference_only=int(sum(~both&diff)),
                affinities_only=int(sum(both&~diff)),neither=int(sum(~both&~diff))))
            for bin,idx in enumerate(np.array_split(np.argsort(dp,kind="mergesort"),10),1):
                points.append(dict(split=split,model=model,bin=bin,count=len(idx),
                                   predicted=dp[idx].mean(),measured=dt[idx].mean()))
            pred_rows.append(pd.DataFrame(dict(split=split,model=model,protein_id=r.prot_ids[i],
                       drug_id_x=r.drug_ids[i],drug_id_Px=r.drug_ids[j],y_x=y[i],y_Px=y[j],
                       pred_x=pred[i],pred_Px=pred[j],delta_true=dt,delta_pred=dp)))
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(scores)
    for k in METRICS:
        if k not in df:df[k]=np.nan
    keys=[k for k in df.columns if k not in {"split","model","seed"}]
    stats=df.groupby(["split","model"],sort=False)[keys].agg(["mean","std"])
    stats.columns=["_".join(k) for k in stats.columns]
    stats=stats.reset_index()
    df.to_csv(out/"metrics_by_seed.csv",index=False)
    stats.to_csv(out/"table2_mean_sd.csv",index=False)
    jc=pd.DataFrame(joint)
    for k in OUTCOMES:
        if len(jc):jc[k+"_pct"]=100*jc[k]/jc.total
    jc.to_csv(out/"table_S6_joint_counts.csv",index=False)
    pd.DataFrame(sources).to_csv(out/"prediction_sources.csv",index=False)
    pt=pd.DataFrame(points)
    pt.to_csv(out/"calibration_points.csv",index=False)
    if pred_rows:pd.concat(pred_rows,ignore_index=True).to_csv(out/"ensemble_pairs.csv",index=False)
    write_tex(stats,jc,models,seeds,out)
    calibration(pt,out)
    if len(pt):
        (out/'figure_calibration.tex').write_text(r"""\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{pair_calibration.pdf}
\caption{Calibration of predicted affinity differences for warm-start and protein-cold-start evaluation. For each method, test comparisons are ranked by the predicted signed difference and divided into ten nearly equal-sized groups. Each marker represents the mean predicted and mean measured difference in one group. The dashed line denotes perfect calibration.}
\label{fig:adda-calibration}
\end{figure*}
""",encoding='utf-8')
    print(stats[["split","model",*[k+"_mean" for k in METRICS]]].round(3).to_string(index=False))
    if len(jc):print(jc[["split","model","total",*OUTCOMES]].to_string(index=False))
    print("Report:",out)



def dataset_table(out):
    data=verify_release(verbose=False)
    rows=data.rows(np.arange(len(data.affinities)))
    i,j=np.asarray(rows.pair_row_indices).T
    y=rows.y.astype(float)
    delta=np.abs(y[i]-y[j])
    counts=[('None',int((delta==0).sum())),('Weak',int(((delta>0)&(delta<1)).sum())),('Strong',int((delta>=1).sum()))]
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(category=k,count=v,share_percent=100*v/len(delta)) for k,v in counts]).to_csv(out/'table1_dataset.csv',index=False)
    tex=[r'\begin{table}[t]',r'\centering',r'\caption{Distribution of absolute affinity differences ($\delta=|\Delta y|$) for the final curated dataset.}',r'\label{tab:adda_differences}',r'\small',r'\begin{tabular}{llrr}',r'\toprule',r'Difference & Criterion & Count & Share (\%) \\',r'\midrule']
    for (k,v),criterion in zip(counts,[r'$\delta=0$',r'$0<\delta<1$',r'$\delta\geq1$']):
        tex.append(f'{k} & {criterion} & {v:,} & {100*v/len(delta):.2f} '+r'\\')
    tex += [f'Total & & {len(delta):,} & 100.00 '+r'\\',r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (out/'table1.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')

def report_if_ready(models,seeds,out,required=False):
    missing=[(m,s,k) for m in models for s in SPLIT_NAMES for k in seeds if not done(m,s,k)]
    if missing:
        msg='Report not yet complete; missing: '+', '.join(f'{m}/{s}/{k}' for m,s,k in missing)
        if required:raise FileNotFoundError(msg)
        print(msg,flush=True);return False
    dataset_table(out)
    build_report(models,seeds,out)
    return True

def lambda_report(weights,seeds,out):
    data=verify_release(verbose=False)
    records=[]
    for lam in weights:
        for split in SPLIT_NAMES:
            r=data.rows(resolve_split(data,split)['test'])
            expected=r.frame.set_index(KEYS)
            for seed in seeds:
                p,_=prediction('ADDA',split,seed,expected,lam)
                records.append(dict(split=split,seed=seed,lambda_weight=lam,
                    **regression_metrics(r.y,p,r.pair_row_indices)))
    out.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(records);df.to_csv(out/'lambda_metrics_by_seed.csv',index=False)
    metrics=['rmse','pair_sign_acc','pair_delta_rmse','pair_delta_pearson_r']
    stat=df.groupby(['split','lambda_weight'])[metrics].agg(['mean','std'])
    stat.columns=['_'.join(c) for c in stat.columns];stat=stat.reset_index()
    stat.to_csv(out/'lambda_mean_sd.csv',index=False)
    plt.rcParams.update({'font.family':'sans-serif','font.size':9,'pdf.fonttype':42,'axes.spines.top':False})
    fig,axs=plt.subplots(1,2,figsize=(7.3,3.4))
    for idx,(ax,split) in enumerate(zip(axs,SPLIT_NAMES)):
        q=stat[stat.split==split].sort_values('lambda_weight');x=np.arange(len(q))
        err=q.pair_sign_acc_std.fillna(0)*100;acc=q.pair_sign_acc_mean*100
        ax.bar(x,acc,yerr=err if len(seeds)>1 else None,capsize=2,color=['#00857E' if l==.75 else '#b7c8c9' for l in q.lambda_weight],width=.67)
        ax.set(xticks=x,xticklabels=[f'{v:g}' for v in q.lambda_weight],xlabel=r'$\lambda$',ylabel='Preference accuracy (%)',ylim=(0,100))
        other=ax.twinx();other.errorbar(x,q.rmse_mean,yerr=q.rmse_std.fillna(0) if len(seeds)>1 else None,color='#b85b25',marker='o',ms=3,capsize=2,lw=1.2)
        other.set_ylabel('Affinity RMSE (pKi)',color='#b85b25');other.tick_params(axis='y',colors='#b85b25')
        ax.set_title(f"{'ab'[idx]}  {LABELS[split]}",loc='left',fontweight='bold')
    fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(out/f'lambda_ablation.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
