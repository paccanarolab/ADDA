"""Read-only diagnostic of pre-curation ADDA data.

Run: python curation_audit.py /path/to/ADDA_final/data/processed --out audit.csv
The original five flags are retained. Two diagnostic additions:
- No shared assay: flag large absolute all-assay differences (default >= 2 pKi).
- Preference reversal: classify as negligible if either absolute difference
  is below the tolerance (default 0.3 pKi), otherwise substantial.
Flagged observations also include assay descriptions and per-measurement
Ki, reactant-set ID and DOI from the retained data, separately for x and Px.
Provide --assays with the same-release BindingDB_Assays.tsv (or its ZIP);
by default the script looks for it in data/raw beside data/processed.
All flags are review criteria, NOT exclusions. The tolerance is an operational
review threshold, not a validated estimate of experimental uncertainty.
"""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd


def read_assay_descriptions(path, wanted):
    """Join only by BindingDB's composite entry-assay ID, never by DOI."""
    table = pd.read_csv(path, sep="\t", dtype="string", keep_default_na=False,
                        encoding="utf-8-sig")
    # Accommodate header capitalization/underscores without guessing column order.
    headers = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in table.columns}
    def col(*names):
        return next((headers[n] for n in names if n in headers), None)

    composite = col("entryidassayid", "entryassayid")
    entry, assay = col("entryid"), col("assayid")
    description = col("assaydescription", "assaydesc", "description", "assaytext",
                      "assaydetails", "assaydescriptiontext")
    name = col("assayname", "name")
    if composite:
        ids = table[composite].str.strip()
    elif entry and assay:
        ids = table[entry].str.strip() + "_" + table[assay].str.strip()
    elif assay and table[assay].str.fullmatch(r"\d+_\d+").all():
        ids = table[assay].str.strip()
    else:
        raise ValueError(f"Cannot identify composite entry-assay IDs in {path}. Headers: {list(table.columns)}")
    if description is None:
        raise ValueError(f"Cannot identify the assay description column in {path}. Headers: {list(table.columns)}")

    subset = table.loc[ids.isin(wanted)].copy()
    subset["__key"] = ids.loc[subset.index]
    descriptions = {}
    for key, rows in subset.groupby("__key", sort=False):
        texts = []
        for _, row in rows.iterrows():
            title = row[name].strip() if name else ""
            desc = row[description].strip()
            if not desc:
                continue
            text = f"{title} — {desc}" if title and title != desc else desc
            if text not in texts:
                texts.append(text)
        if texts:
            # Preserve conflicting or multiple source descriptions rather than selecting one.
            descriptions[key] = "\nOR: ".join(texts)
    print(f"Assay descriptions: {len(descriptions)}/{len(wanted)} known flagged assay IDs matched ({path.name})")
    return descriptions


def assay_details(rows, descriptions, shared):
    """One readable block per assay with all its retained measurement rows."""
    lines = []
    for key, group in rows.groupby("assay_id", dropna=False, sort=False):
        if pd.isna(key):
            label = "Assay ID unavailable (cannot establish shared provenance)"
        else:
            label = f"Assay {key} ({'shared' if key in shared else 'not shared'})"
        text = descriptions.get(key, "[assay description unavailable]") if pd.notna(key) else "[assay description unavailable]"
        lines.append(f"{label}: {text}")
        for row in group.itertuples(index=False):
            rsid = getattr(row, "reactant_set_id", pd.NA)
            doi = getattr(row, "doi", pd.NA)
            lines.append(f"  Ki={row.affinity_nM} nM; pKi={row.affinity:.8g}; "
                         f"reactant_set_id={rsid if pd.notna(rsid) else 'unavailable'}; "
                         f"DOI={doi if pd.notna(doi) else 'unavailable'}")
    return "\n".join(lines)


def audit(folder, no_shared_gap=2.0, reversal_tol=0.3, assays_path=None):
    if not np.isfinite(no_shared_gap) or no_shared_gap <= 0:
        raise ValueError("no_shared_gap must be finite and positive")
    if not np.isfinite(reversal_tol) or reversal_tol < 0:
        raise ValueError("reversal_tol must be finite and nonnegative")
    raw = pd.read_csv(folder / 'affinities.csv', dtype={'assay_id':'string','reactant_set_id':'string','doi':'string'})
    pairs = pd.read_csv(folder / 'enantiomer_pairs.csv')
    drugs = pd.read_csv(folder / 'drugs.csv').set_index('drug_id')
    assert raw.affinity_nM.gt(0).all()
    assert np.allclose(raw.affinity, 9-np.log10(raw.affinity_nM))
    assert not pairs.duplicated(['pair_id','protein_id']).any()
    y = raw.groupby(['protein_id','drug_id']).affinity.mean()
    measurements = dict(tuple(raw.groupby(['protein_id','drug_id'])))
    means = raw.dropna(subset=['assay_id']).groupby(
        ['protein_id','drug_id','assay_id']).affinity.mean()
    assays = {k:v.droplevel([0,1]) for k,v in means.groupby(level=[0,1])}
    out = []
    seen = set()
    for r in pairs.itertuples(index=False):
        p,a,b = r.protein_id,r.drug_id_x,r.drug_id_Px
        assert a < b
        assert drugs.at[a,'mirror_smiles'] == drugs.at[b,'canonical_smiles']
        assert drugs.at[b,'mirror_smiles'] == drugs.at[a,'canonical_smiles']
        assert (p,a) not in seen and (p,b) not in seen
        seen.update([(p,a),(p,b)])
        current = y.loc[p,a]-y.loc[p,b]
        va,vb = assays.get((p,a)),assays.get((p,b))
        shared = va.index.intersection(vb.index) if va is not None and vb is not None else []
        av = va.loc[shared].to_numpy() if len(shared) else np.array([])
        bv = vb.loc[shared].to_numpy() if len(shared) else np.array([])
        delta = av-bv
        shared_mean = delta.mean() if len(delta) else np.nan
        rev = bool(len(delta) and shared_mean*current<0)
        # A sign flip is negligible for review if EITHER estimate is near zero.
        rev_negligible = bool(rev and min(abs(shared_mean), abs(current)) < reversal_tol)
        rev_substantial = bool(rev and not rev_negligible)
        # No shared assay makes J and other direct comparisons undefined.
        # A large unpaired difference is suspicious enough to review, not proof of error.
        no_shared = len(shared) == 0
        no_shared_large = bool(no_shared and abs(current) >= no_shared_gap)
        J = abs(shared_mean-current)
        large = bool(J>=2)
        contra = bool(len(delta)>1 and delta.min()<0<delta.max())
        swap = any(av[i]==bv[j] and bv[i]==av[j] and delta[i]*delta[j]<0
                   for i,j in combinations(range(len(delta)),2))
        # Candidate unit error: any two original values for the SAME ligand and target.
        # A 3-log-unit gap alone is not evidence of an incorrect unit.
        unit = False
        for d in (a,b):
            v = measurements[p,d].affinity.to_numpy()
            gaps = np.abs(v[:,None]-v[None,:])
            unit |= bool(np.any((gaps>=2.7)&(gaps<=3.3)))
        out.append(dict(pair_id=r.pair_id,protein_id=p,drug_id_x=a,drug_id_Px=b,
                        n_shared_assays=len(shared),delta_current=current,
                        delta_shared=shared_mean,J=J,large_discrepancy=large,preference_reversal=rev,
                        contradictory_assays=contra,exact_swap=swap,possible_unit_error=unit,
                        no_shared_assay=no_shared, no_shared_large_difference=no_shared_large,
                        preference_reversal_negligible=rev_negligible,
                        preference_reversal_substantial=rev_substantial,
                        no_shared_gap_threshold=no_shared_gap, reversal_tolerance=reversal_tol))
    assert len(seen)==len(y)==2*len(pairs)
    result = pd.DataFrame(out)
    cols=['preference_reversal','large_discrepancy','contradictory_assays','exact_swap','possible_unit_error']
    # Keep the original five-rule union for comparison with previous audits.
    result['any_original_flag']=result[cols].any(axis=1)
    result['any_implemented_flag']=result[cols+['no_shared_large_difference']].any(axis=1)
    print(f'Retained measurement rows: {len(raw)}')
    print(f'Aggregated affinities: {len(y)}; pair-protein observations: {len(pairs)}')
    print(f'Shared assays: {(result.n_shared_assays>0).sum()}')
    print(f'No-shared-assay large difference threshold: {no_shared_gap:g} pKi')
    print(f'Negligible preference reversal tolerance: {reversal_tol:g} pKi')
    print(result[cols+['no_shared_assay','no_shared_large_difference',
                       'preference_reversal_negligible','preference_reversal_substantial',
                       'any_original_flag','any_implemented_flag']].sum().to_string())
    print(f'Newly flagged observations: {(result.any_implemented_flag & ~result.any_original_flag).sum()}')

    # Enrich flagged pairs only, preserving one CSV row per pair-protein observation.
    flagged = result[result.any_implemented_flag]
    wanted = set()
    for r in flagged.itertuples(index=False):
        for d in (r.drug_id_x, r.drug_id_Px):
            wanted.update(measurements[r.protein_id, d].assay_id.dropna())
    if assays_path is None:
        raw_dir = folder.parent / "raw"
        candidates = [raw_dir / "BindingDB_Assays_202612.tsv",
                      raw_dir / "BindingDB_Assays_202612_tsv.zip"]
        assays_path = next((p for p in candidates if p.is_file()), None)
    if assays_path is not None:
        descriptions = read_assay_descriptions(Path(assays_path), wanted)
    else:
        warnings.warn("No BindingDB_Assays.tsv or 202612 archive found. "
                      "Assay IDs, Ki and DOI are included, but descriptions are unavailable. "
                      "Use --assays with the same-release assay table.")
        descriptions = {}
    result["assay_details_x"] = ""
    result["assay_details_Px"] = ""
    for r in flagged.itertuples():
        x = measurements[r.protein_id, r.drug_id_x]
        px = measurements[r.protein_id, r.drug_id_Px]
        shared = set(x.assay_id.dropna()).intersection(px.assay_id.dropna())
        result.at[r.Index, "assay_details_x"] = assay_details(x, descriptions, shared)
        result.at[r.Index, "assay_details_Px"] = assay_details(px, descriptions, shared)
    return result

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('processed',type=Path)
    ap.add_argument('--out',type=Path,default=Path('audit.csv'))
    ap.add_argument('--no-shared-gap',type=float,default=2.0,
                    help='Flag |delta_current| >= this value without shared assays (default: 2 pKi)')
    ap.add_argument('--reversal-tol',type=float,default=0.3,
                    help='Classify reversals as negligible if either magnitude is below this value (default: 0.3 pKi)')
    ap.add_argument('--assays',type=Path,
                    help='Same-release BindingDB_Assays.tsv or ZIP (default: lookup in data/raw)')
    args=ap.parse_args()
    # Never overwrite the source dataset or description table with the audit CSV.
    protected = [args.processed / n for n in ('affinities.csv','enantiomer_pairs.csv','drugs.csv','proteins.csv')]
    for path in (args.processed.parent / 'raw').glob('*'):
        protected.append(path)
    if args.assays:
        protected.append(args.assays)
    if args.out.resolve() in {p.resolve() for p in protected}:
        ap.error("--out must not overwrite a dataset or assay source file")
    audit(args.processed, no_shared_gap=args.no_shared_gap,
          reversal_tol=args.reversal_tol, assays_path=args.assays).to_csv(args.out,index=False)
