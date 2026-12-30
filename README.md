# ADDA: Predicting protein-dependent stereoselectivity of enantiomers

This release contains the finalized curated dataset and the exact supplied split
files, the paper ADDA configuration, three competitor implementations, and common
reporting, together with the completed paper results. ADDA separates the
mirror-invariant and mirror-antisymmetric ligand contributions to predict binding
affinities and stereoselectivity at a given protein target. It uses chirality-aware
Morgan fingerprints and frozen protein-sequence embeddings.

No embedding caches, model checkpoints or obsolete experiments are distributed.
No new dataset extraction or splitting is needed.

## Layout

```
ADDA/
  run_ADDA.py
  config.py
  data/
    processed/             Final curated CSVs
    splits/                Source partitions and paper evaluation subsets
    audit/                 Supplied curation audit
    embeddings/            ESM-C cache (generated locally)
  models/                  ADDA only
  src/                     Data, training, metrics and reporting
  results/paper/           ADDA paper results (runs generated locally)
  competitors/
    run_competitors.py
    AttentionDTA_TCBB/      Archived upstream files
    TSEDTA/                Archived upstream files
    embeddings/            Separate TSEDTA cache
    results/paper/         Complete four-model paper results
  tests/
```

## Data and evaluation

All data and partition files are immutable and verified against
`data/release_manifest.json` before running. The supplied audit's final dataset
contains **19,046 measurements, 14,536 ligand–target affinities, 7,268
pair–target comparisons, 8,582 ligands and 574 proteins**. Each split uses the
following number of enantiomer-pair–target comparisons:

| Evaluation | Training | Validation | Test |
|---|---:|---:|---:|
| Warm start | 5,083 | 403 | 782 |
| Protein cold start | 5,106 | 262 | 991 |

Warm: both the molecular pair and the protein occur in training. Protein cold:
the molecular pair occurs in training but the protein does not. These eligibility
rules are applied to the source validation and test partitions; the original
training sets remain intact. All four methods use the same eligible rows and the
same fixed split across the three initializations (42, 43, 44).

The JSON files in `data/splits/` are the source partitions. The files in
`data/splits/paper/` are the corresponding evaluation subsets. Both must
remain available because the code recomputes eligibility and verifies the
stored subsets. Do not regenerate or edit these files independently.
`.gitattributes` preserves the exact dataset bytes during Git checkout on
Windows and Linux. The audit directory documents the curation; its files are
also covered by the release manifest.

## 1. Run ADDA

Clone the repository or extract the release into a new directory. Run the
commands from the ADDA root. Install Python 3.11, a CUDA-compatible PyTorch
2.5.1 build and the dependencies in `requirements.txt`. Install the
EvolutionaryScale ESM package compatible with ESM-C 600M in this environment;
the ESM-C weights are obtained separately when generating embeddings. Do not
install `fair-esm` here. The exact ESM package version should match a working
ESM-C installation; the package is not pinned in the supplied training release.

```powershell
py -3.11 -m pip install -r requirements.txt
py -3.11 -m unittest discover -s tests
```

The commands below use PowerShell. For Linux, use the appropriate environment's
`python`. The `$old` path is relevant only for users reusing their existing
embeddings or competitor dependencies.

```powershell
$env:CUDA_VISIBLE_DEVICES="0"
$old = "$HOME\Downloads\ADDA_final_clean\ADDA_final"
py -3.11 -u run_ADDA.py --check
py -3.11 -u run_ADDA.py --prepare --no-symlinks
py -3.11 -u run_ADDA.py --dry-run --seed 42
py -3.11 -u run_ADDA.py
```

To avoid regenerating trusted ESM-C 600M embeddings, you can replace the prepare
command with:

```powershell
py -3.11 -u run_ADDA.py --prepare --reuse-embeddings "$old\data\embeddings" --source-proteins "$old\data\processed\proteins.csv" --no-symlinks
```

Reuse is allowed only for matching protein IDs and exact sequence strings, with
finite float32 arrays of the correct residue shape. The old cache must have been
produced by the original ESM-C 600M script. This check cannot retrospectively
authenticate the old encoder weights. Any missing embeddings are generated.

The default run is six trainings: three seeds on two splits. The architecture is
the existing paper C2 model: chirality-aware Morgan fingerprints (radius 3,
2048 bits), frozen ESM-C 600M per-residue embeddings, a shared molecular encoder,
even/odd decomposition, two protein projections, and two scaled dot products.
The loss is affinity MSE + 0.75 times signed-difference MSE; checkpoint selection
uses validation affinity RMSE. The training defaults remain unchanged.

## 2. Run competitors

Keep the earlier TSEDTA virtual environment and trusted Honda SMILES Transformer
dependency, including `vocab.pkl` and `trfm_12_23000.pkl`. They are not bundled.
TSEDTA uses **ESM-2 (650M, fair-esm)** rather than the ESM-C encoder of ADDA.
The previously used Honda hidden-state adapter is retained because the public
dependency lacks the authors' `return_hidden` interface. This is a documented
reproduction, not a verified byte-identical copy of the private encoder.
The two ESM Python packages must remain in separate environments.

Run all 18 competitor trainings (3 methods × 2 splits × 3 seeds) from the new
root, using the same CUDA device. TSEDTA prepares its own cache automatically.

```powershell
py -3.11 -u competitors\run_competitors.py --tsedta-python "$old\.venv-tsedta\Scripts\python.exe" --st-dir "$old\TSEDTA\honda\smiles_transformer"
```

To run the methods separately instead:

```powershell
py -3.11 -u competitors\run_competitors.py --model GraphDTA
py -3.11 -u competitors\run_competitors.py --model AttentionDTA
& "$old\.venv-tsedta\Scripts\python.exe" -u competitors\run_competitors.py --model TSEDTA --st-dir "$old\TSEDTA\honda\smiles_transformer"
```

For TSEDTA only, `--prepare` generates the embedding cache without training.
For a fresh installation, reuse the versions in the working environments or
consult the dependency lists; install CUDA PyTorch for your hardware first.
GraphDTA and AttentionDTA run in the ADDA training environment. On Linux,
replace `py -3.11` with the appropriate environment's `python`, backslashes with
slashes, and pass the actual TSEDTA executable (e.g. `/path/to/venv/bin/python`).
Use `export CUDA_VISIBLE_DEVICES=0` on Linux.

Competitor architectures, tokenization, and previously used training settings are
preserved. GraphDTA remains the chirality-blind affinity baseline (pair metrics
omitted in the manuscript table). TSEDTA retains its original validation
batch-MSE checkpoint rule, not ADDA's RMSE criterion.

## 3. Reports and optional paper ablation

The repository includes the completed three-seed results, which can be
inspected immediately. The default runs generate new checkpoints, histories,
metrics and train/validation/test predictions locally. The ADDA-only reports are in
`results/paper/all_seeds/`; individual competitor reports are under
`competitors/results/<model>/paper/all_seeds/`. The complete manuscript
comparison is generated in:

```
competitors/results/paper/all_seeds/
```

| File | Content |
|---|---|
| table1.tex, table1_dataset.csv | Final dataset affinity-difference distribution |
| table2.tex, table2_mean_sd.csv | Affinity RMSE, R², CI; difference RMSE, Pearson r; tie MAE, weak and strong preference accuracy |
| table_S6.tex, table_S6_joint_counts.csv | Joint accuracy using 0.5 pKi tolerance |
| ADDA_figure3.pdf / .png | Paper Figure 3: individual differences and shared measured-difference deciles |
| measured_decile_means.csv, figure3.tex | Figure 3 data and Overleaf figure block |
| pair_calibration.pdf / .png, figure_calibration.tex | Additional prediction-binned calibration analysis |
| metrics_by_seed.csv | All metrics for every seed, including overall preference accuracy |
| ensemble_pairs.csv, calibration_points.csv | Ensemble predictions and prediction-binned decile means |
| prediction_sources.csv | Relative paths of the original run files (not distributed) |

Table 2 uses the mean and sample standard deviation across all three runs (standard deviations in parentheses).
Joint accuracy and calibration use the average prediction for each enantiomer
across the same runs. The reporting code matches IDs, checks labels, then
recomputes metrics; a report cannot silently mix old splits or omit a seed.
Use `\usepackage{booktabs,graphicx}` for the supplied LaTeX.

Reproduce the paper Figure 3 directly from the distributed ensemble predictions
(without embeddings, checkpoints or training):

```powershell
py -3.11 -m src.paper_figure --report-dir competitors/results/paper/all_seeds
```

Regenerate the complete comparison after all local training runs are finished
(the published summaries are not a substitute for the original per-seed
prediction files):

```powershell
py -3.11 -u competitors\run_competitors.py --report-only
```

The optional supplementary lambda sweep is separate from the main benchmark.
No final-curation sweep results were supplied with the completed main comparison;
run this option to generate new results on the current dataset.
The reference 0.75 runs are reused if complete. The other six weights
(0, 0.25, 0.5, 1, 1.5, 2) train on both splits for all three seeds.

```powershell
py -3.11 -u run_ADDA.py --lambda-sweep
```

It writes a preference-accuracy bar chart with affinity-RMSE curve, and
corresponding numerical data in `results/paper/all_seeds/ablation/`.
The bars exclude measured ties; they represent accuracy of the preferred
enantiomer among comparisons with nonzero measured differences.

## Diagnostics and restarting

Both entry points accept `--seed 42`, `--split warm` or
`--split cold_protein`, and `--report-only`. Competitors also accept
`--model GraphDTA`, `--model AttentionDTA`, or `--model TSEDTA`.
Use `--dry-run` for a real one-batch forward/backward check.
The default invocation skips completed runs for the same model, split and seed;
interrupted/incomplete runs restart in a new timestamped folder. This is not
epoch-level resume. `--force` starts a new run even when the earlier one is complete.

The release includes only the finalized data and completed main-comparison
reports. To check the dataset and source integrity, run `run_ADDA.py --check`
and `python -m unittest discover -s tests`. Real GPU training requires your own
CUDA environment. Git ignores the generated embedding caches, checkpoints,
per-seed training outputs and virtual environments.

## Source provenance

AttentionDTA and TSEDTA source code files are preserved from the supplied
archives. Their training adapters map only our dataset and output format, with
the documented TSEDTA encoder compatibility adaptation. Data/audit files are
the user's final uploaded source. TSEDTA's public repository:
https://github.com/SunXu24Math/TSEDTA ; Honda SMILES Transformer:
https://github.com/DSPsleeporg/smiles-transformer .

## Data and third-party software

The curated dataset is derived from [BindingDB](https://www.bindingdb.org/).
See the original dataset records and curation audit for provenance. The
competitor sources and pretrained weights have their own applicable terms;
see [THIRD_PARTY.md](THIRD_PARTY.md). The original training release did not
include a project license. Confirm the lab's chosen license and all third-party
redistribution terms before making the repository public.
