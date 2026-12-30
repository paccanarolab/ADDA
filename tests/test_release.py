"""CPU-only release checks, including a temporary synthetic reporting fixture.

Synthetic predictions verify the reporting pipeline only; never distributed as results.
"""
import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import COMPETITORS, PAPER_SEEDS, SPLIT_NAMES
from src.reproducibility import verify_release, fingerprints
from src.splits import resolve_split
from src.metrics import get_rm2, get_rmse
from src import runs
from src.reporting import build_report, dataset_table, lambda_report
from competitors.source_integrity import verify_attentiondta, verify_tsedta

class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=verify_release(structures=True)
    def test_metrics(self):
        self.assertAlmostEqual(get_rm2([1.,2.,3.],[1.,2.,3.]),1.,places=3)
    def test_upstream_and_tokenizers(self):
        import runpy
        from competitors import _tsedta as t
        verify_attentiondta(COMPETITORS/'AttentionDTA_TCBB')
        verify_tsedta(COMPETITORS/'TSEDTA')
        # Load pure tokenizer definitions without importing torch on the audit host.
        path=COMPETITORS/'AttentionDTA_TCBB'/'dataset.py'
        tree=ast.parse(path.read_text())
        include={'CHARISOSMISET','CHARPROTSET','label_smiles','label_sequence'}
        nodes=[n for n in tree.body if
            (isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id in include for x in n.targets))
            or (isinstance(n,ast.FunctionDef) and n.name in include)]
        ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
        drugs={k:ns['label_smiles'](s,ns['CHARISOSMISET'],132) for k,s in self.data.smiles.items()}
        proteins={k:ns['label_sequence'](s,ns['CHARPROTSET'],1200) for k,s in self.data.sequences.items()}
        self.assertLessEqual(max(map(len,self.data.smiles.values())),132)
        self.assertLessEqual(max(map(len,self.data.sequences.values())),1200)
        for split in SPLIT_NAMES:
            for ids in resolve_split(self.data,split).values():
                r=self.data.rows(ids)
                self.assertTrue(all(not np.array_equal(drugs[r.drug_ids[i]],drugs[r.drug_ids[j]]) for i,j in r.pair_row_indices))
                self.assertTrue(all(k in proteins for k in r.prot_ids))
        data,parts=t.protocol()
        tok,ds,ps,dt,pt=t.inputs(data,parts,COMPETITORS/'TSEDTA')
        audit=t.audit(parts,tok,ds,ps,dt,pt)
        self.assertTrue((audit.identical_raw_token_pairs==0).all())
        self.assertTrue(all(len(r)%32!=1 for p in parts.values() for r in p.values()))
        self.assertEqual(set(audit.pair_count),{5083,403,782,5106,262,991})
        # Exact artifact hashes are independently checked, but real forward passes need CUDA envs.
    def test_reporting(self):
        models=['GraphDTA','AttentionDTA','TSEDTA_encoder_adapter','ADDA']
        old=(runs.RESULTS,runs.COMPETITOR_RESULTS)
        try:
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp);runs.RESULTS=p/'adda';runs.COMPETITOR_RESULTS=p/'competitors'
                for model in models:
                    for split in SPLIT_NAMES:
                        r=self.data.rows(resolve_split(self.data,split)['test'])
                        for seed in PAPER_SEEDS:
                            folder=runs.model_root(model)/f'seed_{seed}'/'test-fixture'/split
                            folder.mkdir(parents=True)
                            pred=r.y.astype(float)+np.random.default_rng(seed).normal(0,.2,len(r))
                            r.frame.assign(prediction=pred).to_csv(folder/'test_predictions.csv',index=False)
                            (folder/'config.json').write_text(json.dumps({'data_hashes':fingerprints(split)}))
                            for f in ('metrics.json','checkpoint.pt','history.csv'):
                                (folder/f).touch()
                            (folder.parent/'summary.csv').touch()
                out=p/'paper';dataset_table(out);build_report(models,PAPER_SEEDS,out)
                scores=pd.read_csv(out/'metrics_by_seed.csv')
                self.assertEqual(len(scores),24)
                self.assertEqual(len(pd.read_csv(out/'calibration_points.csv')),60)
                self.assertEqual(set(pd.read_csv(out/'table_S6_joint_counts.csv').total),{782,991})
                self.assertEqual(len(pd.read_csv(out/'table2_mean_sd.csv')),8)
                self.assertTrue((out/'pair_calibration.pdf').is_file())
                for model in models:
                    build_report([model],PAPER_SEEDS,p/model)
                lambda_report([.75],PAPER_SEEDS,p/'ablation')
                # Ensure stale data is refused even if a completed directory exists.
                f=runs.completed_path('ADDA','warm',42).parent/'config.json'
                f.write_text('{}')
                with self.assertRaises(ValueError):runs.completed_path('ADDA','warm',42)
        finally:runs.RESULTS,runs.COMPETITOR_RESULTS=old

if __name__=='__main__':unittest.main()
