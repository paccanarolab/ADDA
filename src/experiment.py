"""Execute one experiment, save predictions, metrics, checkpoints and logs."""
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import PROCESSED, SPLITS
from src.splits import resolve_split


class Tee:
    """Write output to both the terminal and a log file."""
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, message):
        self.stream.write(message)
        self.file.write(message)
        self.flush()
        return len(message)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def isatty(self):
        return False


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str))


from src.reproducibility import fingerprints


def json_save(path, obj):
    """Convert non-finite values to null before saving valid JSON."""
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(json.dumps(clean(obj), indent=2, default=str, allow_nan=False))

def pair_frame(rows, pred, seen):
    """Store both affinities and signed differences for each enantiomer pair."""
    i, j = np.asarray(rows.pair_row_indices).T
    y = np.asarray(rows.y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    frame = pd.DataFrame(dict(
        protein_id=rows.prot_ids[i],
        drug_id_x=rows.drug_ids[i],
        drug_id_Px=rows.drug_ids[j],
        y_x=y[i],
        y_Px=y[j],
        pred_x=pred[i],
        pred_Px=pred[j],
    ))
    frame['delta_true'] = frame.y_x - frame.y_Px
    frame['delta_pred'] = frame.pred_x - frame.pred_Px
    frame['abs_delta_true'] = frame.delta_true.abs()
    frame['seen_pair'] = [
        (int(x), int(y)) in seen
        for x, y in zip(frame.drug_id_x, frame.drug_id_Px)
    ]
    return frame
