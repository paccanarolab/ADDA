"""Byte-verified archived upstream sources; no architecture downloads at train time."""
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def check(folder,key):
    expected=json.loads((ROOT/'upstream_hashes.json').read_text())[key]
    for name,h in expected.items():
        raw=(folder/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:
            lf=raw.replace(b'\r\n',b'\n')
            if all(hashlib.sha256(b).hexdigest()!=h for b in (lf,lf.replace(b'\n',b'\r\n'))):
                raise ValueError(f'Upstream source changed: {folder/name}')
def verify_attentiondta(folder):
    check(folder,'AttentionDTA_TCBB')
def verify_tsedta(folder):
    check(folder,'TSEDTA')
