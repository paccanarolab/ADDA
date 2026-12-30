"""Frozen configuration for the source-verified paper benchmark."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
EMBEDDINGS = DATA / "embeddings"
SPLITS = DATA / "splits"
RESULTS = ROOT / "results"
COMPETITORS = ROOT / "competitors"
COMPETITOR_RESULTS = COMPETITORS / "results"
SEED = 42
MAX_PROTEIN_LENGTH = 1024
PROTEIN_EMB_DIM = 1152
SPLIT_NAMES = ("warm", "cold_protein")
PARTITIONS = ("train", "val", "test")
PAPER_SEEDS = (42, 43, 44)
PAIR_WEIGHT = 0.75

ADDA_PARAMS = dict(proj_hidden=512, latent_dim=128, dropout=0.05,
                   num_proj_layers=2, num_heads=8,
                   num_protein_self_attn_layers=0, num_cross_attn_layers=0)
ADDA_TRAINING = dict(epochs=200, batch_size=64, lr=1e-4, patience=15,
                     weight_decay=1e-5, gradient_clip=1.0, fp32_train=False)
