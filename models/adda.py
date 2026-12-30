"""ADDA with Morgan fingerprints and one shared or two independent trainable protein heads."""
import math

import torch
from torch import nn

from config import ADDA_PARAMS, PROTEIN_EMB_DIM
from .encoders import ProjectionBlock, ProteinPool, CrossAttnBlock
from .encoders.morgan import BITS


class ADDAModel(nn.Module):
    def __init__(self, init_mu=0.0, *, self_attn=0, cross_attn=0, protein_heads=2):
        super().__init__()
        if self_attn not in (0, 1) or cross_attn not in (0, 1):
            raise ValueError("Expected zero or one layer for each attention setting.")
        if protein_heads not in (1, 2):
            raise ValueError("Expected one shared or two separate protein heads.")
        params = ADDA_PARAMS
        latent_dim = params['latent_dim']
        dropout = params['dropout']
        self.scale = math.sqrt(latent_dim)
        self.norm_p_in = nn.LayerNorm(PROTEIN_EMB_DIM)
        self.proj_p = ProjectionBlock(PROTEIN_EMB_DIM, params['proj_hidden'],
                                      latent_dim, dropout, params['num_proj_layers'])
        self.protein_self_attn = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=latent_dim, nhead=params['num_heads'],
                dim_feedforward=latent_dim * 4, dropout=dropout,
                batch_first=True, norm_first=True)
            for _ in range(1)
        ])
        self.norm_p_out = nn.LayerNorm(latent_dim)
        self.protein_pool = ProteinPool()
        self.protein_heads = nn.Linear(latent_dim * 2, latent_dim * protein_heads)
        self.n_protein_heads = protein_heads
        self.mu = nn.Parameter(torch.tensor(float(init_mu)))
        self.norm_d_in = nn.LayerNorm(BITS)
        self.proj_d = ProjectionBlock(BITS, params['proj_hidden'], latent_dim,
                                      dropout, params['num_proj_layers'])
        if not self_attn:
            self.protein_self_attn = nn.ModuleList()
        # Keep shared weights and the training RNG independent of cross-attention.
        with torch.random.fork_rng(devices=[]):
            self.cross_attn_blocks = nn.ModuleList([
                CrossAttnBlock(latent_dim, params['num_heads'], dropout)
                for _ in range(cross_attn)
            ])

    def _encode_protein(self, p, p_mask):
        p = self.proj_p(self.norm_p_in(p))
        for layer in self.protein_self_attn:
            p = layer(p, src_key_padding_mask=p_mask)
        return self.norm_p_out(p)

    def _encode_drug(self, batch, p_enc, p_mask):
        d = self.proj_d(self.norm_d_in(batch.x.unsqueeze(1)))
        for block in self.cross_attn_blocks:
            d = block(d, p_enc, p_mask)
        return d.squeeze(1).float()

    def forward(self, p, p_mask, drug_batch, mirror_batch):
        p_mask = p_mask.bool()
        p_enc = self._encode_protein(p, p_mask)
        a = self._encode_drug(drug_batch, p_enc, p_mask)
        b = self._encode_drug(mirror_batch, p_enc, p_mask)
        # Independent dropout must not create an odd signal for identical inputs.
        identical = (drug_batch.x == mirror_batch.x).all(dim=-1, keepdim=True)
        b = torch.where(identical, a, b)
        e, o = (a + b) / 2, (a - b) / 2
        h = self.protein_heads(self.protein_pool(p_enc, p_mask)).float()
        h_e, h_o = h.chunk(2, dim=-1) if self.n_protein_heads == 2 else (h, h)
        base = (e * h_e).sum(-1) / self.scale + self.mu
        shift = (o * h_o).sum(-1) / self.scale
        return base + shift, base - shift, 2 * shift
