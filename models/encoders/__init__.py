"""Shared projection, protein pooling and attention blocks."""
import torch
import torch.nn as nn


class ProjectionBlock(nn.Module):
    """input -> (Linear -> ReLU -> Dropout) * (n-1) -> Linear -> LayerNorm."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                    dropout: float, num_layers: int = 2):
        super().__init__()
        layers = []
        current_dim = in_dim
        for _ in range(num_layers - 1):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            current_dim = hidden_dim
        layers.extend([
            nn.Linear(current_dim, out_dim),
            nn.LayerNorm(out_dim),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ProteinPool(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, p, p_mask):
        keep = (~p_mask).unsqueeze(-1).float()
        denom = keep.sum(dim=1).clamp(min=1.0)

        mean = (p * keep).sum(dim=1) / denom

        p_for_max = p.masked_fill(p_mask.unsqueeze(-1), float("-inf"))
        mx = p_for_max.max(dim=1).values
        
        # Defensive: rows fully padded would be -inf; replace with 0.
        mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)

        return torch.cat([mean, mx], dim=-1)

class CrossAttnBlock(nn.Module):
    """Drug-as-query cross-attention over protein, with FFN. Pre-norm residual."""

    def __init__(self, latent_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(latent_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim * 4, latent_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(latent_dim)

    def forward(self, d, p, p_mask):
        d_norm = self.attn_norm(d)
        attn_out, _ = self.cross_attn(query=d_norm, key=p, value=p, key_padding_mask=p_mask)
        d = d + self.attn_dropout(attn_out)
        d = d + self.ffn(self.ffn_norm(d))
        return d
