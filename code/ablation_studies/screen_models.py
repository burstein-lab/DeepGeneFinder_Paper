"""Per-ORF model of the equal-budget window-grid screen (Extended Data Fig. 1a), built from screen_blocks.py.

GridModel uses any subset of the windows up, start, end, down (inputs of absent windows are ignored) and scores each
ORF from its own windows, with no shared single-pass map. Trained checkpoints load strictly and give bit-identical
outputs to the development code.
"""
import torch
import torch.nn as nn

from screen_blocks import (
    VOCAB_SIZE,
    AttentionPooling,
    BoundaryPositionalEncoding,
    CodingRegionEncoder,
    NonCodingRegionEncoder,
    _coding_output_len,
)

class GridModel(nn.Module):
    def __init__(
        self,
        towers=("up", "start", "end", "down"),
        embedding_dim=64,
        tower_dim=128,
        non_coding_dilations=(1, 2, 4, 4, 8),
        coding_layers=3,
        pool_heads=8,
        classifier_hidden=96,
        n_features=4,
        dropout=0.1,
        non_coding_kernel=7,
        upstream_bp=126,
        orf_head_bp=30,
        orf_tail_bp=30,
        downstream_bp=126,
        use_se=True,
        **_ignored,
    ):
        super().__init__()
        self.towers = list(towers)
        self.embed = nn.Embedding(VOCAB_SIZE, embedding_dim, padding_idx=0)
        if "up" in self.towers:
            self.enc_up = NonCodingRegionEncoder(embedding_dim, tower_dim, dropout, kernel_size=non_coding_kernel,
                                                 dilations=non_coding_dilations, region_len=upstream_bp, use_se=use_se)
            self.pos_up = BoundaryPositionalEncoding(upstream_bp, tower_dim, right_aligned=True)
            self.pool_up = AttentionPooling(tower_dim, pool_heads)
        if "start" in self.towers:
            self.enc_start = CodingRegionEncoder(embedding_dim, tower_dim, dropout, num_layers=coding_layers, use_se=use_se)
            self.pos_start = BoundaryPositionalEncoding(_coding_output_len(orf_head_bp, 3), tower_dim)
            self.pool_start = AttentionPooling(tower_dim, pool_heads)
        if "end" in self.towers:
            self.enc_end = CodingRegionEncoder(embedding_dim, tower_dim, dropout, num_layers=coding_layers, use_se=use_se)
            self.pos_end = BoundaryPositionalEncoding(_coding_output_len(orf_tail_bp, 3), tower_dim, right_aligned=True)
            self.pool_end = AttentionPooling(tower_dim, pool_heads)
        if "down" in self.towers:
            self.enc_down = NonCodingRegionEncoder(embedding_dim, tower_dim, dropout, kernel_size=non_coding_kernel,
                                                   dilations=non_coding_dilations, region_len=downstream_bp, use_se=use_se)
            self.pos_down = BoundaryPositionalEncoding(downstream_bp, tower_dim, right_aligned=False)  # stop boundary at left
            self.pool_down = AttentionPooling(tower_dim, pool_heads)
        self.len_proj = nn.Sequential(nn.Linear(n_features, 32), nn.SiLU())
        w = tower_dim * len(self.towers) + 32
        self.head = nn.Sequential(
            nn.LayerNorm(w), nn.Linear(w, classifier_hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(classifier_hidden, classifier_hidden // 2), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(classifier_hidden // 2, 2),
        )

    @staticmethod
    def _adapt_mask(mask, target_len):
        L = int(mask.shape[1]); target_len = int(target_len)
        if L == target_len:
            return mask
        stride = max(1, round(L / target_len))
        return mask[:, ::stride][:, :target_len]

    def forward(self, x_up, x_start, x_end, x_down, fv):
        pooled = []
        if "up" in self.towers:
            pooled.append(self.pool_up(self.pos_up(self.enc_up(self.embed(x_up))), mask=(x_up != 0)))
        if "start" in self.towers:
            fs = self.enc_start(self.embed(x_start))
            pooled.append(self.pool_start(self.pos_start(fs), mask=self._adapt_mask(x_start != 0, fs.shape[1])))
        if "end" in self.towers:
            fe = self.enc_end(self.embed(x_end))
            pooled.append(self.pool_end(self.pos_end(fe), mask=self._adapt_mask(x_end != 0, fe.shape[1])))
        if "down" in self.towers:
            pooled.append(self.pool_down(self.pos_down(self.enc_down(self.embed(x_down))), mask=(x_down != 0)))
        return self.head(torch.cat(pooled + [self.len_proj(fv)], 1))
