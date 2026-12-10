from torch import nn
import torch

from ch03.multi_head_attention import MultiHeadAttention
from ch04.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.mha = MultiHeadAttention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            context_length=cfg.context_length,
            num_heads=cfg.n_heads,
            dropout=cfg.dropout_rate,
            qkv_bias=cfg.qkv_bias,
        )

        self.ff = FeedForward(cfg)
        self.pre_attention_norm = nn.LayerNorm(cfg.emb_dim)
        self.pre_ff_norm = nn.LayerNorm(cfg.emb_dim)
        self.drop_shortcut = nn.Dropout(cfg.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x

        x = self.pre_attention_norm(x)
        x = self.mha(x)
        x = self.drop_shortcut(x)

        x = x + shortcut
        shortcut = x

        x = self.pre_ff_norm(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x
