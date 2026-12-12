import torch
from torch import nn

from ch03.causal_attention import CausalAttention


class MultiHeadAttention(nn.Module):
    mask: torch.Tensor

    def __init__(self, d_in, d_out, num_heads, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.num_heads = num_heads

        # Dimensionen pro head
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape  # 2, 6, 3
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Verteilung von d_out auf die Köpfe. Beispiel: d_out=4, num_heads=2
        # (b, num_tokens, d_out)  →  (b, num_tokens, num_heads, head_dim)
        # (2, 6, 4)               →  (2, 6, 2, 2)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # Umsortieren von "pro Token alle Köpfe" zu "pro Kopf alle Tokens".
        # Beispiel: 3 Tokens, 2 Köpfe (A, B), head_dim=2
        #   vorher (Tokens, Köpfe, Zahlen) = (3, 2, 2):
        #     "Your":    A:[1,2]  B:[3,4]
        #     "journey": A:[5,6]  B:[7,8]
        #     "starts":  A:[9,0]  B:[1,2]
        #   nachher (Köpfe, Tokens, Zahlen) = (2, 3, 2):
        #     A: [1,2] [5,6] [9,0]
        #     B: [3,4] [7,8] [1,2]
        # Gleiche Zahlen, nur anders gruppiert -> jeder Kopf rechnet seine Attention separat.
        # (b, num_tokens, num_heads, head_dim) => (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Dot-Product für jeden Head berechnen
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec


inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # Your     (x^1)
        [0.55, 0.87, 0.66],  # journey  (x^2)
        [0.57, 0.85, 0.64],  # starts   (x^3)
        [0.22, 0.58, 0.33],  # with     (x^4)
        [0.77, 0.25, 0.10],  # one      (x^5)
        [0.05, 0.80, 0.55],  # step     (x^6)
    ]
)

# two inputs with six tokens each; each token has embedding dimension 3
batch = torch.stack((inputs, inputs), dim=0)

torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(
    d_in=3, d_out=2, context_length=context_length, dropout=0.0, qkv_bias=False
)
context_vecs = ca(batch)
print(context_vecs)
print("context_vecs.shape:", context_vecs.shape)
