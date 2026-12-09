import tiktoken
import torch
from torch import nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


tokenizer = tiktoken.get_encoding("gpt2")  # pyright: ignore[reportUndefinedVariable]  # noqa: F821

batch = []

txt1 = "Every effort moves you"
txt2 = "Every day holds a"

batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)

torch.manual_seed(123)
tok_emb = nn.Embedding(50257, 5)  # vocabulary -> 5 features per token
x = tok_emb(batch)  # (2, 4) token IDs -> (2, 4, 5) float embeddings
print("Embeddings shape:", x.shape)

ln = LayerNorm(emb_dim=5)
out_ln = ln(x)  # normalizes each token over its 5 features

torch.set_printoptions(sci_mode=False)
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, keepdim=True, unbiased=False)
print("Mean:\n", mean)
print("Variance:\n", var)
