from wave import Wave_write

import torch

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

x_2 = inputs[1]
d_in = inputs.shape[1]  # = 3
d_out = 2

# Initialize weight matrices W_q, W_k and W_v
torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

# Berechne q, k und v vektor für x_2
query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value

# Keys and Values for all inputs
keys = inputs @ W_key
values = inputs @ W_value
print("keys:\n", keys)

# Berechne Attention score w22: q2 * keys
keys_2 = keys[1]
attn_score_22 = query_2.dot(keys_2)
print("attn_score_22:", attn_score_22)

# All attention scores for a viven query 2
attn_scores_2 = query_2 @ keys.T
print("attn_scores_2:", attn_scores_2)

# Attention weights = scaling the attention scores
d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print("attn_weights_2:", attn_weights_2)

# Berechnung des Context-Vectors z(2), indem wir die attention weights mit des
# jeweiligen Value-Vektroren der Input-Sequenz multiplizieren
z_2 = attn_weights_2 @ values
print("z_2", z_2)
