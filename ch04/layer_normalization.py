import torch

torch.manual_seed(123)

# create 2 training examples with 5 dimensions (features) each
batch_example = torch.randn(2, 5)

# Baue ein kleines neuronales Netzwerk, dass pro Feature 5 Werte entgennimmt
# und 6 Werte ausgiebt.
# Intern rechnet der layeer mit y = x @ W.T + b mit der Geweichtsmatrix W (6, 5)
layer = torch.nn.Sequential(torch.nn.Linear(5, 6), torch.nn.ReLU())

# Rechne alle Beispiel auf einmal
out = layer(batch_example)
print(out)

mean = out.mean(dim=-1, keepdim=True)
var = out.var(dim=-1, keepdim=True)

print("Mean:\n", mean)
print("Variance:\n", var)

out_norm = (out - mean) / torch.sqrt(var)
print("Normalized layer outputs:\n", out_norm)

mean = out.mean(dim=-1, keepdim=True)
var = out.var(dim=-1, keepdim=True)

torch.set_printoptions(sci_mode=False)
print("Mean:\n", mean)
print("Variance:\n", var)
