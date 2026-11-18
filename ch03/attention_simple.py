import torch

# die weights der embeddings sind ausgedacht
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

# wir berechnen die Attention Scores für das zweite token, indem wir dessen
# embedding mit dem embedding aller anderen Tokens der Sequenz multiplizieren.
# Der Attention Score sagt aus, wie sehr das betrachtet Token zum jeweils
# anderen in Beziehung steht.
query = inputs[1]  # journey
attn_scores2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores2[i] = torch.dot(query, x_i)
print(
    "Attention Scores :", attn_scores2
)  # [0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865]

# journey hat die höchste Aufmerksamkeit zu sich selber, gefolgt von starts.

# Normalisierung dr Attention Scores zu Gewichten, so dass deren Summe 1
# beträgt.
attn_weights_2_tmp = attn_scores2 / attn_scores2.sum()
print("Attention Weights:", attn_weights_2_tmp)
print("Sum              :", attn_weights_2_tmp.sum())

# Oder Standard: Softmax
attn_weights_2 = torch.softmax(attn_scores2, dim=0)
print("Attention Weights Softmax:", attn_weights_2)
print("Sum Softmax              :", attn_weights_2.sum())

# Kontext Vektor z_2 für x(2) berechnen
# z_2 = x_1 * a2_1
query = inputs[1]  # journey
z_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    z_2 += attn_weights_2[i] * x_i
print("z_2", z_2)

# Attention scores für gesamten input berechnen
attn_scores = torch.empty(6, 6)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        attn_scores[i, j] = torch.dot(x_i, x_j)
print(attn_scores)

# oder einfacher
attn_scores = inputs @ inputs.T
print(attn_scores)

# Normalisierung: Softmax zeilenweise anwenden (dim=-1 = letzte Dimension,
# also über die Spalten). Jede Zeile i enthält danach die Attention Weights
# von Token i zu allen Tokens der Sequenz, und jede Zeile summiert sich zu 1.
attn_weights = torch.softmax(attn_scores, dim=-1)
print(attn_weights)

# Alle Kontextvektoren auf einmal berechnen: (6x6) @ (6x3) -> (6x3).
# Zeile i des Ergebnisses ist die gewichtete Summe aller Input-Embeddings,
# gewichtet mit den Attention Weights aus Zeile i, also z_i = Σ_j a_ij * x_j.
# Das ist dasselbe wie die for-Schleife für z_2 oben, nur für alle Tokens
# gleichzeitig. Zeile 1 (Index 1) entspricht daher genau z_2.
all_context_vecs = attn_weights @ inputs
print("Context Vecs:\n", all_context_vecs)
