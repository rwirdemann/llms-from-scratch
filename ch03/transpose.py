import torch

# Form (3,2)
queries = torch.tensor([[1, 4], [2, 5], [3, 6]])
keys = torch.tensor([[2, 3], [1, 4], [1, 3]])

# score[i,j] = queries[i] = keys[j]
score_00 = torch.dot(queries[0], keys[0])
print(score_00)
