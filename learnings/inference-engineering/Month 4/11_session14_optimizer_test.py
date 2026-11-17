import torch
import torch.nn as nn
import torch.optim as opt

# %% 

## SGD by hand 
N, D = 256, 5
torch.manual_seed(0)
x = torch.randn((N, D))
w_true = torch.tensor([3.0, -2.0, 0.5, 0.0, 1.0]).unsqueeze(dim=1) #shape (D,)
y = x @ w_true + 0.1 * torch.randn(N) 
x.shape,w_true.shape, (x@w_true).shape

def loss_fn(w):
    return ((x@w - y)**2).mean() #simple mean squared error