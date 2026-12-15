import torch
import torch.nn as nn

from gpt.model import TransformerDecoder
from gpt.config import GPTConfig

config = GPTConfig(vocab_size=10, block_size=8, n_embd=6, n_head=3, n_layer=2, dtype=torch.float64, dropout=0.1)
model = TransformerDecoder(config)

# %%
torch.manual_seed(10)
model.eval()
with torch.inference_mode():
    P = 3
    ids = torch.randint(0, config.vocab_size, size=(1,P+1))
    logits = model(ids)
    
    cache = {}
    a = model(ids[:,:P], kv_cache=cache)
    b = model(ids[:,P:P+1], kv_cache=cache)
    
    assert torch.allclose(a[:,-1], logits[:, P-1])
    assert torch.allclose(b, logits[:, P])
    
    assert model.cache_length(cache) == P+1