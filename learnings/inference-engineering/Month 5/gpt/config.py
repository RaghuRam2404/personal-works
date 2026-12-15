import torch
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size:int
    block_size:int
    n_embd:int
    n_head:int
    n_layer:int
    dtype:torch.dtype
    device:str = "cpu"
    dropout:float = 0.2
    
    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, f"n_head:{self.n_head} is not a divisor of n_embd:{self.n_embd}"
        
    def __repr__(self):
        fields = ", ".join(f"{k}={getattr(self, k)!r}"
                           for k in ("vocab_size", "block_size", "n_embd", "n_head", "dropout", "n_layer", "dtype", "device"))
        return f"{type(self).__name__}({fields})"