import torch
from torch import nn

class Embedding(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.emb_table = nn.Embedding(config.vocab_size, config.n_embd, dtype=config.dtype)
        self.position_emb_table = nn.Embedding(config.block_size, config.n_embd, dtype=config.dtype)

    def forward(self, x):
        B, T = x.shape
        assert T <= self.position_emb_table.num_embeddings, f"block_size is less than the Token count in the input"
        out = self.emb_table(x) + self.position_emb_table(torch.arange(0, T, 1))
        return out

class FeedForward(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.ln1 = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd*4, dtype=config.dtype),
            nn.GELU()
        )
        self.ln2 = nn.Sequential(
            nn.Linear(config.n_embd*4, config.n_embd, dtype=config.dtype),
            nn.Dropout(p=config.dropout)
        )
    
    def forward(self, x):
        out = self.ln2(self.ln1(x))
        return out


class CausalSelfAttention(nn.Module):
    
    def __init__(self, config, persist=False): 
        super().__init__()
        self.n_embd = config.n_embd # C
        self.n_head = config.n_head # H
        self.block_size = config.block_size # == T as of now
        self.dropout = config.dropout # dropout ratio
        
        assert config.n_embd % config.n_head == 0
        
        self.register_buffer("mask", 
                             torch.tril(torch.ones((config.block_size, config.block_size), dtype=torch.bool)),
                             persistent=persist)
        self.Wq = nn.Linear(config.n_embd, config.n_embd, bias=False, dtype=config.dtype)
        self.Wk = nn.Linear(config.n_embd, config.n_embd, bias=False, dtype=config.dtype)
        self.Wv = nn.Linear(config.n_embd, config.n_embd, bias=False, dtype=config.dtype)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False, dtype=config.dtype)
        
        self.D = config.n_embd // config.n_head # D = C // H
        
        self.attn_dropout = nn.Dropout(p = config.dropout)
        self.residual_dropout = nn.Dropout(p = config.dropout)
        
    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(dim=0) 
        
        # here Dq, Dk, Dv are all same as of self.D
        
        B, T, C = x.shape
        assert T <= self.block_size, f"{T=} exceeds {self.block_size=}"
        H = self.n_head
        Dq, Dk, Dv = self.D, self.D, self.D
        
        Q = self.Wq(x)
        Qh = Q.view(B, T, H, Dq).transpose(1,2) # B H T Dq
        K = self.Wk(x)
        Kh = K.view(B, T, H, Dk).transpose(1,2) # B H T Dk
        V = self.Wv(x)
        Vh = V.view(B, T, H, Dv).transpose(1,2) # B H T Dv
        
        scores = Qh @ Kh.transpose(2,3) 
        scaled_scores = scores / Dk ** 0.5
        mask = ~self.get_buffer("mask")[:T, :T]
        masked_scores = torch.masked_fill(scaled_scores, mask, value=float("-inf"))
        weights = torch.softmax(masked_scores, dim=3)
        self.last_weights = weights
        attention_weights = self.attn_dropout(weights)
        
        pre_out = attention_weights @ Vh
        concat = pre_out.transpose(1,2).contiguous().view(B, T, C)
        self.last_y = concat
        y = self.c_proj(concat)
        last_y = self.residual_dropout(y)
        
        return last_y

class AttentionBlock(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.masked_attn_block = nn.Sequential(
            CausalSelfAttention(config),
            nn.LayerNorm(config.n_embd, dtype=config.dtype)
        )
        self.feed_forward_block = nn.Sequential(
            FeedForward(config),
            nn.LayerNorm(config.n_embd, dtype=config.dtype)
        )
    
    def forward(self, x):
        out = self.masked_attn_block(x)
        out = out + x
        ffn = self.feed_forward_block(out)
        out = ffn + out
        return out

class RepeatedAttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_blocks = [AttentionBlock(config) for i in range(config.n_times)]    
        
    def forward(self, x):
        out = x
        for ab in self.attn_blocks:
            out = ab(out)
        return out
    
class LastLinear(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.last_linear = nn.Sequential(
            nn.Linear(config.n_embd, config.vocab_size, dtype=config.dtype)
        )
    
    def forward(self, x):
        out = self.last_linear(x)
        return out

class TransformerWithOnlyEmbeddings(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.emb_table = nn.Embedding(config.vocab_size, config.vocab_size, dtype=config.dtype)
        self.position_emb_table = nn.Embedding(config.block_size, config.vocab_size, dtype=config.dtype)
    
    def forward(self,x):
        out = self.emb_table(x) + self.position_emb_table(x)
        return out

    def generate(self, idx, max_tokens):
        config = self.config
        if idx.ndim == 1:
            idx = idx.unsqueeze(dim=0)
        assert idx.ndim == 2, f"{idx.ndim=} is not 2"
        
        for i in range(max_tokens):
            out = self(idx[:, -config.block_size:])
            probs = torch.softmax(out[:,-1], dim=0)
            idx_next = torch.multinomial(probs, 1, True)
            idx = torch.cat([idx, idx_next], dim=1) 
        
        return idx           


class TransformerDecoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.embedding = Embedding(config)
        self.repeated_attention = RepeatedAttentionBlock(config)
        self.last_linear = LastLinear(config)
    
    def forward(self,x):
        out = self.embedding(x)
        out = self.repeated_attention(out)
        out = self.last_linear(out)
        return out

    def generate(self, idx, max_tokens):
        config = self.config
        if idx.ndim == 1:
            idx = idx.unsqueeze(dim=0)
        assert idx.ndim == 2, f"{idx.ndim=} is not 2"
        
        for i in range(max_tokens):
            out = self(idx[:, -config.block_size:])
            probs = torch.softmax(out[:,-1], dim=0)
            idx_next = torch.multinomial(probs, 1, True)
            idx = torch.cat([idx, idx_next], dim=1)            

        return idx