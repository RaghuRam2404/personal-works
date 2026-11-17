import torch
import time
from torch import nn
from dataclasses import dataclass
from itertools import batched
import os
from gpt.tokenizer import CharTokenizer
from gpt.data import encode_and_split, get_batch
from gpt.bigram import BigramLanguageModel, estimate_loss

torch.cuda.is_available()

with open("shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

ct = CharTokenizer(text)

# %%

class Embedding(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.emb_table = nn.Embedding(config.vocab_size, config.n_embd, dtype=config.dtype, device=config.device)
        self.position_emb_table = nn.Embedding(config.block_size, config.n_embd, dtype=config.dtype, device=config.device)

    def forward(self, x):
        B, T = x.shape
        assert T <= self.position_emb_table.num_embeddings, f"block_size is less than the Token count in the input"
        out = self.emb_table(x) + self.position_emb_table(torch.arange(0, T, 1, device=self.config.device))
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
            nn.LayerNorm(config.n_embd, dtype=config.dtype),
            CausalSelfAttention(config)
        )
        self.feed_forward_block = nn.Sequential(
            nn.LayerNorm(config.n_embd, dtype=config.dtype),
            FeedForward(config)
        )
    
    def forward(self, x):
        out = x + self.masked_attn_block(x)
        ffn = out + self.feed_forward_block(out)
        return ffn

class RepeatedAttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_blocks = nn.ModuleList([AttentionBlock(config) for i in range(config.n_times)])
        
    def forward(self, x):
        out = x
        for ab in self.attn_blocks:
            out = ab(out)
        return out
    
class LastLinear(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.last_linear = nn.Sequential(
            nn.LayerNorm(config.n_embd, device=config.device),
            nn.Linear(config.n_embd, config.vocab_size, dtype=config.dtype)
        )
    
    def forward(self, x):
        out = self.last_linear(x)
        return out

def generateTokens(model, config, idx, max_tokens):
        if idx.ndim == 1:
            idx = idx.unsqueeze(dim=0)
        assert idx.ndim == 2, f"{idx.ndim=} is not 2"
        
        for i in range(max_tokens):
            out = model(idx[:, -config.block_size:])
            probs = torch.softmax(out[:,-1], dim=-1)
            idx_next = torch.multinomial(probs, 1, True)
            idx = torch.cat([idx, idx_next], dim=1) 
        
        return idx           

# %%

### Different Models

class TransformerWithOnlyEmbeddings(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.emb_table = nn.Embedding(config.vocab_size, config.vocab_size, dtype=config.dtype)
        self.position_emb_table = nn.Embedding(config.block_size, config.vocab_size, dtype=config.dtype)
    
    def forward(self,x):
        out = self.emb_table(x)
        out = out + self.position_emb_table(torch.arange(0, x.shape[1], 1))
        return out

    def generate(self, idx, max_tokens):
        return generateTokens(self, self.config, idx, max_tokens)


class TransformerDecoder1Attention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.embedding = Embedding(config)
        config.n_times = 1
        self.repeated_attention = RepeatedAttentionBlock(config)
        self.last_linear = LastLinear(config)
    
    def forward(self,x):
        out = self.embedding(x)
        out = self.repeated_attention(out)
        out = self.last_linear(out)
        return out

    def generate(self, idx, max_tokens):
        return generateTokens(self, self.config, idx, max_tokens)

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
        return generateTokens(self, self.config, idx, max_tokens)

# %%
### Test block

@dataclass
class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_size = ct.vocab_size
    block_size = 8
    n_embd = 32
    n_head = 8
    dropout = 0.2
    n_times = 4
    dtype = torch.double
    
    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, f"n_head:{self.n_head} is not a divisor of n_embd:{self.n_embd}"
        
    def __repr__(self):
        fields = ", ".join(f"{k}={getattr(self, k)!r}"
                           for k in ("vocab_size", "block_size", "n_embd", "n_head", "dropout", "n_times", "dtype", "device"))
        return f"{type(self).__name__}({fields})"    
    
config = Config()
B, T, C = 3, config.block_size, config.n_embd
x = torch.randint(0, config.vocab_size, size=(B,T))

td = TransformerDecoder(config) 
td = TransformerWithOnlyEmbeddings(config).to(config.device)

# %%

### Models run block with diff ones.

seed = 1337
batch_size = 64
block_size = 256 #16
learning_rate = 1e-3
max_steps = 20000
eval_interval = 2000
eval_batches = 200
losses = []

@dataclass
class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab_size = ct.vocab_size
    block_size = block_size
    n_embd = 128
    n_head = 4
    dropout = 0.2
    n_times = 6
    dtype = torch.float32
    
    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, f"n_head:{self.n_head} is not a divisor of n_embd:{self.n_embd}"
        
    def __repr__(self):
        fields = ", ".join(f"{k}={getattr(self, k)!r}"
                           for k in ("vocab_size", "block_size", "n_embd", "n_head", "dropout", "n_times", "dtype", "device"))
        return f"{type(self).__name__}({fields})"    
    
config = Config()
print(config)

torch.manual_seed(seed)
ct = CharTokenizer(dictionary=text)

train, test = encode_and_split(text, ct)
train = train.to(config.device)
test = test.to(config.device)
#model = TransformerWithOnlyEmbeddings(config)
#model = TransformerDecoder1Attention(config)
model = TransformerDecoder(config).to(config.device)

print(f"Total Parameters: {sum([p.numel() for p in model.parameters()])}")

loss_fn = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(params=model.parameters(), lr=learning_rate)

input_idx = torch.zeros(size=(1,block_size), dtype=torch.int64, device=config.device)
pred = model.generate(input_idx, max_tokens=300)[0]
words_pred = ct.decode(pred.tolist())
print("Pre-Training Prediction:\n",words_pred.strip(),"\n")
print("="*20)

with torch.no_grad():
    tr = estimate_loss(model, train, batch_size, block_size, eval_batches, loss_fn)
    va = estimate_loss(model, test, batch_size, block_size, eval_batches, loss_fn)
    print(f"Epoch {0:5d}/{max_steps:5d} -> train_loss: {tr:.5f}, test_loss: {va:.5f}")

torch.manual_seed(seed)
for epoch in range(max_steps):
    opt.zero_grad()
    
    ix, iy = get_batch(train, batch_size=batch_size, block_size=block_size)
    ix, iy = ix.to(config.device), iy.to(config.device)
    logits = model(ix)
    loss = loss_fn(logits.view(-1, logits.shape[-1]), iy.view(-1))
    losses.append(loss.item())
    
    loss.backward()
    opt.step()
    
    if (epoch+1) % eval_interval == 0:
        with torch.no_grad():
            model.eval()
            tr = estimate_loss(model, train, batch_size, block_size, eval_batches, loss_fn)
            va = estimate_loss(model, test, batch_size, block_size, eval_batches, loss_fn)
            print(f"Epoch {epoch+1:5d}/{max_steps:5d} -> train_loss: {tr:.5f}, test_loss: {va:.5f}")
            model.train()
print("="*20)

input_idx = torch.zeros(size=(1,config.block_size), dtype=torch.int64).to(config.device)
pred = model.generate(input_idx, max_tokens=300)[0]
words_pred = ct.decode(pred.tolist())
print("Post-Training Prediction:\n",words_pred.strip(),"\n")
#print("="*20)

checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': opt.state_dict(),
    'loss': loss,
}
torch.save(checkpoint, f'{model.__class__.__name__}_run7_checkpoint.pt')

def find_loss(tx, ty, model, loss_fn):
    n = tx.shape[0]
    bsize = 128
    losses = []
    cnt = 0
    for start in torch.arange(0, n, bsize):
        end = (start+bsize) if (start+bsize) < n else n
        #print(f"{start}-->{end}")
        ttx, tty = tx[start:end], ty[start:end]
        pred = model(ttx)[:,-1,:]
        #print(pred.shape)
        loss = loss_fn(pred, tty)
        losses.append(loss.item())
        cnt += 1
    return sum(losses)/cnt

with torch.no_grad():
    model.eval()
    tx = torch.stack([train[i: i+config.block_size] for i in range(len(train) - config.block_size)], dim=0)
    ty = train[config.block_size:]
    train_loss = find_loss(tx, ty, model, loss_fn)
    tx = torch.stack([test[i: i+config.block_size] for i in range(len(test) - config.block_size)], dim=0)
    ty = test[config.block_size:]
    test_loss = find_loss(tx, ty, model, loss_fn)
print(f"train_loss: {train_loss}, test_loss: {test_loss}")

# %%

input_idx = torch.zeros(size=(1,config.block_size), dtype=torch.int64).to(config.device)
pred = model.generate(input_idx, max_tokens=10000)[0]
words_pred = ct.decode(pred.tolist())
print("Post-Training Prediction:\n",words_pred.strip(),"\n")