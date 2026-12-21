import torch, time
from torch import nn

class Embedding(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.emb_table = nn.Embedding(config.vocab_size, config.n_embd, dtype=config.dtype, device=config.device)
        self.position_emb_table = nn.Embedding(config.block_size, config.n_embd, dtype=config.dtype, device=config.device)

    def forward(self, x, start_pos=0):
        B, T = x.shape
        assert start_pos+T <= self.position_emb_table.num_embeddings, f"past_length:{start_pos} + token_length:{T} exceeds allowed block size:{self.config.block_size}"
        out = self.emb_table(x)
        out += self.position_emb_table(torch.arange(start_pos, start_pos+T, 1, device=x.device))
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
    
    def __init__(self, config, persist=False, use_sdpa=True): 
        super().__init__()
        self.use_sdpa = use_sdpa # False: manual attention, which sets self.last_weights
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
        
    def forward(self, x, *, kv_cache=None, layer_id=None):
        if x.ndim == 2:
            x = x.unsqueeze(dim=0) 
        
        P = 0 # previously attended tokens
        if kv_cache is not None:
            assert layer_id is not None, "kv_cache given without layer_id: layers would share one cache entry"
            assert not self.training, "kv_cache requires eval mode: dropout makes stored K/V differ from recomputed K/V"

        #assert (kv_cache == None and layer_id == None) or (kv_cache is not None and layer_id is not None)
        use_kv_cache = kv_cache is not None and layer_id in kv_cache
        prefill = kv_cache is not None and layer_id not in kv_cache
        
        if use_kv_cache:
            P = kv_cache[layer_id][0].shape[2]
            K_cache = kv_cache[layer_id][0]
            V_cache = kv_cache[layer_id][1]
            
        # here Dq, Dk, Dv are all same as of self.D
        B, T, C = x.shape
        assert P+T <= self.block_size, f"{P=}+{T=} exceeds {self.block_size=}"
        H = self.n_head
        Dq, Dk, Dv = self.D, self.D, self.D
        
        Q = self.Wq(x)
        Qh = Q.view(B, T, H, Dq).transpose(1,2) # B H T Dq
        K = self.Wk(x)
        Kh = K.view(B, T, H, Dk).transpose(1,2) # B H T Dk
        V = self.Wv(x)
        Vh = V.view(B, T, H, Dv).transpose(1,2) # B H T Dv
        
        if prefill:
            kv_cache[layer_id] = (Kh, Vh)  # only the dict entry outlives this call

        if use_kv_cache:
            Kh = torch.cat([K_cache, Kh], dim=2)
            Vh = torch.cat([V_cache, Vh], dim=2)
            kv_cache[layer_id] = (Kh, Vh)

        if self.use_sdpa:

            is_causal, attn_mask = False, None
            if P == 0:      # prefill & training
                is_causal = True
            elif T == 1:    # decode
                pass
            else:           # chunk after a prefix: needs the bottom-right offset mask
                attn_mask = self.get_buffer("mask")[P:P+T, :P+T]
                
            self.last_weights = None  # SDPA never builds the weights; don't keep stale ones
            
            pre_out = nn.functional.scaled_dot_product_attention(
                Qh, Kh, Vh,
                is_causal=is_causal,
                attn_mask = attn_mask,
                dropout_p=self.dropout if self.training else 0.0
            )
            
        else:
            # manual path (from the old forward1): keeps the weights inspectable
            scores = Qh @ Kh.transpose(2,3) 
            scaled_scores = scores / Dk ** 0.5
            mask = ~self.get_buffer("mask")[P:P+T, :P+T]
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
    
    def forward(self, x, *, kv_cache=None, layer_id=None):
        ln, csa = self.masked_attn_block[0], self.masked_attn_block[1]
        csa_out = csa(ln(x), kv_cache=kv_cache, layer_id=layer_id)
        out = x + csa_out        
        
        ffn = out + self.feed_forward_block(out)
        return ffn


class RepeatedAttentionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn_blocks = nn.ModuleList([AttentionBlock(config) for i in range(config.n_layer)])
        
    def forward(self, x, *, kv_cache=None):
        out = x
        for idx,ab in enumerate(self.attn_blocks):
            out = ab(out, kv_cache=kv_cache, layer_id=idx)
        return out

class LastLinear(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.last_linear = nn.Sequential(
            nn.LayerNorm(config.n_embd, device=config.device, dtype=config.dtype),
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
    

class TransformerDecoder(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.embedding = Embedding(config)
        self.repeated_attention = RepeatedAttentionBlock(config)
        self.last_linear = LastLinear(config)
    
    def cache_length(self, kv_cache):
        n_layer = self.config.n_layer
        if kv_cache is not None:
            if len(kv_cache) == 0:
                return 0
            
            assert len(kv_cache) == n_layer, f"kv_cache has wrong no. of layers as {len(kv_cache)} compared to n_layer:{n_layer}"
            assert sorted(kv_cache.keys()) == list(range(0,len(kv_cache))), "the keys in kv_cache is wrong, it must be [0, n_layer)"
            past_length = kv_cache[0][0].shape[2]
            
            for i in range(0, len(kv_cache)):
                layer_n_kv_cache = kv_cache[i]
                assert layer_n_kv_cache[0].shape[2] == past_length, f"k_cache's past length {layer_n_kv_cache[0].shape[2]} is not same as others for layer {i}"
                assert layer_n_kv_cache[1].shape[2] == past_length, f"v_cache's past length {layer_n_kv_cache[1].shape[2]} is not same as others for layer {i}"

            return past_length
        
        else:
            return 0
    
    def forward(self,x, *, kv_cache = None, last_logits_only: bool = False):
        past_length = self.cache_length(kv_cache)
        out = self.embedding(x, start_pos=past_length)
        out = self.repeated_attention(out, kv_cache=kv_cache)
        if last_logits_only: #take only the last row to create a prob
            out = out[:, -1, :]
        out = self.last_linear(out)
        return out

    def generate(self, idx, max_tokens):
        return generateTokens(self, self.config, idx, max_tokens)
    
    def count_parameters(self):
        return sum([p.numel() for p in self.parameters()])