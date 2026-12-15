import torch, time
from gpt.config import GPTConfig
from gpt.model import TransformerDecoder
from gpt.tokenizer import CharTokenizer
from gpt.data import estimate_loss, encode_and_split

with open("./data/shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

cuda_available = torch.cuda.is_available()
ct = CharTokenizer(text)
train, test = encode_and_split(text, ct)

# %%

config = GPTConfig(
    vocab_size=ct.vocab_size,
    block_size=256,
    n_embd=128,
    n_head=4,
    n_layer=6,
    dtype=torch.float32,
    device="cpu"
)

model = TransformerDecoder(config).to(config.device)
loss_fn = torch.nn.CrossEntropyLoss()
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=1e-3, betas=(0.9, 0.95),
)

# %%

chkpt = "./models/TransformerDecoder_run4_modified_checkpoint.pt"
ckpt_states = torch.load(chkpt, map_location=config.device, weights_only=True)
model.load_state_dict(ckpt_states['model_state_dict'])
opt.load_state_dict(ckpt_states['optimizer_state_dict'])

params_count = sum([p.numel() for p in model.parameters()])
print(f"Total Params: {params_count}") #1236289

"""
With model.eval(), torch.no_grad(), and seed 1337, 
estimate validation loss over 200 random batches with B=64, T=256. 
Compare it with Run 4.2's logged random-batch value of 1.444. 
The batches differ, so expect agreement within about 0.02, not an exact match.
"""

torch.manual_seed(1337)
train_loss = estimate_loss(model, train, 64, config.block_size, eval_batches=200, loss_fn=loss_fn)
test_loss = estimate_loss(model, test, 64, config.block_size, eval_batches=200, loss_fn=loss_fn)
print(f"Train_loss: {train_loss}, Test_loss: {test_loss}")
#Train_loss: 1.0514765977859497, Test_loss: 1.4422640800476074

# %%

torch.manual_seed(1337)
x = torch.tensor([0]*config.block_size).unsqueeze(0)
generated = model.generate(x, 200)[0][config.block_size:]
str_generated = ct.decode(generated.tolist())
"""
LORK:
Nua:
You do.

Sheavere:
We to lose your body,-Lord:
At put itself and;
on better you have found, 'my lord.

DUKE OF YORK:
Off it, my royal sir, I have guess with all unhonour'd
Hanged us followe
"""

# %%

max_tokens = 100_000 #takes about 13 mins to generate
torch.manual_seed(1337)
x = torch.tensor([0]*config.block_size).unsqueeze(0)
tokens_per_sec = 0
if cuda_available:
    torch.cuda.synchronize()
start = time.perf_counter_ns()
generated = model.generate(x, max_tokens)
if cuda_available:
    torch.cuda.synchronize()
end = time.perf_counter_ns()
total_time = (end-start) * 1e-9
print(f"tokens/sec: {max_tokens/total_time}")
# tokens/sec: 127.94776677417994 (in cpu)
str_generated = ct.decode(generated[0][config.block_size:].tolist())

# %%
def get_param_count_for_model(config):
    # 1 embedding
    emb_table_p = config.vocab_size * config.n_embd
    position_emb_table_p = config.block_size * config.n_embd
    emb_params_p = emb_table_p + position_emb_table_p

    # 2 repeated attention block (ie repeated config.n_layer times)
    ## 2.1 each attention block (add all the 2.1's section)
    ### 2.1.1 masked_attn_block
    #### 2.1.1.1 LayerNorm
    layer_norm_p = 2 * config.n_embd
    #### 2.1.1.2 CausalSelfAttention
    csa_p = 4 * config.n_embd * config.n_embd

    ### 2.1.2 feed_forward_block
    #### 2.1.2.1 LayerNorm
    layer_norm_ffn_p = 2 * config.n_embd
    #### 2.1.2.2 FeedForward
    ln1_p = config.n_embd * config.n_embd*4 + config.n_embd*4
    ln2_p = config.n_embd*4 * config.n_embd + config.n_embd

    attention_block_p = (layer_norm_p + csa_p) + (layer_norm_ffn_p + (ln1_p + ln2_p))
    repeated_attention_block_p = attention_block_p * config.n_layer

    # 3 last linear
    ## 3.1 layernorm
    layer_norm_ll_p = config.n_embd * 2
    ## 3.2 linear
    last_linear_layer_p = config.n_embd * config.vocab_size + config.vocab_size

    last_linear_p = layer_norm_ll_p + last_linear_layer_p

    total_params = emb_params_p + repeated_attention_block_p + last_linear_p

    return total_params

print(f"calculated params: {get_param_count_for_model(config)}, real params count: {params_count}, Matches? {params_count == get_param_count_for_model(config)}")
proposed_config = GPTConfig(vocab_size=ct.vocab_size, block_size=1024, n_embd=384, n_head=6, n_layer=6, dtype=torch.float32)
print(f"For config {proposed_config},\nparam count is {get_param_count_for_model(proposed_config)}")
config3 = GPTConfig(vocab_size=512, block_size=1024, n_embd=384, n_head=6, n_layer=6, dtype=torch.float32)
print(f"For config {config3},\nparam count is {get_param_count_for_model(config3)}")
config3 = GPTConfig(vocab_size=ct.vocab_size, block_size=256, n_embd=384, n_head=6, n_layer=6, dtype=torch.float32)
print(f"For config {config3},\nparam count is {get_param_count_for_model(config3)}")

# %%

def get_params_count(layer):
    sum([p.numel() for p in layer.parameters()])

ln = torch.nn.LayerNorm(config.n_embd)
print(get_params_count(ln), config.n_embd)
dp = torch.nn.Dropout(p = config.dropout)
print(sum([p.numel() for p in dp.parameters()]), config.n_embd)
print(get_params_count(torch.nn.GELU()))