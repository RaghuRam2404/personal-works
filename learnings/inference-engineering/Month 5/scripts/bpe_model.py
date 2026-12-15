import torch, pickle, time
from bpe.tokenizer import BasicBPETokenizer
from gpt.model import TransformerDecoder
from gpt.data import split_text, encode_splits, get_batch, estimate_loss
from gpt.config import GPTConfig
from gpt.generate import generate_uncached
from torch.amp.grad_scaler import GradScaler
from gpt.evaluate import make_val_windows, evaluate_nll

tokenizer = BasicBPETokenizer()
tokenizer.load("./artifacts/bpe.json")

with open("./artifacts/train_tokens.pkl", "rb") as f:
    train_tokens = pickle.load(f)
assert max(train_tokens) < tokenizer.vocab_size
train_tokens = torch.tensor(train_tokens)
with open("./artifacts/test_tokens.pkl", "rb") as f:
    test_tokens = pickle.load(f)
test_tokens = torch.tensor(test_tokens)
# %%
file_name = "./data/shakespeare.txt"
with open(file_name) as f:
    text = f.read()
n_chars = len(split_text(text)[0])
n_tokens = len(train_tokens)
print(n_chars/n_tokens) #1.96 
#so 1 token is about 1.96 chars on average

config = GPTConfig(
    vocab_size = tokenizer.vocab_size,
    block_size = 1024,
    n_embd = 384,
    n_head = 6,
    n_layer = 6,
    dtype=torch.float32
)

"""
x = torch.randint(low=0, high=config.vocab_size, size=(1,config.block_size))
with torch.no_grad():
    model.eval()
    print(model(x).shape)
    out1 = model.forward(x, last_logits_only=True)
    print(out1.shape)
    out2 = model(x)[:, -1, :]
    assert torch.allclose(out1, out2)

torch.manual_seed(10)
train, test = get_batch(train_tokens, 1, config.block_size)
logits = model(train)
loss = loss_fn(logits.view(-1, logits.shape[-1]), test.view(-1))
# tensor(6.3984, dtype=torch.float16, grad_fn=<NllLossBackward0>)
loss.backward()
for p in model.parameters():
    assert torch.all(p.grad.isfinite())
"""
# %%

"""
max_new_tokens = 10
prompt_ids = torch.randint(low=0, high=config.vocab_size, size=(config.block_size,))
model.eval()
new_tokens = generate_uncached(model, prompt_ids, max_new_tokens=max_new_tokens)
new_tokens
"""

# %%

model = TransformerDecoder(config)
total_params = model.count_parameters()
loss_fn = torch.nn.CrossEntropyLoss()
scaler = torch.amp.GradScaler(device=config.device)
epochs = 40
opt = torch.optim.AdamW(model.parameters())

for i in range(epochs):
    opt.zero_grad()
    tx, ty = get_batch(train_tokens, 32, config.block_size)
    start = time.perf_counter_ns()
    logits = model(tx)
    total_time = time.perf_counter_ns() - start
    loss = loss_fn(logits.view(-1, logits.shape[-1]), ty.view(-1))
    print(f"Epoch {str(i):2s}:{str(epochs):3s} in {(total_time*1e-9):.3f}s & loss {loss.item():.2f}")
    loss.backward()
    opt.step()

save_details = {
    "model_dict": model.state_dict(),
    "opt_dict": opt.state_dict(),
    "config": config,
    "epochs": epochs
}
torch.save(save_details, "bpe_model_base.pth")
# %%

with torch.serialization.safe_globals([GPTConfig]):
    details = torch.load("bpe_model_base.pth", weights_only=True)
    config = details['config']
    model = TransformerDecoder(config)
    model.load_state_dict(details['model_dict'])
    model.to(config.device)
    opt = torch.optim.AdamW(model.parameters())
    opt.load_state_dict(details['opt_dict'])


nll,n_targets = evaluate_nll(model, test_tokens[:1024*3], config.block_size, 128)
nll/n_targets


# %%
tokenizer.vocab
max_new_tokens = 10
model.eval()
prompt_ids = torch.tensor([9] * config.block_size) 
#prompt_ids = torch.randint(low=0, high=config.vocab_size, size=(config.block_size,))
new_tokens = generate_uncached(model, prompt_ids, 300)
output_str = tokenizer.decode(new_tokens.tolist())
print(output_str)