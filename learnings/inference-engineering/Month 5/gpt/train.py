# %%
import torch, pickle, time, math, gc
from bpe.tokenizer import BasicBPETokenizer
from gpt.model import TransformerDecoder
from gpt.data import split_text, encode_splits, get_batch, estimate_loss
from gpt.config import GPTConfig
from gpt.checkpoint import save_checkpoint, load_checkpoint, config_from_checkpoint
from gpt.generate import generate_uncached
from torch.amp.grad_scaler import GradScaler
from gpt.evaluate import make_val_windows, evaluate_nll
from concurrent.futures import ThreadPoolExecutor

print(f"cuda available? {torch.cuda.is_available()}")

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
config = GPTConfig(
    vocab_size = tokenizer.vocab_size,
    block_size = 1024,
    n_embd = 384,
    n_head = 6,
    n_layer = 6,
    dropout=0.2,
    dtype=torch.float32,
    device="cuda" if torch.cuda.is_available() else "cpu"
)

learning_rate = 1e-3
max_steps = 20000
eval_interval = 250
batch_size = 32
seed = 100
min_delta, patience = 0.01, 3
best_val, best_step, bad_evals = float("inf"), 0, 0
stop_reason = "budget exhausted: plateau not demonstrated"
val_starts = make_val_windows(test_tokens, config.block_size)
val_meta = {"T": config.block_size, "n_windows":len(val_starts), "starts": val_starts}

model = TransformerDecoder(config=config).to(device=config.device)
total_params = model.count_parameters()
print(f"Total Params: {total_params}")

loss_fn = torch.nn.CrossEntropyLoss()
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW(
    [{"params": decay, "weight_decay": 0.1},
     {"params": no_decay, "weight_decay": 0.0}],
    lr=learning_rate, betas=(0.9, 0.95),
)

warmup = 200
min_lr_ratio = 0.1
def lr_lambda(step):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
# %%

prompt = "ROMEO:\n"
input_idx = torch.tensor(tokenizer.encode(prompt), device=config.device)
#input_idx = torch.zeros(size=(1,config.block_size), dtype=torch.int64, device=config.device)
pred = model.generate(input_idx, max_tokens=300)[0]
words_pred = tokenizer.decode(pred.tolist())
print("Pre-Training Prediction:\n",words_pred.strip(),"\n")
print("="*20)
# %%
if torch.cuda.is_available():
    torch.cuda.synchronize()
start = time.perf_counter_ns()
with torch.no_grad():
    model.eval()
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        # Submit both function calls to run concurrently
        future_tr = executor.submit(
            evaluate_nll, model, train_tokens, config.block_size, batch_size
        )
        future_va = executor.submit(
            evaluate_nll, model, test_tokens, config.block_size, batch_size
        )

        # Wait for both to finish and retrieve their results
        tr = future_tr.result()
        va = future_va.result()
    """
    tr = evaluate_nll(model, train_tokens, config.block_size, batch_size)
    va = evaluate_nll(model, test_tokens, config.block_size, batch_size)
    model.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end = time.perf_counter_ns()
    total_seconds = (end-start)*1e-9
    print(f"Starting Loss -> train_loss: {tr:.5f}, test_loss: {va:.5f} , in {total_seconds:.2f}s")

gc.collect() 
torch.cuda.empty_cache()

# %%
train_loop_timing_epochs = 20
losses = []

start = time.perf_counter_ns()
torch.manual_seed(seed)
for epoch in range(1,max_steps+1):
    opt.zero_grad()
    
    ix, iy = get_batch(train_tokens, batch_size=batch_size, block_size=config.block_size)
    ix, iy = ix.to(config.device), iy.to(config.device)
    logits = model(ix)
    loss = loss_fn(logits.view(-1, logits.shape[-1]), iy.view(-1))
    losses.append(loss.item())
    
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    
    if epoch <= train_loop_timing_epochs:
        if epoch == train_loop_timing_epochs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.perf_counter_ns()
            print(f"Avg train time of {train_loop_timing_epochs} epochs is {((end-start)/train_loop_timing_epochs)/1e9:.2f} seconds")
    
    if epoch % eval_interval == 0:
        with torch.no_grad():
            model.eval()
            """
            with ThreadPoolExecutor(max_workers=2) as executor:
                # Submit both function calls to run concurrently
                future_tr = executor.submit(evaluate_nll, model, train_tokens, config.block_size, batch_size)
                future_va = executor.submit(evaluate_nll, model, test_tokens, config.block_size, batch_size)
                # Wait for both to finish and retrieve their results
                tr = future_tr.result()
                va = future_va.result()
            """
            tr = evaluate_nll(model, train_tokens, config.block_size, batch_size)
            va = evaluate_nll(model, test_tokens, config.block_size, batch_size)
            
            if va < best_val - min_delta:   bad_evals = 0
            else:                           bad_evals += 1
            
            if va < best_val:
                best_val, best_step = va, epoch
                save_checkpoint("artifacts/best_checkpoint.pt", model, opt, sched, epoch, config, best_val, val_meta, tokenizer.fingerprint())
            
            save_checkpoint("artifacts/latest_checkpoint.pt", model, opt, sched, epoch, config, best_val, val_meta, tokenizer.fingerprint())
            
            #print(f"Epoch {epoch:5d}/{max_steps:5d} -> train_loss: {tr:.5f}, test_loss: {va:.5f}")
            print(f"Epoch {epoch:5d}/{max_steps:5d} -> train_loss: {tr:.5f}, test_loss: {va:.5f} | best {best_val:.4f}@{best_step}")
            #build_checkpoint_save(model, config, opt, sched, tr, f'{model.__class__.__name__}_bpe_epoch_{epoch}_checkpoint.pt')
            if bad_evals >= patience:
                stop_reason = f"stopped at {epoch}: {patience} evals without >= {min_delta}"
            
            model.train()

print("="*20)
# %%
artifact = "artifacts/latest_checkpoint.pt"
chkpt = load_checkpoint(artifact, device=config.device)
config = config_from_checkpoint(chkpt, device='cpu')
model = TransformerDecoder(config).to(config.device)
model.load_state_dict(chkpt['model_state_dict'])

model.eval()
prompt = "ROMEO:\n"
input_idx = torch.tensor(tokenizer.encode(prompt))
#input_idx = torch.zeros(size=(config.block_size,), dtype=torch.int64) * 9
input_idx = input_idx.to(config.device)
pred = generate_uncached(model, input_idx, 300)
words_pred = tokenizer.decode(pred.tolist())
print("Post-Training Prediction:\n",words_pred.strip(),"\n")
#print("="*20)
# Results in the "../session5.md" file
# %%
from torch.utils.flop_counter import FlopCounterMode

ix, iy = get_batch(train_tokens, batch_size=1, block_size=config.block_size)
ix, iy = ix.to(config.device), iy.to(config.device)

model = TransformerDecoder(config=config).to(device=config.device)
total_params = model.count_parameters()
print(f"Total Params: {total_params}")
loss_fn = torch.nn.CrossEntropyLoss()

model.train()
with FlopCounterMode(display=False) as fc:
    logits = model(ix)
    loss = loss_fn(logits.view(-1, logits.shape[-1]), iy.view(-1))
    loss.backward()

print(f"{fc.get_total_flops()/1e9} Billion Flops per step")
print(f"{fc.get_total_flops()/1e12} TFlops per step")
#print(f"{fc.get_flop_counts()=}")
print(f"{fc.get_total_flops()/ix.numel()/1e6:.2f} Million FLOPs per token in train mode")
#print(fc.get_table())

model.eval()
with torch.no_grad():
    with FlopCounterMode(display=False) as fc:
        logits = model(ix)

print(f"{fc.get_total_flops()/1e9} Billion Flops per step")
print(f"{fc.get_total_flops()/1e12} TFlops per step")
#print(f"{fc.get_flop_counts()=}")
#print(fc.get_table())
print(f"{fc.get_total_flops()/ix.numel()/1e6:.2f} Million FLOPs per token in eval mode")
