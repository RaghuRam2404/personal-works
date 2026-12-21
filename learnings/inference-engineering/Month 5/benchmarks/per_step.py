import torch, time
import matplotlib.pyplot as plt
from gpt.artifacts import load_artifacts
from pathlib import Path
from gpt.generate import validate_prompt_input, select_next, generate_uncached, generate_cached
from benchmarks.benchmark import sync
from gpt.model import TransformerDecoder

def generate_uncached_timed(model, prompt_ids: torch.Tensor, max_new_tokens: int, *,
                      greedy: bool = False, temperature: float = 1.0,
                      generator: torch.Generator | None = None,
                      return_logits: bool = False) -> torch.Tensor:
    """prompt_ids: 1-D long tensor [P] on the model's device. Returns [N] new IDs only."""
    
    validate_prompt_input(model, prompt_ids, max_new_tokens)
    logits_out = []
    P = len(prompt_ids)
    new_tokens = torch.zeros(P + max_new_tokens, dtype=prompt_ids.dtype, device=prompt_ids.device)
    new_tokens[:P] = prompt_ids
    
    csv_rows = []
    mode = 'generate_uncached'
    cache_len = 0

    with torch.no_grad():
        for i in range(max_new_tokens):
            end = P + i
            input_ids = new_tokens[:end]       # full, uncropped prefix: validate_prompt_input guarantees it fits
            input_len = input_ids.shape[0]
            sync(device=prompt_ids.device)
            start_time = time.perf_counter_ns()
            logits = model(input_ids.unsqueeze(0), last_logits_only=True)[0]  # [1, V] -> [V]
            if return_logits:
                logits_out.append(logits)
            new_token = select_next(logits, greedy=greedy, temperature=temperature, generator=generator)
            sync(device=prompt_ids.device)
            end_time = time.perf_counter_ns()
            elapsed_ns = end_time-start_time
            new_tokens[end] = new_token
            csv_rows.append((mode, max_new_tokens, i, input_len, cache_len, elapsed_ns, prompt_ids.device))
    
    out_tokens = new_tokens[P:]
    ref_tokens = generate_uncached(model, prompt_ids, max_new_tokens, greedy=greedy, temperature=temperature, generator=generator, return_logits=return_logits)
    assert torch.all(out_tokens == ref_tokens)

    if return_logits:
        return out_tokens, csv_rows, logits_out
    
    return out_tokens, csv_rows

def generate_cached_timed(model, prompt_ids: torch.Tensor, max_new_tokens: int, *,
                      greedy: bool = False, temperature: float = 1.0,
                      generator: torch.Generator | None = None, trace: list | None = None,
                      return_logits: bool = False) -> torch.Tensor:
    """prompt_ids: 1-D long tensor [P] on the model's device. Returns [N] new IDs only."""
    
    #print(max_new_tokens)
    validate_prompt_input(model, prompt_ids, max_new_tokens)
    
    logits_out = []
    P = len(prompt_ids)
    assert max_new_tokens+P <= model.config.block_size, f"{max_new_tokens=}+{P=} exceeds the block_size={model.config.block_size}"
    
    csv_rows = []
    mode = 'generate_cached'
    input_len, cache_len = 0, 0
    
    with torch.no_grad():
        block_size = model.config.block_size
        new_tokens = torch.zeros(P + max_new_tokens, dtype=prompt_ids.dtype, device=prompt_ids.device)
        new_tokens[:P] = prompt_ids
        cache = {}
        input = prompt_ids[0:P].unsqueeze(dim=0)
        count = 0
        
        while count < max_new_tokens:
            input_shape = input.shape
            
            start_pos = model.cache_length(cache)
            input_len = input_shape[0]
            cache_len = start_pos
            sync(prompt_ids.device)
            start_time = time.perf_counter_ns()
            logits = model(input, kv_cache=cache, last_logits_only=True)
            if return_logits:
                logits_out.append(logits)
            #print(cache[0][0].shape)
            new_token = select_next(logits[0], greedy=greedy, temperature=temperature, generator=generator)
            sync(prompt_ids.device)
            end_time = time.perf_counter_ns()
            elapsed_ns = end_time - start_time
            #print(input, logits[0], new_token)
            input = new_token.unsqueeze(0).unsqueeze(0)
            new_tokens[P+count] = new_token
            csv_rows.append((mode, max_new_tokens, count, input_len, cache_len, elapsed_ns, prompt_ids.device))
            
            if trace is not None:
                # operation, input length, start position, cache length after the call, selected ID
                operation = f"decode {count}" if count > 0 else "prefill"
                cache_length = {key: value[0].shape[2] for key, value in cache.items()}
                trace.append((operation, input_shape, start_pos, cache_length, new_token.item()))
            
            count += 1
     
    out_tokens = new_tokens[P:]
    ref_tokens = generate_cached(model, prompt_ids, max_new_tokens, greedy=greedy, temperature=temperature, generator=generator, return_logits=return_logits)
    assert torch.all(out_tokens == ref_tokens)
    if return_logits:
        return out_tokens, logits_out
        
    return out_tokens, csv_rows

#`mode, step, input_len, cache_len, elapsed_ns`

import csv
from collections import defaultdict
import numpy as np

def load_per_step(path="benchmarks/per_step.csv"):
    """Returns [((mode, device), array[[step, elapsed_s], ...]), ...], rows sorted by step."""
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["mode"], row["device"])
            groups[key].append((int(row["step"]), int(row["elapsed_ns"])))
    return [(key, np.array(sorted(rows))) for key, rows in groups.items()]

def plot():
    rows = load_per_step(path="benchmarks/per_step.csv")
    plt.figure(figsize=(10,5))
    for row in rows:
        (mode, device), data = row
        plt.plot(data[:,0], torch.log10(torch.tensor(data[:,1])).tolist(), label=f"{mode},{device}")
    
    plt.title("Step vs elaped_time")
    plt.legend()
    plt.show()
#plot()

def main():
    devices = ["cpu", "cuda"]
    with open("benchmarks/per_step.csv", "w") as file:
        file.write(",".join(["mode", "N", "step", "input_len","cache_len", "elapsed_ns", "device"]) + "\n" )
    for device in devices[:1]:
        for N in [50, 200, 800]:
            (tokenizer, model, config) = load_artifacts(Path("artifacts"), device)
            rows = []
            prompt = "Romeo:\n"
            prompt_ids = torch.tensor(tokenizer.encode(prompt)).to(device)
            for gen in [generate_uncached_timed, generate_cached_timed]:
                _, csv_rows = gen(
                    model, prompt_ids, max_new_tokens=N, greedy=True
                )
                rows.append(csv_rows)
                with open("benchmarks/per_step.csv", "a") as file:
                    for row in csv_rows:
                        file.write(",".join([str(a) for a in row]) + "\n" )
                
            #plot(rows)
        
main()