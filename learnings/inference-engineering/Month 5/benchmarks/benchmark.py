import torch, time
from pathlib import Path
from gpt.artifacts import load_artifacts
from gpt.generate import generate_cached, generate_uncached

torch.cuda.is_available()

def sync(device: torch.device) -> None:
    if device.type == "cuda": torch.cuda.synchronize(device)
    elif device.type == "mps": torch.mps.synchronize()


def time_request(generate_fn, model, prompt_ids, n: int, device, seed=10) -> tuple[float, torch.Tensor]:
    with torch.inference_mode():
        sync(device)
        start = time.perf_counter_ns()
        
        #generator = torch.Generator(device).manual_seed(seed)
        out = generate_fn(model, prompt_ids, n, greedy=True)
        
        sync(device)
        elapsed = time.perf_counter_ns() - start
        
    return elapsed, out

def run_benchmark(devices):
    with open("benchmarks/raw_times.csv", "w") as file:
        file.write(",".join(["mode", "new_tokens", "repeat_num","elapsed_ns", "P", "config.dtype", "config.device"]) + "\n" )
    
    for device in devices:
        (tokenizer, model, config) = load_artifacts(Path("artifacts"), device)
        prompt = "Romeo:\n"
        prompt_ids = torch.tensor(tokenizer.encode(prompt)).to(device=device)
        P = prompt_ids.shape[0]

        assert P <= 128, f"Input prompts must have token length <= 128, but it has {P} tokens"
        
        Ns = [50, 200, 800]
        assert P+Ns[-1] <= config.block_size, f"P+800:{P+800} exceeds blocksize:{config.block_size}"

        _, out1 = time_request(generate_uncached, model, prompt_ids, Ns[0], device)
        _, out2 = time_request(generate_cached, model, prompt_ids, Ns[0], device)
        assert torch.all(out1 == out2), "both generators are not creating same IDs"

        generators = [generate_uncached, generate_cached]
        
        for N in Ns:    
            
            # Warmup
            elapsed, out = time_request(generate_uncached, model, prompt_ids, N, device)
            elapsed, out = time_request(generate_cached, model, prompt_ids, N, device)
            
            # timeit
            for r in range(3):
                for g in range(len(generators)):
                    gen = generators[(g+r)%2]
                    elapsed, out = time_request(gen, model, prompt_ids, N, device)
                    assert out.shape[0] == N
                    
                    mode = gen.__name__
                    csv_row = ",".join([str(a) for a in [mode, N, r, elapsed, P, config.dtype, config.device]]) + "\n"
                    
                    with open("benchmarks/raw_times.csv", "a") as file:
                        file.write(csv_row)

