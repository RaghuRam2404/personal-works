import torch

def select_next(logits: torch.Tensor, *, greedy: bool, temperature: float = 1.0,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [V] for one position. Returns a 0-d long tensor."""

    if greedy:
        return torch.argmax(logits)
    
    assert temperature > 0, f"temperature must be > 0 when sampling, got {temperature}"
    logits = logits / temperature
    probs = torch.softmax(logits, dim=0)
    return torch.multinomial(probs, num_samples=1, replacement=True, generator=generator)[0]

def validate_prompt_input(model, prompt_ids: torch.Tensor, max_new_tokens: int):
    assert prompt_ids.ndim == 1, f"prompt_ids must be 1D (ie) (tokens), but now it is {prompt_ids.shape}"
    
    P = len(prompt_ids)
    if P == 0:
        raise ValueError("empty prompt")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    block_size = model.config.block_size
    if P + max_new_tokens > block_size:
        raise ValueError(f"P + max_new_tokens = {P} + {max_new_tokens} = {P + max_new_tokens} "
                         f"exceeds block_size={block_size}; inputs are never cropped")
    assert not model.training, "call model.eval() before generating (dropout must be off)"

def generate_uncached(model, prompt_ids: torch.Tensor, max_new_tokens: int, *,
                      greedy: bool = False, temperature: float = 1.0,
                      generator: torch.Generator | None = None,
                      return_logits: bool = False) -> torch.Tensor:
    """prompt_ids: 1-D long tensor [P] on the model's device. Returns [N] new IDs only."""
    
    validate_prompt_input(model, prompt_ids, max_new_tokens)
    logits_out = []
    P = len(prompt_ids)
    new_tokens = torch.zeros(P + max_new_tokens, dtype=prompt_ids.dtype, device=prompt_ids.device)
    new_tokens[:P] = prompt_ids

    with torch.no_grad():
        for i in range(max_new_tokens):
            end = P + i
            input_ids = new_tokens[:end]       # full, uncropped prefix: validate_prompt_input guarantees it fits
            logits = model(input_ids.unsqueeze(0), last_logits_only=True)[0]  # [1, V] -> [V]
            if return_logits:
                logits_out.append(logits)
            new_token = select_next(logits, greedy=greedy, temperature=temperature, generator=generator)
            #print(new_token)
            new_tokens[end] = new_token
    if return_logits:
        return new_tokens[P:], logits_out
    
    return new_tokens[P:]


def generate_cached(model, prompt_ids: torch.Tensor, max_new_tokens: int, *,
                      greedy: bool = False, temperature: float = 1.0,
                      generator: torch.Generator | None = None, trace: list | None = None,
                      return_logits: bool = False) -> torch.Tensor:
    """prompt_ids: 1-D long tensor [P] on the model's device. Returns [N] new IDs only."""
    
    #print(max_new_tokens)
    validate_prompt_input(model, prompt_ids, max_new_tokens)
    
    logits_out = []
    P = len(prompt_ids)
    assert max_new_tokens+P <= model.config.block_size, f"{max_new_tokens=}+{P=} exceeds the block_size={model.config.block_size}"
    
    with torch.no_grad():
        block_size = model.config.block_size
        new_tokens = torch.zeros(P + max_new_tokens, dtype=prompt_ids.dtype, device=prompt_ids.device)
        new_tokens[:P] = prompt_ids
        cache = {}
        input = prompt_ids[0:P].unsqueeze(dim=0)
        count = 0
        
        while count < max_new_tokens:
            input_shape = input.shape
            if trace is not None:
                start_pos = model.cache_length(cache)
            
            logits = model(input, kv_cache=cache, last_logits_only=True)
            if return_logits:
                logits_out.append(logits)
            #print(cache[0][0].shape)
            new_token = select_next(logits[0], greedy=greedy, temperature=temperature, generator=generator)
            #print(input, logits[0], new_token)
            input = new_token.unsqueeze(0).unsqueeze(0)
            new_tokens[P+count] = new_token

            if trace is not None:
                # operation, input length, start position, cache length after the call, selected ID
                operation = f"decode {count}" if count > 0 else "prefill"
                cache_length = {key: value[0].shape[2] for key, value in cache.items()}
                trace.append((operation, input_shape, start_pos, cache_length, new_token.item()))
            
            count += 1
    if return_logits:
        return new_tokens[P:], logits_out
        
    return new_tokens[P:]


"""
print(select_next(torch.tensor([1,2,3,4,5]), greedy=True))
print(select_next(torch.tensor([1,2,3,4,5]), greedy=False))
print(select_next(torch.tensor([1.1,1.2,1.3,1.14,1.15]), greedy=False))

pids = torch.tensor([1,2,3,4,5])
new_token = select_next(pids, greedy=True)
a = torch.zeros(10)
a[:5] = torch.tensor([1,2,3,4,5])

torch.multinomial(torch.tensor([0.1, 0.3, 0.6]), num_samples=1, replacement=True).shape
torch.cat([torch.tensor([1,2,3,4,5,6]), torch.tensor([7])])
"""