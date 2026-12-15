from gpt.tokenizer import CharTokenizer

import torch

def encode_and_split(
    text: str,
    tokenizer: CharTokenizer,
    train_fraction: float = 0.9,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    encoded_data = torch.tensor(tokenizer.encode(text))
    idx = int(len(encoded_data) * train_fraction)
    train = encoded_data[:idx]
    test = encoded_data[idx : ]
    
    assert isinstance(train, torch.Tensor)
    assert isinstance(test, torch.Tensor)
    assert len(train)+len(test) == len(text)
    
    return train, test

def split_text(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    split_index = int(len(text) * train_fraction)
    train = text[:split_index]
    test = text[split_index:]
    return (train, test)
    
def encode_splits(tokenizer, train_text: str, val_text: str) -> tuple[torch.Tensor, torch.Tensor]:
    train_tokens = tokenizer.encode(train_text)
    test_tokens = tokenizer.encode(val_text)
    return (train_tokens, test_tokens)

    
def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    idxes = torch.randint(low=0, high=len(data)-block_size, size=(batch_size,))

    x, y = [], []
    for idx in idxes:
        idx = idx.item()
        tx = data[idx: idx+block_size]
        ty = data[idx+1: idx+block_size+1]
        x.append(tx)
        y.append(ty)
    x, y = torch.stack(x), torch.stack(y)
    
    return (x,y)

@torch.no_grad()
def estimate_loss(model, data, batch_size, block_size, eval_batches, loss_fn):
    model.eval()
    losses = torch.zeros(eval_batches)
    for k in range(eval_batches):
        ix, iy = get_batch(data, batch_size, block_size)
        logits = model(ix)
        losses[k] = loss_fn(logits.view(-1, logits.shape[-1]), iy.view(-1))
    model.train()
    
    return losses.mean().item()
    