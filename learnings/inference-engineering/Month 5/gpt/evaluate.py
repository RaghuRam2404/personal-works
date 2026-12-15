import torch
import torch.nn.functional as F

# Validation protocol (fixed from the first evaluation onward):
#   Non-overlapping windows starting at 0, T, 2T, ... while start + T + 1 <= len(val_ids).
#   Each window scores T targets. Within a window, target t sees t earlier tokens,
#   so the reported NLL averages over contexts of length 1..T.


def make_val_windows(val_ids: torch.Tensor, T: int) -> list[int]:
    """Start offsets of non-overlapping windows; each needs T + 1 ids."""
    # A window at `start` uses inputs val_ids[start : start+T]
    # and targets val_ids[start+1 : start+T+1], so it needs T + 1 ids.
    n_windows = (len(val_ids) - 1) // T
    return [i * T for i in range(n_windows)]


def evaluate_nll(model, val_ids, T, batch_size) -> tuple[float, int]:
    """Returns (total_nll_nats, n_targets). Mean = total / n_targets."""
    was_training = model.training
    device = model.config.device

    starts = make_val_windows(val_ids=val_ids, T=T)

    total_nll = 0.0
    n_targets = 0

    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(starts), batch_size):
                batch_starts = starts[i : i + batch_size]  # last batch may be smaller
                #print(f"{i} with batch_starts: {batch_starts}")
                #print(batch_starts)
                x = torch.stack([val_ids[s : s + T] for s in batch_starts]).to(device)
                y = torch.stack([val_ids[s + 1 : s + T + 1] for s in batch_starts]).to(device)

                logits = model(x)  # (B, T, V)
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)).float(),
                    y.reshape(-1),
                    reduction="sum",  # sum, NOT mean: each token counts once
                )

                total_nll += loss_sum.item()
                n_targets += y.numel()
    finally:
        model.train(was_training)  # restore whatever mode the caller had

    return total_nll/n_targets
