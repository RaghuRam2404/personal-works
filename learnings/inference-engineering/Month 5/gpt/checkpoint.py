import dataclasses
import torch
from gpt.config import GPTConfig

def save_checkpoint(path, model, optimizer, scheduler, step, config,
                    best_val_nll, val_meta, tokenizer_fingerprint):
    assert tokenizer_fingerprint is not None, "Need a proper tokenizer fingerprint"
    cfg = dataclasses.asdict(config)
    cfg["dtype"] = str(config.dtype).removeprefix("torch.")   # "float32": a plain string
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "config": cfg,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "best_val_nll": best_val_nll,
        "val_meta": val_meta,
    }, path)

def load_checkpoint(path, device, expected_fingerprint=None) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    assert "tokenizer_fingerprint" in ckpt and ckpt["tokenizer_fingerprint"] is not None, "Need a proper fingerprint in the file."
    if expected_fingerprint is not None and ckpt["tokenizer_fingerprint"] != expected_fingerprint:
        raise ValueError("checkpoint was trained with a different tokenizer: "
                         f"{ckpt['tokenizer_fingerprint'][:12]} != {expected_fingerprint[:12]}")
    return ckpt

def config_from_checkpoint(ckpt, device) -> GPTConfig:
    cfg = dict(ckpt["config"])
    cfg["dtype"] = getattr(torch, cfg["dtype"])
    cfg["device"] = device
    return GPTConfig(**cfg)