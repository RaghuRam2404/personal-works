import torch
from pathlib import Path
from gpt.model import TransformerDecoder
from bpe.tokenizer import BasicBPETokenizer
from gpt.config import GPTConfig
from gpt.checkpoint import load_checkpoint, config_from_checkpoint

def load_artifacts(artifacts_dir: Path, device: str) -> tuple[BasicBPETokenizer, TransformerDecoder, GPTConfig]:
    
    model_path = "best_checkpoint.pt"
    tokenizer_path = "bpe.json"
    
    tokenizer_path = artifacts_dir / tokenizer_path
    tokenizer = BasicBPETokenizer()
    tokenizer.load(str(tokenizer_path))
    
    model_path = artifacts_dir/model_path
    chkpt = load_checkpoint(str(model_path), device, expected_fingerprint=tokenizer.fingerprint())
    
    config = config_from_checkpoint(chkpt, device)
    
    model = TransformerDecoder(config).to(device)
    model.load_state_dict(chkpt['model_state_dict'], strict=True)
    model.eval()
    
    return (tokenizer, model, config)
