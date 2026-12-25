"""Session 11, Block 1c: a checkpoint must refuse a tokenizer it was not trained with."""
import json
from pathlib import Path

import pytest
import torch

from bpe.tokenizer import BasicBPETokenizer
from gpt.artifacts import load_artifacts
from gpt.checkpoint import load_checkpoint

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
CHECKPOINT = ARTIFACTS / "best_checkpoint.pt"

# *.pt files are not in git, so a fresh clone has no checkpoint to test against.
needs_checkpoint = pytest.mark.skipif(not CHECKPOINT.exists(), reason="best_checkpoint.pt is not on disk")


def artifacts_copy(folder: Path, edit) -> Path:
    """Artifacts folder with an edited copy of bpe.json and a symlink to the real checkpoint (137 MB)."""
    data = json.loads((ARTIFACTS / "bpe.json").read_text(encoding="utf-8"))
    edit(data)
    (folder / "bpe.json").write_text(json.dumps(data), encoding="utf-8")
    (folder / "best_checkpoint.pt").symlink_to(CHECKPOINT)
    return folder


def swap_first_two_merges(data):
    """Same vocab_size, and text still round-trips: only the meaning of the IDs changes."""
    first, second = data["merges"][:2]
    first[:2], second[:2] = second[:2], first[:2]


def change_text_hash(data):
    data["training_text_hash"] = "something else"


# Control: without this, a check that always raises would pass the tamper test.
@needs_checkpoint
def test_real_artifacts_load():
    tokenizer, model, config = load_artifacts(ARTIFACTS, "cpu")
    assert tokenizer.vocab_size == config.vocab_size
    assert not model.training


@needs_checkpoint
def test_swapped_merges_are_refused(tmp_path):
    folder = artifacts_copy(tmp_path, swap_first_two_merges)
    with pytest.raises(ValueError, match="different tokenizer"):
        load_artifacts(folder, "cpu")


# The fingerprint covers what decides the IDs (the merges), not the metadata around them.
@needs_checkpoint
def test_metadata_change_keeps_fingerprint(tmp_path):
    folder = artifacts_copy(tmp_path, change_text_hash)
    original, edited = BasicBPETokenizer(), BasicBPETokenizer()
    original.load(ARTIFACTS / "bpe.json")
    edited.load(folder / "bpe.json")
    assert edited.fingerprint() == original.fingerprint()
    load_artifacts(folder, "cpu")


# An unstamped checkpoint must be refused with a clear message, not a KeyError or TypeError.
@pytest.mark.parametrize("contents", [{}, {"tokenizer_fingerprint": None}], ids=["key_absent", "value_none"])
def test_checkpoint_without_fingerprint_is_refused(tmp_path, contents):
    path = tmp_path / "unstamped.pt"
    torch.save(contents, path)
    with pytest.raises((AssertionError, ValueError), match="proper fingerprint"):
        load_checkpoint(path, "cpu", expected_fingerprint="a" * 64)
