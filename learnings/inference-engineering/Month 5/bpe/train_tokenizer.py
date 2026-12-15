from bpe.tokenizer import BasicBPETokenizer
from gpt.data import split_text
import time
import torch

file_name = "./data/shakespeare.txt"
with open(file_name) as f:
    text = f.read()
    
tokenize, _ = split_text(text)
bpe = BasicBPETokenizer()

start = time.perf_counter_ns()
bpe.train(text=tokenize, vocab_size=512)
end = time.perf_counter_ns()
total_time = (end - start) * 1e-9
print(f"total time to train the tokenizer: {total_time:.3f}s") # 28.448s

log = "./artifacts/merge_log_512.txt"
with open(log, "w") as f:
    f.write(str(bpe.merges))
    
final_ids = bpe.encode(tokenize)
assert bpe.decode(final_ids) == tokenize
print(f"{len(tokenize)/len(final_ids):.2f}") #1.96

validation_ids = bpe.encode(_)
assert bpe.decode(validation_ids) == _
print(f"{len(_)/len(validation_ids):.2f}") #1.94