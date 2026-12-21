Output of the make_table.py file

```
Generation throughput INCLUDING prefill (median of repeats).

### mac_cpu  (dtype torch.float32, P = 5, repeats 3/3)

| New BPE tokens | Uncached median s | Cached median s | Uncached tok/s | Cached tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 50 | 0.138 | 0.051 | 362.8 | 981.0 | 2.70x |
| 200 | 0.906 | 0.265 | 220.8 | 755.9 | 3.42x |
| 800 | 7.108 | 1.099 | 112.5 | 728.3 | 6.47x |

### mac_mps  (dtype torch.float32, P = 5, repeats 3/3)

| New BPE tokens | Uncached median s | Cached median s | Uncached tok/s | Cached tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 50 | 0.045 | 0.042 | 1115.8 | 1190.9 | 1.07x |
| 200 | 0.235 | 0.163 | 850.9 | 1224.5 | 1.44x |
| 800 | 2.462 | 0.674 | 324.9 | 1186.7 | 3.65x |

### colab_cpu  (dtype torch.float32, P = 5, repeats 3/3)

| New BPE tokens | Uncached median s | Cached median s | Uncached tok/s | Cached tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 50 | 0.342 | 0.164 | 146.1 | 305.6 | 2.09x |
| 200 | 2.144 | 0.696 | 93.3 | 287.5 | 3.08x |
| 800 | 21.018 | 2.937 | 38.1 | 272.4 | 7.16x |

### colab_cuda  (dtype torch.float32, P = 5, repeats 3/3)

| New BPE tokens | Uncached median s | Cached median s | Uncached tok/s | Cached tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| 50 | 0.158 | 0.171 | 315.9 | 291.7 | 0.92x |
| 200 | 0.642 | 0.689 | 311.4 | 290.3 | 0.93x |
| 800 | 2.549 | 2.736 | 313.8 | 292.4 | 0.93x |

Wrote /Users/raghu-2264/Raghu/Personal Works/learnings/inference-engineering/Month 5/benchmarks/results.csv
```

session9_flop_compare.ipynb contains the flops involved in both cached & uncached path, and also no of ops (ie torch.{} operations).