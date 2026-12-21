"""Session 9 Part 7: rebuild the headline table from benchmarks/raw_times.csv alone.

Reads every measured request, takes the MEDIAN elapsed time per (device, mode, N),
and computes
    throughput = N / t_median          (generation throughput INCLUDING prefill)
    speedup    = t_uncached / t_cached
Writes benchmarks/results.csv and prints one markdown table per device.

Usage (from the Month 5 folder):  python benchmarks/make_table.py
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
RAW_CSV = HERE / "raw_times.csv"
RESULTS_CSV = HERE / "results.csv"

UNCACHED, CACHED = "generate_uncached", "generate_cached"
NS_PER_S = 1e9


def load_raw(path: Path):
    """Group elapsed seconds by (device, mode, N). Also collect per-device metadata."""
    times = defaultdict(list)          # (device, mode, N) -> [elapsed_s, ...]
    meta = {}                          # device -> (P, dtype)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            device = row["config.device"]
            mode = row["mode"]
            n = int(row["new_tokens"])
            times[(device, mode, n)].append(int(row["elapsed_ns"]) / NS_PER_S)

            p, dtype = int(row["P"]), row["config.dtype"]
            # Contract check: one prompt and one dtype per device, both modes.
            if meta.setdefault(device, (p, dtype)) != (p, dtype):
                raise ValueError(f"{device}: mixed P/dtype in raw data: {meta[device]} vs {(p, dtype)}")
    return times, meta


def summarize(times, meta):
    """One result row per (device, N), built only from the raw timings."""
    devices = list(dict.fromkeys(d for d, _, _ in times))        # keep CSV order
    rows = []
    for device in devices:
        ns = sorted({n for d, _, n in times if d == device})
        for n in ns:
            unc = times.get((device, UNCACHED, n))
            cac = times.get((device, CACHED, n))
            if not unc or not cac:
                raise ValueError(f"{device}, N={n}: missing a mode (uncached={bool(unc)}, cached={bool(cac)})")

            t_unc, t_cac = statistics.median(unc), statistics.median(cac)
            rows.append({
                "device": device,
                "dtype": meta[device][1],
                "prompt_tokens": meta[device][0],
                "new_tokens": n,
                "repeats_uncached": len(unc),
                "repeats_cached": len(cac),
                "uncached_median_s": t_unc,
                "cached_median_s": t_cac,
                "uncached_tok_per_s": n / t_unc,      # numerator is N, never N + P
                "cached_tok_per_s": n / t_cac,
                "speedup": t_unc / t_cac,
                # Noise check from Part 6: (max - min) / median, per mode.
                "uncached_spread_pct": 100 * (max(unc) - min(unc)) / t_unc,
                "cached_spread_pct": 100 * (max(cac) - min(cac)) / t_cac,
            })
    return rows


def write_results(rows, path: Path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_tables(rows):
    for device in dict.fromkeys(r["device"] for r in rows):
        dev_rows = [r for r in rows if r["device"] == device]
        first = dev_rows[0]
        print(f"\n### {device}  (dtype {first['dtype']}, P = {first['prompt_tokens']}, "
              f"repeats {first['repeats_uncached']}/{first['repeats_cached']})\n")
        print("| New BPE tokens | Uncached median s | Cached median s | Uncached tok/s | Cached tok/s | Speedup |")
        print("|---|---:|---:|---:|---:|---:|")
        for r in dev_rows:
            print(f"| {r['new_tokens']} | {r['uncached_median_s']:.3f} | {r['cached_median_s']:.3f} | "
                  f"{r['uncached_tok_per_s']:.1f} | {r['cached_tok_per_s']:.1f} | {r['speedup']:.2f}x |")

        noisy = [r for r in dev_rows if max(r["uncached_spread_pct"], r["cached_spread_pct"]) > 20]
        for r in noisy:
            print(f"  ! N={r['new_tokens']}: repeat spread uncached {r['uncached_spread_pct']:.0f}%, "
                  f"cached {r['cached_spread_pct']:.0f}% (> 20%, check for background load)")


def main():
    times, meta = load_raw(RAW_CSV)
    rows = summarize(times, meta)
    write_results(rows, RESULTS_CSV)
    print("Generation throughput INCLUDING prefill (median of repeats).")
    print_tables(rows)
    print(f"\nWrote {RESULTS_CSV}")


if __name__ == "__main__":
    main()

