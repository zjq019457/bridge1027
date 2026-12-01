"""CPU packing cost of chunk packing and DedupPack (BGE-small ranking, 1,024 tokens, Qwen tokenizer), one instance at a
time on one pinned CPU core, after encoding (BGE similarities from the cache), as the two CPU rows of the cost table.
Runs the same 100 instances as timing2.py (seed-0 shuffle) and then all 1,150 test instances.
usage: python timing_cpu.py OUT.json"""
import json, os, random, statistics, sys, time
for v in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
RES = Path(os.environ.get("BP_ROOT", "D:/BridgePack_backup_20261027")) / "bridge1027/research"
sys.path.insert(0, str(RES))
import localpack as L  # noqa: E402
import packers as P  # noqa: E402
try:
    import psutil
    psutil.Process().cpu_affinity([2])
    PIN = "core 2"
except Exception as e:  # noqa: BLE001
    PIN = f"not pinned ({e.__class__.__name__})"

tok = L.HFLike(L.TOKDIR)
ALL = L.load_samples()
SUB = list(ALL); random.Random(0).shuffle(SUB); SUB = SUB[:100]
METHODS = {"DedupPack": lambda s: P.lex_rep(s, tok, budget=1024, seed_mode=1, sent=1),
           "Chunk packing": lambda s: P.bge_chunk(s, tok, budget=1024)}
R = {"pinned": PIN}
for name, fn in METHODS.items():
    fn(ALL[0])  # warm-up (loads the BGE cache)
    for split, S in (("100 (timing2 subset)", SUB), ("1150 (all test)", ALL)):
        ts = []
        for s in S:
            t = time.perf_counter(); fn(s); ts.append(time.perf_counter() - t)
        R[f"{name} | {split}"] = dict(n=len(ts), mean_s=round(statistics.mean(ts), 3), median_s=round(statistics.median(ts), 3),
                                     p90_s=round(sorted(ts)[int(0.9 * len(ts))], 3), max_s=round(max(ts), 3))
        print(name, split, R[f"{name} | {split}"], flush=True)
        json.dump(R, open(sys.argv[1], "w"), indent=1)
print("TIMING_DONE", flush=True)
