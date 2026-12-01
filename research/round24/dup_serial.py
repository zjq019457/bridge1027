"""Serial (no multiprocessing) version of dup_controls.py for configs whose workers crash in a pool.
usage: python dup_serial.py CONFIG [START] [END]  -> prints progress, writes per-instance rows to dup_<cfg>.jsonl
(resumable: instances already in the file are skipped)."""
import json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import dup_controls as DC  # noqa: E402

cfg = sys.argv[1]
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
end = int(sys.argv[3]) if len(sys.argv) > 3 else None
samples = DC.L.load_samples()[start:end]
out = Path(__file__).with_name(f"dup_{cfg}.jsonl")
done = {json.loads(l)["key"] for l in out.open(encoding="utf-8")} if out.exists() else set()
t0 = time.time()
with out.open("a", encoding="utf-8") as f:
    for n, s in enumerate(samples):
        key = f"{s['task']}/{s['sample_id']}"
        if key in done:
            continue
        try:
            r = DC.work((cfg, 1024, s))
        except Exception:
            print("ERROR", key, traceback.format_exc()[-600:], flush=True)
            continue
        f.write(json.dumps(r) + "\n"); f.flush()
        if n % 50 == 0:
            print(n, key, round(time.time() - t0), flush=True)
print("DONE", cfg, flush=True)
