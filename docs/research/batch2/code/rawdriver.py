"""Raw path over a queue of events, N at a time (processes): overtone.rawpath.process -> data/raw/.
Strain files downloaded by a run are deleted after it (files that were on disk before are kept). Crash -> retry
once -> log. Stops starting new events while free disk < 11 GB.

uv run python rawdriver.py queue.txt [N]"""
import json
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

B = Path("/private/tmp/claude-501/s/888114121113/scratchpad/batch2")
OUT = Path("/Users/thijs/Projects/overtone/data/raw")
STATUS = B / "raw_status.json"


def strain_paths(name):
    from overtone.data import DATA_DIR, FILES
    return [DATA_DIR / u.rsplit("/", 1)[1] for u in FILES[name].values()]


def one(name):
    import warnings
    warnings.filterwarnings("ignore")
    from overtone import rawpath
    pre = {p for p in strain_paths(name) if p.exists()}
    err = None
    for attempt in (1, 2):
        try:
            s = rawpath.process(name, OUT, verbose=False)
            res = {"state": "done", "attempt": attempt, "seconds": s["seconds"], "network_snr": s["network_snr"],
                   "amplitude": s["amplitude"], "ratio": s["snr_ratio_published"]}
            break
        except Exception:
            err = traceback.format_exc()
            for p in strain_paths(name):          # a broken download: fetch again
                if p not in pre and p.exists() and attempt == 1 and "OSError" in err:
                    p.unlink()
    else:
        res = {"state": "failed", "error": err[-2000:]}
    for p in strain_paths(name):
        if p not in pre and p.exists():
            p.unlink()
    return name, res


def main():
    names = [l.split("#")[0].strip() for l in Path(sys.argv[1]).read_text().splitlines() if l.split("#")[0].strip()]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    todo = [e for e in names if status.get(e, {}).get("state") != "done"]
    with ProcessPoolExecutor(n) as ex:
        futs = {}
        it = iter(todo)
        def submit():
            for e in it:
                if shutil.disk_usage(OUT.parent).free / 1e9 < 11:
                    print("disk low, not starting", e, flush=True)
                    return False
                futs[ex.submit(one, e)] = e
                return True
            return False
        for _ in range(n):
            submit()
        while futs:
            done = next(as_completed(futs))
            e = futs.pop(done)
            try:
                name, res = done.result()
            except Exception as exc:
                name, res = e, {"state": "failed", "error": repr(exc)}
            status[name] = res
            STATUS.write_text(json.dumps(status, indent=1))
            print(time.strftime("%H:%M:%S"), name, res.get("state"), {k: v for k, v in res.items() if k != "error"},
                  flush=True)
            submit()


if __name__ == "__main__":
    main()
