"""Batch queue: run scripts/run_event.py on the events in queue.txt, at most `cat maxjobs.txt` at a time.

Re-reads queue.txt and maxjobs.txt whenever a slot frees up (so both can be edited while it runs). A failed run is
retried once. After a success the event's strain HDF5 files are deleted. Pauses starting new runs while free disk
< 12 GB. State in status.json; logs in logs/<event>[.retry].log."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Users/thijs/Projects/overtone")
B = Path("/private/tmp/claude-501/s/888114121113/scratchpad/batch")
LOGS = B / "logs"
TAG = "-lvk"
STATUS = B / "status.json"


def queue():
    return [l.split("#")[0].strip() for l in (B / "queue.txt").read_text().splitlines() if l.split("#")[0].strip()]


def maxjobs():
    try:
        return int((B / "maxjobs.txt").read_text().strip())
    except Exception:
        return 2


def free_gb():
    return shutil.disk_usage(ROOT).free / 1e9


def strain_files(ev):
    sys.path.insert(0, str(ROOT / "src"))
    out = subprocess.run(["uv", "run", "python", "-c",
                          f"from overtone.data import FILES, DATA_DIR; print('\\n'.join(str(DATA_DIR / u.rsplit('/',1)[1]) for u in FILES['{ev}'].values()))"],
                         cwd=ROOT, capture_output=True, text=True)
    return [Path(p) for p in out.stdout.split() if p.endswith(".hdf5")]


def main():
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    running = {}                    # ev -> (proc, attempt, t_start)
    while True:
        for ev, (proc, attempt, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[ev]
            dt = time.time() - t0
            ok = rc == 0 and (ROOT / "data/runs" / f"{ev}{TAG}_summary.json").exists()
            if ok:
                status[ev] = {"state": "done", "attempt": attempt, "seconds": dt}
                for p in strain_files(ev):
                    if p.exists():
                        p.unlink()
            elif attempt == 1:
                status[ev] = {"state": "retry", "rc": rc, "seconds": dt}
                running[ev] = (start(ev, 2), 2, time.time())
            else:
                status[ev] = {"state": "failed", "rc": rc, "seconds": dt}
            STATUS.write_text(json.dumps(status, indent=1))
        todo = [e for e in queue() if e not in status and e not in running]
        if (B / "stop").exists() and not running:
            break
        if not todo and not running:
            break
        while todo and len(running) < maxjobs() and free_gb() > 12 and not (B / "stop").exists():
            ev = todo.pop(0)
            status[ev] = {"state": "running"}
            running[ev] = (start(ev, 1), 1, time.time())
            STATUS.write_text(json.dumps(status, indent=1))
            time.sleep(60)          # stagger downloads / loads
        time.sleep(20)
    print("driver done", flush=True)


def start(ev, attempt):
    log = LOGS / f"{ev}{'' if attempt == 1 else '.retry'}.log"
    workers = (B / "workers.txt").read_text().strip() if (B / "workers.txt").exists() else "4"
    cmd = ["uv", "run", "python", "scripts/run_event.py", ev, f"--tag={TAG}", "--posterior", "0", "--compact",
           "--workers", workers]
    fh = open(log, "w")
    fh.write(" ".join(cmd) + f"\n# start {time.strftime('%H:%M:%S')}\n")
    fh.flush()
    return subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)


if __name__ == "__main__":
    main()
