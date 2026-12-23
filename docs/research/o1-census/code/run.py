"""Run a lines/ (or census/) script for one event: python run.py EVENT script.py [args]"""
import os, sys, runpy
CEN = "/private/tmp/claude-501/s/888114121113/scratchpad/census"
LINES = "/private/tmp/claude-501/s/888114121113/scratchpad/lines"
ev, script = sys.argv[1], sys.argv[2]
os.environ["EVENT"] = ev
sys.path[:0] = [CEN, LINES]
from evcfg import evdir
d = evdir(ev); os.chdir(d)
if not os.path.exists("web"): os.symlink(LINES + "/web", "web")
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script if os.path.isabs(script) else (CEN + "/" + script if os.path.exists(CEN + "/" + script) else LINES + "/" + script), run_name="__main__")
