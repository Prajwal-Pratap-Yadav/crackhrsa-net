# ═══════ SAFETY CHECK — stops Run All here (on purpose) if this is not the persistent Phase-3 notebook ═══════
import os, json
from pathlib import Path
from collections import Counter
P3_SAFETY_OK = False
_P = Path("/kaggle/working/persist"); _problems = []
if not (_P/"v3"/"queue"/"state.json").exists():
    _problems.append("persist/v3/queue/state.json not found: import this notebook into the Kaggle notebook used so far "
                     "(Persistence: Files), not into a new notebook")
for _f in ("v3lib.py", "models_v3.py", "train_v3.py", "eval_v3.py", "queue_v3.py", "plan_v3.py"):
    if not (_P/"scripts"/_f).exists(): _problems.append(f"persist/scripts/{_f} missing")
if not isinstance(RUN_TRAINING, bool): _problems.append("SETTINGS: RUN_TRAINING must be True or False (without quotes)")
if not (RUN_FINAL_ANALYSIS == "auto" or isinstance(RUN_FINAL_ANALYSIS, bool)):
    _problems.append('SETTINGS: RUN_FINAL_ANALYSIS must be "auto", True or False')
try:
    _ok_h = float(RUN_SESSION_H) > 0
except Exception:
    _ok_h = False
if not _ok_h: _problems.append("SETTINGS: RUN_SESSION_H must be a number of hours, e.g. 11 + 50 / 60 or 7.0")
try:
    import torch; _ngpu = torch.cuda.device_count()
except Exception:
    _ngpu = 0
if RUN_TRAINING is True and _ngpu < 1 and not os.environ.get("V3_ALLOW_CPU"):
    _problems.append("no GPU: set Accelerator to GPU T4 x2 (or RUN_TRAINING = False in the SETTINGS cell)")
with open(REPORT, "a") as _fh:
    _fh.write("SAFETY CHECK: " + ("OK" if not _problems else "STOP: " + " | ".join(_problems)) + "\n")
if _problems:
    raise RuntimeError("STOP — Run All halted on purpose:\n  - " + "\n  - ".join(_problems))
_st = json.loads((_P/"v3"/"queue"/"state.json").read_text())
print(f"persistent Phase-3 files found | GPUs: {_ngpu} | queue: {dict(Counter(s['status'] for s in _st.values()))}")
if float(RUN_SESSION_H) > P3_MAX_SESSION_H: print(f"note: RUN_SESSION_H above {p3_hm(P3_MAX_SESSION_H)} -> {p3_hm(P3_MAX_SESSION_H)} is used")
_end = P3_SESSION_T0 + min(float(RUN_SESSION_H), P3_MAX_SESSION_H) * 3600
_sched = (f"session schedule: started {p3_clock(P3_SESSION_T0)} | training stops {p3_clock(_end - P3_END_RESERVE_S)} | "
          f"session end, report ready, press Stop Session: {p3_clock(_end)} | Kaggle's 12-h limit: {p3_clock(P3_SESSION_T0 + 43200)}")
_src = (f"session start = {P3_T0_SOURCE} (this kernel started {p3_clock(P3_KERNEL_T0)}); if this is later than the time you "
        f"started the session, tell me")
print(_sched); print(_src)
_net = []                                     # internet: Block 2 installs pinned packages, Block 50P repairs the weights cache
for _u in ("https://pypi.org/simple/timm/", "https://huggingface.co/api/models/nvidia/mit-b2"):
    try:
        import urllib.request
        with urllib.request.urlopen(urllib.request.Request(_u, method="HEAD"), timeout=15) as _r: _net.append(None)
    except Exception as _e:
        _net.append(f"{_u.split('/')[2]} not reachable ({type(_e).__name__}: {str(_e)[:80]})")
_net_msg = ("internet: on (pypi.org and huggingface.co reachable)" if not any(_net) else
            "WARNING internet: " + "; ".join(n for n in _net if n) + " -> switch Internet on in the notebook settings: "
            "without it Block 2 cannot install the pinned packages and Block 50P cannot repair a damaged weights cache")
print(_net_msg)
_ldg = p3_ledger_load()                       # a damaged stage ledger is set aside here (NOTE printed), never deleted
print(f"stage ledger: {len(_ldg['sessions'])} earlier session(s) recorded | stages: "
      + (", ".join(f"{k} {v.get('status')}" for k, v in sorted(_ldg["stages"].items())) or "none yet"))
with open(REPORT, "a") as _fh: _fh.write(_sched + "\n" + _src + "\n" + _net_msg + "\n")
P3_SAFETY_OK = True
