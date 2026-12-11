%%phase3 setup BLOCK 50
# ═══════ BLOCK 50 — PHASE-3 SESSION CHECK (CPU, ~1 min; every Phase-3 session, right after Blocks 1 and 2) ═══════
# Checks the pinned libraries, installs transformers only if missing (SegFormer baseline), reports GPUs and disk,
# and records any change of a Phase-3 script after pre-registration in persist/v3/prereg/amendments.log
# (append-only: reviewers can see every post-registration code change and its time).
import sys, json, subprocess, time, hashlib, shutil
from pathlib import Path
PERSIST = Path("/kaggle/working/persist"); SCRIPTS = PERSIST/"scripts"; V3 = PERSIST/"v3"
sys.path.insert(0, str(SCRIPTS))
P3 = ("v3lib.py", "models_v3.py", "train_v3.py", "eval_v3.py", "queue_v3.py", "plan_v3.py")
fails, warns = [], []
r = subprocess.run([sys.executable, "-c", "import albumentations as a, timm as t; print(a.__version__, t.__version__)"],
                   capture_output=True, text=True)
got = tuple(r.stdout.split()[-2:]) if r.returncode == 0 else ("?", "?")
print("albumentations / timm:", got)
if got != ("1.4.18", "1.0.11"): fails.append(f"albumentations/timm are {got}, expected ('1.4.18', '1.0.11') -> run Block 2 first")
def _tf():
    r = subprocess.run([sys.executable, "-c", "import transformers; from transformers import SegformerForSemanticSegmentation; "
                        "print(transformers.__version__)"], capture_output=True, text=True)
    return r.stdout.strip().split("\n")[-1] if r.returncode == 0 else None
tv = _tf()
if tv is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-warn-script-location", "transformers>=4.40,<5"])
    tv = _tf()
print("transformers:", tv)
if tv is None: fails.append("transformers (SegFormer) not importable")
try:                                         # absent in CPU-only sessions (Block 62 may be run in one)
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader"],
                       capture_output=True, text=True).stdout.strip()
except OSError:
    q = ""
print("GPUs:\n" + (q or "none (CPU session: training blocks 57, 60, 61 need GPU T4 x2)"))
du = shutil.disk_usage("/kaggle/working"); print(f"/kaggle/working free: {du.free / 2**30:.1f} GB of {du.total / 2**30:.1f} GB")
if du.free / 2**30 < 4: warns.append("less than 4 GB free on /kaggle/working")
present = {f: (SCRIPTS/f).exists() for f in P3}
print("Phase-3 scripts present:", {k: ("yes" if v else "NO") for k, v in present.items()})
pf = V3/"prereg"/"PREREG.json"
if pf.exists() and all(present.values()):
    reg = json.loads(pf.read_text())
    cur = {f: hashlib.sha256((SCRIPTS/f).read_text(errors="replace").rstrip().encode()).hexdigest()[:16] for f in P3}
    lf = V3/"prereg"/"amendments.log"; seen = lf.read_text() if lf.exists() else ""
    for f, h in cur.items():
        if reg["scripts"].get(f) != h:
            tag = f"{f} {reg['scripts'].get(f)} -> {h}"
            if tag not in seen:
                with open(lf, "a") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + tag + "\n")
            warns.append(f"{f} changed after pre-registration ({h}); logged in amendments.log")
    print("pre-registration:", reg["created"], "| scripts unchanged since then:" , all(reg["scripts"].get(f) == h for f, h in cur.items()))
elif not all(present.values()):
    print("-> first Phase-3 session: run Blocks 51-56 (they write the scripts), then 57-61")
qs = V3/"queue"/"state.json"
if qs.exists():
    st = json.loads(qs.read_text()); from collections import Counter
    print("queue:", dict(Counter(s["status"] for s in st.values())))
for w in warns: print("  WARN ", w)
for f in fails: print("  FAIL ", f)
print(f"\nBLOCK 50 GATE: {'PASS' if not fails else 'FAIL'}")
