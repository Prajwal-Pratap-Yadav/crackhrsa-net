%%phase3 setup BLOCK 2
# ═══════════════════════ BLOCK 2 — DEPENDENCIES ═══════════════════════
import subprocess, sys, importlib, importlib.util, warnings
warnings.filterwarnings("ignore")
_pip = subprocess.run([sys.executable,"-m","pip","install","-q","--no-warn-script-location",
                       "timm==1.0.11","albumentations==1.4.18","einops","fvcore"], capture_output=True, text=True)
import importlib.metadata as _md                 # the registered versions must be the installed ones (fail loudly if not)
_got = {d: _md.version(d) if importlib.util.find_spec(d.replace("-", "_")) else None for d in ("timm", "albumentations")}
if _got != {"timm": "1.0.11", "albumentations": "1.4.18"}:
    raise RuntimeError(f"pinned packages not installed: {_got} (registered: timm 1.0.11, albumentations 1.4.18); pip exit "
                       f"{_pip.returncode}: {(_pip.stderr or _pip.stdout)[-600:]} -> is Internet on in the notebook settings?")
for m in ("torch","timm","albumentations","cv2","numpy"):
    print(f"{m:16s}", getattr(importlib.import_module(m), "__version__", "?"))
import torch
print("cuda:", torch.cuda.is_available(), "| devices:", torch.cuda.device_count())
if torch.cuda.is_available():                    # absent in a CPU-only session
    p = torch.cuda.get_device_properties(0)
    print(f"SM {p.major}.{p.minor} | fp16 (bf16 depthwise unsupported below SM 8.0)")

# verify the backbone downloads cleanly — a truncated cache is a common failure
import os, logging
for n in ("huggingface_hub","timm"): logging.getLogger(n).setLevel(logging.ERROR)
HF = os.environ.get("HF_HOME", "/kaggle/working/persist/cache/huggingface")
from pathlib import Path
def _small(f):                                   # a broken cache link counts as truncated
    try: return f.stat().st_size < 50_000_000
    except OSError: return True
bad = [f for f in Path(HF).rglob("*.safetensors") if _small(f)]
if bad:
    import shutil
    for f in bad: print("removing truncated cache file:", f.name); f.unlink(missing_ok=True)
    for d in Path(HF).rglob("*convnext*"):
        if d.is_dir(): shutil.rmtree(d, ignore_errors=True)
import timm, shutil, time
for _try in range(1, 4):                         # a download can be cut: remove this model's cache and try again
    try:
        _m = timm.create_model("convnextv2_tiny.fcmae_ft_in22k_in1k", pretrained=True,
                               features_only=True, out_indices=(0,1,2,3))
        break
    except Exception as _e:
        if _try == 3: raise
        print(f"backbone load failed (attempt {_try}: {type(_e).__name__}: {str(_e)[:150]})"
              " -> its cache is removed and it is downloaded again")
        for d in list(Path(HF).rglob("*convnextv2_tiny*")):
            if d.is_dir(): shutil.rmtree(d, ignore_errors=True)
        time.sleep(10 * _try)
print("backbone OK — channels:", _m.feature_info.channels(),
      f"| {sum(q.numel() for q in _m.parameters())/1e6:.2f}M")
del _m
