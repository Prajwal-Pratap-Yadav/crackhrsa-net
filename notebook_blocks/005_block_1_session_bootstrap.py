%%phase3 setup BLOCK 1
# ═══════════════════════ BLOCK 1 — SESSION BOOTSTRAP ═══════════════════════
import os, sys, json, subprocess, warnings, logging
from pathlib import Path

os.environ["NO_ALBUMENTATIONS_UPDATE"]     = "1"
os.environ["PYTHONWARNINGS"]               = "ignore"
os.environ["TORCH_CPP_LOG_LEVEL"]          = "ERROR"
os.environ["TORCH_DISTRIBUTED_DEBUG"]      = "OFF"
os.environ["GLOG_minloglevel"]             = "2"
os.environ["OMP_NUM_THREADS"]              = "2"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]     = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]         = "3"
warnings.filterwarnings("ignore"); warnings.simplefilter("ignore")
for n in ("huggingface_hub","huggingface_hub.file_download","timm",
          "albumentations","torch","torch.distributed","py.warnings","PIL"):
    logging.getLogger(n).setLevel(logging.ERROR)

PERSIST = Path("/kaggle/working/persist")
for d in ["scripts","checkpoints","logs","data","cache/huggingface","cache/torch"]:
    (PERSIST/d).mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"]    = str(PERSIST/"cache/huggingface")
os.environ["TORCH_HOME"] = str(PERSIST/"cache/torch")
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"]  = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"
sys.path.insert(0, str(PERSIST/"scripts"))

try:
    print(subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.used",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout)
except OSError:                                  # no nvidia-smi in a CPU-only session
    print("no GPU (CPU session: training needs GPU T4 x2)")
st = os.statvfs("/kaggle/working"); print(f"working free: {st.f_bavail*st.f_frsize/1e9:.1f} GB")
print("scripts:", sorted(p.name for p in (PERSIST/'scripts').glob('*.py')))
RS = PERSIST/"run_state.json"
if not RS.exists(): json.dump({"runs":{}}, open(RS,"w"), indent=2)
state = json.load(open(RS))
print("run_state:", {k: v.get("status") for k, v in state.get("runs", {}).items()} or "empty")
br = PERSIST/"data/build_report.json"
if br.exists(): print("datasets:", {k: (v["train"], v["test"]) for k, v in json.load(open(br)).items()})
