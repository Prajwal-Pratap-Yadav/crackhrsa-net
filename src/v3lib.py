# ═══════════════════════ BLOCK 51 — v3lib.py (Phase 3 shared library; confirmation version) ═══════════════════════
"""Phase 3 (Experiment III): controlled benchmark under a frozen, competitor-free protocol.

Guarantees (same discipline as v2lib):
  * never modifies or deletes an Experiment I / II artefact; every Phase-3 output lives under persist/v3/
  * every result file is written atomically, never overwritten, and registered with its sha256 in the
    registry of its own directory (_registry.json, file-locked so two GPU workers can write safely)
  * operating points are always selected on validation and frozen (hashed) before a test image is read
"""
import os, sys, json, time, hashlib, math, random, shutil, warnings, logging, fcntl, contextlib
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore"); warnings.simplefilter("ignore")
for _n in ("huggingface_hub", "timm", "albumentations", "torch", "PIL", "skimage", "transformers"):
    logging.getLogger(_n).setLevel(logging.ERROR)
from pathlib import Path
import numpy as np
import cv2
cv2.setNumThreads(0)          # OpenCV's thread pool + fork()ed DataLoader workers deadlock; workers parallelise instead
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt as edt

PERSIST = Path("/kaggle/working/persist")
SCRIPTS, DATA, CKPT, LOGS = PERSIST/"scripts", PERSIST/"data", PERSIST/"checkpoints", PERSIST/"logs"
V3 = PERSIST/"v3"
RUNS, QDIR, EXPI, RECON, EXT = V3/"runs", V3/"queue", V3/"expI", V3/"recon", V3/"external"
WEIGHTS, RESUME, TABLES, LABEL, PREREG = V3/"weights", V3/"resume", V3/"tables", V3/"labeling", V3/"prereg"
HELD = V3/"held"        # fp32 checkpoints of validation-only runs (amendment 2), kept until their test evaluation
SCR = Path(os.environ.get("V3_SCRATCH", "/tmp/v3scr"))         # big local disk; lost when the session ends
INPUT = Path(os.environ.get("V3_INPUT", "/kaggle/input"))
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")
EXPECT = {"deepcrack": (300, 237, 60), "crack500": (1088, 725, 204),
          "cracktree": (810, 206, 162), "crackmix": (2198, 1168, 460)}
if os.environ.get("V3_EXPECT_OVERRIDE"):                         # local smoke tests only
    EXPECT = {k: tuple(v) for k, v in json.loads(os.environ["V3_EXPECT_OVERRIDE"]).items()}
IMG_H, IMG_W = 384, 544
KEYS = ("precision", "iou", "recall", "f1")
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

sys.path.insert(0, str(SCRIPTS))
import crack_arch as CA                                          # noqa: E402  (audited, unchanged)
DCMA = {k: dict(v) for k, v in CA.DCMA.items()}                  # DCMA-Net published values (precision/iou/recall/f1)
DCMA_SD = {"deepcrack": dict(precision=0.63, iou=0.25, recall=0.93, f1=0.18),
           "crack500": dict(precision=0.33, iou=0.25, recall=0.64, f1=0.15),
           "cracktree": dict(precision=0.28, iou=0.42, recall=0.27, f1=0.26),
           "crackmix": dict(precision=1.53, iou=0.11, recall=1.94, f1=0.07)}

# ── values REPORTED in DCMA-Net's paper for all 16 methods (never re-run there by us; used for tables only) ──
REPORTED = {   # DCMA-Net paper (Yan et al., EAAI 148 (2025) 110411), Tables 2-5: mean +- SD as printed (runs not stated)
    # method: (P, sd, IoU, sd, R, sd, F1, sd); parsed from the PDF text layer, cell-by-cell checked (Block 65 prints them)
    "deepcrack": {
        "UNet": (57.38, 1.04, 51.90, 1.26, 89.34, 0.81, 69.88, 0.97),
        "SegNet": (59.11, 0.39, 53.41, 0.06, 88.75, 0.60, 70.96, 0.15),
        "PSPNet": (59.11, 1.16, 53.25, 0.92, 87.95, 2.59, 70.68, 0.68),
        "DeepLabV3": (58.56, 1.14, 52.88, 1.21, 88.64, 2.33, 70.51, 0.89),
        "ResUNet++": (60.13, 0.81, 53.72, 0.80, 87.10, 1.32, 71.14, 0.54),
        "AttenUNet": (60.12, 1.06, 52.91, 0.77, 86.56, 2.09, 70.94, 0.52),
        "UNet++": (60.15, 1.15, 53.74, 0.29, 87.63, 1.95, 71.31, 0.20),
        "DeepCrack1": (59.99, 1.85, 54.65, 1.17, 89.41, 1.69, 71.77, 0.92),
        "DeepCrack2": (60.37, 0.31, 55.10, 0.72, 89.55, 1.77, 72.11, 0.41),
        "CrackSegNet": (59.71, 0.34, 53.59, 0.19, 87.95, 0.77, 71.13, 0.09),
        "RUCNet": (58.63, 1.32, 53.33, 1.23, 88.40, 0.86, 70.49, 0.93),
        "STRNet": (58.53, 0.66, 52.39, 1.07, 88.14, 1.85, 70.34, 0.62),
        "ADCNet": (60.33, 0.80, 54.72, 0.33, 89.13, 1.92, 71.94, 0.11),
        "TransMUNet": (61.36, 0.72, 56.04, 0.21, 88.99, 1.53, 72.63, 0.15),
        "CrackformerII": (60.62, 1.27, 55.64, 0.37, 89.37, 1.35, 72.22, 0.46),
        "DCMA-Net": (62.07, 0.63, 57.12, 0.25, 89.84, 0.93, 73.41, 0.18),
    },
    "crack500": {
        "UNet": (64.91, 2.17, 53.56, 0.34, 77.30, 2.94, 70.51, 0.25),
        "SegNet": (67.82, 1.28, 55.12, 1.48, 76.19, 1.65, 71.76, 1.18),
        "PSPNet": (67.92, 1.04, 56.76, 0.32, 79.25, 0.76, 73.14, 0.29),
        "DeepLabV3": (68.16, 0.93, 56.41, 0.48, 77.98, 0.86, 72.73, 0.38),
        "ResUNet++": (71.35, 0.66, 55.72, 1.13, 73.44, 2.68, 72.35, 0.94),
        "AttenUNet": (68.61, 2.09, 57.03, 0.99, 78.71, 2.01, 73.28, 0.79),
        "UNet++": (68.58, 0.62, 57.15, 0.15, 79.03, 0.81, 73.43, 0.09),
        "DeepCrack1": (70.55, 2.23, 58.24, 0.18, 78.34, 2.92, 74.18, 0.12),
        "DeepCrack2": (72.50, 2.15, 58.27, 0.46, 76.20, 2.02, 74.27, 0.39),
        "CrackSegNet": (71.43, 1.24, 57.40, 0.28, 76.05, 1.66, 73.65, 0.22),
        "RUCNet": (70.45, 1.23, 55.76, 0.56, 74.76, 1.02, 72.53, 0.38),
        "STRNet": (69.71, 1.60, 56.42, 1.81, 76.03, 1.50, 72.73, 1.44),
        "ADCNet": (73.05, 1.93, 58.61, 0.20, 76.36, 2.02, 74.63, 0.12),
        "TransMUNet": (74.56, 1.31, 58.83, 0.20, 75.15, 1.60, 74.84, 0.15),
        "CrackformerII": (71.31, 0.89, 57.84, 0.82, 77.25, 0.73, 74.16, 0.48),
        "DCMA-Net": (75.60, 0.33, 59.84, 0.25, 75.68, 0.64, 75.64, 0.15),
    },
    "cracktree": {
        "UNet": (80.77, 0.78, 63.40, 1.21, 75.38, 2.30, 77.96, 0.86),
        "SegNet": (67.94, 0.91, 52.11, 0.93, 70.17, 1.28, 69.03, 0.74),
        "PSPNet": (22.51, 0.15, 18.08, 0.01, 56.72, 0.38, 32.23, 0.09),
        "DeepLabV3": (47.28, 0.66, 41.02, 0.30, 76.05, 0.74, 58.30, 0.30),
        "ResUNet++": (78.75, 1.53, 64.93, 0.44, 78.96, 0.96, 78.84, 0.37),
        "AttenUNet": (81.12, 0.72, 65.30, 0.92, 77.52, 1.18, 79.28, 0.60),
        "UNet++": (82.43, 0.12, 65.94, 0.37, 77.36, 0.42, 79.82, 0.26),
        "DeepCrack1": (76.61, 1.13, 61.25, 0.27, 75.73, 0.80, 76.16, 0.16),
        "DeepCrack2": (79.56, 0.81, 62.35, 0.78, 74.75, 1.26, 77.07, 0.53),
        "CrackSegNet": (77.99, 0.78, 61.01, 0.69, 74.08, 0.64, 75.98, 0.48),
        "RUCNet": (80.66, 0.21, 66.40, 0.50, 79.18, 0.88, 79.91, 0.35),
        "STRNet": (75.75, 2.36, 60.34, 1.54, 75.21, 2.33, 75.44, 1.15),
        "ADCNet": (80.67, 0.25, 66.41, 0.81, 79.18, 0.74, 79.92, 0.49),
        "TransMUNet": (80.07, 0.71, 66.72, 0.50, 80.03, 1.33, 80.04, 0.33),
        "CrackformerII": (80.83, 0.76, 67.43, 0.60, 80.18, 0.07, 80.50, 0.41),
        "DCMA-Net": (82.08, 0.28, 69.02, 0.42, 81.41, 0.27, 81.74, 0.26),
    },
    "crackmix": {
        "UNet": (60.04, 0.83, 49.23, 0.50, 77.87, 0.91, 67.80, 0.47),
        "SegNet": (60.59, 1.08, 48.11, 0.54, 73.30, 1.49, 66.32, 0.51),
        "PSPNet": (57.58, 1.48, 47.77, 0.24, 74.05, 2.14, 64.75, 0.24),
        "DeepLabV3": (59.97, 0.97, 49.20, 0.38, 76.65, 1.06, 67.28, 0.43),
        "ResUNet++": (61.80, 1.55, 49.85, 0.22, 75.75, 1.64, 68.04, 0.30),
        "AttenUNet": (62.46, 1.08, 51.02, 0.57, 77.63, 0.71, 69.22, 0.44),
        "UNet++": (66.90, 1.89, 52.58, 0.35, 74.89, 1.88, 70.63, 0.34),
        "DeepCrack1": (66.78, 1.23, 53.18, 0.31, 75.68, 1.66, 70.93, 0.10),
        "DeepCrack2": (69.59, 2.03, 53.84, 0.66, 73.58, 2.93, 71.46, 0.37),
        "CrackSegNet": (66.83, 3.30, 51.41, 0.42, 72.70, 3.87, 69.50, 0.34),
        "RUCNet": (67.86, 2.97, 53.56, 0.66, 74.77, 3.16, 71.05, 0.50),
        "STRNet": (61.64, 3.49, 48.42, 0.47, 73.75, 4.37, 66.97, 0.66),
        "ADCNet": (70.02, 0.71, 57.09, 0.16, 78.39, 0.92, 73.96, 0.06),
        "TransMUNet": (71.67, 1.64, 56.47, 1.15, 75.85, 2.77, 73.66, 0.55),
        "CrackformerII": (71.33, 1.25, 56.90, 0.48, 76.65, 1.71, 73.87, 0.23),
        "DCMA-Net": (71.97, 1.53, 59.38, 0.11, 79.84, 1.94, 75.67, 0.07),
    },
}
REPORTED_EFF = {   # DCMA-Net paper, Table 6 (CrackMix, 2 x RTX 4090): params M, size MB, train s/epoch, 'FLOPs (G)', inference s (1168 images)
    "UNet": (31.04, 118.51, 121.07, 174.5, 46.75),
    "SegNet": (29.44, 112.43, 111.27, 128.16, 43.18),
    "PSPNet": (46.59, 178.06, 99.25, 141.55, 42.78),
    "DeepLabV3": (21.55, 82.32, 97.98, 145.75, 44.74),
    "ResUNet++": (14.48, 55.38, 203.01, 226.31, 65.77),
    "AttenUNet": (34.87, 133.19, 169.86, 212.42, 62.19),
    "UNet++": (36.62, 139.85, 362.96, 442.01, 95.32),
    "DeepCrack1": (14.72, 56.22, 67.43, 64.2, 36.81),
    "DeepCrack2": (16.52, 63.11, 285.78, 145.48, 57.84),
    "CrackSegNet": (12.15, 46.45, 559.71, 163.33, 51.32),
    "RUCNet": (15.19, 58.02, 111.64, 93.91, 57.92),
    "STRNet": (2.08, 8.1, 94.19, 11.48, 52.53),
    "ADCNet": (29.36, 112.31, 103.25, 56.58, 66.35),
    "TransMUNet": (22.88, 87.54, 316.52, 128.99, 93.16),
    "CrackformerII": (4.55, 19.23, 396.93, 65.23, 102.85),
    "DCMA-Net": (9.23, 35.7, 161.25, 66.1, 76.32),
}
REPORTED_REF = {"UNet": "Ronneberger et al., 2015", "SegNet": "Badrinarayanan et al., 2017", "PSPNet": "Zhao et al., 2017", "DeepLabV3": "Chen et al., 2018", "ResUNet++": "Jha et al., 2019", "AttenUNet": "Oktay et al., 2018", "UNet++": "Zhou et al., 2018", "DeepCrack1": "Liu et al., 2019", "DeepCrack2": "Zou et al., 2018", "CrackSegNet": "Ran et al., 2021", "RUCNet": "Yu et al., 2022", "STRNet": "Kang and Cha, 2022", "ADCNet": "Yan et al., 2022", "TransMUNet": "Tao et al., 2023", "CrackformerII": "Liu et al., 2023", "DCMA-Net": "Yan et al., 2025"}

# ── grids (identical to Experiment II; fixed before any Phase-3 evaluation) ────────────────────
_lo, _mid, _hi = np.arange(0.002, 0.100, 0.008), np.arange(0.100, 0.902, 0.020), np.arange(0.910, 0.999, 0.008)
THRS = sorted({round(float(x), 4) for x in np.concatenate([_lo, _mid, _hi])})             # 66 thresholds
RADII = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
THRS_ORIG = [round(float(x), 2) for x in np.arange(0.10, 0.92, 0.02)]                   # evaluate.py grid (41)
RADII_ORIG = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
THRS_TRAIN = [round(float(x), 2) for x in np.arange(0.20, 0.82, 0.05)]                  # train.py grid (13)
RADII_TRAIN = [-2, -1, 0, 1, 2, 3]
TI50, RI0 = THRS.index(0.5), RADII.index(0)
TI_ORIG = [THRS.index(round(t, 4)) for t in THRS_ORIG]; RI_ORIG = [RADII.index(r) for r in RADII_ORIG]
assert len(THRS) == 66 and len(TI_ORIG) == 41 and len(RI_ORIG) == 9


class StopBlock(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise StopBlock(msg)


# ── logging, hashing, locked registry, atomic no-overwrite writers ─────────────────────────────
def log(msg, f=None):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg)
    print(msg, flush=True)
    try:
        V3.mkdir(parents=True, exist_ok=True)
        with open(f or V3/"run_log.txt", "a") as fh: fh.write(line + "\n")
    except Exception:
        pass


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def norm_hash(p):
    return hashlib.sha256(Path(p).read_text(errors="replace").rstrip().encode()).hexdigest()[:16]


def spec_hash(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


@contextlib.contextmanager
def locked(lockfile):
    lockfile = Path(lockfile); lockfile.parent.mkdir(parents=True, exist_ok=True)
    with open(lockfile, "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _register(path):
    path = Path(path); reg_f = path.parent/"_registry.json"
    with locked(path.parent/"_registry.lock"):
        reg = json.loads(reg_f.read_text()) if reg_f.exists() else {}
        reg[path.name] = dict(sha256=sha256_file(path), bytes=path.stat().st_size,
                              created=time.strftime("%Y-%m-%d %H:%M:%S"))
        tmp = reg_f.with_name(reg_f.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(reg, f, indent=1); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, reg_f)


def verify(path):
    path = Path(path); reg_f = path.parent/"_registry.json"
    if not (path.exists() and reg_f.exists()): return False
    rec = json.loads(reg_f.read_text()).get(path.name)
    return rec is not None and rec["sha256"] == sha256_file(path)


def _safe(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (Path, torch.dtype)): return str(o)
    if isinstance(o, (set, tuple)): return list(o)
    raise TypeError(type(o))


def write_json(obj, path, overwrite=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_safe); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); _register(path)
    return path


def write_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); _register(path)
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def free_gb(p=PERSIST):
    return shutil.disk_usage(str(p)).free / 2**30


def seed_all(s):
    random.seed(s); np.random.seed(s % (2**32 - 1)); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def env_versions():
    out = {}
    for m in ("torch", "timm", "albumentations", "numpy", "cv2", "scipy", "skimage", "transformers"):
        try:
            mod = __import__(m); out[m] = getattr(mod, "__version__", "?")
        except Exception:
            out[m] = "missing"
    out["cuda"] = torch.version.cuda; out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return out


SCRIPT_FILES = ("v3lib.py", "models_v3.py", "train_v3.py", "eval_v3.py", "queue_v3.py", "plan_v3.py")


def script_hashes():
    return {f: (norm_hash(SCRIPTS/f) if (SCRIPTS/f).exists() else None) for f in SCRIPT_FILES}


# ── data ───────────────────────────────────────────────────────────────────────────────────────
def parent_of(path):
    s = Path(path).stem
    return s.rsplit("__c", 1)[0] if "__c" in s else s


def source_of(path):
    s = str(path).lower()
    return ("cracktree" if "cracktree" in s else "crack500" if "crack500" in s else
            "deepcrack" if "deepcrack" in s else "other")


def splits(ds):
    tr_all = CA.load_pairs(DATA/f"{ds}.json", "train")
    trn, va = CA.grouped_val_split(tr_all, CA.Config.val_frac, 42)
    te = CA.load_pairs(DATA/f"{ds}.json", "test")
    require((len(tr_all), len(te), len(va)) == EXPECT[ds],
            f"{ds}: split sizes {(len(tr_all), len(te), len(va))} != {EXPECT[ds]}")
    return dict(train=trn, val=va, test=te)


def cluster_ids(pairs):
    keys = [(source_of(a), parent_of(a)) for a, _ in pairs]
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([uniq[k] for k in keys], np.int64), [f"{s}/{p}" for s, p in keys]


def read_pair(ip, mp):
    """Exactly crack_arch.CrackDataset's read path: EXIF ignored, BGR->RGB, mask >127."""
    img, msk = CA.imread_rgb(ip), CA.imread_gray(mp)
    if img is None or msk is None:
        raise RuntimeError(f"unreadable pair: {ip} | {mp}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[:2] != msk.shape[:2]:
        msk = cv2.resize(msk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, (msk > 127).astype(np.uint8)


def label_mod(m, mode):
    """Controlled annotation-width manipulation (Phase-3 stroke-width test).
    thin : 1-px centre-lines (skeleton of the annotation)        -> CrackTree-like convention
    thick: annotation dilated by a disk of radius 2 (+4 px width)"""
    if not mode: return m
    m = m.astype(bool)
    if mode == "thin":
        from skimage.morphology import skeletonize
        return skeletonize(m).astype(np.uint8) if m.any() else m.astype(np.uint8)
    if mode == "thick":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.dilate(m.astype(np.uint8), k)
    raise ValueError(mode)


def sample_seed(seed, epoch, idx):
    """Augmentation seed of one training sample: a pure function of (run seed, epoch, sample index), so every model
    trained with the same seed sees exactly the same augmented sample at the same epoch, whatever its batch size,
    worker count or interruptions."""
    h = hashlib.blake2b(f"{int(seed)}|{int(epoch)}|{int(idx)}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % (2**32 - 1)


class CachedTrainSet(torch.utils.data.Dataset):
    """Training set held in RAM (decoded once); augmentation pipeline identical to crack_arch.CrackDataset, with the
    random state of every sample fixed by sample_seed(seed, epoch, index).
    Optional (amendment 2, candidate B): bg_pool = crack-free windows of the training photographs (crackfree_pool);
    each epoch adds round(bg_ratio x len(pairs)) of them, drawn without replacement as a fixed function of
    (seed, epoch), with an all-zero mask and the same augmentation. Without a pool the set is exactly as before."""
    def __init__(self, pairs, need_orient=False, lmod=None, seed=0, bg_pool=None, bg_ratio=0.0):
        self.tf, self.need_orient, self.seed, self.epoch = CA.build_transforms(True), need_orient, int(seed), 0
        self.imgs, self.msks = [], []
        for ip, mp in pairs:
            im, m = read_pair(ip, mp); self.imgs.append(im); self.msks.append(label_mod(m, lmod))
        self.n_core, self.bg = len(self.imgs), list(bg_pool or [])
        self.n_bg = min(len(self.bg), int(round(float(bg_ratio) * self.n_core))) if self.bg else 0
        self.bg_sel = []
        self.set_epoch(0)
    def set_epoch(self, e):
        self.epoch = int(e)
        if self.n_bg:
            self.bg_sel = np.random.default_rng([self.seed, self.epoch, 7]).permutation(len(self.bg))[:self.n_bg].tolist()
    def __len__(self): return self.n_core + self.n_bg
    def __getitem__(self, i):
        s = sample_seed(self.seed, self.epoch, i); random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if i < self.n_core:
            out = self.tf(image=self.imgs[i], mask=self.msks[i])
        else:
            im = self.bg[self.bg_sel[i - self.n_core]]
            out = self.tf(image=im, mask=np.zeros(im.shape[:2], np.uint8))
        x, y = out["image"], out["mask"]
        if x.shape[-2] != IMG_H or x.shape[-1] != IMG_W:
            x = F.interpolate(x[None].float(), size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)[0]
            y = F.interpolate(y[None, None].float(), size=(IMG_H, IMG_W), mode="nearest")[0, 0]
        y = y.float().unsqueeze(0)
        item = {"image": x.float(), "mask": y}
        if self.need_orient:
            ov, vv = CA.orientation_target(y[0].numpy())
            item["orient"], item["ovalid"] = torch.from_numpy(ov), torch.from_numpy(vv)
        return item


class CachedEvalSet(torch.utils.data.Dataset):
    """544x384 crops, no augmentation; returns uint8 RGB and {0,1} mask (normalised on the GPU)."""
    def __init__(self, pairs, lmod=None):
        self.items = []
        for ip, mp in pairs:
            im, m = read_pair(ip, mp)
            require(im.shape[:2] == (IMG_H, IMG_W), f"eval crop {ip} is {im.shape[:2]}, expected 384x544")
            self.items.append((im, label_mod(m, lmod)))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        im, m = self.items[i]
        return torch.from_numpy(np.ascontiguousarray(im)), torch.from_numpy(np.ascontiguousarray(m))


# ── training-side source photographs (amendment 2: candidate B and the validation-photograph metric) ──────────
def source_photos(ds, stems):
    """Source photographs of CRACK500 / CrackTree with the given stems (parents of training / validation crops), found
    exactly as build_data.build() found them: {stem: (image path, mask path)}. Only the CRACK500 train / val folders
    are listed; in the shared CrackTree folder only these stems are opened, so no test photograph is ever read."""
    import build_data as BD
    if ds == "crack500":
        c5 = BD.find_dir("CRACK500"); require(c5 is not None, "CRACK500 input folder not found")
        out = {}
        for sub in ("traindata", "valdata"):
            d = c5/sub
            if not d.exists():
                hits = [h for h in sorted(c5.glob(f"**/{sub}")) if h.is_dir()]; d = hits[0] if hits else None
            require(d is not None, f"CRACK500 {sub} folder not found")
            for ip, mp in BD.pair_flat(d): out[Path(ip).stem] = (ip, mp)   # a later duplicate wins, as in make_crops
    elif ds == "cracktree":
        ctd = BD.find_dir("CrackTree_260", "cracktree-260", "CrackTree260")
        if ctd is None:
            g = BD.find_dir("gt"); ctd = g.parent if g else None
        require(ctd is not None, "CrackTree input folder not found")
        imgd = ctd/"image" if (ctd/"image").exists() else BD.find_dir("image")
        gtd = ctd/"gt" if (ctd/"gt").exists() else BD.find_dir("gt")
        out = {Path(ip).stem: (ip, mp) for ip, mp in BD.pair_by_stem(imgd, gtd)}       # paths only, nothing decoded
    else:
        return {}
    return {k: out[k] for k in stems if k in out}


def iter_split_photos(ds, pairs):
    """Yields (record, image BGR, mask 0/255) for every source photograph of the window crops in `pairs` (one split),
    read with build_data's reader. Every crop of the split is checked against its grid window of the photograph,
    pixel for pixel (image and mask), so the photograph <-> crop mapping is exact."""
    import build_data as BD
    by = {}
    for i, (a, _) in enumerate(pairs):
        st = Path(a).stem
        require("__c" in st, f"{a}: not a window crop")
        pid, k = st.rsplit("__c", 1); by.setdefault(pid, {})[int(k)] = i
    src = source_photos(ds, sorted(by))
    for pid in sorted(by):
        require(pid in src, f"{ds}: source photograph of the crops {pid}__c* not found")
        ip, mp = src[pid]; img, msk = BD._load(Path(ip), Path(mp))
        require(img is not None, f"unreadable photograph {ip}")
        H, W = img.shape[:2]; wins = BD.grid_windows(H, W)
        require(not (ds == "cracktree" and (W, H) == (960, 720)), f"{ip}: a CrackTree test-size photograph")
        for k, i in by[pid].items():
            require(k < len(wins), f"{pairs[i][0]}: window index {k} outside the grid of {ip}")
            x, y = wins[k]; a, b = pairs[i]
            ci, cm = CA.imread_rgb(a), CA.imread_gray(b)
            require(ci is not None and cm is not None and np.array_equal(ci, img[y:y + IMG_H, x:x + IMG_W])
                    and np.array_equal(cm > 127, msk[y:y + IMG_H, x:x + IMG_W] > 127),
                    f"{a}: crop differs from window {k} of {ip}")
        yield dict(pid=pid, img=str(ip), gt=str(mp), H=H, W=W, crops=sorted(by[pid]), windows=wins), img, msk


def crackfree_pool(ds, train_pairs):
    """Candidate B: the grid windows of the TRAINING photographs (parents of the training crops; never a validation or
    test photograph) that contain no annotated crack pixel. These are windows the crop rule discards.
    -> (list of RGB uint8 windows, list of (photo, k, x, y)), in a fixed order."""
    if ds == "crackmix":                                 # CrackMix = DeepCrack + CRACK500 + CrackTree crops: the pool of
        wins, meta = [], []                              # each source, from CrackMix's own training split
        for src in ("crack500", "cracktree"):
            w_, m_ = crackfree_pool(src, [p for p in train_pairs if source_of(p[0]) == src])
            wins += w_; meta += [(src,) + tuple(m) for m in m_]
        return wins, meta
    if ds not in ("crack500", "cracktree"): return [], []
    wins, meta = [], []
    for rec, img, msk in iter_split_photos(ds, train_pairs):
        for k, (x, y) in enumerate(rec["windows"]):
            if k in rec["crops"] or (msk[y:y + IMG_H, x:x + IMG_W] > 127).any(): continue
            wins.append(np.ascontiguousarray(cv2.cvtColor(img[y:y + IMG_H, x:x + IMG_W], cv2.COLOR_BGR2RGB)))
            meta.append((rec["pid"], k, int(x), int(y)))
    return wins, meta


_LUT = {}


def _norm_lut(dev):
    """(3, 256) float32 table built with exactly the float32 operations of albumentations 1.4.18 A.Normalize on uint8
    input (albucore.normalize_lut: (v - mean*255) * (1 / (std*255)))."""
    if dev not in _LUT:
        mean_np = np.array(MEAN, dtype=np.float32) * 255.0
        den = np.reciprocal(np.array(STD, dtype=np.float32) * 255.0)
        lut = (np.arange(0, 256, dtype=np.float32) - mean_np.reshape(-1, 1)) * den.reshape(-1, 1)
        _LUT[dev] = torch.from_numpy(np.ascontiguousarray(lut, dtype=np.float32)).to(dev)
    return _LUT[dev]


def to_input(x_uint8, dev):
    """(B,H,W,3) uint8 -> normalised (B,3,H,W) float32, bit-identical to A.Normalize + ToTensorV2 of the Experiment I
    evaluation (crack_arch.build_transforms(False)): a table look-up, so no floating-point re-association."""
    x = x_uint8.to(dev, non_blocking=True).permute(0, 3, 1, 2).long()
    lut = _norm_lut(dev)
    return torch.stack([lut[c][x[:, c]] for c in range(3)], 1)


def seg_prob(model, x, tta=False):
    o = model(x); p = torch.sigmoid(o["seg"].float())
    if tta:
        for dims in ([-1], [-2], [-1, -2]):
            p = p + torch.sigmoid(torch.flip(model(torch.flip(x, dims))["seg"].float(), dims))
        p = p / 4.0
    return p


def oom_fallback(fn, bs, log=print):
    """Runs fn(bs) and returns (result, bs). On CUDA out-of-memory the batch is halved and fn re-run from the start.
    Only for inference (eval mode, no gradients), where the batch size does not change per-image outputs beyond
    floating-point noise; the batch actually used is recorded by the caller."""
    while True:
        try:
            return fn(bs), bs
        except torch.cuda.OutOfMemoryError:
            if bs <= 1: raise
            import gc; gc.collect(); torch.cuda.empty_cache(); bs = max(1, bs // 2)
            log(f"CUDA out of memory -> inference batch reduced to {bs}")


@torch.no_grad()
def infer_crops(model, ds_or_pairs, dev, bs=4, tta=False, lmod=None, workers=2):
    """Yields (i0, prob (B,1,H,W) cuda float, mask (B,1,H,W) cuda float) over 544x384 crops."""
    ds = ds_or_pairs if isinstance(ds_or_pairs, torch.utils.data.Dataset) else CachedEvalSet(ds_or_pairs, lmod)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers,
                                     pin_memory=dev.startswith("cuda"))
    i0, dt = 0, dev.split(":")[0]
    for xb, yb in dl:
        x = to_input(xb, dev); y = yb.to(dev).float().unsqueeze(1)
        with torch.autocast(device_type=dt, dtype=torch.float16, enabled=dt == "cuda"):
            p = seg_prob(model, x, tta)
        require(p.shape == y.shape, f"prob {tuple(p.shape)} vs mask {tuple(y.shape)}")
        require(bool(torch.isfinite(p).all()), "non-finite probabilities")
        yield i0, p, y
        i0 += x.shape[0]


def _origins(L, w, s):
    if L <= w: return [0]
    n = int(math.ceil((L - w) / s)) + 1
    return sorted({int(round(i * (L - w) / (n - 1))) for i in range(n)})


@torch.no_grad()
def predict_full(model, img_rgb, dev, bs=4, stride=(288, 408), tta=False):
    """Probability map at native resolution for an arbitrary-size image: 544x384 windows (reflect-padded if the
    image is smaller), origins spread uniformly with at most `stride` spacing, overlapping probabilities averaged."""
    H0, W0 = img_rgb.shape[:2]
    ph, pw = max(0, IMG_H - H0), max(0, IMG_W - W0)
    img = cv2.copyMakeBorder(img_rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else img_rgb
    H, W = img.shape[:2]
    wins = [(x, y) for y in _origins(H, IMG_H, stride[0]) for x in _origins(W, IMG_W, stride[1])]
    acc = torch.zeros((H, W), device=dev); cnt = torch.zeros((H, W), device=dev)
    dt = dev.split(":")[0]
    for k in range(0, len(wins), bs):
        chunk = wins[k:k + bs]
        xb = torch.from_numpy(np.stack([img[y:y + IMG_H, x:x + IMG_W] for x, y in chunk]))
        with torch.autocast(device_type=dt, dtype=torch.float16, enabled=dt == "cuda"):
            p = seg_prob(model, to_input(xb, dev), tta)[:, 0].float()
        for j, (x, y) in enumerate(chunk):
            acc[y:y + IMG_H, x:x + IMG_W] += p[j]; cnt[y:y + IMG_H, x:x + IMG_W] += 1
    prob = (acc / cnt.clamp(min=1))[:H0, :W0]
    require(bool(torch.isfinite(prob).all()), "non-finite stitched probabilities")
    return prob


# ── counting (GPU) ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _cnt(pred, m, gsum):
    tp = (pred * m).sum(dim=(1, 2, 3)); ps = pred.sum(dim=(1, 2, 3))
    return torch.stack([tp, ps - tp, gsum - tp], -1).round().long()


@torch.no_grad()
def counts_thr(prob, m, thrs=THRS):
    """(B, T, 3) TP/FP/FN at r = 0."""
    gsum = m.sum(dim=(1, 2, 3))
    return torch.stack([_cnt((prob >= t).float(), m, gsum) for t in thrs], 1)


@torch.no_grad()
def counts_grid(prob, m, thrs=THRS, radii=RADII):
    """(B, T, R, 3) TP/FP/FN for threshold x morphological radius (crack_arch.t_morph)."""
    gsum = m.sum(dim=(1, 2, 3))
    out = torch.empty(prob.shape[0], len(thrs), len(radii), 3, dtype=torch.long, device=prob.device)
    for ti, t in enumerate(thrs):
        base = (prob >= t).float()
        for ri, r in enumerate(radii):
            out[:, ti, ri] = _cnt(CA.t_morph(base, r), m, gsum)
    return out


def binarize(prob, cell):
    """(B,1,H,W) prob -> (B,1,H,W) float {0,1} prediction for a (tau, r) cell."""
    return CA.t_morph((prob >= float(cell["tau"])).float(), int(cell.get("r", 0)))


@torch.no_grad()
def counts_cells(prob, m, cells):
    gsum = m.sum(dim=(1, 2, 3))
    return torch.stack([_cnt(binarize(prob, c), m, gsum) for c in cells], 1)        # (B, C, 3)


@torch.no_grad()
def relaxed_counts(pred, m, tol=2):
    """Tolerance-based counts (Chebyshev tolerance `tol` px): [pred px within tol of GT, pred px,
    GT px within tol of pred, GT px] -> relaxed P = a/b, relaxed R = c/d."""
    k = 2 * tol + 1
    near_g = F.max_pool2d(m, k, 1, tol); near_p = F.max_pool2d(pred, k, 1, tol)
    return torch.stack([(pred * near_g).sum((1, 2, 3)), pred.sum((1, 2, 3)),
                        (m * near_p).sum((1, 2, 3)), m.sum((1, 2, 3))], -1).round().long()


class Hist:
    """2048-bin probability histogram of positive and negative pixels (exact AUCs at bin resolution)."""
    def __init__(self, dev, bins=2048):
        self.h = CA.ProbHistogram(dev, bins)
    def update(self, p, y): self.h.update(p, y)
    def arrays(self): return self.h.pos.cpu().numpy(), self.h.neg.cpu().numpy()
    def curves(self): return self.h.curves()


def hist_metrics(pos, neg, nb_ece=15):
    """AUC-ROC, AUC-PR, best F1 (=ODS, pixel level) and its threshold, ECE and Brier score from a histogram."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64); B = len(pos)
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0: return {}
    tp = np.cumsum(pos[::-1])[::-1]; fp = np.cumsum(neg[::-1])[::-1]
    tpr, fpr = tp / P, fp / N; prec = tp / np.maximum(tp + fp, 1e-12)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    auc_roc = float(trapz(np.concatenate([[0], tpr[::-1], [1]]), np.concatenate([[0], fpr[::-1], [1]])))
    rec_a, prec_a = np.concatenate([[0], tpr[::-1]]), np.concatenate([[1], prec[::-1]])
    auc_pr = float(np.sum(np.diff(rec_a) * prec_a[1:]))
    f1 = 2 * prec * tpr / np.maximum(prec + tpr, 1e-12); k = int(np.argmax(f1))
    centers = np.clip((np.arange(B) + 0.5) / (B - 1), 0.0, 1.0)            # bin i = [i, i+1)/(B-1)
    ece, brier = 0.0, 0.0
    edges = np.linspace(0, 1, nb_ece + 1); tot = P + N
    for i in range(nb_ece):
        sel = (centers >= edges[i]) & ((centers < edges[i + 1]) if i < nb_ece - 1 else (centers <= 1))
        n = pos[sel].sum() + neg[sel].sum()
        if n > 0:
            conf = (centers[sel] * (pos[sel] + neg[sel])).sum() / n; acc = pos[sel].sum() / n
            ece += n / tot * abs(acc - conf)
    brier = float(((1 - centers) ** 2 * pos + centers ** 2 * neg).sum() / tot)
    return dict(auc_roc=auc_roc * 100, auc_pr=auc_pr * 100, ods_f1=float(f1[k]) * 100,
                ods_thr=float(k / (B - 1)), ece=float(ece) * 100, brier=brier, prevalence=float(P / tot) * 100)


# ── metrics from counts ────────────────────────────────────────────────────────────────────────
def prf(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, np.float64) for v in (tp, fp, fn)); e = 1e-12
    P = tp / np.maximum(tp + fp, e) * 100; R = tp / np.maximum(tp + fn, e) * 100
    I = tp / np.maximum(tp + fp + fn, e) * 100; Fm = 2 * P * R / np.maximum(P + R, e)
    return P, I, R, Fm


def global_metrics(c):
    s = np.asarray(c).reshape(-1, 3).sum(0); P, I, R, Fm = prf(s[0], s[1], s[2])
    return dict(precision=float(P), iou=float(I), recall=float(R), f1=float(Fm))


def per_image(c):
    """Convention (c): mean P, R, IoU over images with defined P and R; F1 from mean P and R.
    Also mean per-image F1 (convention b) and the number of images used."""
    c = np.asarray(c, np.float64); tp, fp, fn = c[:, 0], c[:, 1], c[:, 2]
    ok = ((tp + fp) > 0) & ((tp + fn) > 0)
    if not ok.any(): return dict(precision=np.nan, iou=np.nan, recall=np.nan, f1=np.nan, f1_mean=np.nan, n=0)
    P = np.mean(tp[ok] / (tp[ok] + fp[ok])) * 100; R = np.mean(tp[ok] / (tp[ok] + fn[ok])) * 100
    I = np.mean(tp[ok] / (tp[ok] + fp[ok] + fn[ok])) * 100
    Fm = np.mean(2 * tp[ok] / (2 * tp[ok] + fp[ok] + fn[ok])) * 100
    return dict(precision=float(P), iou=float(I), recall=float(R), f1=float(2 * P * R / (P + R)),
                f1_mean=float(Fm), n=int(ok.sum()))


def ois_f1(cthr):
    """OIS: mean over images (with GT or prediction) of the image-optimal F1 over the threshold grid."""
    c = np.asarray(cthr, np.float64); tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * tp + fp + fn; f = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), np.nan)
    has = (c[:, 0, 0] + c[:, 0, 2]) > 0                    # image has GT
    best = np.nanmax(np.where(np.isfinite(f), f, -1), 1); best[best < 0] = np.nan
    return float(np.nanmean(best[has]) * 100) if has.any() else float("nan")


def tally(m, ds):
    d = DCMA[ds]
    return dict(four=int(sum(m[k] > d[k] for k in KEYS)),
                pr=int(m["precision"] > d["precision"]) + int(m["recall"] > d["recall"]))


# ── operating-point rules, selected on validation (exact replicas of Experiment II) ─────────────
def margin_pick(Mg, thrs_idx, radii_idx, d):
    sub = Mg[np.ix_(thrs_idx, radii_idx)]
    P, I, R, Fm = prf(sub[..., 0], sub[..., 1], sub[..., 2]); mg = CA.VAL_MARGIN; cap = CA.MARGIN_CAP
    st = np.stack([np.minimum(P - (d["precision"] + mg[0]), cap), np.minimum(I - (d["iou"] + mg[1]), cap),
                   np.minimum(R - (d["recall"] + mg[2]), cap), np.minimum(Fm - (d["f1"] + mg[3]), cap)], 0)
    m = st.min(0); a, b = np.unravel_index(np.argmax(m), m.shape)
    return thrs_idx[a], radii_idx[b], float(m[a, b])


def select_rules(Mg, ds):
    """Mg: validation counts summed over crops, shape (66, 10, 3). Returns the frozen rule cells."""
    Mg = np.asarray(Mg, np.float64); d = DCMA[ds]
    cells = {"DEF": dict(tau=0.5, r=0)}
    PT, IT, RT, FT = prf(Mg[:, RI0, 0], Mg[:, RI0, 1], Mg[:, RI0, 2])
    k1 = int(np.argmax(FT)); cells["T_R1"] = dict(tau=THRS[k1], r=0); Rstar = float(RT[k1])
    ok = RT >= Rstar + 5.0
    k3 = int(np.argmax(np.where(ok, IT, -np.inf))) if ok.any() else int(np.argmax(RT))
    cells["T_R3"] = dict(tau=THRS[k3], r=0, infeasible=bool(not ok.any()))
    PM, IM, RM, FM = prf(Mg[..., 0], Mg[..., 1], Mg[..., 2])
    a, b = np.unravel_index(int(np.argmax(FM)), FM.shape); cells["M_R1"] = dict(tau=THRS[a], r=RADII[b])
    a, b, mg = margin_pick(Mg, TI_ORIG, RI_ORIG, d); cells["ORIG"] = dict(tau=THRS[a], r=RADII[b], val_margin=mg)
    for nm, c in cells.items():
        s = Mg[THRS.index(round(c["tau"], 4)), RADII.index(c["r"])]
        c["name"] = nm; c["val"] = dict(zip(KEYS, map(float, prf(s[0], s[1], s[2]))))
    return cells, Rstar


RULES = ("DEF", "T_R1", "T_R3", "M_R1", "ORIG")


def train_margin(Mtr, ds):
    """Exact replica of MorphConfusion.best_by_margin on train.py's grid (13 thresholds x radii -2..3)."""
    P, I, R, Fm = prf(Mtr[..., 0], Mtr[..., 1], Mtr[..., 2]); d = DCMA[ds]; mg = CA.VAL_MARGIN; cap = CA.MARGIN_CAP
    st = np.stack([np.minimum(P - (d["precision"] + mg[0]), cap), np.minimum(I - (d["iou"] + mg[1]), cap),
                   np.minimum(R - (d["recall"] + mg[2]), cap), np.minimum(Fm - (d["f1"] + mg[3]), cap)], 0).min(0)
    ti, ri = np.unravel_index(int(np.argmax(st)), st.shape)
    return float(st[ti, ri]), THRS_TRAIN[ti], RADII_TRAIN[ri]


# ── crack measurement (inspection quantities) ─────────────────────────────────────────────────
def measure(b, min_area=10):
    """Length = skeleton pixel count; mean / p95 width = 2 x EDT at skeleton pixels; components >= min_area."""
    from skimage.morphology import skeletonize
    b = np.asarray(b, bool)
    if not b.any(): return dict(length=0.0, w_mean=0.0, w_p95=0.0, n_comp=0, area=0)
    sk = skeletonize(b); d = edt(b)[sk]
    lab, n = ndi.label(b, structure=np.ones((3, 3), bool))
    area = np.bincount(lab.ravel())[1:] if n else np.zeros(0)
    return dict(length=float(sk.sum()), w_mean=float(2 * d.mean()) if d.size else 0.0,
                w_p95=float(2 * np.percentile(d, 95)) if d.size else 0.0,
                n_comp=int((area >= min_area).sum()), area=int(b.sum()))


# ── statistics ─────────────────────────────────────────────────────────────────────────────────
def boot_weights(cid, B=10000, seed=12345, chunk=1000):
    rng = np.random.default_rng(seed); K = int(cid.max()) + 1
    for s in range(0, B, chunk):
        b = min(chunk, B - s)
        yield rng.multinomial(K, np.full(K, 1.0 / K), size=b)[:, cid].astype(np.float64)


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi))) if x.size else (np.nan, np.nan)


def boot_p(d):
    """Two-sided bootstrap p for H0: difference = 0. Bootstrap replicates exactly at 0 count half to each side (so a
    distribution concentrated at 0 gives p = 1, never more); floored at 1/B."""
    d = np.asarray(d, np.float64); d = d[np.isfinite(d)]
    if not d.size: return np.nan
    z = 0.5 * (d == 0).mean()
    return float(min(1.0, max(2 * min((d < 0).mean() + z, (d > 0).mean() + z), 1.0 / d.size)))


def holm(pvals):
    p = np.asarray(pvals, np.float64); m = len(p); order = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def hier_boot_f1(counts_by_model, cid, B=10000, seed=7, metric="f1", conv="global"):
    """Hierarchical bootstrap: resample source photographs (shared across models: paired over images) and,
    independently per model, seeds with replacement. counts_by_model: {model: (S, N, 3)} per-crop counts on the
    SAME test crops. Returns {model: (B,) bootstrap distribution of the seed-mean metric}."""
    rng = np.random.default_rng(seed); out = {k: [] for k in counts_by_model}
    flat = {k: np.asarray(v, np.float64) for k, v in counts_by_model.items()}
    idx = {"precision": 0, "iou": 1, "recall": 2, "f1": 3}[metric]
    for W in boot_weights(cid, B, seed):
        for k, C in flat.items():
            S = C.shape[0]
            if conv == "global":
                s = np.einsum("bn,snc->bsc", W, C)                                   # (b, S, 3)
                M = np.stack(prf(s[..., 0], s[..., 1], s[..., 2]), 0)[idx]           # (b, S)
            else:
                tp, fp, fn = C[..., 0], C[..., 1], C[..., 2]
                ok = ((tp + fp) > 0) & ((tp + fn) > 0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    pi = np.where(ok, tp / (tp + fp), 0.0); ri = np.where(ok, tp / (tp + fn), 0.0)
                    ii = np.where(ok, tp / (tp + fp + fn), 0.0)
                wo = W @ ok.T.astype(np.float64)                                      # (b, S)
                Pc = (W @ pi.T) / wo * 100; Rc = (W @ ri.T) / wo * 100; Ic = (W @ ii.T) / wo * 100
                M = {0: Pc, 1: Ic, 2: Rc, 3: 2 * Pc * Rc / (Pc + Rc)}[idx]
            pick = rng.integers(0, S, size=(M.shape[0], S))
            out[k].append(np.take_along_axis(M, pick, 1).mean(1))
    return {k: np.concatenate(v) for k, v in out.items()}


REF_HASH = {"crack_arch.py": "473260912eaa6e56", "train.py": "0d169d0d96d0da91", "evaluate.py": "a15eaf05bcbf1347",
            "build_data.py": "204d27befef0f40c", "runner.py": "a0fb2ff7f38f34c9", "v2lib.py": "ed71777a2b16d1f9"}


def bootstrap(block, need_gpu=False, need_scripts=SCRIPT_FILES):
    """Guarded start of every Phase-3 block: audited Experiment I/II scripts unchanged, Phase-3 scripts present,
    data splits as expected, device and disk."""
    problems = []
    for f, h in REF_HASH.items():
        p = SCRIPTS/f
        if not p.exists(): problems.append(f"{f} missing")
        elif norm_hash(p) != h: problems.append(f"{f} differs from the audited version")
    for f in need_scripts:
        if not (SCRIPTS/f).exists(): problems.append(f"{f} missing -> run its %%writefile block")
    for ds in DATASETS:
        jp = DATA/f"{ds}.json"
        if not jp.exists(): problems.append(f"{jp.name} missing"); continue
        d = json.loads(jp.read_text())
        if (len(d["train"]), len(d["test"])) != EXPECT[ds][:2]:
            problems.append(f"{ds}: split sizes {len(d['train'])}/{len(d['test'])} != {EXPECT[ds][:2]}")
    cuda = torch.cuda.is_available()
    if need_gpu and not cuda and not os.environ.get("V3_ALLOW_CPU"): problems.append("no CUDA device (GPU block)")
    if free_gb() < 1.0: problems.append(f"only {free_gb():.1f} GB free under {PERSIST}")
    require(not problems, "; ".join(problems))
    for d in (V3, RUNS, QDIR, EXPI, RECON, EXT, WEIGHTS, RESUME, TABLES, LABEL, PREREG, HELD): d.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0" if cuda else "cpu"
    ng = torch.cuda.device_count() if cuda else 0
    log(f"[{block}] bootstrap OK | torch {torch.__version__} | {ng} GPU(s) "
        f"{torch.cuda.get_device_name(0) if cuda else ''} | free {free_gb():.1f} GB | out {V3}")
    return dict(dev=dev, n_gpu=ng)


def gate(block, fails, warns=()):
    for w in warns: print(f"  WARN  {w}")
    for f in fails: print(f"  FAIL  {f}")
    ok = not fails
    print(f"\n{block} GATE: {'PASS' if ok else 'FAIL'}", flush=True)
    log(f"[{block}] GATE {'PASS' if ok else 'FAIL'} ({len(fails)} fail, {len(warns)} warn)")
    return ok
