# ═══════════════════════ BLOCK 36 — v2lib.py ═══════════════════════
"""Shared library for the post-hoc study (Blocks 37-44).

Guarantees: never trains, never modifies or deletes an existing artefact.
Every new output goes to persist/v2/<VER>/ through atomic, no-overwrite writes
and is registered with its sha256 in persist/v2/<VER>/MANIFEST.json. A unit
whose output already exists is skipped (resume). To recompute anything, change
VER (a new directory) -- nothing is ever overwritten in place.
"""
import os, sys, json, time, hashlib, math, gc, re, warnings, logging, random, shutil
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore"); warnings.simplefilter("ignore")
for _n in ("huggingface_hub", "timm", "albumentations", "torch", "PIL", "skimage"):
    logging.getLogger(_n).setLevel(logging.ERROR)
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy import ndimage as ndi
from scipy.ndimage import distance_transform_edt as edt

PERSIST = Path("/kaggle/working/persist")
SCRIPTS, DATA, CKPT, LOGS = PERSIST/"scripts", PERSIST/"data", PERSIST/"checkpoints", PERSIST/"logs"
PAPER = Path("/kaggle/working/paper_results")
VER = os.environ.get("V2_VER", "r1")          # never set this on Kaggle; local smoke tests only
V2 = PERSIST/"v2"/VER
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")
REF_HASH = {"crack_arch.py": "473260912eaa6e56", "train.py": "0d169d0d96d0da91",
            "evaluate.py": "a15eaf05bcbf1347", "build_data.py": "204d27befef0f40c",
            "runner.py": "a0fb2ff7f38f34c9"}
EXPECT = {"deepcrack": (300, 237, 60), "crack500": (1088, 725, 204),
          "cracktree": (810, 206, 162), "crackmix": (2198, 1168, 460)}
if os.environ.get("V2_EXPECT_OVERRIDE"):                       # local smoke tests only
    EXPECT = {k: tuple(v) for k, v in json.loads(os.environ["V2_EXPECT_OVERRIDE"]).items()}
# reference values and their reported run-to-run SDs (Tables 9-12 of the manuscript)
DCMA = {"deepcrack": dict(precision=62.07, iou=57.12, recall=89.84, f1=73.41),
        "crack500":  dict(precision=75.60, iou=59.84, recall=75.68, f1=75.64),
        "cracktree": dict(precision=82.08, iou=69.02, recall=81.41, f1=81.74),
        "crackmix":  dict(precision=71.97, iou=59.38, recall=79.84, f1=75.67)}
DCMA_SD = {"deepcrack": dict(precision=0.63, iou=0.25, recall=0.93, f1=0.18),
           "crack500":  dict(precision=0.33, iou=0.25, recall=0.64, f1=0.15),
           "cracktree": dict(precision=0.28, iou=0.42, recall=0.27, f1=0.26),
           "crackmix":  dict(precision=1.53, iou=0.11, recall=1.94, f1=0.07)}
KEYS = ("precision", "iou", "recall", "f1")

sys.path.insert(0, str(SCRIPTS))
import crack_arch as CA                                         # noqa: E402

# ── decision-rule families (grids fixed before any new evaluation) ─────────
_lo  = np.arange(0.002, 0.100, 0.008)
_mid = np.arange(0.100, 0.902, 0.020)
_hi  = np.arange(0.910, 0.999, 0.008)
THRS = sorted({round(float(x), 4) for x in np.concatenate([_lo, _mid, _hi])})      # 66, = forensics
RADII = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
THRS_ORIG = [round(float(x), 2) for x in np.arange(0.10, 0.92, 0.02)]            # evaluate.py grid
RADII_ORIG = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
ALPHAS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]      # <0 blends toward `thin`, >0 toward `thick`
HLO = [0.01, 0.018, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]     # hysteresis low thresholds
HHI = [0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98]            # hysteresis high thresholds
ATAU = [0.018, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
AMIN = [0, 8, 16, 32, 64, 128]                               # area opening (pixels)
TI50, RI0, AI0 = THRS.index(0.5), RADII.index(0), ALPHAS.index(0.0)
STRUCT8 = np.ones((3, 3), bool)
WBINS = np.linspace(-3.0, 3.0, 241)                          # log2 width-ratio histogram bins
DIST_TOL = 2.0                                               # centreline tolerance (px)


class StopBlock(Exception):
    """Raised by guarded bootstraps: the block stops with an explicit reason."""


def require(cond, msg):
    if not cond:
        raise StopBlock(msg)


# ── logging, hashing, atomic no-overwrite writers ──────────────────────────
def log(msg):
    print(msg, flush=True)
    try:
        V2.mkdir(parents=True, exist_ok=True)
        with open(V2/"run_log.txt", "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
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


def _register(path):
    path = Path(path); man = V2/"MANIFEST.json"
    reg = json.loads(man.read_text()) if man.exists() else {}
    reg[str(path.relative_to(V2))] = dict(sha256=sha256_file(path), bytes=path.stat().st_size,
                                          created=time.strftime("%Y-%m-%d %H:%M:%S"))
    tmp = man.with_name(man.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(reg, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, man)


def verify_registered(path):
    path = Path(path); man = V2/"MANIFEST.json"
    reg = json.loads(man.read_text()) if man.exists() else {}
    rec = reg.get(str(path.relative_to(V2)))
    return rec is not None and rec["sha256"] == sha256_file(path)


def _safe(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, Path): return str(o)
    raise TypeError(type(o))


def write_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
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


# ── environment, seeding, precision ────────────────────────────────────────
def seed_all(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def amp_dtype(dev):
    """bf16 only where tensor cores support it natively (SM >= 8.0); T4 (SM 7.5) -> fp16,
    which is also the precision every reported number was produced with."""
    if dev.startswith("cuda"):
        major, _ = torch.cuda.get_device_capability(int(dev.split(":")[1]) if ":" in dev else 0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.bfloat16


def bootstrap(block, need_gpu=True, need_ckpt=True):
    """Guarded start for every new block: validates scripts, data, checkpoints, device."""
    problems = []
    for f, h in REF_HASH.items():
        p = SCRIPTS/f
        if not p.exists(): problems.append(f"{f} missing")
        elif norm_hash(p) != h: problems.append(f"{f} differs from the audited version")
    for ds in DATASETS:
        jp = DATA/f"{ds}.json"
        if not jp.exists(): problems.append(f"{jp.name} missing"); continue
        d = json.loads(jp.read_text())
        if (len(d["train"]), len(d["test"])) != EXPECT[ds][:2]:
            problems.append(f"{ds}: split sizes {len(d['train'])}/{len(d['test'])} != {EXPECT[ds][:2]}")
        if need_ckpt and not (CKPT/ds/"best.pth").exists():
            problems.append(f"{ds}/best.pth missing")
    cuda = torch.cuda.is_available()
    if need_gpu and not cuda and not os.environ.get("V2_ALLOW_CPU"):
        problems.append("no CUDA device")
    free = shutil.disk_usage(str(PERSIST)).free / 2**30
    if free < 1.0: problems.append(f"only {free:.1f} GB free under {PERSIST}")
    require(not problems, "; ".join(problems))
    V2.mkdir(parents=True, exist_ok=True)
    dev = "cuda:0" if cuda else "cpu"
    amp = amp_dtype(dev)
    seed_all(0)
    log(f"[{block}] bootstrap OK | torch {torch.__version__} | device {dev} | amp {str(amp).split('.')[-1]}"
        f" | free {free:.1f} GB | out {V2}")
    return dict(dev=dev, amp=amp)


# ── data ───────────────────────────────────────────────────────────────────
def parent_of(path):
    s = Path(path).stem
    return s.rsplit("__c", 1)[0] if "__c" in s else s


def source_of(path):
    s = str(path).lower()
    return ("cracktree" if "cracktree" in s else "crack500" if "crack500" in s else
            "deepcrack" if "deepcrack" in s else "other")


def split_pairs(ds):
    tr_all = CA.load_pairs(DATA/f"{ds}.json", "train")
    trn, va = CA.grouped_val_split(tr_all, CA.Config.val_frac, 42)
    te = CA.load_pairs(DATA/f"{ds}.json", "test")
    require(len(va) == EXPECT[ds][2], f"{ds}: val size {len(va)} != {EXPECT[ds][2]}")
    return dict(train=trn, val=va, test=te)


def cluster_ids(pairs):
    """Cluster = (source collection, source photograph). Crops of one photo share a cluster."""
    keys = [(source_of(a), parent_of(a)) for a, _ in pairs]
    uniq = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    return np.array([uniq[k] for k in keys], np.int64), [f"{s}/{p}" for s, p in keys]


# ── model loading with strict key coverage ─────────────────────────────────
SCALE_FALLBACK = {"cracktree": 2.0}          # only for checkpoints that lack cfg_scale


def load_model(run, fname="best.pth", dev="cuda:0", weights=None, path=None):
    p = Path(path) if path else CKPT/run/fname
    require(p.exists(), f"{p} missing")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    msd = ck["model"]
    cfg = CA.Config()
    if "cfg_scale" in ck: cfg.input_scale = float(ck["cfg_scale"])
    else: cfg.input_scale = float(SCALE_FALLBACK.get(run.split("_")[0], 1.0))
    cfg.use_hr = bool(ck.get("cfg_hr", any(k.startswith("hr.") for k in msd)))
    cfg.asa_stages = tuple(s for s in (3, 2) if any(k.startswith(f"dec{s}.asa.") for k in msd))
    model = CA.CrackHRSANet(cfg, pretrained=False)
    use_ema = bool(ck.get("use_ema", True)) if weights is None else (weights == "ema")
    src = CA.ema_weights(ck) if use_ema else {}
    sd = model.state_dict(); missing, badshape = [], []
    for k in sd:
        v = src[k] if k in src else msd.get(k)
        if v is None: missing.append(k); continue
        if tuple(v.shape) != tuple(sd[k].shape): badshape.append(k); continue
        sd[k].copy_(v.to(sd[k].dtype))
    extra = [k for k in msd if k not in sd]
    require(not missing and not badshape and not extra,
            f"{p}: {len(missing)} missing / {len(badshape)} mis-shaped / {len(extra)} unexpected keys "
            f"(e.g. {(missing + badshape + extra)[:3]})")
    for k, v in sd.items():
        require(torch.isfinite(v).all() if v.dtype.is_floating_point else True, f"{p}: non-finite {k}")
    model = model.to(dev).eval()
    meta = dict(run=run, file=str(p.name), epoch=ck.get("epoch"), use_ema=use_ema,
                cfg_scale=cfg.input_scale, cfg_hr=cfg.use_hr, asa_stages=list(cfg.asa_stages),
                threshold=ck.get("threshold"), radius=ck.get("radius"),
                params_M=round(sum(t.numel() for t in model.parameters()) / 1e6, 3))
    del ck, msd, src; gc.collect()
    return model, meta


# ── inference (bit-identical to evaluate.py for `seg`) ─────────────────────
@torch.no_grad()
def infer(model, pairs, dev, amp, tta, bs, heads=("seg",)):
    dl = DataLoader(CA.CrackDataset(pairs, False, False), batch_size=bs, shuffle=False,
                    num_workers=2, pin_memory=dev.startswith("cuda"))
    import contextlib
    i0, dt = 0, dev.split(":")[0]
    for b in dl:
        x, y = b["image"].to(dev), b["mask"].to(dev)
        ctx = torch.autocast(device_type=dt, dtype=amp) if amp is not None else contextlib.nullcontext()
        with ctx:
            o = model(x)
            P = {h: torch.sigmoid(o[h].float()) for h in heads}
            if tta:
                for dims in ([-1], [-2], [-1, -2]):
                    o = model(torch.flip(x, dims))
                    for h in heads:
                        P[h] = P[h] + torch.sigmoid(torch.flip(o[h].float(), dims))
                for h in heads:
                    P[h] = P[h] / 4.0
        for h in heads:
            assert P[h].shape == y.shape, f"shape {tuple(P[h].shape)} vs mask {tuple(y.shape)}"
            assert torch.isfinite(P[h]).all(), f"non-finite probabilities in head {h}"
        yield i0, P, y
        i0 += x.shape[0]
        del x, o


# ── per-crop confusion counts for every family ─────────────────────────────
@torch.no_grad()
def _cnt(pred, m, gsum):
    tp = (pred * m).sum(dim=(1, 2, 3)); ps = pred.sum(dim=(1, 2, 3))
    return torch.stack([tp, ps - tp, gsum - tp], -1).round().long()


@torch.no_grad()
def counts_grid(prob, m, thrs=THRS, radii=RADII):
    """(B, T, R, 3) TP/FP/FN for threshold x morphological radius (paper's family)."""
    gsum = m.sum(dim=(1, 2, 3))
    out = torch.empty(prob.shape[0], len(thrs), len(radii), 3, dtype=torch.long, device=prob.device)
    for ti, t in enumerate(thrs):
        base = (prob >= t).float()
        for ri, r in enumerate(radii):
            out[:, ti, ri] = _cnt(CA.t_morph(base, r), m, gsum)
    return out


def blend_extent(seg, thin, thick, a):
    if a > 0: return (1.0 - a) * seg + a * thick
    if a < 0: return (1.0 + a) * seg + (-a) * thin
    return seg


@torch.no_grad()
def counts_extent(seg, thin, thick, m, thrs=THRS, alphas=ALPHAS):
    """(B, T, A, 3): threshold x learned stroke-extent blend (model's own thin/thick heads)."""
    gsum = m.sum(dim=(1, 2, 3))
    out = torch.empty(seg.shape[0], len(thrs), len(alphas), 3, dtype=torch.long, device=seg.device)
    for ai, a in enumerate(alphas):
        pa = blend_extent(seg, thin, thick, a)
        for ti, t in enumerate(thrs):
            out[:, ti, ai] = _cnt((pa >= t).float(), m, gsum)
    return out


def counts_hyst(p, g, los=HLO, his=HHI):
    """(L, H, 3) hysteresis: keep 8-connected components of p>=lo that reach p>=hi. -1 = invalid."""
    out = np.full((len(los), len(his), 3), -1, np.int64); gsum = int(g.sum())
    for i, lo in enumerate(los):
        lab, n = ndi.label(p >= lo, structure=STRUCT8)
        mx = ndi.maximum(p, labels=lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
        for j, hi in enumerate(his):
            if hi <= lo: continue
            lut = np.zeros(n + 1, bool); lut[1:] = np.asarray(mx) >= hi
            pr = lut[lab]; tp = int((pr & g).sum()); ps = int(pr.sum())
            out[i, j] = (tp, ps - tp, gsum - tp)
    return out


def counts_area(p, g, taus=ATAU, amins=AMIN):
    """(T, A, 3) threshold followed by removal of 8-connected components smaller than amin px."""
    out = np.zeros((len(taus), len(amins), 3), np.int64); gsum = int(g.sum())
    for i, t in enumerate(taus):
        lab, n = ndi.label(p >= t, structure=STRUCT8)
        area = np.bincount(lab.ravel(), minlength=n + 1)
        for j, a in enumerate(amins):
            lut = area >= a; lut[0] = False
            pr = lut[lab]; tp = int((pr & g).sum()); ps = int(pr.sum())
            out[i, j] = (tp, ps - tp, gsum - tp)
    return out


def apply_cell(P, cell):
    """Binary prediction (B, H, W) bool numpy for one named cell. Must agree exactly with
    the vectorised family counts (checked in the smoke test and at run time)."""
    fam = cell["fam"]
    if fam in ("T", "M", "DEF", "ORIG", "ORIGX"):
        b = CA.t_morph((P["seg"] >= cell["tau"]).float(), int(cell.get("r", 0)))
        return (b[:, 0] > 0.5).cpu().numpy()
    if fam == "L":
        pa = blend_extent(P["seg"], P.get("thin"), P.get("thick"), float(cell["alpha"]))
        return (pa[:, 0] >= cell["tau"]).cpu().numpy()
    p = P["seg"][:, 0].float().cpu().numpy()
    out = np.zeros(p.shape, bool)
    for j in range(p.shape[0]):
        if fam == "H":
            lab, n = ndi.label(p[j] >= cell["lo"], structure=STRUCT8)
            mx = ndi.maximum(p[j], labels=lab, index=np.arange(1, n + 1)) if n else np.zeros(0)
            lut = np.zeros(n + 1, bool); lut[1:] = np.asarray(mx) >= cell["hi"]; out[j] = lut[lab]
        elif fam == "A":
            lab, n = ndi.label(p[j] >= cell["tau"], structure=STRUCT8)
            area = np.bincount(lab.ravel(), minlength=n + 1)
            lut = area >= cell["amin"]; lut[0] = False; out[j] = lut[lab]
        else:
            raise ValueError(fam)
    return out


def heads_for(cells):
    need = {"seg"}
    for c in cells:
        if c["fam"] == "L":
            need |= {"thick"} if c["alpha"] > 0 else ({"thin"} if c["alpha"] < 0 else set())
    return tuple(sorted(need))


# ── metrics ────────────────────────────────────────────────────────────────
def prf(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, np.float64) for v in (tp, fp, fn)); e = 1e-12
    P = tp / np.maximum(tp + fp, e) * 100; R = tp / np.maximum(tp + fn, e) * 100
    I = tp / np.maximum(tp + fp + fn, e) * 100; F = 2 * P * R / np.maximum(P + R, e)
    return P, I, R, F


def per_image(c):
    """Convention (c): mean P, mean R, mean IoU over images with defined P and R; F1 from mean P, R.
    Also returns mean per-image F1 (convention b) for completeness."""
    tp, fp, fn = (c[:, 0].astype(np.float64), c[:, 1].astype(np.float64), c[:, 2].astype(np.float64))
    ok = ((tp + fp) > 0) & ((tp + fn) > 0)
    if not ok.any(): return dict(precision=np.nan, iou=np.nan, recall=np.nan, f1=np.nan, f1_mean=np.nan, n=0)
    P = np.mean(tp[ok] / (tp[ok] + fp[ok])) * 100; R = np.mean(tp[ok] / (tp[ok] + fn[ok])) * 100
    I = np.mean(tp[ok] / (tp[ok] + fp[ok] + fn[ok])) * 100
    Fm = np.mean(2 * tp[ok] / (2 * tp[ok] + fp[ok] + fn[ok])) * 100
    return dict(precision=float(P), iou=float(I), recall=float(R), f1=float(2 * P * R / (P + R)),
                f1_mean=float(Fm), n=int(ok.sum()))


def cell_metrics(c):
    s = c.sum(0); P, I, R, F = prf(s[0], s[1], s[2])
    return dict(precision=float(P), iou=float(I), recall=float(R), f1=float(F))


# ── clustered bootstrap ────────────────────────────────────────────────────
def boot_weights(cid, B=10000, seed=12345, chunk=1000):
    rng = np.random.default_rng(seed); K = int(cid.max()) + 1
    for s in range(0, B, chunk):
        b = min(chunk, B - s)
        yield rng.multinomial(K, np.full(K, 1.0 / K), size=b)[:, cid].astype(np.float64)


def boot_metrics(counts, cid, B=10000, seed=12345):
    """counts: (N, C, 3) per-crop counts for C cells. Returns dict of (B, C) arrays for P,I,R,F
    (global accumulation) and per-image convention (c) P,I,R,F."""
    N, C, _ = counts.shape
    flat = counts.reshape(N, C * 3).astype(np.float64)
    tp, fp, fn = counts[..., 0].astype(np.float64), counts[..., 1].astype(np.float64), counts[..., 2].astype(np.float64)
    ok = ((tp + fp) > 0) & ((tp + fn) > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pi = np.where(ok, tp / (tp + fp), 0.0); ri = np.where(ok, tp / (tp + fn), 0.0)
        ii = np.where(ok, tp / (tp + fp + fn), 0.0)
    G = {k: [] for k in ("P", "I", "R", "F", "Pc", "Ic", "Rc", "Fc")}
    for W in boot_weights(cid, B, seed):
        s = (W @ flat).reshape(-1, C, 3)
        P, I, R, F = prf(s[..., 0], s[..., 1], s[..., 2])
        G["P"].append(P); G["I"].append(I); G["R"].append(R); G["F"].append(F)
        wo = W @ ok.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            Pc = (W @ pi) / wo * 100; Rc = (W @ ri) / wo * 100; Ic = (W @ ii) / wo * 100
        G["Pc"].append(Pc); G["Rc"].append(Rc); G["Ic"].append(Ic); G["Fc"].append(2 * Pc * Rc / (Pc + Rc))
    return {k: np.concatenate(v, 0) for k, v in G.items()}


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi))) if x.size else (np.nan, np.nan)


def boot_p(d):
    """Two-sided bootstrap p-value for H0: difference = 0 (floored at 1/B)."""
    d = np.asarray(d, np.float64); d = d[np.isfinite(d)]
    if not d.size: return np.nan
    return float(max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1.0 / d.size))


def holm(pvals):
    p = np.asarray(pvals, np.float64); m = len(p); order = np.argsort(p); adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


# ── spatial error decomposition (the confusion matrix cannot identify error type) ──
def _skel(b):
    from skimage.morphology import skeletonize
    return skeletonize(b) if b.any() else np.zeros_like(b)


def decompose(pred, gt):
    """Per-crop sufficient statistics for the error decomposition:
    FN/FP split into boundary-type (within half a local stroke width, min 1 px, of the other
    mask) vs far-type; matched-location width ratio on covered GT centreline; centreline
    tolerance precision/recall; component-level misses and false alarms."""
    pred = pred.astype(bool); gt = gt.astype(bool); r = {}
    fn = gt & ~pred; fp = pred & ~gt
    r["fn"], r["fp"], r["tp"] = int(fn.sum()), int(fp.sum()), int((pred & gt).sum())
    r["fn_b"] = r["fp_b"] = 0; r["whist"] = np.zeros(len(WBINS) - 1, np.int64)
    r["sg"] = r["sg_hit"] = r["sp"] = r["sp_hit"] = 0
    r["cg"] = r["cg_miss"] = r["cp"] = r["cp_false"] = 0
    sg, sp = _skel(gt), _skel(pred)
    d_to_pred = edt(~pred) if pred.any() else np.full(gt.shape, np.inf)
    d_to_gt = edt(~gt) if gt.any() else np.full(gt.shape, np.inf)
    if gt.any():
        dt_g = edt(gt)
        if sg.any():
            _, (iy, ix) = edt(~sg, return_indices=True); w_gt_loc = 2.0 * dt_g[iy, ix]
        else:
            w_gt_loc = np.full(gt.shape, 2.0)
    if pred.any():
        dt_p = edt(pred)
        if sp.any():
            _, (jy, jx) = edt(~sp, return_indices=True); w_pr_loc = 2.0 * dt_p[jy, jx]
        else:
            w_pr_loc = np.full(gt.shape, 2.0)
    if r["fn"] and pred.any():
        r["fn_b"] = int((d_to_pred[fn] <= np.maximum(1.0, 0.5 * w_gt_loc[fn])).sum())
    if r["fp"] and gt.any():
        r["fp_b"] = int((d_to_gt[fp] <= np.maximum(1.0, 0.5 * w_pr_loc[fp])).sum())
    if gt.any() and pred.any():
        cov = sg & pred
        if cov.any():
            ratio = w_pr_loc[cov] / np.maximum(2.0 * dt_g[cov], 1e-6)
            r["whist"] = np.histogram(np.clip(np.log2(np.maximum(ratio, 1e-6)), WBINS[0], WBINS[-1]),
                                      bins=WBINS)[0].astype(np.int64)
    r["sg"], r["sp"] = int(sg.sum()), int(sp.sum())
    r["sg_hit"] = int((sg & (d_to_pred <= DIST_TOL)).sum())
    r["sp_hit"] = int((sp & (d_to_gt <= DIST_TOL)).sum())
    if gt.any():
        lab, n = ndi.label(gt, structure=STRUCT8); r["cg"] = int(n)
        if n:
            tot = ndi.sum(sg, lab, index=np.arange(1, n + 1))
            hit = ndi.sum(sg & (d_to_pred <= 1.0), lab, index=np.arange(1, n + 1))
            r["cg_miss"] = int(np.sum(np.asarray(hit) < 0.5 * np.maximum(np.asarray(tot), 1)))
    if pred.any():
        lab, n = ndi.label(pred, structure=STRUCT8); r["cp"] = int(n)
        if n:
            area = ndi.sum(np.ones_like(pred), lab, index=np.arange(1, n + 1))
            ov = ndi.sum(d_to_gt <= 2.0, lab, index=np.arange(1, n + 1))
            r["cp_false"] = int(np.sum(np.asarray(ov) < 0.5 * np.asarray(area)))
    return r


def decomp_summary(rows):
    """Pool per-crop decomposition statistics over a split."""
    S = lambda k: float(sum(x[k] for x in rows))
    wh = np.sum([x["whist"] for x in rows], 0) if rows else np.zeros(len(WBINS) - 1)
    med = np.nan
    if wh.sum() > 0:
        cdf = np.cumsum(wh) / wh.sum(); k = int(np.searchsorted(cdf, 0.5))
        med = float(2 ** ((WBINS[k] + WBINS[k + 1]) / 2))
    sr = S("sg_hit") / max(S("sg"), 1) * 100; sp = S("sp_hit") / max(S("sp"), 1) * 100
    return dict(fn_px=S("fn"), fp_px=S("fp"),
                fn_boundary_pct=S("fn_b") / max(S("fn"), 1) * 100,
                fp_boundary_pct=S("fp_b") / max(S("fp"), 1) * 100,
                width_ratio_median=med, centreline_recall=sr, centreline_precision=sp,
                centreline_f=2 * sr * sp / max(sr + sp, 1e-9),
                gt_components=S("cg"), gt_missed_pct=S("cg_miss") / max(S("cg"), 1) * 100,
                pred_components=S("cp"), pred_false_pct=S("cp_false") / max(S("cp"), 1) * 100)


def gate(block, fails, warns=()):
    for w in warns: print(f"  WARN  {w}")
    for f in fails: print(f"  FAIL  {f}")
    ok = not fails
    print(f"\n{block} GATE: {'PASS' if ok else 'FAIL'}", flush=True)
    log(f"[{block}] GATE {'PASS' if ok else 'FAIL'} ({len(fails)} fail, {len(warns)} warn)")
    return ok
