# ═══════════════════════ BLOCK 20 — collect_figdata.py ═══════════════════════
"""Collect everything the figure blocks need, once, into a cache.

Runs inference (a few minutes) and stores ROC/PR curve arrays, the
(threshold x morphology) metric grids, and qualitative predictions for
representative test images. Plotting then runs in seconds from the cache, so
figures can be restyled without repeating any inference.
"""
import os, sys, json, warnings, logging
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore"); warnings.simplefilter("ignore")
for _n in ("huggingface_hub", "timm", "albumentations", "torch"):
    logging.getLogger(_n).setLevel(logging.ERROR)

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/kaggle/working/persist/scripts")
from crack_arch import (Config, DCMA, DATA, CKPT, VAL_MARGIN, CrackHRSANet, CrackDataset,
                        load_pairs, grouped_val_split, ema_weights, MorphConfusion,
                        ProbHistogram, t_morph, cleanup_memory)

CACHE = Path("/kaggle/working/paper_figures/cache"); CACHE.mkdir(parents=True, exist_ok=True)
DEV = "cuda:0"
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")
THRS = [round(float(x), 2) for x in np.arange(0.10, 0.92, 0.02)]
RADII = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
N_QUAL = 3          # hard / median / easy test images cached per dataset


def load_model(run):
    p = CKPT/run/"best.pth"
    if not p.exists(): return None, None, None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg = Config()
    cfg.input_scale = float(ck.get("cfg_scale", 1.0))
    cfg.use_hr = bool(ck.get("cfg_hr", True))
    m = CrackHRSANet(cfg, pretrained=False).to(DEV).eval()
    src = ema_weights(ck) if ck.get("use_ema", True) else {}
    sd = m.state_dict()
    for k in sd:
        if k in src: sd[k].copy_(src[k].to(sd[k].dtype))
        elif k in ck["model"]: sd[k].copy_(ck["model"][k].to(sd[k].dtype))
    ep = ck.get("epoch"); del ck
    return m, cfg, ep


def curve_arrays(hist, npts=512):
    P, N = float(hist.pos.sum()), float(hist.neg.sum())
    tp = torch.flip(torch.cumsum(torch.flip(hist.pos, [0]), 0), [0]).cpu().numpy()
    fp = torch.flip(torch.cumsum(torch.flip(hist.neg, [0]), 0), [0]).cpu().numpy()
    tpr, fpr = tp/P, fp/N
    prec = tp/np.maximum(tp+fp, 1e-12)
    idx = np.unique(np.linspace(0, len(tpr)-1, npts).astype(int))
    return dict(fpr=fpr[idx][::-1].tolist(), tpr=tpr[idx][::-1].tolist(),
                rec=tpr[idx][::-1].tolist(), prec=prec[idx][::-1].tolist(),
                prevalence=float(P/(P+N)))


@torch.no_grad()
def collect(ds, tta=True):
    model, cfg, ep = load_model(ds)
    if model is None:
        print(f"[{ds}] no checkpoint — skipped"); return None
    bs = 2 if cfg.input_scale > 1.0 else 4
    tr = load_pairs(DATA/f"{ds}.json", "train")
    _, va = grouped_val_split(tr, cfg.val_frac, 42)
    te = load_pairs(DATA/f"{ds}.json", "test")
    d = DCMA[ds]

    def run(pairs, want_qual=False):
        acc = MorphConfusion(THRS, RADII, DEV); hist = ProbHistogram(DEV)
        dl = DataLoader(CrackDataset(pairs, False, False), batch_size=bs,
                        shuffle=False, num_workers=2, pin_memory=True)
        per_img, probs, gts, imgs = [], [], [], []
        for bi, b in enumerate(dl):
            x, y = b["image"].to(DEV), b["mask"].to(DEV)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p = torch.sigmoid(model(x)["seg"].float())
                if tta:
                    for dims in ([-1], [-2], [-1, -2]):
                        p = p + torch.sigmoid(torch.flip(
                            model(torch.flip(x, dims))["seg"].float(), dims))
                    p = p/4.0
            acc.update(p, y); hist.update(p, y)
            if want_qual:
                pb = (p >= 0.5).float()
                inter = (pb*y).sum((1,2,3)); union = ((pb+y) > 0).float().sum((1,2,3))
                iou = (inter/union.clamp(min=1)).cpu().numpy()
                for j in range(x.shape[0]):
                    per_img.append((float(iou[j]), bi*bs + j))
                probs.append(p.cpu().numpy()); gts.append(y.cpu().numpy())
                imgs.append(x.cpu().numpy())
            del x, y, p
        if want_qual:
            return (acc, hist, per_img, np.concatenate(probs),
                    np.concatenate(gts), np.concatenate(imgs))
        return acc, hist, None, None, None, None

    av, _, _, _, _, _ = run(va)
    ti, ri, _ = av.best_by_margin(d, VAL_MARGIN)
    at, ht, per_img, probs, gts, imgs = run(te, want_qual=True)

    P, I, R, F1 = at.arrays()
    out = dict(dataset=ds, epoch=ep, tta=tta, n_test=len(te),
               thrs=THRS, radii=RADII,
               grid=dict(precision=P.tolist(), iou=I.tolist(),
                         recall=R.tolist(), f1=F1.tolist()),
               pick=dict(ti=int(ti), ri=int(ri),
                         threshold=THRS[ti], radius=RADII[ri]),
               cell=at.cell(ti, ri), curves=ht.curves(), points=curve_arrays(ht))

    per_img.sort()
    n = len(per_img)
    sel = [per_img[max(0, int(n*0.10))], per_img[n//2],
           per_img[min(n-1, int(n*0.92))]][:N_QUAL]
    mean = np.array([0.485, 0.456, 0.406])[:, None, None]
    std = np.array([0.229, 0.224, 0.225])[:, None, None]
    thr, rad = THRS[ti], RADII[ri]
    store = {}
    for i, (iou_v, k) in enumerate(sel):
        rgb = np.clip(imgs[k]*std + mean, 0, 1).transpose(1, 2, 0).astype(np.float32)
        pb = torch.from_numpy(probs[k:k+1])
        pb = t_morph((pb >= thr).float(), rad)[0, 0].numpy().astype(np.uint8)
        store[f"image_{i}"] = rgb
        store[f"gt_{i}"] = gts[k, 0].astype(np.uint8)
        store[f"pred_{i}"] = pb
        store[f"iou_{i}"] = np.float32(iou_v)
    np.savez_compressed(CACHE/f"qual_{ds}.npz", n=len(sel), thr=thr, rad=rad, **store)
    del model, av, at, ht, probs, gts, imgs
    cleanup_memory()
    print(f"[{ds}] cached — grid {len(THRS)}x{len(RADII)}, "
          f"AUC-ROC {out['curves']['auc_roc']:.2f}, AUC-PR {out['curves']['auc_pr']:.2f}, "
          f"{len(sel)} qualitative samples")
    return out


if __name__ == "__main__":
    allout = {}
    for ds in DATASETS:
        r = collect(ds, tta=True)
        if r is not None: allout[ds] = r
    json.dump(allout, open(CACHE/"figdata.json", "w"))
    print(f"\ncache written to {CACHE}")
    for f in sorted(CACHE.iterdir()):
        print(f"  {f.name:26s} {f.stat().st_size/1024:9.1f} KB")
