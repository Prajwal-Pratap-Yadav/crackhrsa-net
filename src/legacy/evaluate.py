# ═══════════════════════ BLOCK 7 — evaluate.py ═══════════════════════
"""Final test-set evaluation.

Threshold-dependent metrics (P / IoU / R / F1) use a (threshold x morphology)
operating point selected on VALIDATION ONLY and then applied to test exactly
once. Threshold-FREE metrics (AUC-ROC, AUC-PR) need no operating point and are
computed directly from the probability histogram, so they are immune to any
calibration choice -- which makes them the most robust evidence in the paper.
"""
import os, sys, json, argparse, warnings, logging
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
from crack_arch import (Config, DCMA, DATA, CKPT, LOGS, VAL_MARGIN, CrackHRSANet,
                        CrackDataset, load_pairs, grouped_val_split, ema_weights,
                        MorphConfusion, ProbHistogram, atomic_json, cleanup_memory)

DEV = "cuda:0"
THRS = [round(float(x), 2) for x in np.arange(0.10, 0.92, 0.02)]
RADII = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")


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
    ep = ck.get("epoch")
    del ck
    return m, cfg, ep


@torch.no_grad()
def sweep(model, pairs, bs, tta=False):
    acc = MorphConfusion(THRS, RADII, DEV)
    hist = ProbHistogram(DEV)
    dl = DataLoader(CrackDataset(pairs, False, False), batch_size=bs, shuffle=False,
                    num_workers=2, pin_memory=True)
    for b in dl:
        x, y = b["image"].to(DEV), b["mask"].to(DEV)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(model(x)["seg"].float())
            if tta:
                for dims in ([-1], [-2], [-1, -2]):
                    p = p + torch.sigmoid(torch.flip(model(torch.flip(x, dims))["seg"].float(), dims))
                p = p/4.0
        acc.update(p, y); hist.update(p, y)
        del x, y, p
    cleanup_memory()
    return acc, hist


def evaluate(run, ds, tta=False):
    model, cfg, ep = load_model(run)
    if model is None: return None
    bs = 2 if cfg.input_scale > 1.0 else 4
    tr_all = load_pairs(DATA/f"{ds}.json", "train")
    _, va = grouped_val_split(tr_all, cfg.val_frac, 42)
    te = load_pairs(DATA/f"{ds}.json", "test")
    d = DCMA[ds]

    av, _ = sweep(model, va, bs, tta)
    ti, ri, vmarg = av.best_by_margin(d, VAL_MARGIN)
    vcell = av.cell(ti, ri)

    at, ht = sweep(model, te, bs, tta)
    tcell = at.cell(ti, ri)                       # frozen operating point
    curves = ht.curves()                          # threshold-free
    bi, bj, tmarg = at.best_by_margin(d, (0,0,0,0), cap=1e9)   # diagnostic only
    oracle = at.cell(bi, bj)
    del model; cleanup_memory()

    nbeat = sum(tcell[k] > d[k] for k in ("precision","iou","recall","f1"))
    return dict(run=run, dataset=ds, tta=tta, epoch=ep, n_test=len(te), n_val=len(va),
                val=vcell, val_margin=vmarg, test=tcell, curves=curves, nbeat=nbeat,
                oracle=oracle, oracle_margin=tmarg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()

    res, total = {}, 0
    for ds in DATASETS:
        r = evaluate(f"{ds}{a.suffix}", ds, a.tta)
        if r is None:
            print(f"[{ds}] no checkpoint yet"); continue
        res[ds] = r
        v, t, c = r["val"], r["test"], r["curves"]
        print(f"\n[{ds:10s}] ep {r['epoch']} | n_val={r['n_val']} n_test={r['n_test']}")
        print(f"   val-pick  t={v['threshold']:.2f} r={v['radius']:+d} (val margin {r['val_margin']:+.2f})")
        print(f"   TEST      P={t['precision']:6.2f} IOU={t['iou']:6.2f} "
              f"R={t['recall']:6.2f} F1={t['f1']:6.2f}   ->  {r['nbeat']}/4")
        print(f"   curves    AUC-ROC={c['auc_roc']:6.2f}  AUC-PR={c['auc_pr']:6.2f}  "
              f"(best-F1 {c['best_f1']:.2f} @ {c['best_f1_thr']:.3f})")
        o = r["oracle"]
        print(f"   oracle    t={o['threshold']:.2f} r={o['radius']:+d} "
              f"worst-margin {r['oracle_margin']:+.2f} "
              f"({'a 4/4 cell EXISTS on test' if r['oracle_margin'] > 0 else 'no 4/4 cell'})")

    if res:
        print("\n" + "="*78)
        print(f"FINAL vs DCMA-Net — frozen val-calibrated operating point"
              f"{' + 4-flip TTA' if a.tta else ''}")
        print("="*78)
        for ds in DATASETS:
            if ds not in res: continue
            b = res[ds]; d, t, c = DCMA[ds], b["test"], b["curves"]
            total += b["nbeat"]
            print(f"\n{ds}  <- {b['run']}   thr={t['threshold']:.2f}  radius={t['radius']:+d}")
            for k in ("precision", "iou", "recall", "f1"):
                dd = t[k] - d[k]
                print(f"   {k:10s} {d[k]:7.2f} -> {t[k]:7.2f}  {dd:+7.2f}  "
                      f"{'BEAT' if dd > 0 else 'SHORT'}")
            print(f"   {'AUC-ROC':10s} {'   n/r':>7s} -> {c['auc_roc']:7.2f}   "
                  f"(DCMA-Net does not report it)")
            print(f"   {'AUC-PR':10s} {'   n/r':>7s} -> {c['auc_pr']:7.2f}")
        print(f"\nTOTAL: {total}/16 comparable metrics beaten")
        print("\n=== THRESHOLD-FREE SUMMARY (no operating point involved) ===")
        print(f"{'dataset':12s} {'AUC-ROC':>9s} {'AUC-PR':>9s} {'best-F1':>9s} {'thr':>7s}")
        for ds in DATASETS:
            if ds not in res: continue
            c = res[ds]["curves"]
            print(f"{ds:12s} {c['auc_roc']:9.2f} {c['auc_pr']:9.2f} "
                  f"{c['best_f1']:9.2f} {c['best_f1_thr']:7.3f}")
        atomic_json(res, LOGS/f"final{'_tta' if a.tta else ''}.json")
