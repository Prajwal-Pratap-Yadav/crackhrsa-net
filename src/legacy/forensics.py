# ═══════════════════════ BLOCK 33 — forensics.py ═══════════════════════
"""Operating-point forensics on the frozen checkpoints. Inference only.

Regenerates, from ONE accumulator per dataset, every threshold/morphology
number the paper reports, plus the direct measurements the diagnosis in
Section 5.1 currently infers:

  G1  extended (tau x radius) grid, tau in [0.002, 0.998], r in [-3, +6]
  G2  default cell (0.50, 0) and the validation-selected cell, side by side
  G3  threshold-only sweep at r = 0 over the FULL tau range (Table 7)
  G4  radius sweep at tau = 0.50 (Table 8)
  G5  precision at matched recall: tau-only vs joint (tau, r)      [H2]
  G6  FN / FP distance geometry: share within k px of the other class [H1]
  G7  signed stroke-width bias from skeleton + distance transform    [H11]
  G8  metric-aggregation conventions: global vs per-image            [H13]
  G9  CrackMix per-source breakdown                                  [A22]
  G10 per-crop TP/FP/FN dumped for cluster bootstrap

Crash-safe: one JSON + one NPZ per dataset, written as each finishes; an
interrupted session resumes by skipping datasets already on disk.
"""
import os, sys, json, argparse, warnings, logging, gc, signal, time
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore"); warnings.simplefilter("ignore")
for _n in ("huggingface_hub", "timm", "albumentations", "torch", "PIL", "skimage"):
    logging.getLogger(_n).setLevel(logging.ERROR)

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "/kaggle/working/persist/scripts")
from crack_arch import (Config, DCMA, DATA, CKPT, LOGS, VAL_MARGIN, MARGIN_CAP,
                        CrackHRSANet, CrackDataset, load_pairs, grouped_val_split,
                        ema_weights, t_morph, ProbHistogram, atomic_json, cleanup_memory)

from scipy.ndimage import distance_transform_edt
try:
    from skimage.morphology import skeletonize
    HAVE_SKEL = True
except Exception:
    HAVE_SKEL = False

DEV = "cuda:0"
OUT = LOGS/"forensics"
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")
KEYS = ("precision", "iou", "recall", "f1")

# ── extended grid: the 0.02 grid of the paper, plus both tails ──────────────
_lo  = np.arange(0.002, 0.100, 0.008)
_mid = np.arange(0.100, 0.902, 0.020)
_hi  = np.arange(0.910, 0.999, 0.008)
THRS = sorted({round(float(x), 4) for x in np.concatenate([_lo, _mid, _hi])})
RADII = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
TI50 = THRS.index(0.5)
RI0  = RADII.index(0)
RECALL_TARGETS = (80.0, 85.0, 90.0, 95.0)
DIST_K = (1, 2, 3, 5)

_stop = {"hit": False}
def _sig(s, f):
    _stop["hit"] = True
    print(f"\n[signal {s}] finishing the current dataset, then stopping cleanly.", flush=True)
for s in (signal.SIGINT, signal.SIGTERM):
    try: signal.signal(s, _sig)
    except Exception: pass


# ───────────────────────────── accumulators ─────────────────────────────
class Grid:
    """Global confusion over (threshold x radius). Same definitions as the paper."""
    def __init__(self, thrs, radii, dev):
        self.thrs, self.radii = list(thrs), list(radii)
        T, R = len(self.thrs), len(self.radii)
        self.tp = torch.zeros(T, R, device=dev, dtype=torch.float64)
        self.fp = torch.zeros_like(self.tp); self.fn = torch.zeros_like(self.tp)

    @torch.no_grad()
    def update(self, prob, mask):
        for ti, t in enumerate(self.thrs):
            base = (prob >= t).float()
            for ri, r in enumerate(self.radii):
                p = t_morph(base, r)
                self.tp[ti, ri] += (p*mask).sum().double()
                self.fp[ti, ri] += (p*(1-mask)).sum().double()
                self.fn[ti, ri] += ((1-p)*mask).sum().double()

    def arrays(self):
        e = 1e-9
        tp, fp, fn = (x.cpu().numpy() for x in (self.tp, self.fp, self.fn))
        P = tp/(tp+fp+e)*100
        R = tp/(tp+fn+e)*100
        I = tp/(tp+fp+fn+e)*100
        F1 = 2*P*R/(P+R+e)
        return P, I, R, F1

    def cell(self, ti, ri):
        P, I, R, F1 = self.arrays()
        return dict(threshold=float(self.thrs[ti]), radius=int(self.radii[ri]),
                    precision=float(P[ti, ri]), iou=float(I[ti, ri]),
                    recall=float(R[ti, ri]), f1=float(F1[ti, ri]))

    def best_by_margin(self, d, margin, cap):
        P, I, R, F1 = self.arrays()
        mg = margin if isinstance(margin, (tuple, list)) else (margin,)*4
        st = np.stack([np.minimum(P-(d["precision"]+mg[0]), cap),
                       np.minimum(I-(d["iou"]+mg[1]), cap),
                       np.minimum(R-(d["recall"]+mg[2]), cap),
                       np.minimum(F1-(d["f1"]+mg[3]), cap)], 0)
        m = st.min(0)
        ti, ri = np.unravel_index(np.argmax(m), m.shape)
        return int(ti), int(ri), float(m[ti, ri])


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


@torch.no_grad()
def predict(model, x, tta):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(model(x)["seg"].float())
        if tta:
            for dims in ([-1], [-2], [-1, -2]):
                p = p + torch.sigmoid(torch.flip(model(torch.flip(x, dims))["seg"].float(), dims))
            p = p/4.0
    return p.float()


# ───────────────────── per-crop geometry measurements ─────────────────────
def crop_geometry(pred01, gt01):
    """FN/FP distance profile and signed stroke-width bias for one crop."""
    out = {}
    pr = pred01.astype(bool); gt = gt01.astype(bool)
    tp = int((pr & gt).sum()); fp = int((pr & ~gt).sum()); fn = int((~pr & gt).sum())
    out["tp"], out["fp"], out["fn"] = tp, fp, fn

    # FN pixels: how far to the nearest PREDICTED pixel (thin-stroke signature
    # => almost all within 1-2 px). FP pixels: how far to the nearest GT pixel.
    if fn > 0 and pr.any():
        d = distance_transform_edt(~pr)[gt & ~pr]
        out["fn_within"] = [int((d <= k).sum()) for k in DIST_K]
    else:
        out["fn_within"] = [fn]*len(DIST_K) if fn == 0 else [0]*len(DIST_K)
    if fp > 0 and gt.any():
        d = distance_transform_edt(~gt)[pr & ~gt]
        out["fp_within"] = [int((d <= k).sum()) for k in DIST_K]
    else:
        out["fp_within"] = [fp]*len(DIST_K) if fp == 0 else [0]*len(DIST_K)

    # Signed width bias: mean stroke width = 2 x mean EDT value on the skeleton.
    out["w_gt"] = out["w_pr"] = float("nan")
    if HAVE_SKEL and gt.any() and pr.any():
        sg = skeletonize(gt)
        sp = skeletonize(pr)
        if sg.any(): out["w_gt"] = float(2.0*distance_transform_edt(gt)[sg].mean())
        if sp.any(): out["w_pr"] = float(2.0*distance_transform_edt(pr)[sp].mean())
    return out


def conventions(tp, fp, fn):
    """Global accumulation vs per-image averaging, on the SAME predictions."""
    tp, fp, fn = (np.asarray(v, dtype=np.float64) for v in (tp, fp, fn))
    e = 1e-12
    Pg = tp.sum()/(tp.sum()+fp.sum()+e)*100
    Rg = tp.sum()/(tp.sum()+fn.sum()+e)*100
    out = {"global": dict(precision=Pg, recall=Rg, f1=2*Pg*Rg/(Pg+Rg+e),
                          iou=tp.sum()/(tp.sum()+fp.sum()+fn.sum()+e)*100)}
    ok = ((tp+fp) > 0) & ((tp+fn) > 0)
    if ok.sum() == 0: return out
    Pi = float(np.mean(tp[ok]/(tp[ok]+fp[ok])))*100
    Ri = float(np.mean(tp[ok]/(tp[ok]+fn[ok])))*100
    Ii = float(np.mean(tp[ok]/(tp[ok]+fp[ok]+fn[ok])))*100
    Fi = float(np.mean(2*tp[ok]/(2*tp[ok]+fp[ok]+fn[ok])))*100
    out["per_image"] = dict(precision=Pi, recall=Ri, f1=Fi, iou=Ii,
                            f1_from_mean_PR=2*Pi*Ri/(Pi+Ri+e),
                            iou_identity_gap=Ii - 100/(100/Pi + 100/Ri - 1),
                            n_images=int(ok.sum()))
    return out


def matched_recall(P, R, targets):
    """Max precision subject to recall >= target, for r = 0 only vs all radii."""
    rows = []
    for t in targets:
        m = R >= t
        tau_only = float(P[:, RI0][m[:, RI0]].max()) if m[:, RI0].any() else float("nan")
        joint = float(P[m].max()) if m.any() else float("nan")
        where = None
        if m.any():
            idx = np.argmax(np.where(m, P, -np.inf))
            ti, ri = np.unravel_index(idx, P.shape)
            where = dict(threshold=float(THRS[ti]), radius=int(RADII[ri]))
        rows.append(dict(recall_target=t, precision_tau_only=tau_only,
                         precision_joint=joint,
                         gain=(joint - tau_only) if np.isfinite(tau_only) else float("nan"),
                         joint_cell=where))
    return rows


def synthetic_check():
    """Validate the G6/G7 measures on cases whose answer is known in advance.

    Three error modes are constructed on a 6-px synthetic stroke: a uniformly
    thinned prediction, a prediction missing one whole component at a similar
    recall, and an over-drawn prediction. If the FN-distance profile and the
    signed width bias separate these three, they are capable of discriminating
    the stroke-width hypothesis from its alternatives on real data.
    """
    H = W = 128
    gt = np.zeros((H, W), bool); gt[60:66, 10:118] = True; gt[10:118, 30:36] = True
    thin = np.zeros((H, W), bool); thin[62:64, 10:118] = True; thin[10:118, 32:34] = True
    drop = gt.copy(); drop[10:118, 30:36] = False
    wide = np.zeros((H, W), bool); wide[58:68, 10:118] = True; wide[10:118, 28:38] = True
    print("="*96)
    print("G0  SYNTHETIC VALIDATION of the FN-distance and width measures")
    print("="*96)
    print(f"   {'error mode':20s} {'P':>7s} {'R':>7s} "
          + " ".join(f'FN<={k}px' for k in DIST_K) + f" {'w_gt':>6s} {'w_pred':>7s} {'rel':>8s}")
    rows = {}
    for nm, pr in (("uniform thinning", thin), ("whole component", drop), ("over-drawing", wide)):
        g = crop_geometry(pr, gt)
        P_ = g["tp"]/max(g["tp"]+g["fp"], 1)*100
        R_ = g["tp"]/max(g["tp"]+g["fn"], 1)*100
        sh = [g_/g["fn"]*100 if g["fn"] else 0.0 for g_ in g["fn_within"]]
        rel = (g["w_pr"]-g["w_gt"])/g["w_gt"]*100 if g["w_gt"] else float("nan")
        rows[nm] = dict(precision=P_, recall=R_, fn_share_within=sh,
                        w_gt=g["w_gt"], w_pred=g["w_pr"], width_rel_error=rel)
        print(f"   {nm:20s} {P_:7.2f} {R_:7.2f} "
              + " ".join(f"{v:7.1f}%" for v in sh)
              + f" {g['w_gt']:6.2f} {g['w_pr']:7.2f} {rel:+7.1f}%")
    print("   The three profiles must be clearly distinct for G6/G7 to be informative.\n")
    return rows


# ───────────────────────────── per-dataset run ─────────────────────────────
def run_dataset(ds, tta, bs_override=None):
    tag = f"{ds}{'_tta' if tta else ''}"
    dst = OUT/f"{tag}.json"
    if dst.exists():
        print(f"[{ds}{' +TTA' if tta else ''}] already done -> {dst.name}"); return json.load(open(dst))

    model, cfg, ep = load_model(ds)
    if model is None:
        print(f"[{ds}] no checkpoint"); return None
    bs = bs_override or (2 if cfg.input_scale > 1.0 else 4)

    tr_all = load_pairs(DATA/f"{ds}.json", "train")
    _, va = grouped_val_split(tr_all, cfg.val_frac, 42)
    te = load_pairs(DATA/f"{ds}.json", "test")
    d = DCMA[ds]

    # ---- validation: select the operating point exactly as the paper does ----
    gv = Grid(THRS, RADII, DEV)
    dl = DataLoader(CrackDataset(va, False, False), batch_size=bs, shuffle=False,
                    num_workers=2, pin_memory=True)
    for b in dl:
        gv.update(predict(model, b["image"].to(DEV), tta), b["mask"].to(DEV))
    sel_ti, sel_ri, vmarg = gv.best_by_margin(d, VAL_MARGIN, MARGIN_CAP)
    vcell = gv.cell(sel_ti, sel_ri)
    # was the saturation cap ever active? (all four margins > cap)
    Pv, Iv, Rv, Fv = gv.arrays()
    raw = np.stack([Pv-(d["precision"]+VAL_MARGIN[0]), Iv-(d["iou"]+VAL_MARGIN[1]),
                    Rv-(d["recall"]+VAL_MARGIN[2]), Fv-(d["f1"]+VAL_MARGIN[3])], 0)
    cap_active_cells = int((raw.min(0) > MARGIN_CAP).sum())
    sel_raw_margins = [float(raw[k, sel_ti, sel_ri]) for k in range(4)]
    del gv, Pv, Iv, Rv, Fv, raw; cleanup_memory()

    # ---- test: grid + curves + per-crop counts + geometry, in one pass ----
    gt_ = Grid(THRS, RADII, DEV)
    hist = ProbHistogram(DEV)
    per = {"default": [], "selected": []}
    geo = {"default": [], "selected": []}
    sel_t, sel_r = THRS[sel_ti], RADII[sel_ri]
    dl = DataLoader(CrackDataset(te, False, False), batch_size=bs, shuffle=False,
                    num_workers=2, pin_memory=True)
    t0 = time.time()
    for bi, b in enumerate(dl):
        x, y = b["image"].to(DEV), b["mask"].to(DEV)
        p = predict(model, x, tta)
        gt_.update(p, y); hist.update(p, y)
        for name, (tt, rr) in (("default", (0.5, 0)), ("selected", (sel_t, sel_r))):
            bn = t_morph((p >= tt).float(), rr)
            bn_np = bn.detach().cpu().numpy()[:, 0] > 0.5
            y_np = y.detach().cpu().numpy()[:, 0] > 0.5
            for i in range(bn_np.shape[0]):
                g = crop_geometry(bn_np[i], y_np[i])
                per[name].append((g["tp"], g["fp"], g["fn"]))
                geo[name].append(g)
            del bn, bn_np, y_np
        del x, y, p
        if bi % 25 == 0:
            print(f"   [{ds}{' +TTA' if tta else ''}] batch {bi+1}/{len(dl)} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    P, I, R, F1 = gt_.arrays()
    curves = hist.curves()

    # best cells on test (diagnostic only)
    bf_idx = np.unravel_index(np.argmax(F1), F1.shape)
    bi_idx = np.unravel_index(np.argmax(I), I.shape)
    or_ti, or_ri, ormarg = gt_.best_by_margin(d, (0, 0, 0, 0), 1e9)

    res = dict(
        dataset=ds, tta=bool(tta), epoch=ep, n_val=len(va), n_test=len(te),
        grid=dict(thresholds=THRS, radii=RADII),
        selected=dict(cell=vcell, test=gt_.cell(sel_ti, sel_ri), val_margin=vmarg,
                      raw_margins=sel_raw_margins,
                      cap=MARGIN_CAP, cap_active_cells_on_val=cap_active_cells),
        default=dict(test=gt_.cell(TI50, RI0)),
        best_f1_cell=gt_.cell(int(bf_idx[0]), int(bf_idx[1])),
        best_iou_cell=gt_.cell(int(bi_idx[0]), int(bi_idx[1])),
        oracle=dict(cell=gt_.cell(or_ti, or_ri), margin=ormarg),
        curves=curves,
        threshold_sweep_r0=[dict(threshold=float(t), precision=float(P[i, RI0]),
                                 iou=float(I[i, RI0]), recall=float(R[i, RI0]),
                                 f1=float(F1[i, RI0])) for i, t in enumerate(THRS)],
        radius_sweep_t50=[dict(radius=int(r), precision=float(P[TI50, j]),
                               iou=float(I[TI50, j]), recall=float(R[TI50, j]),
                               f1=float(F1[TI50, j])) for j, r in enumerate(RADII)],
        matched_recall=matched_recall(P, R, RECALL_TARGETS),
        conventions={k: (conventions(*zip(*per[k])) if per[k] else {}) for k in per},
    )

    # FN / FP geometry, aggregated over the split
    for name in ("default", "selected"):
        fnw = np.array([g["fn_within"] for g in geo[name]], dtype=np.float64).sum(0)
        fpw = np.array([g["fp_within"] for g in geo[name]], dtype=np.float64).sum(0)
        nfn = float(sum(g["fn"] for g in geo[name])); nfp = float(sum(g["fp"] for g in geo[name]))
        wg = np.array([g["w_gt"] for g in geo[name]], dtype=np.float64)
        wp = np.array([g["w_pr"] for g in geo[name]], dtype=np.float64)
        ok = np.isfinite(wg) & np.isfinite(wp) & (wg > 0)
        rel = (wp[ok]-wg[ok])/wg[ok]*100 if ok.any() else np.array([np.nan])
        res[f"geometry_{name}"] = dict(
            n_fn=nfn, n_fp=nfp, dist_k=list(DIST_K),
            fn_share_within=[float(x/nfn*100) if nfn > 0 else float("nan") for x in fnw],
            fp_share_within=[float(x/nfp*100) if nfp > 0 else float("nan") for x in fpw],
            width_gt_median=float(np.nanmedian(wg[ok])) if ok.any() else float("nan"),
            width_pred_median=float(np.nanmedian(wp[ok])) if ok.any() else float("nan"),
            width_rel_error_median=float(np.nanmedian(rel)),
            width_rel_error_mean=float(np.nanmean(rel)),
            width_rel_error_q=[float(np.nanpercentile(rel, q)) for q in (10, 25, 75, 90)],
            n_crops_width=int(ok.sum()))

    # CrackMix per-source breakdown (paths carry the source collection)
    if ds == "crackmix":
        src = []
        for ip, _ in te:
            s = str(ip).lower()
            src.append("cracktree" if "cracktree" in s else
                       "crack500" if "crack500" in s else
                       "deepcrack" if "deepcrack" in s else "other")
        res["per_source"] = {}
        for name in ("default", "selected"):
            if not per[name]: continue
            arr = np.array(per[name], dtype=np.float64)
            tab = {}
            for s in sorted(set(src)):
                m = np.array([x == s for x in src])
                tp, fp, fn = arr[m, 0].sum(), arr[m, 1].sum(), arr[m, 2].sum()
                e = 1e-12
                pp, rr = tp/(tp+fp+e)*100, tp/(tp+fn+e)*100
                tab[s] = dict(n=int(m.sum()), precision=pp, recall=rr,
                              iou=tp/(tp+fp+fn+e)*100, f1=2*pp*rr/(pp+rr+e))
            res["per_source"][name] = tab

    np.savez_compressed(OUT/f"{tag}_grid.npz",
                        thresholds=np.array(THRS), radii=np.array(RADII),
                        tp=gt_.tp.cpu().numpy(), fp=gt_.fp.cpu().numpy(), fn=gt_.fn.cpu().numpy(),
                        per_crop_default=np.array(per["default"] or [[0,0,0]], dtype=np.int64),
                        per_crop_selected=np.array(per["selected"] or [[0,0,0]], dtype=np.int64))
    atomic_json(res, dst)
    del model, gt_, hist, per, geo, P, I, R, F1; cleanup_memory()
    print(f"[{ds}{' +TTA' if tta else ''}] written -> {dst.name}", flush=True)
    return res


# ───────────────────────────── report ─────────────────────────────
def report(all_res):
    def row(c): return (f"P {c['precision']:6.2f}  IoU {c['iou']:6.2f}  "
                        f"R {c['recall']:6.2f}  F1 {c['f1']:6.2f}")
    print("\n" + "="*96)
    print("G2  DEFAULT (tau=0.50, r=0) vs VALIDATION-SELECTED  -- test set, identical predictions")
    print("="*96)
    for k, r in all_res.items():
        if r is None: continue
        dft, sel = r["default"]["test"], r["selected"]["test"]
        print(f"\n{k}")
        print(f"   default   tau 0.50 r +0   {row(dft)}   R/P {dft['recall']/dft['precision']:.3f}")
        print(f"   selected  tau {sel['threshold']:.3f} r {sel['radius']:+d}   {row(sel)}   "
              f"R/P {sel['recall']/sel['precision']:.3f}")
        print(f"   delta selected-default        dF1 {sel['f1']-dft['f1']:+6.2f}   "
              f"dIoU {sel['iou']-dft['iou']:+6.2f}   dR {sel['recall']-dft['recall']:+6.2f}")
        print(f"   best-F1 cell on test          {row(r['best_f1_cell'])}   "
              f"(tau {r['best_f1_cell']['threshold']:.3f} r {r['best_f1_cell']['radius']:+d})")
        print(f"   threshold-free best F1        {r['curves']['best_f1']:6.2f} "
              f"@ tau {r['curves']['best_f1_thr']:.4f}")
        print(f"   cap: raw margins at selected  "
              f"{['%.2f' % m for m in r['selected']['raw_margins']]}  "
              f"cells on val where all four exceed C={MARGIN_CAP}: "
              f"{r['selected']['cap_active_cells_on_val']}")

    print("\n" + "="*96)
    print("G3  THRESHOLD-ONLY SWEEP AT r = 0  (full range -- replaces Table 7)")
    print("="*96)
    for k, r in all_res.items():
        if r is None: continue
        sw = r["threshold_sweep_r0"]
        rec = [s["recall"] for s in sw]
        print(f"\n{k}: recall span over tau in [{sw[0]['threshold']:.3f}, {sw[-1]['threshold']:.3f}] "
              f"= {max(rec)-min(rec):.2f} points  ({min(rec):.2f} -> {max(rec):.2f})")
        show = [0.002, 0.05, 0.10, 0.24, 0.32, 0.40, 0.50, 0.60, 0.72, 0.84, 0.90, 0.998]
        sel = [min(sw, key=lambda s: abs(s["threshold"]-v)) for v in show]
        print("   tau    " + " ".join(f"{s['threshold']:7.3f}" for s in sel))
        print("   recall " + " ".join(f"{s['recall']:7.2f}" for s in sel))
        print("   prec   " + " ".join(f"{s['precision']:7.2f}" for s in sel))
        print("   F1     " + " ".join(f"{s['f1']:7.2f}" for s in sel))

    print("\n" + "="*96)
    print("G4  RADIUS SWEEP AT tau = 0.50  (replaces Table 8)")
    print("="*96)
    for k, r in all_res.items():
        if r is None: continue
        sw = r["radius_sweep_t50"]
        print(f"\n{k}")
        print("   radius " + " ".join(f"{s['radius']:+7d}" for s in sw))
        for m in ("recall", "precision", "f1", "iou"):
            print(f"   {m:6s} " + " ".join(f"{s[m]:7.2f}" for s in sw))
        rec = [s["recall"] for s in sw]
        print(f"   recall span across radius = {max(rec)-min(rec):.2f} points")

    print("\n" + "="*96)
    print("G5  [H2] PRECISION AT MATCHED RECALL -- does the radius add anything beyond tau?")
    print("="*96)
    for k, r in all_res.items():
        if r is None: continue
        print(f"\n{k}")
        print(f"   {'R target':>9s} {'P (tau only)':>13s} {'P (tau,r)':>11s} {'gain':>7s}   cell")
        for m in r["matched_recall"]:
            c = m["joint_cell"]
            cs = f"tau {c['threshold']:.3f} r {c['radius']:+d}" if c else "unreachable"
            print(f"   {m['recall_target']:9.0f} {m['precision_tau_only']:13.2f} "
                  f"{m['precision_joint']:11.2f} {m['gain']:+7.2f}   {cs}")

    print("\n" + "="*96)
    print("G6  [H1] FN / FP DISTANCE GEOMETRY -- the direct test of the stroke-width diagnosis")
    print("="*96)
    for k, r in all_res.items():
        if r is None: continue
        for name in ("default", "selected"):
            g = r[f"geometry_{name}"]
            print(f"\n{k} / {name}:  FN = {g['n_fn']:.0f} px, FP = {g['n_fp']:.0f} px")
            print("   share of FN within k px of a PREDICTED pixel: " +
                  "  ".join(f"{k_}px {v:5.1f}%" for k_, v in zip(g["dist_k"], g["fn_share_within"])))
            print("   share of FP within k px of an ANNOTATED pixel: " +
                  "  ".join(f"{k_}px {v:5.1f}%" for k_, v in zip(g["dist_k"], g["fp_share_within"])))

    print("\n" + "="*96)
    print("G7  [H11] SIGNED STROKE-WIDTH BIAS (skeleton + distance transform)")
    print("="*96)
    if not HAVE_SKEL:
        print("   scikit-image unavailable -- width statistics skipped")
    for k, r in all_res.items():
        if r is None: continue
        for name in ("default", "selected"):
            g = r[f"geometry_{name}"]
            print(f"   {k:10s} / {name:8s}  width GT {g['width_gt_median']:5.2f} px  "
                  f"pred {g['width_pred_median']:5.2f} px  "
                  f"signed rel. error median {g['width_rel_error_median']:+6.1f}%  "
                  f"[q10 {g['width_rel_error_q'][0]:+.1f}, q90 {g['width_rel_error_q'][3]:+.1f}]  "
                  f"n={g['n_crops_width']}")

    print("\n" + "="*96)
    print("G8  [H13] METRIC AGGREGATION: global accumulation vs per-image averaging")
    print("="*96)
    print("   The reference method does not state which it uses. Its reported IoU sits 0.9-2.1")
    print("   points below the value implied by its own P and R; global accumulation cannot do")
    print("   that, per-image averaging can. This measures the size of that effect on OUR maps.")
    for k, r in all_res.items():
        if r is None: continue
        for name in ("default", "selected"):
            c = r["conventions"].get(name) or {}
            if "global" not in c: continue
            g = c["global"]; pi = c.get("per_image")
            print(f"\n   {k} / {name}")
            print(f"      global     P {g['precision']:6.2f}  IoU {g['iou']:6.2f}  "
                  f"R {g['recall']:6.2f}  F1 {g['f1']:6.2f}")
            if pi:
                print(f"      per-image  P {pi['precision']:6.2f}  IoU {pi['iou']:6.2f}  "
                      f"R {pi['recall']:6.2f}  F1 {pi['f1']:6.2f}   "
                      f"(n={pi['n_images']}, F1 from mean P,R = {pi['f1_from_mean_PR']:.2f})")
                print(f"      per-image IoU minus the value implied by per-image P,R: "
                      f"{pi['iou_identity_gap']:+.2f} points")

    print("\n" + "="*96)
    print("G9  [A22] CRACKMIX PER-SOURCE BREAKDOWN")
    print("="*96)
    r = all_res.get("crackmix")
    if r and "per_source" in r:
        for name in ("default", "selected"):
            print(f"\n   {name}")
            print(f"      {'source':12s} {'n':>5s} {'P':>8s} {'IoU':>8s} {'R':>8s} {'F1':>8s}")
            for s, v in r["per_source"][name].items():
                print(f"      {s:12s} {v['n']:5d} {v['precision']:8.2f} {v['iou']:8.2f} "
                      f"{v['recall']:8.2f} {v['f1']:8.2f}")
    else:
        print("   CrackMix not evaluated in this pass")

    print("\n" + "="*96)
    print("G1  IDENTITY CHECK on every reported cell (must be ~0.00)")
    print("="*96)
    for k, r in all_res.items():
        if r is None: continue
        for nm, c in (("default", r["default"]["test"]), ("selected", r["selected"]["test"])):
            f1i = 2*c["precision"]*c["recall"]/(c["precision"]+c["recall"])
            ioui = 100/(100/c["precision"] + 100/c["recall"] - 1)
            print(f"   {k:10s} {nm:8s}  F1 gap {c['f1']-f1i:+.4f}   IoU gap {c['iou']-ioui:+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--batch", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    want = [d.strip() for d in a.datasets.split(",") if d.strip()]
    print(f"grid: {len(THRS)} thresholds x {len(RADII)} radii = {len(THRS)*len(RADII)} cells")
    print(f"tau in [{THRS[0]}, {THRS[-1]}]   r in [{RADII[0]}, {RADII[-1]}]")
    print(f"skeleton support: {HAVE_SKEL}\n")
    syn = synthetic_check()
    atomic_json(syn, OUT/"synthetic_check.json")
    out = {}
    for ds in want:
        if _stop["hit"]: print("stopping before", ds); break
        try:
            out[ds] = run_dataset(ds, a.tta, a.batch or None)
        except KeyboardInterrupt:
            print("interrupted"); break
        except Exception as e:
            print(f"[{ds}] FAILED: {type(e).__name__}: {e}")
            out[ds] = None
            cleanup_memory()
    # reload everything on disk so the report is complete across sessions
    full = {}
    for ds in DATASETS:
        p = OUT/f"{ds}{'_tta' if a.tta else ''}.json"
        if p.exists(): full[ds] = json.load(open(p))
    if full: report(full)
    print(f"\nartifacts in {OUT}")
    for p in sorted(OUT.glob("*")):
        print(f"   {p.name:40s} {p.stat().st_size/1024:9.1f} KB")
