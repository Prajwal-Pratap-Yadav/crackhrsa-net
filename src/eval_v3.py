# ═══════════════════════ BLOCK 54 — eval_v3.py (Phase 3 frozen-protocol evaluation) ═══════════════════════
"""Identical evaluation for every model and every checkpoint.
Per checkpoint (C1 = best validation F1 [primary], C2 = best validation AUC-PR, C3 = Experiment I's margin criterion):
  1. validation pass -> the five operating-point rules (DEF, T_R1, T_R3, M_R1, ORIG; v3lib.select_rules) are selected
     and frozen: their sha256 is appended to freeze_log.txt BEFORE the first test image is read
  2. test pass -> per-crop counts at the rule cells, at the 66 thresholds (r = 0) and the full 66 x 10 grid;
     2-px tolerance counts at the rule cells; 2048-bin probability histogram; (C1) crack measurements per rule
C1 extras: stitched full-photograph inference on the source photographs (every reconstruction window is cut from the
stitched map), the other benchmarks' test sets (cross-dataset), external test sets never used in development, and five
image corruptions. Nothing is written to eval/ before everything has been computed; every file is registered (sha256).
Amendment 2: jobs of group v2val run evaluate_val() instead (validation crops and validation photographs only; no test
image is read) and write runs/<job>/val_eval.json.
"""
import os, sys, json, time, argparse, gc, hashlib, shutil
sys.path.insert(0, "/kaggle/working/persist/scripts")
from pathlib import Path
import numpy as np, torch, cv2
import v3lib as V, models_v3 as M
CA = V.CA
CRITS = {"C1": "bestf1", "C2": "aucpr", "C3": "margin"}
NR = len(V.RULES)


# ── model loading ──────────────────────────────────────────────────────────────────────────────
def load_run_model(spec, C, dev, path=None):
    crit = CRITS[C]; src = V.RESUME/spec["id"]/f"best_{crit}.pt"; alt = V.WEIGHTS/f"{spec['id']}__{C}.pt"
    held = V.HELD/spec["id"]/f"best_{crit}.pt"                      # validation-only runs (amendment 2)
    p = Path(path) if path else (src if src.exists() else held if held.exists() else alt)
    V.require(p.exists(), f"{spec['id']}: no weights for {C} ({src.name} / {alt.name})")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    V.require(ck.get("spec_hash") == V.spec_hash(spec), f"{p}: weights belong to a different spec")
    model = M.build(spec, pretrained=False)
    sd = model.state_dict(); w = ck["weights"]
    missing = [k for k in sd if k not in w]; extra = [k for k in w if k not in sd]
    bad = [k for k in sd if k in w and tuple(w[k].shape) != tuple(sd[k].shape)]
    V.require(not (missing or extra or bad), f"{p}: {len(missing)} missing / {len(extra)} unexpected / {len(bad)} mis-shaped")
    model.load_state_dict({k: w[k].to(sd[k].dtype) for k in sd}, strict=True)
    for k, v in model.state_dict().items():
        if v.dtype.is_floating_point: V.require(bool(torch.isfinite(v).all()), f"{p}: non-finite {k}")
    meta = dict(C=C, crit=crit, epoch=ck.get("epoch"), value=ck.get("value"), use_ema=ck.get("use_ema"), file=p.name)
    del ck, w
    return model.to(dev).eval(), meta


# ── image corruptions: the five conditions of Experiment II (Block 40), deterministic per image ────────────
CONDS = ("blur2", "jpeg10", "noise10", "bright08", "scale12")


def corrupt(rgb, m, cond, seed):
    if cond == "blur2": rgb = cv2.GaussianBlur(rgb, (0, 0), 2.0)
    elif cond == "jpeg10":
        ok, enc = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 10]); rgb = cv2.imdecode(enc, 1)[..., ::-1]
    elif cond == "noise10":
        rgb = np.clip(rgb.astype(np.float32) + np.random.default_rng(seed).normal(0, 10, rgb.shape), 0, 255).astype(np.uint8)
    elif cond == "bright08": rgb = np.clip(rgb.astype(np.float32) * 0.8, 0, 255).astype(np.uint8)
    elif cond == "scale12":
        H, W = m.shape; h2, w2 = int(round(H * 1.2)), int(round(W * 1.2))
        r2 = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_LINEAR); m2 = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_NEAREST)
        y0, x0 = (h2 - H) // 2, (w2 - W) // 2; rgb, m = r2[y0:y0 + H, x0:x0 + W], m2[y0:y0 + H, x0:x0 + W]
    else: raise ValueError(cond)
    return np.ascontiguousarray(rgb), np.ascontiguousarray(m)


class CorruptSet(torch.utils.data.Dataset):
    def __init__(self, base, cond): self.base, self.cond = base, cond
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        im, m = corrupt(*self.base.items[i], self.cond, i)
        return torch.from_numpy(im), torch.from_numpy(m)


# ── passes ─────────────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def pass_crops(model, ds_, dev, bs, cells=None, grid=False, relaxed=False, measure=False):
    """One pass over 544x384 crops -> per-crop arrays (int32 counts; float32 measurements)."""
    out = {k: [] for k in ("grid", "thr", "cells", "rel", "meas", "gtm")}; h = V.Hist(dev)
    for i0, p, y in V.infer_crops(model, ds_, dev, bs=bs, workers=2):
        if grid:
            g = V.counts_grid(p, y).cpu().numpy().astype(np.int32); out["grid"].append(g); out["thr"].append(g[:, :, V.RI0])
        else:
            out["thr"].append(V.counts_thr(p, y).cpu().numpy().astype(np.int32))
        if cells is not None:
            out["cells"].append(V.counts_cells(p, y, cells).cpu().numpy().astype(np.int32))
            if relaxed:
                out["rel"].append(torch.stack([V.relaxed_counts(V.binarize(p, c), y) for c in cells], 1)
                                  .cpu().numpy().astype(np.int32))
            if measure:
                bins = [V.binarize(p, c).cpu().numpy()[:, 0] > 0.5 for c in cells]; yy = y.cpu().numpy()[:, 0] > 0.5
                for j in range(p.shape[0]):
                    out["meas"].append([[*V.measure(b[j]).values()] for b in bins])
                    out["gtm"].append([*V.measure(yy[j]).values()])
        h.update(p, y)
    res = {k: (np.concatenate(v) if k in ("grid", "thr", "cells", "rel") else np.asarray(v, np.float32))
           for k, v in out.items() if len(v)}
    res["hpos"], res["hneg"] = h.arrays()
    return res


def load_photo(rec):
    import build_data as BD                            # the exact reader used to cut the crops
    img, msk = BD._load(Path(rec["img"]), Path(rec["gt"]))
    V.require(img is not None, f"unreadable photo {rec['img']}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (msk > 127).astype(np.uint8)


@torch.no_grad()
def pass_photos(model, photos, windows, dev, bs, cells, measure=False):
    """Stitched inference per photograph; counts on the whole photograph and on every listed window."""
    fc, ft, fr, wi, wc, fm, gm = [], [], [], [], [], [], []; h = V.Hist(dev)
    for pi, rec in enumerate(photos):
        img, msk = load_photo(rec)
        V.require(img.shape[:2] == (rec["H"], rec["W"]), f"{rec['pid']}: size {img.shape[:2]} != index")
        prob = V.predict_full(model, img, dev, bs=bs)
        P, G = prob[None, None], torch.from_numpy(msk).to(dev).float()[None, None]
        fc.append(V.counts_cells(P, G, cells)[0].cpu().numpy()); ft.append(V.counts_thr(P, G)[0].cpu().numpy())
        fr.append(torch.stack([V.relaxed_counts(V.binarize(P, c), G)[0] for c in cells], 0).cpu().numpy())
        h.update(P, G)
        if measure:
            fm.append([[*V.measure(V.binarize(P, c)[0, 0].cpu().numpy() > 0.5).values()] for c in cells])
            gm.append([*V.measure(msk > 0).values()])
        wl = windows.get(rec["pid"], [])
        for k in range(0, len(wl), 32):
            ch = wl[k:k + 32]
            pw = torch.stack([prob[y:y + V.IMG_H, x:x + V.IMG_W] for x, y in ch])[:, None]
            gw = torch.stack([G[0, 0, y:y + V.IMG_H, x:x + V.IMG_W] for x, y in ch])[:, None]
            V.require(pw.shape[-2:] == (V.IMG_H, V.IMG_W), f"{rec['pid']}: window outside the photo")
            wc.append(V.counts_cells(pw, gw, cells).cpu().numpy()); wi += [(pi, x, y) for x, y in ch]
        del prob, P, G
    res = dict(full_cells=np.asarray(fc, np.int64), full_thr=np.asarray(ft, np.int64), full_rel=np.asarray(fr, np.int64),
               win_index=np.asarray(wi, np.int32).reshape(-1, 3),
               win_cells=(np.concatenate(wc) if wc else np.zeros((0, len(cells), 3))).astype(np.int32))
    if measure: res["full_meas"], res["full_gtm"] = np.asarray(fm, np.float32), np.asarray(gm, np.float32)
    res["hpos"], res["hneg"] = h.arrays()
    return res


@torch.no_grad()
def pass_external(model, recs, dev, bs, cells):
    fc, ft, fr = [], [], []; h = V.Hist(dev)
    for rec in recs:
        img = cv2.cvtColor(CA.imread_rgb(rec["img"]), cv2.COLOR_BGR2RGB)
        m = (CA.imread_gray(rec["gt"]) > 127).astype(np.uint8)
        V.require(img.shape[:2] == m.shape[:2], f"{rec['img']}: image/label size mismatch")
        P = V.predict_full(model, img, dev, bs=bs)[None, None]; G = torch.from_numpy(m).to(dev).float()[None, None]
        fc.append(V.counts_cells(P, G, cells)[0].cpu().numpy()); ft.append(V.counts_thr(P, G)[0].cpu().numpy())
        fr.append(torch.stack([V.relaxed_counts(V.binarize(P, c), G)[0] for c in cells], 0).cpu().numpy())
        h.update(P, G)
    hp, hn = h.arrays()
    return dict(cells=np.asarray(fc, np.int64), thr=np.asarray(ft, np.int64), rel=np.asarray(fr, np.int64), hpos=hp, hneg=hn)


# ── summaries ──────────────────────────────────────────────────────────────────────────────────
def rule_metrics(cnt, ds_ref):
    """cnt: (N, NR, 3) per-crop counts at the rule cells -> metrics per rule, both conventions, tallies."""
    out = {}
    for j, r in enumerate(V.RULES):
        g = V.global_metrics(cnt[:, j]); pi = V.per_image(cnt[:, j])
        out[r] = dict(global_=g, per_image=pi)
        if ds_ref in V.DCMA:
            out[r]["tally_global"] = V.tally(g, ds_ref)
            out[r]["tally_per_image"] = V.tally(pi, ds_ref) if np.isfinite(pi["f1"]) else None
    return out


def thr_summary(thr, hp, hn):
    s = thr.sum(0).astype(np.float64); P, I, R, Fm = V.prf(s[:, 0], s[:, 1], s[:, 2]); k = int(np.argmax(Fm))
    return dict(ods_grid_f1=float(Fm[k]), ods_grid_tau=V.THRS[k], ois_f1=V.ois_f1(thr), **V.hist_metrics(hp, hn))


def relaxed_summary(rel):
    s = rel.sum(0).astype(np.float64)                     # (NR, 4)
    P = s[:, 0] / np.maximum(s[:, 1], 1) * 100; R = s[:, 2] / np.maximum(s[:, 3], 1) * 100
    return {r: dict(precision=float(P[j]), recall=float(R[j]), f1=float(2 * P[j] * R[j] / max(P[j] + R[j], 1e-12)))
            for j, r in enumerate(V.RULES)}


def freeze(run_dir, C, cells, Rstar):
    blob = json.dumps(dict(C=C, cells={k: {kk: cells[k][kk] for kk in ("tau", "r")} for k in V.RULES}, Rstar=Rstar),
                      sort_keys=True)
    h = hashlib.sha256(blob.encode()).hexdigest()
    with open(Path(run_dir)/"freeze_log.txt", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {C} rules frozen sha256={h} {blob}\n"); fh.flush(); os.fsync(fh.fileno())
    return h


# ── generic evaluation (Phase-3 runs and Experiment I checkpoints) ─────────────────────────────
EXTRAS = ("photos", "cross", "external", "robust")


def evaluate(get_model, ckpts, ds, out_dir, run_dir, dev, bs=8, lmod=None, extras=EXTRAS, measure_photos=False,
             ext_limit=None, log=print):
    """get_model(C) -> (model, meta). Returns (summary dict, {filename: arrays}) without writing anything."""
    sp = V.splits(ds); va = V.CachedEvalSet(sp["val"], lmod=lmod); te = V.CachedEvalSet(sp["test"], lmod=lmod)
    summ, arrays = dict(dataset=ds, lmod=lmod, n_val=len(va), n_test=len(te), ckpts={}), {}
    for C in ckpts:
        t0 = time.time(); model, meta = get_model(C)
        rv = pass_crops(model, va, dev, bs, grid=True)
        cells, Rstar = V.select_rules(rv["grid"].sum(0), ds); cl = [cells[k] for k in V.RULES]
        h = freeze(run_dir, C, cells, Rstar)                       # frozen before the test set is read
        rt = pass_crops(model, te, dev, bs, cells=cl, grid=True, relaxed=True, measure=(C == ckpts[0]))
        arrays[f"val_{C}.npz"] = dict(grid=rv["grid"], hpos=rv["hpos"], hneg=rv["hneg"])
        arrays[f"test_{C}.npz"] = {k: v for k, v in rt.items()}
        summ["ckpts"][C] = dict(meta=meta, rules=cells, Rstar=Rstar, rules_sha256=h,
                                val=dict(**thr_summary(rv["thr"], rv["hpos"], rv["hneg"])),
                                test=dict(rules=rule_metrics(rt["cells"], ds), relaxed=relaxed_summary(rt["rel"]),
                                          **thr_summary(rt["thr"], rt["hpos"], rt["hneg"])),
                                secs=round(time.time() - t0, 1))
        if C == ckpts[0]:
            summ["extras"] = run_extras(model, ds, cl, dev, bs, arrays, lmod, tuple(extras or ()), measure_photos, ext_limit, log)
        log(f"    {C}: val F1*={summ['ckpts'][C]['val']['ods_grid_f1']:.2f} | test F1 at T_R1 "
            f"{summ['ckpts'][C]['test']['rules']['T_R1']['global_']['f1']:.2f} | {time.time() - t0:.0f}s")
        del model; gc.collect()
        if dev.startswith("cuda"): torch.cuda.empty_cache()
    return summ, arrays


def run_extras(model, ds, cl, dev, bs, arrays, lmod, which, measure_photos, ext_limit, log):
    ex = {}
    if lmod or not which:                                          # label-width runs: in-distribution test only
        return ex
    # stitched full photographs + reconstruction windows
    srcs = ["crack500", "cracktree"] if ds == "crackmix" else [ds] if ds in ("crack500", "cracktree") else []
    for src in (srcs if "photos" in which else []):
        pf, wf = V.RECON/f"photos_{src}.json", V.RECON/f"windows_{src}.json"
        if not (pf.exists() and wf.exists()):
            ex[f"photos_{src}"] = "skipped: run Block 58 first"; continue
        photos = V.read_json(pf)["photos"]; wins = {k: [tuple(t) for t in v] for k, v in V.read_json(wf)["windows"].items()}
        t0 = time.time(); r = pass_photos(model, photos, wins, dev, bs, cl, measure=measure_photos)
        arrays[f"photos_{src}.npz"] = r
        ex[f"photos_{src}"] = dict(n_photos=len(photos), n_windows=int(len(r["win_index"])),
                                   rules=rule_metrics(r["full_cells"], src), relaxed=relaxed_summary(r["full_rel"]),
                                   **thr_summary(r["full_thr"], r["hpos"], r["hneg"]), secs=round(time.time() - t0, 1))
        log(f"    photos {src}: {len(photos)} photographs, {len(r['win_index'])} windows, {time.time() - t0:.0f}s")
    # cross-dataset (the other single benchmarks)
    if ds in ("deepcrack", "crack500", "cracktree") and "cross" in which:
        for tgt in [d for d in ("deepcrack", "crack500", "cracktree") if d != ds]:
            r = pass_crops(model, V.CachedEvalSet(V.splits(tgt)["test"]), dev, bs, cells=cl, relaxed=True)
            arrays[f"cross_{tgt}.npz"] = r
            ex[f"cross_{tgt}"] = dict(rules=rule_metrics(r["cells"], tgt), relaxed=relaxed_summary(r["rel"]),
                                      **thr_summary(r["thr"], r["hpos"], r["hneg"]))
    # external test sets (prepared by Block 58; never used in development)
    for idx in (sorted(V.EXT.glob("*/index.json")) if "external" in which else []):
        name = idx.parent.name; recs = V.read_json(idx)["items"][:ext_limit]
        t0 = time.time(); r = pass_external(model, recs, dev, bs, cl); arrays[f"ext_{name}.npz"] = r
        ex[f"ext_{name}"] = dict(n=len(recs), rules=rule_metrics(r["cells"], None), relaxed=relaxed_summary(r["rel"]),
                                 **thr_summary(r["thr"], r["hpos"], r["hneg"]), secs=round(time.time() - t0, 1))
        log(f"    external {name}: {len(recs)} images, F1 at T_R1 {ex[f'ext_{name}']['rules']['T_R1']['global_']['f1']:.2f}")
    # corruptions of the source test crops
    te = V.CachedEvalSet(V.splits(ds)["test"]) if "robust" in which else None
    for cond in (CONDS if "robust" in which else ()):
        r = pass_crops(model, CorruptSet(te, cond), dev, bs, cells=cl)
        arrays[f"robust_{cond}.npz"] = dict(cells=r["cells"], thr=r["thr"], hpos=r["hpos"], hneg=r["hneg"])
        ex[f"robust_{cond}"] = dict(rules=rule_metrics(r["cells"], ds), **thr_summary(r["thr"], r["hpos"], r["hneg"]))
    return ex


def commit(out_dir, summ, arrays):
    """All files go to <out>_tmp (registered there), which is then renamed to <out> in one step: an interrupted
    commit never leaves a half-written result directory."""
    out_dir = Path(out_dir); tmp = out_dir.with_name(out_dir.name + "_tmp")
    V.require(not out_dir.exists(), f"{out_dir} exists already")
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for fn, arr in arrays.items():
        V.write_npz(tmp/fn, **arr)
    V.write_json(summ, tmp/"summary.json")
    os.replace(tmp, out_dir)


# ── validation-only evaluation (amendment 2: selection of the improved model; no test image is read) ─────────
@torch.no_grad()
def evaluate_val(model, ds, dev, bs, log=print):
    """Validation crops: F1* (best of the 66 thresholds = the T_R1 cell), AUC-PR and the frozen rule cells, as for any
    run. CRACK500 / CrackTree also: every validation source photograph, stitched (the same windows as the test
    photographs), scored at the T_R1 cell of the crops; and every grid window of those photographs that contains
    no annotated crack (false-positive pixels there). Only sp["val"] and its photographs are read."""
    sp = V.splits(ds); va = V.CachedEvalSet(sp["val"]); t0 = time.time()
    rv = pass_crops(model, va, dev, bs, grid=True)
    cells, Rstar = V.select_rules(rv["grid"].sum(0), ds); cl = [cells[k] for k in V.RULES]
    out = dict(dataset=ds, n_val_crops=len(va), rules=cells, Rstar=Rstar,
               crops=dict(**thr_summary(rv["thr"], rv["hpos"], rv["hneg"]), T_R1=cells["T_R1"]["val"]))
    log(f"    validation crops: {len(va)} | F1* {out['crops']['ods_grid_f1']:.2f} | AUC-PR {out['crops']['auc_pr']:.2f} "
        f"| {time.time() - t0:.0f}s")
    if ds in ("crack500", "cracktree"):
        t0 = time.time(); fc, ft, h = [], [], V.Hist(dev); n_free = n_hit = fp_px = 0; npix = V.IMG_H * V.IMG_W
        for rec, img, msk in V.iter_split_photos(ds, sp["val"]):
            g = (msk > 127).astype(np.uint8)
            prob = V.predict_full(model, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), dev, bs=bs)
            P_, G = prob[None, None], torch.from_numpy(g).to(dev).float()[None, None]
            fc.append(V.counts_cells(P_, G, cl)[0].cpu().numpy()); ft.append(V.counts_thr(P_, G)[0].cpu().numpy())
            h.update(P_, G)
            pred = V.binarize(P_, cells["T_R1"])[0, 0]
            for x, y in rec["windows"]:
                if g[y:y + V.IMG_H, x:x + V.IMG_W].any(): continue
                k = int(pred[y:y + V.IMG_H, x:x + V.IMG_W].sum().item()); n_free += 1; fp_px += k; n_hit += k >= 10
            del prob, P_, G, pred
        hp, hn = h.arrays(); fc, ft = np.asarray(fc, np.int64), np.asarray(ft, np.int64)
        out["photos"] = dict(n_photos=len(fc), rules=rule_metrics(fc, ds), **thr_summary(ft, hp, hn),
                             crackfree_windows=n_free, crackfree_windows_with_fp=n_hit,
                             crackfree_fp_rate_pct=100.0 * fp_px / max(1, n_free * npix), secs=round(time.time() - t0, 1))
        ph = out["photos"]
        log(f"    validation photographs: {ph['n_photos']} | F1 at T_R1 {ph['rules']['T_R1']['global_']['f1']:.2f} | "
            f"AUC-PR {ph['auc_pr']:.2f} | crack-free windows {n_free} (FP pixels {ph['crackfree_fp_rate_pct']:.3f} %, "
            f"{n_hit} with a detection) | {time.time() - t0:.0f}s")
    return out


def val_main(spec):
    """Queue job of group v2val: validation-only evaluation of the trained run spec["target"], from its kept C1 weights
    (fp16 parameters, fp32 buffers; the same copy for every run compared, incl. the v1 references) ->
    runs/<this job>/val_eval.json (registered)."""
    jid, tid = spec["id"], spec["target"]; out_f = V.RUNS/jid/"val_eval.json"
    if out_f.exists():
        print(f"[{jid}] validation evaluation already complete", flush=True); return 0
    tf = V.QDIR/"jobs"/f"{tid}.resolved.json"
    V.require(tf.exists(), f"{tid}: resolved spec missing"); tspec = json.loads(tf.read_text())
    V.require((V.RUNS/tid/"train_summary.json").exists(), f"{tid}: training not complete")
    V.require(torch.cuda.is_available() or bool(os.environ.get("V3_ALLOW_CPU")), "no CUDA device")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False; V.seed_all(0); t0 = time.time()
    model, meta = load_run_model(tspec, "C1", dev, path=V.WEIGHTS/f"{tid}__C1.pt")
    print(f"[{jid}] validation-only evaluation of {tid} ({meta['file']}, epoch {meta['epoch']})", flush=True)
    res, bs_used = V.oom_fallback(lambda b: evaluate_val(model, tspec["dataset"], dev, b, log=lambda m: print(m, flush=True)),
                                  int((spec.get("eval") or {}).get("bs", 8)), log=lambda m: print(f"[{jid}] {m}", flush=True))
    tr = V.read_json(V.RUNS/tid/"train_summary.json")
    rec = dict(id=jid, target=tid, target_spec_hash=V.spec_hash(tspec), weights=meta, **res,
               train=dict(c1=tr["best"]["bestf1"], convergence=tr["convergence"], epochs_run=tr["epochs_run"],
                          train_hours_total=tr["train_hours_total"], oom_events=len(tr.get("oom_events", [])),
                          bg=tr.get("bg")),
               params_M=M.n_params(model) / 1e6, eval_bs=bs_used, hours=(time.time() - t0) / 3600,
               test_images_read=0, versions=V.env_versions(), scripts=V.script_hashes())
    (V.RUNS/jid).mkdir(parents=True, exist_ok=True); V.write_json(rec, out_f)
    print(f"[{jid}] VALIDATION EVALUATION COMPLETE in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


# ── Phase-3 run entry point ────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); a = ap.parse_args()
    spec = json.loads(open(a.spec).read()); jid = spec["id"]; run_dir = V.RUNS/jid; out = run_dir/"eval"
    if spec.get("group") == "v2val": return val_main(spec)
    if (out/"summary.json").exists():
        print(f"[{jid}] evaluation already complete", flush=True); return 0
    V.require((run_dir/"train_summary.json").exists(), f"{jid}: training not complete")
    V.require(not out.exists(), f"{out} exists without summary.json; inspect it")
    V.require(torch.cuda.is_available() or bool(os.environ.get("V3_ALLOW_CPU")), "no CUDA device")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False; V.seed_all(0)   # as Experiment I's evaluate.py: stable algorithm choice
    ev = spec.get("eval", {})
    ckpts = ev.get("ckpts", ["C1", "C2", "C3"])
    t0 = time.time()
    extras = tuple(ev.get("extras", EXTRAS))
    print(f"[{jid}] evaluation: {ckpts} on {spec['dataset']} (extras: {', '.join(extras) or 'none'})", flush=True)
    (summ, arrays), bs_used = V.oom_fallback(
        lambda b: evaluate(lambda C: load_run_model(spec, C, dev), ckpts, spec["dataset"], out, run_dir, dev,
                           bs=b, lmod=spec.get("lmod"), extras=extras, measure_photos=bool(ev.get("measure_photos", False)),
                           ext_limit=(int(os.environ["V3_EXT_LIMIT"]) if os.environ.get("V3_EXT_LIMIT") else None),
                           log=lambda m: print(m, flush=True)),
        int(ev.get("bs", 8)), log=lambda m: print(f"[{jid}] {m}", flush=True))
    summ.update(id=jid, spec=spec, spec_hash=V.spec_hash(spec), train=V.read_json(run_dir/"train_summary.json"),
                eval_hours=(time.time() - t0) / 3600, eval_bs=bs_used, versions=V.env_versions(), scripts=V.script_hashes())
    commit(out, summ, arrays)
    print(f"[{jid}] EVALUATION COMPLETE in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except V.StopBlock as e:
        print(f"STOP: {e}", flush=True); sys.exit(3)
