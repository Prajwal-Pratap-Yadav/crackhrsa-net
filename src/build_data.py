# ═══════════════════════ BLOCK 5 — build_data.py ═══════════════════════
"""Rebuild the four benchmarks to DCMA-Net's Table 1 protocol.

Windows: nx = max(2, W//544), ny = max(2, H//384), spread over the full frame.
Selection: rank windows by crack-pixel count, keep top-N to hit published counts.
All reads ignore EXIF -- CRACK500 photos are JPEGs with rotation tags while their
masks are PNGs without, so a default read 90-degree-misaligns pairs.
"""
import os, sys, json, shutil, re, warnings
os.environ.setdefault("PYTHONWARNINGS", "ignore"); warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, "/kaggle/working/persist/scripts")
from crack_arch import DATA, IMG_H, IMG_W, atomic_json, imread_rgb, imread_gray, mask_alignment

INPUT, CROPS = Path("/kaggle/input"), DATA/"crops"
TARGETS = {"crack500": (1088, 725), "cracktree": (810, 206)}
IMEXT = {".jpg",".jpeg",".png",".bmp",".tif",".tiff"}
MASK_SUFFIX = re.compile(r"(_mask|_gt|_label|_lab|_seg|_gtruth)$", re.I)
FIXED = {"transposed": 0, "dropped": 0}


def norm_stem(s): return MASK_SUFFIX.sub("", s).lower()


def find_dir(*names):
    for n in names:
        hits = [h for h in sorted(INPUT.glob(f"**/{n}")) if h.is_dir()]
        if hits: return hits[0]
    return None


def read_mask(p):
    m = imread_gray(p)
    if m is None: return None
    b = (m > 127).astype(np.uint8)
    if b.mean() > 0.5: b = 1 - b          # inverted-polarity guard
    return b*255


def pair_by_stem(img_dir, lab_dir):
    labs = {}
    for p in Path(lab_dir).iterdir():
        if p.suffix.lower() in IMEXT: labs[norm_stem(p.stem)] = p
    return [(p, labs[norm_stem(p.stem)]) for p in sorted(Path(img_dir).iterdir())
            if p.suffix.lower() in IMEXT and norm_stem(p.stem) in labs]


def pair_flat(d):
    """One folder holding <stem>.jpg photos and <stem>_mask.png masks."""
    imgs, labs = {}, {}
    for p in sorted(Path(d).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMEXT: continue
        if MASK_SUFFIX.search(p.stem): labs.setdefault(norm_stem(p.stem), p)
        else: imgs.setdefault(p.stem.lower(), p)
    miss = [k for k in imgs if k not in labs]
    if miss: print(f"      warn: {len(miss)} images without a mask, e.g. {miss[:3]}")
    return [(imgs[k], labs[k]) for k in sorted(imgs) if k in labs]


def _load(ip, mp):
    img, msk = imread_rgb(ip), read_mask(mp)
    if img is None or msk is None:
        FIXED["dropped"] += 1; return None, None
    ih, iw = img.shape[:2]; mh, mw = msk.shape[:2]
    if (mh, mw) != (ih, iw):
        if (mw, mh) == (ih, iw):                     # exact transpose -> repair
            cands = [cv2.rotate(msk, cv2.ROTATE_90_CLOCKWISE),
                     cv2.rotate(msk, cv2.ROTATE_90_COUNTERCLOCKWISE)]
            sc = [mask_alignment(img, (c > 127).astype(np.uint8)) for c in cands]
            sc = [9.9 if (s != s) else s for s in sc]
            msk = cands[int(np.argmin(sc))]; FIXED["transposed"] += 1
        else:
            FIXED["dropped"] += 1; return None, None
    if ih < IMG_H or iw < IMG_W:
        img = cv2.copyMakeBorder(img, 0, max(0,IMG_H-ih), 0, max(0,IMG_W-iw), cv2.BORDER_REFLECT_101)
        msk = cv2.copyMakeBorder(msk, 0, max(0,IMG_H-ih), 0, max(0,IMG_W-iw), cv2.BORDER_CONSTANT, value=0)
    return img, msk


def grid_windows(H, W):
    nx, ny = max(2, W//IMG_W), max(2, H//IMG_H)
    xs = [0] if W <= IMG_W else [int(round(i*(W-IMG_W)/(nx-1))) for i in range(nx)]
    ys = [0] if H <= IMG_H else [int(round(i*(H-IMG_H)/(ny-1))) for i in range(ny)]
    return sorted(set((x,y) for y in ys for x in xs))


def make_crops(pairs, out_dir, target, tag):
    out_dir = Path(out_dir)
    if out_dir.exists(): shutil.rmtree(out_dir)
    (out_dir/"img").mkdir(parents=True, exist_ok=True)
    (out_dir/"lab").mkdir(parents=True, exist_ok=True)
    cand = []
    for ip, mp in pairs:
        img, msk = _load(ip, mp)
        if img is None: continue
        H, W = img.shape[:2]
        for k, (x, y) in enumerate(grid_windows(H, W)):
            cand.append((ip, mp, k, x, y, int((msk[y:y+IMG_H, x:x+IMG_W] > 127).sum())))
    if not cand:
        print(f"  [{tag}] NO SOURCE PAIRS"); return [], 0, {}
    counts = np.array([c[5] for c in cand]); n_empty = int((counts == 0).sum())
    keep = (sorted(np.argsort(-counts, kind="stable")[:target].tolist())
            if target and target < len(cand) else list(range(len(cand))))
    sel = [cand[i] for i in keep]
    by_src, res, aligns = {}, [], []
    for s in sel: by_src.setdefault((s[0], s[1]), []).append(s)
    for (ip, mp), items in by_src.items():
        img, msk = _load(ip, mp)
        if img is None: continue
        for _, _, k, x, y, _ in items:
            ci, cm = img[y:y+IMG_H, x:x+IMG_W], msk[y:y+IMG_H, x:x+IMG_W]
            a, b = out_dir/"img"/f"{ip.stem}__c{k}.png", out_dir/"lab"/f"{ip.stem}__c{k}.png"
            cv2.imwrite(str(a), ci); cv2.imwrite(str(b), cm)
            if len(aligns) < 200: aligns.append(mask_alignment(ci, (cm > 127).astype(np.uint8)))
            res.append((str(a), str(b)))
    kc = np.array([s[5] for s in sel]); dens = float(kc.mean())/(IMG_H*IMG_W)
    al = float(np.nanmean(aligns)) if aligns else float("nan")
    print(f"  [{tag}] {len(pairs)} src -> {len(cand)} windows ({n_empty} empty) -> "
          f"kept {len(res)}/{target} | density={dens:.4f} align={al:.3f}")
    return res, len(res), dict(kept=len(res), density=round(dens,4), align=round(al,3))


def copy_native(pairs, out_dir, tag):
    out_dir = Path(out_dir)
    if out_dir.exists(): shutil.rmtree(out_dir)
    (out_dir/"img").mkdir(parents=True, exist_ok=True)
    (out_dir/"lab").mkdir(parents=True, exist_ok=True)
    res, dens, aligns = [], [], []
    for ip, mp in pairs:
        img, msk = _load(ip, mp)
        if img is None: continue
        if img.shape[0] != IMG_H or img.shape[1] != IMG_W:
            img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        a, b = out_dir/"img"/f"{ip.stem}.png", out_dir/"lab"/f"{ip.stem}.png"
        cv2.imwrite(str(a), img); cv2.imwrite(str(b), msk)
        dens.append((msk > 127).mean())
        aligns.append(mask_alignment(img, (msk > 127).astype(np.uint8)))
        res.append((str(a), str(b)))
    al = float(np.nanmean(aligns)) if aligns else float("nan")
    print(f"  [{tag}] native {len(res)} | density={np.mean(dens):.4f} align={al:.3f}")
    return res, dict(kept=len(res), density=round(float(np.mean(dens)),4), align=round(al,3))


def build():
    DATA.mkdir(parents=True, exist_ok=True); report, stats = {}, {}
    tri, trl = find_dir("train_img"), find_dir("train_lab")
    tei, tel = find_dir("test_img"), find_dir("test_lab")
    assert tri and trl and tei and tel, "DeepCrack dirs not found"
    print("DeepCrack:", tri.parent)
    dc_tr, sa = copy_native(pair_by_stem(tri, trl), CROPS/"deepcrack/train", "deepcrack-train")
    dc_te, sb = copy_native(pair_by_stem(tei, tel), CROPS/"deepcrack/test", "deepcrack-test")
    atomic_json({"train": dc_tr, "test": dc_te}, DATA/"deepcrack.json")
    report["deepcrack"] = dict(train=len(dc_tr), test=len(dc_te), target=(300, 237))
    stats["deepcrack"] = dict(train=sa, test=sb)

    c5 = find_dir("CRACK500"); assert c5, "CRACK500 not found"
    print("Crack500:", c5)
    def folder(sub):
        d = c5/sub
        if not d.exists():
            hits = [h for h in sorted(c5.glob(f"**/{sub}")) if h.is_dir()]; d = hits[0] if hits else None
        assert d is not None, f"{sub} missing"
        pr = pair_flat(d); print(f"    {sub}: {len(pr)} pairs"); return pr
    src_tr, src_te = folder("traindata") + folder("valdata"), folder("testdata")
    print(f"  originals: train+val={len(src_tr)} test={len(src_te)} (expect 300 / 200)")
    c5_tr, n1, s1 = make_crops(src_tr, CROPS/"crack500/train", TARGETS["crack500"][0], "crack500-train")
    c5_te, n2, s2 = make_crops(src_te, CROPS/"crack500/test", TARGETS["crack500"][1], "crack500-test")
    atomic_json({"train": c5_tr, "test": c5_te}, DATA/"crack500.json")
    report["crack500"] = dict(train=n1, test=n2, target=TARGETS["crack500"])
    stats["crack500"] = dict(train=s1, test=s2)

    ctd = find_dir("CrackTree_260","cracktree-260","CrackTree260")
    if ctd is None:
        g = find_dir("gt"); ctd = g.parent if g else None
    assert ctd, "CrackTree not found"
    print("CrackTree:", ctd)
    imgd = ctd/"image" if (ctd/"image").exists() else find_dir("image")
    gtd = ctd/"gt" if (ctd/"gt").exists() else find_dir("gt")
    tr_src, te_src = [], []
    for ip, mp in pair_by_stem(imgd, gtd):
        im = imread_gray(ip)
        if im is None: continue
        h, w = im.shape[:2]
        (te_src if (w,h) == (960,720) else tr_src).append((ip, mp))
    print(f"  originals: train(800x600)={len(tr_src)} test(960x720)={len(te_src)} (expect 206 / 54)")
    ct_tr, n3, s3 = make_crops(tr_src, CROPS/"cracktree/train", TARGETS["cracktree"][0], "cracktree-train")
    ct_te, n4, s4 = make_crops(te_src, CROPS/"cracktree/test", TARGETS["cracktree"][1], "cracktree-test")
    atomic_json({"train": ct_tr, "test": ct_te}, DATA/"cracktree.json")
    report["cracktree"] = dict(train=n3, test=n4, target=TARGETS["cracktree"])
    stats["cracktree"] = dict(train=s3, test=s4)

    # CrackMix = DeepCrack + Crack500 + CrackTree, exactly as DCMA-Net Sec 4.1.4
    atomic_json({"train": dc_tr+c5_tr+ct_tr, "test": dc_te+c5_te+ct_te}, DATA/"crackmix.json")
    report["crackmix"] = dict(train=len(dc_tr)+len(c5_tr)+len(ct_tr),
                              test=len(dc_te)+len(c5_te)+len(ct_te), target=(2198, 1168))

    atomic_json(dict(report=report, stats=stats, fixed=FIXED), DATA/"crop_stats.json")
    atomic_json(report, DATA/"build_report.json")
    print(f"\nEXIF repairs: {FIXED['transposed']} masks rotated, {FIXED['dropped']} pairs dropped")
    print("\n=== BUILD REPORT (target = DCMA-Net Table 1) ===")
    ok = True
    for k, v in report.items():
        tt = v["target"]
        m1 = abs(v["train"]-tt[0]) <= max(3, 0.02*tt[0])
        m2 = abs(v["test"]-tt[1]) <= max(3, 0.02*tt[1])
        ok &= (m1 and m2)
        print(f"{k:10s} train {v['train']:5d}/{tt[0]:<5d} {'OK' if m1 else 'MISMATCH'}   "
              f"test {v['test']:5d}/{tt[1]:<5d} {'OK' if m2 else 'MISMATCH'}")
    print("\n=== ALIGNMENT (inside/outside intensity; must be < 0.95) ===")
    for k, v in stats.items():
        for sp in ("train","test"):
            a = v[sp].get("align", float("nan"))
            good = (a == a and a < 0.95); ok &= good
            print(f"  {k:10s} {sp:5s} align={a:.3f}  {'OK' if good else 'SUSPECT'}")
    print("\n" + ("ALL MATCH" if ok else "PROBLEM -- inspect before training"))
    return report


if __name__ == "__main__":
    build()
