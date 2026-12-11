%%phase3 final BLOCK 63
# ═══════ BLOCK 63 — PHASE-3 AGGREGATION AND STATISTICS (CPU, ~5-30 min; any time, works on partial results) ═══════
# Reads every finished run and prints / saves (persist/v3/tables/vNNN/*.csv) the tables for items 1-15:
#  T1 main benchmark (per-seed values, mean +- SD)          T2 paired hierarchical-bootstrap differences + Holm + TOST
#  T3 rules / checkpoints vs. the win tally (item 4)        T4 test-window reconstructions (item 5)
#  T5 full photographs (item 8)   T6 external CFD (item 7)  T7 cross-dataset   T8 corruptions
#  T9 stroke width (item 10)      T10 component ablations (items 11-12)       T11 crack measurements (item 13)
#  T12 threshold stability (item 14)  T13 efficiency + training cost (item 15)  T14 convergence  T15 Friedman ranks
#  T16 calibration   T17 Experiment I checkpoints under this protocol   T18 pilots   T19 DCMA-Net re-implementation
#  T20 annotation stroke geometry   T21 code / environment audit (which script versions trained and evaluated each run)
import os, sys, json, importlib, csv
sys.path.insert(0, "/kaggle/working/persist/scripts")
from collections import Counter
import numpy as np
from scipy import stats
import v3lib as V; importlib.reload(V)
import queue_v3 as Qm; importlib.reload(Qm)
import plan_v3 as P; importlib.reload(P)
BLOCK = "BLOCK 63"
USE_CAP_REPEATS = True   # amendment 2: a finished 1.5x-cap repeat replaces its capped main run in every comparison;
                         # the capped run stays visible as group "main_capped" (T14, T14b). False: the capped runs only.
B = int(os.environ.get("V3_BOOT", P.B_BOOT))
RI = {r: i for i, r in enumerate(V.RULES)}
MODELS = ("hrsa", "dcma", "unet", "segformer", "deeplab", "deepcrack", "unet0")
NAME = {"hrsa": "CrackHRSA-Net", "dcma": "DCMA-Net (re-impl.)", "unet": "ConvNeXtV2 U-Net", "segformer": "SegFormer-B2",
        "deeplab": "DeepLabV3+ R50", "deepcrack": "DeepCrack (Liu, re-impl.)", "unet0": "U-Net (Ronneberger)"}
BRIDGE = {"dcma": "DCMA-Net", "deepcrack": "DeepCrack1", "unet0": "UNet"}       # same architecture in DCMA-Net's tables
V2TAG, V2W = None, None                  # the final v2 model (V2_SELECTION_FINAL.json): its run tag, e.g. "hrsa-combo"
try:
    _fin = json.loads((V.PREREG/"V2_SELECTION_FINAL.json").read_text()); V2W = _fin["winner"]
    if V2W != "v1": V2TAG = _fin["winner_runs"]["deepcrack"].split("__")[1]
except Exception:
    pass
if V2TAG:
    MODELS = (V2TAG,) + MODELS
    NAME.update({V2TAG: "CrackHRSA-Net v2 (final)", "hrsa": "CrackHRSA-Net v1"})
OURS = tuple(t for t in (V2TAG, "hrsa") if t)
OUT = None
TABLES = {}


def table(name, header, rows, note=""):
    TABLES[name] = (header, rows)
    with open(OUT/f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"\n=== {name} ===" + (f"  ({note})" if note else ""))
    widths = [max(len(str(h)), *(len(fmt(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(header)]
    print("  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    for r in rows: print("  ".join(fmt(v).ljust(w) for v, w in zip(r, widths)))


def fmt(v):
    if isinstance(v, float):
        return "nan" if not np.isfinite(v) else f"{v:.2f}"
    return str(v)


def ms(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not x.size: return "-"
    return f"{x.mean():.2f}" if x.size == 1 else f"{x.mean():.2f}+-{x.std(ddof=1):.2f}"


def load_runs():
    st = Qm.load_state(); R = {}
    for jid, s in st.items():
        if s["status"] != "done" or s["group"] == "pilot": continue
        f = V.RUNS/jid/"eval"/"summary.json"
        if not f.exists(): continue
        spec = json.loads((Qm.JOBS/f"{jid}.resolved.json").read_text())
        tag = jid.split("__")[1]
        R[jid] = dict(id=jid, group=spec["group"], tag=tag, model=spec["model"], ds=spec["dataset"], seed=int(spec["seed"]),
                      spec=spec, s=V.read_json(f), dir=V.RUNS/jid/"eval")
    for jid, r in list(R.items()):                      # the final v2 model's seed-101 runs (screened, held, released)
        if V2TAG and r["group"] == "v2" and r["tag"] == V2TAG: r["group"] = "main"
    for jid, r in list(R.items()):                      # amendment 2: converged repeats of runs that reached the cap
        if r["group"] == "cap15":                       # amendment 7: a repeat takes the group of its original run
            orig = r["spec"].get("repeat_of")           # (main, abl, ...); the original becomes "<group>_capped"
            if USE_CAP_REPEATS:
                g0 = R[orig]["group"] if orig in R else str(orig).split("__")[0]
                r["group"], r["cap_repeat"] = g0, orig
                if orig in R: R[orig]["group"] = f"{g0}_capped"
    return R


def sel(R, group, tag, ds):
    return sorted([r for r in R.values() if r["group"] == group and r["tag"] == tag and r["ds"] == ds], key=lambda r: r["seed"])


def npz(r, name):
    p = r["dir"]/name
    return np.load(p) if p.exists() else None


def rule_m(r, rule, conv="global_", C="C1", key="f1"):
    return r["s"]["ckpts"][r.get("C", C)]["test"]["rules"][rule][conv][key]


def ck(r):
    return r["s"]["ckpts"][r.get("C", "C1")]


def lr_s(v):
    return f"{v:.0e}" if isinstance(v, (int, float)) else str(v)


def code_key(h):
    return " ".join(f"{k.split('.')[0]}:{v}" for k, v in sorted((h or {}).items()))


def tnpz(r, kind="test"):
    return npz(r, f"{kind}_{r.get('C', 'C1')}.npz")


_cid = {}
def cid(ds):
    if ds not in _cid: _cid[ds] = V.cluster_ids(V.splits(ds)["test"])[0]
    return _cid[ds]


def boot_contrast(runs_a, runs_b, ds, rule="T_R1", metric="f1", conv="global", C="C1", lab=None):
    """Hierarchical bootstrap of mean(metric over seeds of A) - mean(over seeds of B); test crops shared."""
    if not runs_a or not runs_b: return None
    ca = np.stack([npz(r, f"test_{r.get('C', C)}.npz")["cells"][:, RI[rule]] for r in runs_a])
    cb = np.stack([npz(r, f"test_{r.get('C', C)}.npz")["cells"][:, RI[rule]] for r in runs_b])
    d = V.hier_boot_f1({"a": ca, "b": cb}, cid(ds), B=B, seed=7, metric=metric, conv=conv)
    diff = d["a"] - d["b"]
    key = metric; cv = "global_" if conv == "global" else "per_image"
    obs = np.mean([rule_m(r, rule, cv, C, key) for r in runs_a]) - np.mean([rule_m(r, rule, cv, C, key) for r in runs_b])
    lo, hi = V.ci(diff); lo90, hi90 = V.ci(diff, 5, 95)
    return dict(diff=float(obs), lo=lo, hi=hi, p=V.boot_p(diff), equiv=bool(-P.PRIMARY["tost_margin"] < lo90 and
                hi90 < P.PRIMARY["tost_margin"]), na=len(runs_a), nb=len(runs_b))


fails, warns = [], []
try:
    V.bootstrap(BLOCK)
    vers = sorted(V.TABLES.glob("v[0-9][0-9][0-9]"))
    OUT = V.TABLES/f"v{len(vers) + 1:03d}"; OUT.mkdir(parents=True)
    R = load_runs()
    EX = {}                                              # Experiment I checkpoints evaluated by Block 60 (same protocol)
    for ds in V.DATASETS:
        f = V.EXPI/ds/"eval"/"summary.json"
        if f.exists():
            EX[ds] = dict(id=f"expI_{ds}", group="expI", tag="expI", model="hrsa", ds=ds, seed=0, C="EXPI",
                          s=V.read_json(f), dir=V.EXPI/ds/"eval", spec={"lmod": None})
    GM = [(NAME[m], (lambda ds, m=m: sel(R, "main", m, ds))) for m in MODELS] + \
         [("Exp. I checkpoint", lambda ds: [EX[ds]] if ds in EX else [])]
    print(f"{len(R)} finished runs (+ {len(EX)} Experiment I checkpoints); bootstrap B = {B}; tables -> {OUT}")
    print("coverage:", dict(Counter((r["group"], r["tag"]) for r in R.values())))

    # ── T1 main benchmark ──
    rows = []
    for ds in V.DATASETS:
        for nm_, get in GM:
            rr = get(ds)
            if not rr: continue
            g = lambda k, conv="global_": ms([rule_m(r, "T_R1", conv, "C1", k) for r in rr])
            rows.append([ds, nm_, len(rr), g("precision"), g("iou"), g("recall"), g("f1"), g("f1", "per_image"),
                         ms([ck(r)["test"]["rules"]["T_R1"]["per_image"]["f1_mean"] for r in rr]),
                         ms([ck(r)["test"]["auc_pr"] for r in rr]), ms([ck(r)["test"]["ods_f1"] for r in rr]),
                         ms([ck(r)["test"]["ois_f1"] for r in rr]), ms([ck(r)["test"]["relaxed"]["T_R1"]["f1"] for r in rr]),
                         " ".join(f"{rule_m(r, 'T_R1'):.2f}" for r in rr)])
    table("T1_main_benchmark", ["dataset", "model", "seeds", "P", "IoU", "R", "F1", "F1 per-img(c)", "mean F1(b)",
                                "AUC-PR", "ODS*", "OIS*", "F1 2px", "per-seed F1"], rows,
          "C1 checkpoint, T_R1 rule frozen on validation, global accumulation unless stated; *oracle (test-optimal) "
          "thresholds, comparability only")

    # ── T2 paired differences (primary family + key secondary families) ──
    fams = [("primary F1 global T_R1", "f1", "global", "T_R1"), ("F1 per-image T_R1", "f1", "per_image", "T_R1"),
            ("IoU global T_R1", "iou", "global", "T_R1"), ("F1 global DEF", "f1", "global", "DEF"),
            ("F1 global ORIG", "f1", "global", "ORIG")]
    rows = []
    for ours in OURS:                                    # the final v2 model first (primary), then v1
        for fam, met, conv, rule in fams:
            res = []
            for ds in V.DATASETS:
                for b in P.BASELINES:
                    c = boot_contrast(sel(R, "main", ours, ds), sel(R, "main", b, ds), ds, rule, met, conv)
                    if c: res.append((ds, b, c))
            if not res: continue
            adj = V.holm([c["p"] for _, _, c in res])
            for (ds, b, c), pa in zip(res, adj):
                rows.append([f"{fam} [{NAME[ours]}]", ds, f"{NAME[ours]} - {NAME[b]}", f"{c['na']}v{c['nb']}", c["diff"],
                             c["lo"], c["hi"], c["p"], float(pa), "yes" if pa < 0.05 else "no", "yes" if c["equiv"] else "no"])
    if V2TAG:                                            # v2 - v1 with matched seeds
        res = []
        for ds in V.DATASETS:
            a, b = sel(R, "main", V2TAG, ds), sel(R, "main", "hrsa", ds)
            sd = sorted({r["seed"] for r in a} & {r["seed"] for r in b})
            c = boot_contrast([r for r in a if r["seed"] in sd], [r for r in b if r["seed"] in sd], ds)
            if c: res.append((ds, c))
        for (ds, c), pa in zip(res, V.holm([c["p"] for _, c in res]) if res else []):
            rows.append(["v2 - v1, F1 global T_R1 (matched seeds)", ds, f"{NAME[V2TAG]} - {NAME['hrsa']}",
                         f"{c['na']}v{c['nb']}", c["diff"], c["lo"], c["hi"], c["p"], float(pa),
                         "yes" if pa < 0.05 else "no", "yes" if c["equiv"] else "no"])
    res = []                                             # H6: loss held equal (all BCE + Dice) -> architecture effect
    for ds in P.ARCH_ONLY["datasets"]:
        for b in P.BASELINES:
            c = boot_contrast(sel(R, "bcedice", "hrsa-bcedice", ds) or sel(R, "v2", "hrsa-bcedice", ds),
                              sel(R, "main", b, ds), ds)          # H6 = screening candidate A (same configuration)
            if c: res.append((ds, b, c))
    for (ds, b, c), pa in zip(res, V.holm([c["p"] for _, _, c in res]) if res else []):
        rows.append(["arch. only, F1 global T_R1", ds, f"CrackHRSA-Net (BCE+Dice) - {NAME[b]}", f"{c['na']}v{c['nb']}",
                     c["diff"], c["lo"], c["hi"], c["p"], float(pa), "yes" if pa < 0.05 else "no", "yes" if c["equiv"] else "no"])
    table("T2_paired_differences", ["family", "dataset", "contrast", "seeds", "diff", "CI95 lo", "CI95 hi", "p",
                                    "p Holm", "sig", "equiv(+-0.5)"], rows,
          f"hierarchical bootstrap, photos shared across models, seeds resampled within model, B={B}; Holm within family")

    # ── T3 rules and checkpoints vs. the win tally against DCMA-Net's published values (item 4) ──
    rows = []
    for m in MODELS:
        for C in ("C1", "C3"):
            row = [NAME[m], C]
            for ds in V.DATASETS:
                rr = sel(R, "main", m, ds)
                for rule in ("DEF", "T_R1", "ORIG"):
                    if not rr: row.append("-"); continue
                    tg = [r["s"]["ckpts"][C]["test"]["rules"][rule]["tally_global"]["four"] for r in rr]
                    tp = [(r["s"]["ckpts"][C]["test"]["rules"][rule]["tally_per_image"] or {}).get("four", 0) for r in rr]
                    row.append(f"{np.mean(tg):.1f}|{np.mean(tp):.1f} ({sum(t == 4 for t in tg)}/{len(rr)})")
            rows.append(row)
    SHORT = {"deepcrack": "DC", "crack500": "C500", "cracktree": "CT", "crackmix": "CM"}
    table("T3_rules_vs_tally", ["model", "ckpt"] + [f"{SHORT[ds]}-{rl}" for ds in V.DATASETS for rl in ("DEF", "T_R1", "ORIG")],
          rows, "mean wins of 4 (global|per-image) and (#seeds with 4/4 global); C3 and ORIG are referenced to DCMA-Net")

    # ── T4 reconstructions (item 5) ──
    rows, cons = [], []
    rec = {src: V.read_json(V.RECON/f"windows_{src}.json") for src in ("crack500", "cracktree")}
    pho = {src: V.read_json(V.RECON/f"photos_{src}.json") for src in ("crack500", "cracktree")}
    names = sorted(rec["crack500"]["recons"])
    CM_SRC = np.array([V.source_of(a) for a, _ in V.splits("crackmix")["test"]])

    def recon_counts(r, src, nm):
        z = npz(r, f"photos_{src}.npz")
        if z is None: return None
        pids = [p["pid"] for p in pho[src]["photos"]]
        idx = {(pids[int(a)], int(x), int(y)): i for i, (a, x, y) in enumerate(z["win_index"])}
        it = rec[src]["recons"][nm]
        if not it["feasible"]: return None
        return z["win_cells"][[idx[(p, int(x), int(y))] for p, x, y in it["items"]]]

    for nm_, get in GM:
        for ds in ("crack500", "cracktree", "crackmix"):
            rr = get(ds)
            if not rr: continue
            for rule in ("T_R1", "ORIG"):
                tl, f1s = [], []
                for nm in names:
                    per_seed_t, per_seed_f = [], []
                    for r in rr:
                        if ds == "crackmix":
                            dc = tnpz(r)["cells"][CM_SRC == "deepcrack"]
                            parts = [recon_counts(r, s_, nm) for s_ in ("crack500", "cracktree")]
                            if any(p_ is None for p_ in parts): continue
                            cnt = np.concatenate([dc] + parts)
                        else:
                            cnt = recon_counts(r, ds, nm)
                            if cnt is None: continue
                        g = V.global_metrics(cnt[:, RI[rule]]); per_seed_t.append(V.tally(g, ds)["four"]); per_seed_f.append(g["f1"])
                    if per_seed_t: tl.append(np.mean(per_seed_t)); f1s.append(np.mean(per_seed_f))
                if tl:
                    rows.append([nm_, ds, rule, len(rr), len(tl), f"{min(tl):.1f}-{max(tl):.1f}", float(np.mean(tl)),
                                 f"{min(f1s):.2f}-{max(f1s):.2f}", float(np.std(f1s)), sum(t >= 3.999 for t in tl)])
            if ds in ("crack500", "cracktree"):                              # stitched windows vs. stored crops (R00)
                for r in rr[:1]:
                    z = npz(r, f"photos_{ds}.npz"); t = tnpz(r)
                    if z is None: continue
                    pids = [p["pid"] for p in pho[ds]["photos"]]
                    idx = {(pids[int(a)], int(x), int(y)): i for i, (a, x, y) in enumerate(z["win_index"])}
                    rows_ = [idx[tuple(c)] if c and tuple(c) in idx else -1 for c in
                             [(c[0], c[1], c[2]) if c else None for c in pho[ds]["crop_xy"]]]
                    if min(rows_) >= 0:
                        a_ = V.global_metrics(t["cells"][:, RI["T_R1"]])["f1"]; b_ = V.global_metrics(z["win_cells"][rows_, RI["T_R1"]])["f1"]
                        cons.append([nm_, ds, r["seed"], a_, b_, b_ - a_])
    table("T4_reconstructions", ["model", "dataset", "rule", "seeds", "#recons", "tally range", "tally mean", "F1 range",
                                 "F1 SD", "#recons 4/4"], rows,
          "18 test-window reconstructions with the published counts (R00 = ours); windows cut from stitched maps")
    table("T4b_stitched_vs_crops", ["model", "dataset", "seed", "F1 crops", "F1 stitched R00", "diff"], cons,
          "same windows: crop-level inference vs. windows cut from the stitched full-photo map (context effect)")

    # ── T5 full photographs (item 8) ──
    rows = []
    for src in ("crack500", "cracktree"):
        for nm_, get in GM:
            rr = [r for r in get(src) + get("crackmix") if f"photos_{src}" in r["s"].get("extras", {})
                  and isinstance(r["s"]["extras"][f"photos_{src}"], dict)]
            for trn in (src, "crackmix"):
                q = [r["s"]["extras"][f"photos_{src}"] for r in rr if r["ds"] == trn]
                if not q: continue
                for rule in ("T_R1", "DEF", "ORIG"):
                    rows.append([src, nm_, trn, rule, len(q), ms([x["rules"][rule]["global_"]["precision"] for x in q]),
                                 ms([x["rules"][rule]["global_"]["iou"] for x in q]), ms([x["rules"][rule]["global_"]["recall"] for x in q]),
                                 ms([x["rules"][rule]["global_"]["f1"] for x in q]), ms([x["rules"][rule]["per_image"]["f1"] for x in q]),
                                 ms([x["auc_pr"] for x in q]), ms([x["relaxed"][rule]["f1"] for x in q])])
    table("T5_full_photographs", ["photos", "model", "trained on", "rule", "seeds", "P", "IoU", "R", "F1", "F1 per-photo",
                                  "AUC-PR", "F1 2px"], rows, "every test photograph, no window discarded, stitched inference")

    # ── T6 external, T7 cross-dataset, T8 corruptions ──
    rows = []
    exts = sorted({k[4:] for r in R.values() for k in r["s"].get("extras", {}) if k.startswith("ext_")})
    for e in exts:
        for m in MODELS + ("hrsa-nohr", "hrsa-noasa", "hrsa-bcedice", "unet-hr"):
            for ds in V.DATASETS:
                rr = [r for r in R.values() if r["tag"] == m and r["ds"] == ds and r["group"] in ("main", "nohr", "noasa",
                      "bcedice", "unethr") and f"ext_{e}" in r["s"].get("extras", {})]
                if not rr: continue
                q = [r["s"]["extras"][f"ext_{e}"] for r in rr]
                rows.append([e, NAME.get(m, m), ds, len(q), ms([x["rules"]["T_R1"]["global_"]["f1"] for x in q]),
                             ms([x["rules"]["DEF"]["global_"]["f1"] for x in q]), ms([x["rules"]["T_R1"]["global_"]["precision"] for x in q]),
                             ms([x["rules"]["T_R1"]["global_"]["recall"] for x in q]), ms([x["relaxed"]["T_R1"]["f1"] for x in q]),
                             ms([x["auc_pr"] for x in q]), ms([x["ods_f1"] for x in q])])
        for ds, r in EX.items():
            x = r["s"].get("extras", {}).get(f"ext_{e}")
            if isinstance(x, dict):
                rows.append([e, "Exp. I checkpoint", ds, 1, x["rules"]["T_R1"]["global_"]["f1"], x["rules"]["DEF"]["global_"]["f1"],
                             x["rules"]["T_R1"]["global_"]["precision"], x["rules"]["T_R1"]["global_"]["recall"],
                             x["relaxed"]["T_R1"]["f1"], x["auc_pr"], x["ods_f1"]])
    table("T6_external", ["set", "model", "trained on", "seeds", "F1 T_R1", "F1 DEF", "P T_R1", "R T_R1", "F1 2px",
                          "AUC-PR", "ODS*"], rows, "rules frozen on the SOURCE validation set; *oracle threshold")
    rows = []
    for m in MODELS:
        for ds in ("deepcrack", "crack500", "cracktree"):
            rr = sel(R, "main", m, ds)
            for tgt in ("deepcrack", "crack500", "cracktree"):
                q = [r["s"]["extras"][f"cross_{tgt}"] for r in rr if f"cross_{tgt}" in r["s"].get("extras", {})]
                if q: rows.append([NAME[m], ds, tgt, len(q), ms([x["rules"]["T_R1"]["global_"]["f1"] for x in q]),
                                   ms([x["relaxed"]["T_R1"]["f1"] for x in q]), ms([x["auc_pr"] for x in q])])
    table("T7_cross_dataset", ["model", "train", "test", "seeds", "F1 T_R1", "F1 2px", "AUC-PR"], rows)
    rows = []
    for nm_, get in GM:
        for ds in V.DATASETS:
            rr = [r for r in get(ds) if "robust_blur2" in r["s"].get("extras", {})]
            if not rr: continue
            row = [nm_, ds, len(rr)]
            for cond in ("blur2", "jpeg10", "noise10", "bright08", "scale12"):
                dF = [r["s"]["extras"][f"robust_{cond}"]["rules"]["T_R1"]["global_"]["f1"] - rule_m(r, "T_R1") for r in rr]
                dA = [r["s"]["extras"][f"robust_{cond}"]["auc_pr"] - ck(r)["test"]["auc_pr"] for r in rr]
                row.append(f"{np.mean(dF):+.2f}/{np.mean(dA):+.2f}")
            rows.append(row)
    table("T8_corruptions", ["model", "dataset", "seeds", "blur2", "jpeg10", "noise10", "bright08", "scale12"], rows,
          "change vs. clean test: dF1 at T_R1 / dAUC-PR (the five conditions of Experiment II)")

    # ── T9 stroke width (item 10) ──
    rows = []
    for ds in V.DATASETS:
        a, b = sel(R, "main", "hrsa", ds), sel(R, "nohr", "hrsa-nohr", ds)
        seeds = sorted({r["seed"] for r in a} & {r["seed"] for r in b})
        a, b = [r for r in a if r["seed"] in seeds], [r for r in b if r["seed"] in seeds]
        c = boot_contrast(a, b, ds)
        if c: rows.append([ds, "native", len(seeds), ms([rule_m(r, "T_R1") for r in a]), ms([rule_m(r, "T_R1") for r in b]),
                           c["diff"], c["lo"], c["hi"], c["p"]])
    wid = {}
    for lm in ("thin", "thick"):
        a, b = sel(R, "width", f"hrsa-{lm}", "deepcrack"), sel(R, "width", f"hrsa-nohr-{lm}", "deepcrack")
        c = boot_contrast(a, b, "deepcrack")
        if c:
            wid[lm] = (a, b)
            rows.append(["deepcrack", lm, len(a), ms([rule_m(r, "T_R1") for r in a]), ms([rule_m(r, "T_R1") for r in b]),
                         c["diff"], c["lo"], c["hi"], c["p"]])
    table("T9_stroke_width", ["dataset", "labels", "seeds", "F1 with path", "F1 without", "gain", "CI lo", "CI hi", "p"], rows,
          "gain of the full-resolution path (C1, T_R1, global); thin = 1-px centre-lines, thick = labels dilated by 2 px")
    if len(wid) == 2:
        cnt = {k: np.stack([npz(r, "test_C1.npz")["cells"][:, RI["T_R1"]] for r in v])
               for k, v in (("tA", wid["thin"][0]), ("tB", wid["thin"][1]), ("kA", wid["thick"][0]), ("kB", wid["thick"][1]))}
        d = V.hier_boot_f1(cnt, cid("deepcrack"), B=B, seed=11)
        inter = (d["tA"] - d["tB"]) - (d["kA"] - d["kB"]); lo, hi = V.ci(inter)
        print(f"  interaction (gain on thin labels - gain on thick labels): {np.mean(inter):+.2f} [{lo:+.2f}, {hi:+.2f}], "
              f"p = {V.boot_p(inter):.4f}")

    # ── T10 component ablations (items 11-12); amendment 6: ablations of the final model, the path transfer and the
    #    crack-free-window recipe in a baseline, each against its own reference model with matched seeds ──
    def ph10(r):
        x = (r["s"].get("extras") or {}).get("photos_crack500")
        return x["rules"]["T_R1"]["global_"]["f1"] if isinstance(x, dict) and "rules" in x else None
    rows = []
    T10_SPECS = [("nohr", "hrsa-nohr", "no full-resolution path", "hrsa"), ("noasa", "hrsa-noasa", "no ASA", "hrsa"),
                 ("bcedice", "hrsa-bcedice", "BCE + Dice instead of TPCL", "hrsa"),
                 ("decoder", "hrsa-nogate", "no boundary gate", "hrsa"),
                 ("decoder", "hrsa-bilinear", "bilinear instead of sub-pixel", "hrsa"),
                 ("decoder", "hrsa-convneck", "1x1 conv neck", "hrsa"),
                 ("unethr", "unet-hr", "U-Net + full-resolution path (vs U-Net)", "unet"),
                 ("abl", "unet-bg25", "U-Net + crack-free windows (vs U-Net)", "unet")]
    if V2TAG:
        T10_SPECS[:0] = [("abl", f"{V2TAG}-nohr", f"{NAME[V2TAG]} without the full-resolution path", V2TAG),
                         ("abl", f"{V2TAG}-noasa", f"{NAME[V2TAG]} without ASA", V2TAG)]
    for grp, tag, what, ref_tag in T10_SPECS:
        for ds in V.DATASETS:
            b = sel(R, grp, tag, ds); ref = sel(R, "main", ref_tag, ds)
            seeds = sorted({r["seed"] for r in b} & {r["seed"] for r in ref})
            b, ref = [r for r in b if r["seed"] in seeds], [r for r in ref if r["seed"] in seeds]
            c = boot_contrast(b, ref, ds)
            if not c: continue
            pb, pr_ = [ph10(r) for r in b], [ph10(r) for r in ref]
            phot = (f"{ms(pb)} vs {ms(pr_)}" if all(v is not None for v in pb + pr_) else "-")
            rows.append([what, ds, len(seeds), ms([rule_m(r, "T_R1") for r in b]), ms([rule_m(r, "T_R1") for r in ref]),
                         c["diff"], c["lo"], c["hi"], c["p"], ms([r["s"]["ckpts"]["C1"]["test"]["auc_pr"] for r in b]),
                         ms([r["s"]["ckpts"]["C1"]["test"]["auc_pr"] for r in ref]), phot])
    table("T10_ablations", ["variant", "dataset", "seeds", "F1", "F1 reference", "dF1 vs reference", "CI lo", "CI hi", "p",
                            "AUC-PR", "AUC-PR reference", "C500 photographs F1 (variant vs reference)"], rows,
          "matched seeds; C1, T_R1, global; reference = the full model of the same family (rows 'U-Net + ...': the U-Net)")
    # ── T10b the v2 screening on the TEST sets (seed 101; evaluated only after the final choice was frozen) ──
    rows = []
    v2tags = sorted({r["tag"] for r in R.values() if r["group"] == "v2"} | ({V2TAG} if V2TAG else set()))
    for t_, nm_ in (("hrsa-bcedice", "A: BCE + Dice"), ("hrsa-bg25", "B: + crack-free windows"),
                    ("hrsa-hr48", "C: 48-channel path"), ("hrsa-combo", "D: combination")):
        NAME.setdefault(t_, nm_)
    def ph(r):
        x = (r["s"].get("extras") or {}).get("photos_crack500")
        return x["rules"]["T_R1"]["global_"]["f1"] if isinstance(x, dict) and "rules" in x else None
    for tag in v2tags:
        for ds in V.DATASETS:
            a = [r for r in R.values() if r["tag"] == tag and r["ds"] == ds and r["seed"] == 101 and r["group"] in ("v2", "main")]
            b = [r for r in sel(R, "main", "hrsa", ds) if r["seed"] == 101]
            if not (a and b): continue
            c = boot_contrast(a, b, ds); pa_, pb_ = ph(a[0]), ph(b[0])
            rows.append([NAME.get(tag, tag), ds, rule_m(a[0], "T_R1"), c["diff"], c["lo"], c["hi"], ck(a[0])["test"]["auc_pr"],
                         ck(a[0])["test"]["auc_pr"] - ck(b[0])["test"]["auc_pr"],
                         pa_ if pa_ is not None else float("nan"),
                         (pa_ - pb_) if (pa_ is not None and pb_ is not None) else float("nan")])
    table("T10b_v2_screening_on_test", ["candidate", "dataset", "test F1", "dF1 vs v1", "CI lo", "CI hi", "AUC-PR",
                                        "dAUC-PR vs v1", "C500 photographs F1", "d photographs vs v1"], rows,
          "seed 101; C1, T_R1, global; candidates chosen on validation only (V2_SELECTION*.json), tested afterwards; "
          "hrsa-bcedice = A (BCE+Dice), hrsa-bg25 = B (+ crack-free windows), hrsa-hr48 = C (48-channel path), "
          "hrsa-combo = their combination D")

    # ── T11 crack measurements (item 13) ──
    rows = []
    for nm_, get in GM:
        for ds in V.DATASETS:
            rr = get(ds)
            if not rr: continue
            for rule in V.RULES:
                L, Wm, Wp, Nc, Lr = [], [], [], [], []
                for r in rr:
                    z = tnpz(r); me, gt = z["meas"][:, RI[rule]], z["gtm"]
                    ok = gt[:, 0] > 0
                    L.append((me[:, 0].sum() / max(gt[:, 0].sum(), 1) - 1) * 100)
                    Lr.append(float(np.mean(np.abs(me[ok, 0] - gt[ok, 0]) / gt[ok, 0]) * 100) if ok.any() else np.nan)
                    both = ok & (me[:, 0] > 0)
                    Wm.append(float(np.mean(me[both, 1] - gt[both, 1])) if both.any() else np.nan)
                    Wp.append(float(np.mean(me[both, 2] - gt[both, 2])) if both.any() else np.nan)
                    Nc.append(float(np.mean(me[:, 3] - gt[:, 3])))
                rows.append([nm_, ds, rule, len(rr), ms(L), ms(Lr), ms(Wm), ms(Wp), ms(Nc)])
    table("T11_measurements", ["model", "dataset", "rule", "seeds", "total length err %", "per-image |length err| %",
                               "mean width err px", "p95 width err px", "component count err"], rows,
          "skeleton length and 2xEDT width of the binarised prediction vs. ground truth, per test crop")

    # ── T12 threshold stability (item 14) ──
    rows = []
    def stability(val_grid, test_grid, val_pairs, ds, Bs=1000, seed=3):
        c_v = V.cluster_ids(val_pairs)[0]; rng = np.random.default_rng(seed)
        TG = test_grid.sum(0).astype(np.float64); taus, f1s, tl = [], [], []
        for W in V.boot_weights(c_v, Bs, seed):
            for w in W:
                Mg = np.einsum("n,ntrc->trc", w, val_grid.astype(np.float64))
                cells, _ = V.select_rules(Mg, ds)
                for nm in ("T_R1", "ORIG"):
                    c = cells[nm]; s_ = TG[V.THRS.index(round(c["tau"], 4)), V.RADII.index(c["r"])]
                    m_ = dict(zip(V.KEYS, map(float, V.prf(s_[0], s_[1], s_[2]))))
                    if nm == "T_R1": taus.append(c["tau"]); f1s.append(m_["f1"])
                    else: tl.append(V.tally(m_, ds)["four"])
        # split-half on test photographs: threshold chosen on half A (r = 0), scored on half B, vs. the frozen T_R1 cell
        c_t = cid(ds); K = int(c_t.max()) + 1; opt = []; tg0 = test_grid[:, :, V.RI0].astype(np.float64)
        tot = tg0.sum(0)
        for _ in range(Bs):
            A = np.isin(c_t, rng.permutation(K)[: K // 2])
            sa = tg0[A].sum(0); sb = tot - sa
            fa = V.prf(sa[:, 0], sa[:, 1], sa[:, 2])[3]; fb = V.prf(sb[:, 0], sb[:, 1], sb[:, 2])[3]
            opt.append(float(fb.max() - fb[int(np.argmax(fa))]))
        return taus, f1s, tl, opt
    for nm_, get in GM:
        for ds in V.DATASETS:
            rr = get(ds)
            if not rr: continue
            vp = V.splits(ds)["val"]; T_, F_, L_, O_ = [], [], [], []
            for r in rr[:5]:
                v, t = tnpz(r, "val"), tnpz(r)
                a1, a2, a3, a4 = stability(v["grid"], t["grid"], vp, ds, Bs=(1000 if ds == "deepcrack" else 300))
                T_ += a1; F_ += [np.std(a2)]; L_ += a3; O_ += a4
            rows.append([nm_, ds, len(rr), f"{np.percentile(T_, 5):.3f}-{np.percentile(T_, 95):.3f}", float(np.mean(F_)),
                         f"{np.mean(np.array(L_) == 4) * 100:.0f}%", float(np.mean(O_))])
    table("T12_threshold_stability", ["model", "dataset", "seeds", "T_R1 tau 90% range", "SD test F1 (val resampling)",
                                      "P(4/4 under ORIG)", "test-tuning gain (split-half)"], rows,
          "validation photographs resampled -> rules re-selected -> scored on test; split-half: tau tuned on half the "
          "test photographs, scored on the other half")

    # ── T13 efficiency and training cost (item 15) ──
    ef = V.read_json(V.V3/"efficiency.json"); rows = []
    if (V.V3/"efficiency_v2.json").exists():               # Block 57B: the final v2 model + same-session re-measurements
        for k, r in V.read_json(V.V3/"efficiency_v2.json")["models"].items(): ef["models"][f"{k} (57B)"] = r
    for k, r in ef["models"].items():
        rows.append([k, r["params_M"], r["size_MB_fp32"], r["size_MiB_fp32"], r["GFLOPs"], r["GMACs"], r["bs1"]["ms_per_image"],
                     r["bs1_tta"]["ms_per_image"], r["bs4"]["ms_per_image"], r["bs4_tta"]["ms_per_image"], r["bs4"]["peak_MB"]])
    table("T13_efficiency", ["model", "params M", "MB fp32", "MiB fp32", "GFLOPs", "GMACs", "ms/img bs1", "bs1+TTA",
                             "ms/img bs4", "bs4+TTA", "peak MB bs4"], rows, ef.get("device", "") + "; " + ef.get("tool", ""))
    rows = []
    for m in MODELS:
        for ds in V.DATASETS:
            rr = sel(R, "main", m, ds)
            if rr: rows.append([NAME[m], ds, len(rr), ms([x["s"]["train"]["train_hours_total"] for x in rr]),
                                ms([x["s"].get("eval_hours", np.nan) for x in rr]),
                                f"{ms([x['s']['train']['epochs_run'] for x in rr])} / {rr[0]['spec']['epochs']}",
                                " ".join(sorted({f"{x['s']['train'].get('bs_final', x['spec']['bs'])}x"
                                                 f"{x['s']['train'].get('accum_final', x['spec']['accum'])}" for x in rr})),
                                sum(len(x["s"]["train"].get("oom_events", [])) for x in rr),
                                lr_s(rr[0]["spec"].get("lr")), json.dumps(rr[0]["spec"].get("variant") or {})])
    table("T13b_training_cost", ["model", "dataset", "runs", "train h/run (T4)", "eval h/run", "epochs run / cap",
                                 "micro-batch x accum (final)", "OOM recoveries", "lr (pilot)", "variant"], rows)

    # ── T14 convergence ──
    rows = []
    grp = {}
    for r in R.values(): grp.setdefault((r["group"], r["tag"], r["ds"]), []).append(r)
    for (g_, t_, ds), rr in sorted(grp.items()):
        cv = [x["s"]["train"]["convergence"] for x in rr]; E = rr[0]["spec"]["epochs"]
        cap = sum(c.get("stop_reason", "max_epochs") == "max_epochs" for c in cv)
        rows.append([g_, t_, ds, len(rr), E, rr[0]["spec"].get("patience", "-"), ms([x["s"]["train"]["epochs_run"] for x in rr]),
                     ms([c["best_epoch"] for c in cv]), f"{len(cv) - cap}/{cap}", ms([c["gain_last_quarter"] for c in cv])])
        if cap > len(cv) / 4 and g_ == "main":
            rep_ = any(x.get("cap_repeat") for x in rr)
            warns.append(f"T14: {cap}/{len(cv)} run(s) of {t_} on {ds} reached the epoch cap" +
                         (" again in the 1.5x repeat (reported as such; no further repeat is registered)" if rep_ else
                          " (pre-registered rule: repeat with a 1.5x cap; Block 59D)"))
    table("T14_convergence", ["group", "model", "dataset", "runs", "cap", "patience", "epochs run", "best epoch",
                              "early-stopped/cap", "F1 gain last 25%"], rows,
          f"C1 = validation best F1 (better of raw/EMA) per epoch; cosine over the cap, early stopping on C1 (min_delta "
          f"{P.MIN_DELTA}); <group>_capped = runs that reached the cap, replaced in every comparison by their 1.5x repeat")
    rows = []                                            # ── T14b capped run vs its 1.5x repeat (both reported) ──
    for r in sorted((x for x in R.values() if x.get("cap_repeat")), key=lambda x: (x["tag"], x["ds"], x["seed"])):
        o = R.get(r["cap_repeat"])
        if o is None: continue
        line = [f"{r['tag']} s{r['seed']}", r["ds"]]
        for x in (o, r):
            cv = x["s"]["train"]["convergence"]
            line += [f"{x['s']['train']['epochs_run']}/{x['spec']['epochs']}", cv["best_epoch"], cv.get("stop_reason", "-"),
                     ck(x)["val"]["ods_grid_f1"], rule_m(x, "T_R1"), ck(x)["test"]["auc_pr"]]
        line.append(rule_m(r, "T_R1") - rule_m(o, "T_R1")); rows.append(line)
    if rows or USE_CAP_REPEATS:
        table("T14b_cap_repeats", ["model", "dataset", "capped: epochs/cap", "best ep.", "stop", "val F1*", "test F1",
                                   "AUC-PR", "repeat: epochs/cap", "best ep.", "stop", "val F1*", "test F1", "AUC-PR",
                                   "test F1 change"], rows,
              "registered convergence rule: runs that reached the cap are repeated with a 1.5x cap (same seed and "
              "settings); C1, T_R1, global. The comparison tables use the repeat")

    # ── T15 Friedman ranks ──
    blocks = []; FR_MODELS = (OURS[0],) + tuple(P.BASELINES)
    for ds in V.DATASETS:
        for seed in P.SEEDS:
            vals = []
            for m in FR_MODELS:
                q = [r for r in sel(R, "main", m, ds) if r["seed"] == seed]
                vals.append(rule_m(q[0], "T_R1") if q else None)
            if all(v is not None for v in vals): blocks.append(vals)
    if len(blocks) >= 3:
        Xb = np.array(blocks); rk = np.array([stats.rankdata(-b) for b in Xb])
        chi, pv = stats.friedmanchisquare(*Xb.T); k = len(FR_MODELS)
        cd = {5: 2.728, 6: 2.850, 7: 2.949}.get(k, 2.850) * np.sqrt(k * (k + 1) / (6 * len(Xb)))   # Nemenyi q_0.05 (Demsar 2006)
        table("T15_friedman", ["model", "mean rank"], [[NAME[m], float(rk[:, i].mean())] for i, m in enumerate(FR_MODELS)],
              f"{len(Xb)} (dataset, seed) blocks; Friedman chi2 = {chi:.2f}, p = {pv:.2e}; Nemenyi CD(0.05) = {cd:.2f}; "
              "descriptive only: seeds of one dataset share its test set, so blocks are not independent (inference: T2)")

    # ── T16 calibration ──
    rows = []
    for nm_, get in GM:
        for ds in V.DATASETS:
            rr = get(ds)
            if rr: rows.append([nm_, ds, len(rr), ms([ck(r)["test"]["ece"] for r in rr]),
                                ms([ck(r)["test"]["brier"] * 100 for r in rr])])
    table("T16_calibration", ["model", "dataset", "seeds", "ECE %", "Brier x100"], rows, "15-bin ECE from the 2048-bin histogram")

    # ── T17 Experiment I checkpoints under this protocol ──
    rows = []
    for ds in V.DATASETS:
        f = V.EXPI/ds/"eval"/"summary.json"
        if not f.exists(): continue
        s = V.read_json(f); c = s["ckpts"]["EXPI"]
        for rule in V.RULES:
            g = c["test"]["rules"][rule]["global_"]; pi = c["test"]["rules"][rule]["per_image"]
            rows.append([ds, rule, f"{c['rules'][rule]['tau']:.3f}", c["rules"][rule]["r"], g["precision"], g["iou"], g["recall"], g["f1"],
                         pi["f1"], f"{c['test']['rules'][rule]['tally_global']['four']}|{(c['test']['rules'][rule]['tally_per_image'] or {}).get('four')}"])
    table("T17_experimentI_checkpoints", ["dataset", "rule", "tau", "r", "P", "IoU", "R", "F1", "F1 per-img", "tally g|pi"], rows)

    # ── T18 pilots, T19 DCMA-Net re-implementation vs. its paper ──
    st = Qm.load_state(); rows = []
    for j in sorted(st):
        if st[j]["group"] == "pilot":
            v = Qm.pilot_value(j); rows.append([j, st[j]["status"], v if v is not None else float("nan")])
    table("T18_pilots", ["pilot", "status", "val best F1"], rows,
          f"DeepCrack seed {P.PILOT_SEED}, cap {P.PILOT_EPOCHS} epochs, patience {P.PILOT_PATIENCE}")
    rows = []
    for m, rep_name in BRIDGE.items():                   # architectures present in DCMA-Net's tables: protocol offset
        for ds in V.DATASETS:
            rr = sel(R, "main", m, ds)
            if not rr or rep_name not in V.REPORTED[ds]: continue
            rp = V.REPORTED[ds][rep_name]; rv = dict(precision=rp[0], iou=rp[2], recall=rp[4], f1=rp[6])
            for conv, lab in (("global_", "global"), ("per_image", "per-image (c)")):
                for rule in ("T_R1", "DEF"):
                    ours = {k: [rule_m(r, rule, conv, "C1", k) for r in rr] for k in V.KEYS}
                    rows.append([NAME[m], ds, lab, rule, len(rr)] + [f"{ms(ours[k])} ({rv[k]:.2f}; {np.mean(ours[k]) - rv[k]:+.2f})"
                                                                     for k in V.KEYS])
    table("T19_bridge_models", ["model", "dataset", "convention", "rule", "seeds", "P (reported; diff)", "IoU (reported; diff)",
                                "R (reported; diff)", "F1 (reported; diff)"], rows,
          "re-trained here (C1) vs. the values DCMA-Net's paper reports for the same architecture; a consistent offset across "
          "bridge models measures the protocol difference, not a model difference")
    # ── T20 annotated stroke geometry per dataset (motivates item 10) ──
    rows = []
    for ds in V.DATASETS:
        rr = [r for r in list(R.values()) + list(EX.values()) if r["ds"] == ds and r["spec"].get("lmod") in (None, "")
              and tnpz(r) is not None]
        if not rr: continue
        g = tnpz(rr[0])["gtm"]; ok = g[:, 0] > 0
        rows.append([ds, int(len(g)), int((~ok).sum()), float(np.median(g[ok, 1])), float(np.mean(g[ok, 1])), float(np.median(g[ok, 2])),
                     float(np.median(g[ok, 0])), float(np.mean(g[ok, 4] / (V.IMG_H * V.IMG_W)) * 100)])
    table("T20_annotation_geometry", ["dataset", "test crops", "crack-free", "median width px", "mean width px",
                                      "median p95 width px", "median length px", "crack pixels %"], rows,
          "ground truth of the test crops: width = 2 x EDT at the skeleton; length = skeleton pixels")
    # ── T21 code and environment audit (reproducibility statement for the paper) ──
    ver, mixed, ev_diff, envs = {}, [], [], Counter()
    for r in R.values():
        tr = r["s"]["train"]; parts = tr.get("parts") or [dict(scripts=tr.get("scripts"))]
        keys = {code_key(p_["scripts"]) for p_ in parts} | {code_key(r["s"].get("scripts"))}
        for k in keys: ver.setdefault(k, set()).add(r["id"])
        if len({code_key(p_["scripts"]) for p_ in parts}) > 1: mixed.append(r["id"])
        if code_key(tr.get("scripts")) != code_key(r["s"].get("scripts")): ev_diff.append(r["id"])
        vv = tr.get("versions", {}); envs[(vv.get("torch"), vv.get("timm"), vv.get("gpu"))] += 1
    pf = V.PREREG/"PREREG.json"; reg = code_key(V.read_json(pf)["scripts"]) if pf.exists() else None
    order = sorted(ver, key=lambda k: -len(ver[k]))
    table("T21_code_versions", ["version", "runs", "= pre-registered", "script hashes (sha256, first 16 hex, normalised)"],
          [[f"code-{i + 1}", len(ver[k]), "yes" if k == reg else "no", k] for i, k in enumerate(order)],
          "a run counts under every version that trained (any part) or evaluated it")
    print(f"  runs whose training spanned a code change: {len(mixed)} {mixed[:10]}")
    print(f"  runs evaluated with different code than the final training part: {len(ev_diff)} {ev_diff[:10]}")
    print("  environments (torch, timm, device) of the training runs:", dict(envs))
    if len(ver) > 1: warns.append(f"{len(ver)} code versions among the runs: state the amendments in the paper (T21, amendments.log)")
    if not R: warns.append("no finished Phase-3 runs yet: tables are empty")
except V.StopBlock as e:
    fails.append(str(e))
V.gate(BLOCK, fails, warns)
