%%phase3 final BLOCK 65
# ═══════ BLOCK 65 — PUBLICATION TABLES: DCMA-NET-STYLE COMPARISON, EFFICIENCY, PROTOCOL AUDIT (CPU, ~1 min; any time) ═══════
# Builds the comparison tables of the paper in the layout of DCMA-Net's Tables 2-6, from verified sources only:
#   (a) values REPORTED in DCMA-Net's paper for its 16 methods (v3lib.REPORTED: parsed from the PDF text layer and checked
#       cell by cell; never re-run by us; their threshold, aggregation and number of runs are not stated),
#   (b) Experiment I as submitted (logs/final.json, final_tta.json: one run, ORIG operating point, global accumulation),
#   (c) every model RE-TRAINED here under one protocol (Phase 3: same crops, splits, seeds, schedule, early stopping,
#       evaluation; C1 checkpoint, threshold T_R1 frozen on validation; mean +- SD over seeds).
# Bold marks the best value WITHIN group (c) only: values of different groups are not comparable as measured.
# Two conventions are written (global pixel accumulation; per-image means), because DCMA-Net's reported IoU cannot come
# from the same global confusion matrix as its F1 (table P6 shows this for every reported row).
# Outputs: persist/v3/paper_tables/vNNN/ as CSV + Markdown + LaTeX (booktabs). Nothing earlier is overwritten.
import sys, json, csv, importlib, hashlib
sys.path.insert(0, "/kaggle/working/persist/scripts")
import numpy as np
import v3lib as V; importlib.reload(V)
import queue_v3 as Qm; importlib.reload(Qm)
import plan_v3 as P; importlib.reload(P)
BLOCK = "BLOCK 65"
USE_CAP_REPEATS = True   # amendment 2: a finished 1.5x-cap repeat replaces its capped main run (as in Block 63)
DSN = {"deepcrack": "DeepCrack", "crack500": "CRACK500", "cracktree": "CrackTree", "crackmix": "CrackMix"}
ORDER = ("hrsa", "dcma", "deepcrack", "unet0", "unet", "segformer", "deeplab")
NAME = {"hrsa": "CrackHRSA-Net (ours)", "dcma": "DCMA-Net (re-implemented)", "unet": "ConvNeXt V2 U-Net",
        "segformer": "SegFormer-B2", "deeplab": "DeepLabV3+ (ResNet-50)", "deepcrack": "DeepCrack (Liu et al.; re-impl.)",
        "unet0": "U-Net (Ronneberger et al.)"}
BRIDGE = {"dcma": "DCMA-Net", "deepcrack": "DeepCrack1", "unet0": "UNet"}
KEYS = ("precision", "iou", "recall", "f1"); KH = ("P (%)", "IoU (%)", "R (%)", "F1 (%)")
REP_COUNTS = {"deepcrack": (300, 237), "crack500": (1088, 725), "cracktree": (810, 206), "crackmix": (2198, 1168)}  # its Table 1
# erratum found while verifying the old manuscript ("Crack Journal", Table 9) against the PDF (rendered page 9):
ERRATA = ["DeepCrack, STRNet recall: the old manuscript prints 88.14 +- 1.35; DCMA-Net's Table 2 prints 88.14 +- 1.85."]
V2TAG = None                             # the final v2 model's run tag (V2_SELECTION_FINAL.json), e.g. "hrsa-combo"
try:
    _fin = json.loads((V.PREREG/"V2_SELECTION_FINAL.json").read_text())
    if _fin["winner"] != "v1": V2TAG = _fin["winner_runs"]["deepcrack"].split("__")[1]
except Exception:
    pass
if V2TAG:
    ORDER = (V2TAG,) + ORDER
    NAME.update({V2TAG: "CrackHRSA-Net v2 (ours, final)", "hrsa": "CrackHRSA-Net v1 (ours, before the v2 screening)"})
OUT = None
REPL = {}                # capped main run -> its 1.5x-cap repeat (filled by load_main)


def fmt(m, s=None, n=1):
    if m is None or not np.isfinite(m): return "–"
    return f"{m:.2f}" if (s is None or n < 2 or not np.isfinite(s)) else f"{m:.2f} ± {s:.2f}"


def ms(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if not x.size: return (np.nan, np.nan, 0)
    return (float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else np.nan, int(x.size))


def write(name, header, rows, caption, bold_rows=(), note=""):
    """rows: list of lists of display strings; bold_rows: {(row_index, col_index)} rendered bold in MD/TeX."""
    with open(OUT/f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows([[c.replace("**", "") for c in r] for r in rows])
    md = [f"**{caption}**", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for i, r in enumerate(rows):
        md.append("| " + " | ".join(f"**{c}**" if (i, j) in bold_rows else c for j, c in enumerate(r)) + " |")
    if note: md += ["", note]
    (OUT/f"{name}.md").write_text("\n".join(md) + "\n")
    esc = lambda t: t.replace("±", "$\\pm$").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("†", "$^\\dagger$")
    tex = ["\\begin{table*}[!t]", "\\centering", f"\\caption{{{esc(caption)}}}", f"\\label{{tab:{name}}}",
           "\\begin{tabular}{l" + "c" * (len(header) - 1) + "}", "\\toprule", " & ".join(esc(h) for h in header) + " \\\\",
           "\\midrule"]
    for i, r in enumerate(rows):
        if r[0].startswith("—"):                                       # group header row
            tex.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\textit{{{esc(r[0].strip('— '))}}}}} \\\\"); continue
        tex.append(" & ".join(("\\textbf{" + esc(c) + "}") if (i, j) in bold_rows else esc(c) for j, c in enumerate(r)) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"] + ([f"\\par\\smallskip\\footnotesize {esc(note)}"] if note else []) + ["\\end{table*}"]
    (OUT/f"{name}.tex").write_text("\n".join(tex) + "\n")
    print("\n" + "\n".join(md))


def load_main():
    st = Qm.load_state(); R = {}; rep = {}
    for jid, s in st.items():                            # amendment 2: converged repeats of capped runs
        if USE_CAP_REPEATS and s["group"] == "cap15" and s["status"] == "done" and (V.RUNS/jid/"eval"/"summary.json").exists():
            rep[json.loads((Qm.JOBS/f"{jid}.resolved.json").read_text())["repeat_of"]] = jid
    for jid, s in st.items():                            # keyed by run tag (v1 and v2 are both model "hrsa")
        tag = jid.split("__")[1]
        if s["status"] != "done" or not (s["group"] == "main" or (V2TAG and s["group"] == "v2" and tag == V2TAG)): continue
        use = rep.get(jid, jid); f = V.RUNS/use/"eval"/"summary.json"
        if f.exists():
            spec = json.loads((Qm.JOBS/f"{use}.resolved.json").read_text())
            R.setdefault((tag, spec["dataset"]), []).append(V.read_json(f))
    rep = {a: b for a, b in rep.items() if st.get(a, {}).get("group") == "main"}   # amendment 7: ablation repeats are not P-table runs
    if rep: print("capped runs replaced by their 1.5x repeat:", ", ".join(f"{a} -> {b}" for a, b in sorted(rep.items())))
    REPL.update(rep)
    return R


def retrained(R, m, ds, conv, rule="T_R1"):
    rr = R.get((m, ds), [])
    vals = {k: ms([r["ckpts"]["C1"]["test"]["rules"][rule][conv][k] for r in rr]) for k in KEYS}
    return vals, len(rr)


fails, warns = [], []
try:
    V.bootstrap(BLOCK, need_scripts=("v3lib.py", "queue_v3.py", "plan_v3.py"))
    root = V.V3/"paper_tables"; root.mkdir(parents=True, exist_ok=True)
    vers = sorted(root.glob("v[0-9][0-9][0-9]")); OUT = root/f"v{len(vers) + 1:03d}"; OUT.mkdir()
    blob = json.dumps(dict(r=V.REPORTED, e=V.REPORTED_EFF), sort_keys=True).encode()
    print(f"reported values: {sum(len(v) for v in V.REPORTED.values())} rows x 4 metrics (mean, SD) + "
          f"{len(V.REPORTED_EFF)} efficiency rows | sha256 {hashlib.sha256(blob).hexdigest()[:16]} | tables -> {OUT}")
    R = load_main()
    final = V.read_json(V.LOGS/"final.json") if (V.LOGS/"final.json").exists() else {}
    final_tta = V.read_json(V.LOGS/"final_tta.json") if (V.LOGS/"final_tta.json").exists() else {}
    if not final: warns.append("logs/final.json not found: Experiment I rows are left empty")
    print("re-trained runs found:", {f"{m}/{ds}": len(v) for (m, ds), v in sorted(R.items())} or "none yet")
    _seeds = sorted({int(r["spec"]["seed"]) for v in R.values() for r in v}); _ns = sorted({len(v) for v in R.values()})
    SEEDS_TXT = ("one run per model and dataset (seed " + ", ".join(map(str, _seeds)) + "): single values, no SD"
                 if _ns == [1] else f"mean ± SD over n = {'/'.join(map(str, _ns))} seeds ({', '.join(map(str, _seeds))})"
                 if _ns else "no runs")

    # ── P1: one table per dataset, as DCMA-Net's Tables 2-5 (two conventions) ──
    for conv, cname in (("global_", "global"), ("per_image", "perimage")):
        for ds in V.DATASETS:
            rows, bold = [], set()
            rows.append([f"— Reported in DCMA-Net's paper (Yan et al., 2025; Table {2 + V.DATASETS.index(ds)})†", "", "", "", "", ""])
            for meth, v in V.REPORTED[ds].items():
                rows.append([f"{meth} ({V.REPORTED_REF.get(meth, '')})", "†"] + [fmt(v[2 * j], v[2 * j + 1], 2) for j in range(4)])
            rows.append(["— Experiment I (original submission; single run; ORIG operating point)", "", "", "", "", ""])
            if conv == "global_":
                for lab, src in (("CrackHRSA-Net", final), ("CrackHRSA-Net + flip-TTA", final_tta)):
                    t = src.get(ds, {}).get("test")
                    if t: rows.append([f"{lab} (τ = {t['threshold']:.2f}, r = {t['radius']:+d})", "1"] + [fmt(t[k]) for k in KEYS])
            else:
                f = V.EXPI/ds/"eval"/"summary.json"
                if f.exists():
                    c = V.read_json(f)["ckpts"]["EXPI"]; g = c["test"]["rules"]["ORIG"]["per_image"]
                    rows.append(["CrackHRSA-Net (Experiment I checkpoint and cell, per-image convention)", "1"] + [fmt(g[k]) for k in KEYS])
            g0 = len(rows)
            rows.append(["— Re-trained here under one protocol (C1 checkpoint, T_R1 frozen on validation; " + SEEDS_TXT + ")",
                         "", "", "", "", ""])
            best = {k: -1.0 for k in KEYS}; pos = {}
            for m in ORDER:
                vals, n = retrained(R, m, ds, conv)
                if not n: continue
                rows.append([NAME[m], str(n)] + [fmt(*vals[k]) for k in KEYS]); pos[m] = len(rows) - 1
                for k in KEYS:
                    if np.isfinite(vals[k][0]) and vals[k][0] > best[k]: best[k] = vals[k][0]
            for m, i in pos.items():
                vals, _ = retrained(R, m, ds, conv)
                for j, k in enumerate(KEYS):
                    if np.isfinite(vals[k][0]) and abs(vals[k][0] - best[k]) < 1e-9: bold.add((i, 2 + j))
            note = ("† As reported by Yan et al. (2025) with mean ± SD; their number of runs, binarisation threshold and "
                    "metric aggregation are not stated and these models were not re-run here. Bold: best value within the "
                    "re-trained group only. Re-trained rows: " + ("global pixel accumulation over the test set" if conv == "global_"
                    else "per-image means of P, R and IoU; F1 = 2PR/(P+R) of the means") + ". Test set: "
                    f"{V.EXPECT[ds][1]} crops of 544 × 384 ("
                    + ("the same count as" if V.EXPECT[ds][1] == REP_COUNTS[ds][1] else "DIFFERENT from")
                    + f" DCMA-Net's Table 1: {REP_COUNTS[ds][1]})."
                    + ("" if not any(a.split("__")[2] == ds for a in REPL) else " Runs that reached their epoch cap are "
                       "the registered repeats with a 1.5x cap: " + ", ".join(sorted(NAME.get(a.split("__")[1], a.split("__")[1])
                                                                                for a in REPL if a.split("__")[2] == ds)) + "."))
            write(f"P1_{cname}_{ds}", ["Method", "n", *KH], rows,
                  f"Segmentation results on the {DSN[ds]} dataset ({'global accumulation' if conv == 'global_' else 'per-image means'})",
                  bold, note)
            if g0 == len(rows) - 1: print(f"  (no re-trained runs on {ds} yet)")

    # ── P2: compact F1 summary (main-text table) ──
    rows = []
    best_other = {ds: max((v[6], m) for m, v in V.REPORTED[ds].items() if m != "DCMA-Net") for ds in V.DATASETS}
    rows.append(["DCMA-Net, reported†", "†"] + [fmt(V.REPORTED[ds]["DCMA-Net"][6], V.REPORTED[ds]["DCMA-Net"][7], 2) for ds in V.DATASETS])
    rows.append(["best other method, reported† (name)", "†"] + [f"{best_other[ds][0]:.2f} ({best_other[ds][1]})" for ds in V.DATASETS])
    rows.append(["CrackHRSA-Net, Experiment I (single run, ORIG)", "1"] +
                [fmt(final.get(ds, {}).get("test", {}).get("f1", np.nan)) for ds in V.DATASETS])
    for conv, lab in (("global_", "global"), ("per_image", "per-image")):
        for m in ORDER:
            cells = []; ns = set()
            for ds in V.DATASETS:
                vals, n = retrained(R, m, ds, conv); ns.add(n); cells.append(fmt(*vals["f1"]))
            if any(c != "–" for c in cells):
                rows.append([f"{NAME[m]} — re-trained, {lab}", "/".join(map(str, sorted(x for x in ns if x)))] + cells)
    write("P2_f1_summary", ["Method", "n", *[DSN[d] for d in V.DATASETS]], rows, "F1-score (%) on the four datasets",
          note="† Reported by Yan et al. (2025); protocol not stated. Re-trained rows: C1 checkpoint, T_R1 threshold "
               f"frozen on validation; {SEEDS_TXT}.")

    # ── P3: efficiency, as DCMA-Net's Table 6 (reported vs. measured here on one T4) ──
    rows = [["— Reported in DCMA-Net's paper (Table 6; CrackMix; 2 × RTX 4090)†", "", "", "", "", ""]]
    for meth, (pm, mb, tr, fl, inf) in V.REPORTED_EFF.items():
        rows.append([f"{meth} ({V.REPORTED_REF.get(meth, '')})", f"{pm:.2f}", f"{mb:.2f}", f"{fl:.2f}", f"{tr:.2f}", f"{inf:.2f}"])
    rows.append(["— Measured here (one T4, fp16; FLOPs counted with PyTorch FlopCounterMode, given as GMACs)",
                 "", "", "", "", ""])
    ef = V.read_json(V.V3/"efficiency.json") if (V.V3/"efficiency.json").exists() else {"models": {}}
    if (V.V3/"efficiency_v2.json").exists():            # Block 57B (same T4 type, the final v2 model)
        ef["models"]["v2-final"] = V.read_json(V.V3/"efficiency_v2.json")["models"]["v2-final"]
    cal_dc = (V.REPORTED_EFF["DeepCrack1"][3] / ef["models"]["deepcrack"]["GMACs"]) if "deepcrack" in ef["models"] else None
    zoo = {"hrsa": "hrsa", "dcma": "dcma-tile", "deepcrack": "deepcrack", "unet0": "unet0", "unet": "unet",
           "segformer": "segformer", "deeplab": "deeplab", **({V2TAG: "v2-final"} if V2TAG else {})}
    for m in ORDER:
        e = ef["models"].get(zoo[m])
        if m == "dcma":                                    # the variant actually trained (pilot choice)
            rr = R.get(("dcma", "crackmix")) or next((v for (mm, _), v in R.items() if mm == "dcma"), [])
            if rr:
                var = rr[0]["spec"].get("variant") or {}
                key = "dcma-" + var.get("slice_mode", "tile") + ("-cal" if var.get("widths") else "")
                e = ef["models"].get(key, e)
        if not e: continue
        tr = [np.median([r_["train_s"] for r_ in map(json.loads, open(V.RUNS/r["id"]/"train_log.jsonl"))])
              for r in R.get((m, "crackmix"), []) if (V.RUNS/r["id"]/"train_log.jsonl").exists()]
        inf_s = e["bs4"]["ms_per_image"] * V.EXPECT["crackmix"][1] / 1000
        rows.append([NAME[m], f"{e['params_M']:.2f}", f"{e['size_MiB_fp32']:.2f}", f"{e['GMACs']:.2f}",
                     f"{np.mean(tr):.2f}" if tr else "–", f"{inf_s:.2f}"])
    write("P3_efficiency", ["Method", "Parameters (M)", "Model size (MB)", "FLOPs (G)", "Training/epoch (s)", "Inference (s)"],
          rows, "Computational cost on CrackMix (544 × 384)",
          note="† Reported by Yan et al. (2025) on 2 × RTX 4090; their FLOP unit is not stated (DeepCrack, rebuilt from "
               "its public code, gives reported/GMACs = " + (f"{cal_dc:.3f}" if cal_dc else "n/a (run Block 57)")
               + ", so the column is read as GMACs). Model size = fp32 parameters in MiB (2^20 bytes), the convention that "
               "reproduces 13 of the 16 sizes reported by Yan et al. Measured rows: one NVIDIA T4, fp16 autocast; training time per epoch = median "
               f"training-only seconds per epoch of the re-trained CrackMix runs ({V.EXPECT['crackmix'][0] - V.EXPECT['crackmix'][2]} "
               f"training crops after the validation hold-out, effective batch 24); inference = batch-4 latency x "
               f"{V.EXPECT['crackmix'][1]} test crops. Hardware differs: compare within groups.")

    # ── P4: protocol comparability audit ──
    cnt = {ds: V.EXPECT[ds] for ds in V.DATASETS}
    rep_counts = REP_COUNTS
    rows = []
    for ds in V.DATASETS:
        tr, te, va = cnt[ds]
        same = (tr, te) == rep_counts[ds]
        rows.append([f"{DSN[ds]}: train / test crops", f"{rep_counts[ds][0]} / {rep_counts[ds][1]}",
                     f"{tr} / {te} (of which {va} train crops held out for validation)", "same" if same else "DIFFERENT"])
        if not same: warns.append(f"{ds}: our crop counts {tr}/{te} differ from DCMA-Net's Table 1")
    rows += [["input size", "544 × 384", "544 × 384", "same"],
             ["validation split", "not stated", "20 % of the training crops, grouped by source photograph", "ours is stricter"],
             ["binarisation threshold", "not stated", "T_R1 frozen on validation; DEF = 0.5 and other rules as secondary", "unknown"],
             ["metric aggregation", "not stated (IoU inconsistent with global accumulation, P6)", "both: global and per-image",
              "both reported"],
             ["runs per entry", "mean ± SD, number not stated", SEEDS_TXT + ", per-seed values kept", "–"],
             ["post-processing / TTA", "not stated", "none (TTA only in clearly labelled Experiment I rows)", "–"],
             ["FLOP unit", "'FLOPs (G)', unit not stated",
              f"GMACs; DeepCrack rebuilt: reported/GMACs = {cal_dc:.3f}" if cal_dc else "GMACs",
              "calibrated"],
             ["model size unit", "'MB', not defined", "fp32 parameters in MiB (reproduces 13 of its 16 sizes)", "calibrated"],
             ["hardware", "2 × RTX 4090", "1 × T4 per run", "different"]]
    write("P4_protocol_audit", ["Item", "DCMA-Net's paper", "This work", "Comparable?"], rows,
          "Comparability of the evaluation protocols")

    # ── P5: bridge models — the protocol offset measured on architectures both papers train ──
    rows = []
    for m, rn in BRIDGE.items():
        for ds in V.DATASETS:
            if rn not in V.REPORTED[ds]: continue
            rp = V.REPORTED[ds][rn]
            for conv, lab in (("global_", "global"), ("per_image", "per-image")):
                vals, n = retrained(R, m, ds, conv)
                if not n: continue
                rows.append([NAME[m], DSN[ds], lab, str(n)] +
                            [f"{fmt(*vals[k])} vs {rp[2 * j]:.2f} ({vals[k][0] - rp[2 * j]:+.2f})" for j, k in enumerate(KEYS)])
    write("P5_bridge_offsets", ["Model", "Dataset", "Convention", "n", "P: ours vs reported (diff)", "IoU", "R", "F1"], rows,
          "Bridge models: the same architecture re-trained here vs. the value DCMA-Net's paper reports",
          note="A difference shared by all bridge models on a dataset is a protocol offset, not a model effect.")

    # ── P6: internal consistency of the reported values ──
    rows = []
    for ds in V.DATASETS:
        for meth, v in V.REPORTED[ds].items():
            Pm, Im, Rm, Fm = v[0], v[2], v[4], v[6]
            f_pr = 2 * Pm * Rm / (Pm + Rm); i_glob = 100 * Fm / (200 - Fm)
            rows.append([DSN[ds], meth, f"{Fm:.2f}", f"{f_pr:.2f}", f"{Fm - f_pr:+.2f}", f"{Im:.2f}", f"{i_glob:.2f}", f"{Im - i_glob:+.2f}"])
    d = np.array([float(r[7]) for r in rows])
    write("P6_reported_consistency", ["Dataset", "Method", "F1 reported", "2PR/(P+R)", "diff", "IoU reported",
                                      "IoU implied by F1 (global)", "diff"], rows,
          "Internal consistency of the reported values",
          note=f"Under global accumulation IoU = F1/(2 - F1) exactly. Reported IoU minus that value: median {np.median(d):+.2f}, "
               f"range {d.min():+.2f} to {d.max():+.2f} over {len(d)} rows; F1 matches 2PR/(P+R) to rounding. The reported "
               "IoU therefore does not come from the same global confusion matrix as the reported F1 (per-image "
               "averaging is the simplest explanation).")
    print("\nverification notes:")
    for e in ERRATA: print("  ERRATUM (old manuscript):", e)
    V.write_json(dict(reported_sha256=hashlib.sha256(blob).hexdigest(), errata=ERRATA,
                      retrained_runs={f"{m}/{ds}": len(v) for (m, ds), v in R.items()}), OUT/"provenance.json")
except V.StopBlock as e:
    fails.append(str(e))
V.gate(BLOCK, fails, warns)
