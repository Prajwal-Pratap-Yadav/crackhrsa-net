# ═══════════════════════ BLOCK 21 — makefigs.py ═══════════════════════
"""Figure generators. Each reads the cache and writes one PDF + PNG."""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, "/kaggle/working/persist/scripts")
from figstyle import (set_style, save, FIGS, CACHE, W1, W15, W2, OKABE, DS_COLOR,
                      DS_LABEL, DATASETS, DCMA, METRICS, load_results, load_history,
                      load_state, panel_label)


def _data():
    f = CACHE/"figdata.json"
    if not f.exists(): raise SystemExit("cache missing — run the collect block first")
    return json.load(open(f))


# ─────────────────────── Fig: ROC and PR curves ───────────────────────
def fig_curves():
    D = _data()
    fig, axes = plt.subplots(1, 2, figsize=(W2, W2*0.36))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls=(0, (3, 3)), c="0.55", lw=0.8, zorder=1)
    for ds in DATASETS:
        if ds not in D: continue
        p, c = D[ds]["points"], D[ds]["curves"]
        ax.plot(p["fpr"], p["tpr"], color=DS_COLOR[ds], zorder=3,
                label=f"{DS_LABEL[ds]} ({c['auc_roc']:.2f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.003)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", title="AUC-ROC (%)", title_fontsize=7)
    panel_label(ax, "(a)")

    ax = axes[1]
    for ds in DATASETS:
        if ds not in D: continue
        p, c = D[ds]["points"], D[ds]["curves"]
        ax.plot(p["rec"], p["prec"], color=DS_COLOR[ds], zorder=3,
                label=f"{DS_LABEL[ds]} ({c['auc_pr']:.2f})")
        ax.axhline(p["prevalence"], color=DS_COLOR[ds], lw=0.6,
                   ls=(0, (1, 2)), alpha=0.7, zorder=2)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.003)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(loc="lower left", title="AUC-PR (%)", title_fontsize=7)
    panel_label(ax, "(b)")
    save(fig, "fig_roc_pr_curves")


# ──────────────── Fig: quantitative comparison vs DCMA-Net ────────────────
def fig_comparison():
    R = load_results(); base, tta = R.get("final", {}), R.get("final_tta", {})
    if not base and not tta: raise SystemExit("no final.json — run the evaluation block")
    fig, axes = plt.subplots(1, 4, figsize=(W2, W2*0.30), sharey=True)
    x = np.arange(len(DATASETS)); w = 0.26
    for ax, (key, label) in zip(axes, METRICS):
        d_v = [DCMA[ds][key] for ds in DATASETS]
        b_v = [base.get(ds, {}).get("test", {}).get(key, np.nan) for ds in DATASETS]
        t_v = [tta.get(ds, {}).get("test", {}).get(key, np.nan) for ds in DATASETS]
        ax.bar(x-w, d_v, w, label="DCMA-Net", color="0.72", edgecolor="0.25", lw=0.5)
        ax.bar(x,   b_v, w, label="Ours", color=OKABE["blue"], edgecolor="0.15", lw=0.5)
        ax.bar(x+w, t_v, w, label="Ours + TTA", color=OKABE["sky"], edgecolor="0.15", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([DS_LABEL[d] for d in DATASETS], rotation=38,
                           ha="right", rotation_mode="anchor")
        ax.set_title(label, pad=3)
        ax.set_ylim(45, 100); ax.set_yticks([50, 60, 70, 80, 90, 100])
        ax.grid(axis="y", ls=":", lw=0.4, alpha=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("Score (%)")
    axes[0].legend(loc="upper left", borderaxespad=0.2)
    save(fig, "fig_metric_comparison")


# ─────────────────── Fig: operating-point landscape ───────────────────
def fig_heatmap(metric="iou"):
    D = _data()
    keys = [d for d in DATASETS if d in D]
    if not keys: raise SystemExit("cache empty")
    fig, axes = plt.subplots(1, len(keys), figsize=(W2, W2*0.30), squeeze=False)
    axes = axes[0]
    vmin = min(np.nanmin(np.array(D[d]["grid"][metric])) for d in keys)
    vmax = max(np.nanmax(np.array(D[d]["grid"][metric])) for d in keys)
    im = None
    for ax, ds in zip(axes, keys):
        g = np.array(D[ds]["grid"][metric])          # (threshold, radius)
        thrs, radii = D[ds]["thrs"], D[ds]["radii"]
        im = ax.imshow(g.T, origin="lower", aspect="auto", cmap="viridis",
                       vmin=vmin, vmax=vmax,
                       extent=[thrs[0], thrs[-1], -0.5, len(radii)-0.5])
        pk = D[ds]["pick"]
        ax.plot(pk["threshold"], radii.index(pk["radius"]), marker="*", ms=9,
                mfc=OKABE["red"], mec="white", mew=0.6, ls="none", zorder=5)
        ax.set_yticks(range(len(radii)))
        ax.set_yticklabels([f"{r:+d}" for r in radii])
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("Threshold"); ax.set_title(DS_LABEL[ds], pad=3)
        for s in ("top", "right"): ax.spines[s].set_visible(True)
    axes[0].set_ylabel("Morphological radius (px)")
    cb = fig.colorbar(im, ax=axes, fraction=0.020, pad=0.012)
    cb.set_label(f"{dict(METRICS)[metric]} (%)"); cb.outline.set_linewidth(0.5)
    save(fig, f"fig_operating_point_{metric}")


# ─────────────────── Fig: qualitative results ───────────────────
def fig_qualitative(n_per=1):
    files = {d: CACHE/f"qual_{d}.npz" for d in DATASETS}
    keys = [d for d in DATASETS if files[d].exists()]
    if not keys: raise SystemExit("no qualitative cache")
    rows = []
    for ds in keys:
        z = np.load(files[ds])
        for i in range(min(n_per, int(z["n"]))):
            rows.append((ds, z[f"image_{i}"], z[f"gt_{i}"], z[f"pred_{i}"]))
    nr, nc = len(rows), 4
    cell_w = W2/nc
    est_h = cell_w*(384/544)*nr*1.02*25.4
    if est_h > 240:
        print(f"  note: {nr} rows is {est_h:.0f} mm tall — reduce n_per or split")
    fig, axes = plt.subplots(nr, nc, figsize=(W2, cell_w*(384/544)*nr*1.02), squeeze=False)
    titles = ["Input image", "Ground truth", "Prediction", "Error map"]
    for r, (ds, img, gt, pr) in enumerate(rows):
        err = np.zeros((*gt.shape, 3), np.float32)
        g = img.mean(2)
        err[..., 0] = err[..., 1] = err[..., 2] = g*0.55 + 0.20
        tp = (gt > 0) & (pr > 0); fp = (gt == 0) & (pr > 0); fn = (gt > 0) & (pr == 0)
        err[tp] = [0.00, 0.72, 0.42]   # green  — true positive
        err[fp] = [0.84, 0.33, 0.00]   # orange — false positive
        err[fn] = [0.00, 0.45, 0.70]   # blue   — false negative
        for c, arr in enumerate([img, 1.0-gt, 1.0-pr, err]):
            ax = axes[r][c]
            grey = arr.ndim == 2
            ax.imshow(np.clip(arr, 0, 1), cmap="gray" if grey else None,
                      vmin=0 if grey else None, vmax=1 if grey else None,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_linewidth(0.4); s.set_color("0.5")
            if r == 0: ax.set_title(titles[c], pad=3)
        axes[r][0].set_ylabel(DS_LABEL[ds], labelpad=3)
    fig.legend(handles=[Patch(fc=[0, .72, .42], label="True positive"),
                        Patch(fc=[.84, .33, 0], label="False positive"),
                        Patch(fc=[0, .45, .70], label="False negative")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.012))
    save(fig, "fig_qualitative", dpi=400)


# ─────────────────── Fig: training convergence ───────────────────
def fig_training():
    fig, axes = plt.subplots(1, 3, figsize=(W2, W2*0.28))
    any_data = False
    for ds in DATASETS:
        h = load_history(ds)
        if not h: continue
        any_data = True
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["loss"] for r in h], color=DS_COLOR[ds], label=DS_LABEL[ds])
        axes[1].plot(ep, [r["curves"]["auc_pr"] for r in h], color=DS_COLOR[ds])
        axes[2].plot(ep, [r["base"]["iou"] for r in h], color=DS_COLOR[ds])
    if not any_data: raise SystemExit("no training logs found")
    axes[0].set_ylabel("Training loss"); axes[0].set_yscale("log")
    axes[1].set_ylabel("Validation AUC-PR (%)")
    axes[2].set_ylabel("Validation IoU (%)")
    for ax, lab in zip(axes, "abc"):
        ax.set_xlabel("Epoch"); ax.grid(ls=":", lw=0.4, alpha=0.6)
        ax.set_axisbelow(True); panel_label(ax, f"({lab})")
    axes[0].legend(loc="upper right")
    save(fig, "fig_training_curves")


# ─────────────────── Fig: ablation ───────────────────
ABL_LABEL = {"A1_full": "Full model", "A2_no_hr": "w/o HR branch",
             "A3_no_asa": "w/o ASA", "A4_no_thick": "w/o stroke-extent heads",
             "A5_no_cldice": r"w/o $\mathcal{L}_{clDice}$",
             "A6_no_bound": r"w/o $\mathcal{L}_{bnd}$",
             "A7_no_ds": "w/o deep supervision", "A8_sym_tversky": "Symmetric Tversky"}


def fig_ablation(seeds=(42, 1337, 2024)):
    st = load_state()
    names = [n for n in ABL_LABEL if any(f"abl_{n}_s{s}" in st for s in seeds)]
    if not names: raise SystemExit("no ablation runs in run_state.json")
    means, stds = [], []
    for n in names:
        v = [st.get(f"abl_{n}_s{s}", {}).get("best") for s in seeds]
        v = [x for x in v if x is not None]
        means.append(float(np.mean(v))); stds.append(float(np.std(v)))
    base_m = means[0] if names[0] == "A1_full" else float(np.mean(means))
    delta = [m - base_m for m in means]
    ref_sd = stds[0] if names[0] == "A1_full" else float(np.mean(stds))

    fig, ax = plt.subplots(figsize=(W15, W15*0.42))
    y = np.arange(len(names))[::-1]
    cols = ["0.45" if n == "A1_full" else
            (OKABE["blue"] if d < 0 else OKABE["orange"]) for n, d in zip(names, delta)]
    ax.barh(y, delta, xerr=stds, color=cols, edgecolor="0.15", lw=0.5,
            error_kw=dict(elinewidth=0.7, capsize=2, capthick=0.7, ecolor="0.2"))
    ax.axvline(0, color="0.15", lw=0.7)
    ax.axvspan(-ref_sd, ref_sd, color="0.85", zorder=0,
               label=f"Seed noise ($\\pm$1 s.d. = {ref_sd:.2f})")
    ax.set_yticks(y); ax.set_yticklabels([ABL_LABEL[n] for n in names])
    ax.set_xlabel(r"$\Delta$ validation margin vs. full model")
    ax.grid(axis="x", ls=":", lw=0.4, alpha=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    save(fig, "fig_ablation")


# ─────────────────── LaTeX tables ───────────────────
def latex_tables():
    R = load_results(); base, tta = R.get("final", {}), R.get("final_tta", {})
    out = []
    b = lambda v, w: (r"\textbf{%.2f}" % v) if w else ("%.2f" % v)

    out.append(r"""% requires \usepackage{booktabs,multirow}
% ---- Table 1: comparison with DCMA-Net ----
\begin{table}[!t]
\centering
\caption{Segmentation performance against DCMA-Net. Operating points are
selected on a held-out validation split and applied once to the test set;
TTA denotes 4-flip test-time augmentation. Bold marks the better value.}
\label{tab:comparison}
\begin{tabular}{llrrrr}
\toprule
Dataset & Method & Precision (\%) & IoU (\%) & Recall (\%) & F1 (\%) \\
\midrule""")
    for di, ds in enumerate(DATASETS):
        d = DCMA[ds]
        rows = [("DCMA-Net", d, False)]
        if ds in base: rows.append(("CrackHRSA-Net", base[ds]["test"], True))
        if ds in tta:  rows.append(("CrackHRSA-Net + TTA", tta[ds]["test"], True))
        for i, (name, m, ours) in enumerate(rows):
            lead = r"\multirow{%d}{*}{%s}" % (len(rows), DS_LABEL[ds]) if i == 0 else ""
            cells = " & ".join(b(m[k], ours and m[k] > d[k]) for k, _ in METRICS)
            out.append(f"{lead} & {name} & {cells} \\\\")
        if di != len(DATASETS)-1: out.append(r"\midrule")
    out.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

    out.append(r"""% ---- Table 2: threshold-free metrics ----
\begin{table}[!t]
\centering
\caption{Threshold-independent performance of the proposed method. These
metrics are computed directly from predicted probabilities and therefore do
not depend on any operating-point selection.}
\label{tab:auc}
\begin{tabular}{lrrr}
\toprule
Dataset & AUC-ROC (\%) & AUC-PR (\%) & Best F1 (\%) \\
\midrule""")
    src = tta or base
    for ds in DATASETS:
        if ds not in src: continue
        c = src[ds]["curves"]
        out.append(f"{DS_LABEL[ds]} & {c['auc_roc']:.2f} & {c['auc_pr']:.2f} "
                   f"& {c['best_f1']:.2f} \\\\")
    out.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

    st = load_state(); seeds = (42, 1337, 2024)
    names = [n for n in ABL_LABEL if any(f"abl_{n}_s{s}" in st for s in seeds)]
    if names:
        out.append(r"""% ---- Table 3: ablation ----
\begin{table}[!t]
\centering
\caption{Component ablation on DeepCrack. All variants share an identical
training budget and are averaged over three random seeds. $\Delta$ is measured
against the full model; values within one standard deviation are not
statistically meaningful.}
\label{tab:ablation}
\begin{tabular}{lrr}
\toprule
Configuration & Validation margin & $\Delta$ \\
\midrule""")
        vals = {}
        for n in names:
            v = [st.get(f"abl_{n}_s{s}", {}).get("best") for s in seeds]
            v = [x for x in v if x is not None]
            vals[n] = (float(np.mean(v)), float(np.std(v)))
        bm = vals.get("A1_full", (0, 0))[0]
        for n in names:
            m, s = vals[n]
            dl = "--" if n == "A1_full" else f"{m-bm:+.2f}"
            out.append(f"{ABL_LABEL[n]} & ${m:.2f} \\pm {s:.2f}$ & {dl} \\\\")
        out.append(r"""\bottomrule
\end{tabular}
\end{table}
""")

    out.append(r"""% ---- Table 4: computational cost ----
\begin{table}[!t]
\centering
\caption{Computational cost at the common $544\times384$ input resolution.}
\label{tab:complexity}
\begin{tabular}{lrr}
\toprule
Model & Parameters (M) & FLOPs (G) \\
\midrule
DCMA-Net & 9.23 & 66.10 \\
CrackHRSA-Net (ours) & 37.64 & 46.37 \\
\bottomrule
\end{tabular}
\end{table}
""")
    txt = "\n".join(out)
    (FIGS/"tables.tex").write_text(txt)
    print(txt)
    print(f"\nwritten to {FIGS/'tables.tex'}")


if __name__ == "__main__":
    set_style()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = dict(curves=fig_curves, comparison=fig_comparison, heatmap=fig_heatmap,
                qualitative=fig_qualitative, training=fig_training,
                ablation=fig_ablation, tables=latex_tables)
    for name, fn in jobs.items():
        if which not in ("all", name): continue
        try: fn()
        except SystemExit as e: print(f"  [{name}] skipped: {e}")
        except Exception as e: print(f"  [{name}] FAILED: {type(e).__name__}: {e}")
