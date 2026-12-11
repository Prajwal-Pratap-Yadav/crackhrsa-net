# ═══════════════════════ BLOCK 56 — plan_v3.py (run matrix and analysis plan; amendment-2 version) ═══════════════════════
"""Single source of truth for Phase 3: which runs exist, in which order they are trained, and how they are analysed.
Block 59 hashed the registered version into PREREG.json; Block 59C records amendment 1 (core plan, shorter schedule);
Block 59D records amendment 2 (repeats of the runs that reached their epoch cap; screening of an improved model on
validation data only, with the selection rule V2_RULE fixed before any candidate is trained)."""
import os, sys, json, itertools
sys.path.insert(0, "/kaggle/working/persist/scripts")
import crack_arch as CA

DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")
SEEDS = (101, 202, 303, 404, 505)
# Training schedule, identical for EVERY model: linear warm-up (5 epochs), cosine decay over the epoch cap, early
# stopping when the primary validation criterion (C1: best F1 over thresholds, better of raw / EMA) has not improved
# by more than MIN_DELTA (F1 points) for `patience` epochs.
# Pre-registered: Experiment I's caps / patiences (EXPI_SCHEDULE). Amendment 1 (Block 59C, recorded in
# prereg/AMENDMENT_01.json): compute-limited schedule below, chosen from Experiment I's best epochs (213, 33, 217, 58),
# the CrackTree ablation (early stops at epochs 187-245 with patience 70) and the learning-rate pilots (best epochs
# 100-147 of 150 on DeepCrack for every model).
EXPI_SCHEDULE = {ds: dict(max_epochs=int(CA.DATASET_CFG[ds]["max_epochs"]), patience=int(CA.DATASET_CFG[ds]["patience"]))
                 for ds in DATASETS}                                                # 600/120, 450/90, 500/110, 400/90
SCHEDULE = {"deepcrack": dict(max_epochs=250, patience=50), "crack500": dict(max_epochs=150, patience=30),
            "cracktree": dict(max_epochs=250, patience=50), "crackmix": dict(max_epochs=120, patience=30)}
MIN_DELTA = 0.05                                    # F1 points; below the resolution of a 60-460-crop validation set
EPOCHS = {ds: SCHEDULE[ds]["max_epochs"] for ds in DATASETS}                        # caps (kept for older code paths)
PILOT_DS, PILOT_SEED, PILOT_EPOCHS, PILOT_PATIENCE = "deepcrack", 101, 150, 40      # = Exp. I's DeepCrack ablation budget
PILOT_MIN_DELTA = 0.005                             # pilots as registered (all trained before amendment 1)
# Prior for compute estimates only: expected fraction of the cap at which runs stop. Block 62 replaces it by the
# measured fractions as runs finish.
STOP_FRAC_PRIOR = {"deepcrack": 0.8, "crack500": 0.6, "cracktree": 0.8, "crackmix": 0.75}
EFF_BATCH = 24                                                                    # = Experiment I (4 x 3 x 2 GPUs)
BASE = dict(warmup=5, save_every_s=600, lmod=None, scale=1.0)        # resume snapshot at most every 10 min

# Every model: the same data, crops, splits, augmentation stream, schedule, budget, EMA, checkpoint criteria and
# evaluation. Model-specific: the optimiser recipe of its family and its own loss; the learning rate (and, for
# DCMA-Net, the unstated slicing variant) is chosen per model by the same 3-point validation pilot.
LR3 = [1e-4, 2e-4, 4e-4]
# DCMA-Net's stage widths are not stated. Two readings are piloted (with both slicing modes): the doubling default
# (16,32,64,128,128) and (32,32,64,128,128), whose channel-stacked form ("stacked on the channel") matches its Table 6
# within 0.1 % on parameter size (35.74 vs 35.70 MiB) and 1.8 % on MACs (64.90 vs 66.10 G); see Block 57.
DCMA_CAL_WIDTHS = (32, 32, 64, 128, 128)
MODELS = {
    "hrsa":      dict(model="hrsa", variant={}, loss="tpcl", tversky=[0.5, 0.5], opt="adamw", wd=0.05, enc_mult=0.25,
                      pretrained=True, grid=dict(lr=LR3)),
    "unet":      dict(model="unet", variant={}, loss="bcedice", opt="adamw", wd=0.05, enc_mult=0.25, pretrained=True,
                      grid=dict(lr=LR3)),
    "segformer": dict(model="segformer", variant={}, loss="bcedice", opt="adamw", wd=0.05, enc_mult=0.25, pretrained=True,
                      grid=dict(lr=LR3)),
    "deeplab":   dict(model="deeplab", variant={}, loss="bcedice", opt="adamw", wd=0.05, enc_mult=0.25, pretrained=True,
                      grid=dict(lr=LR3)),
    "dcma":      dict(model="dcma", variant=None, loss="bcedice", opt="adam", wd=0.0, enc_mult=1.0, pretrained=False,
                      grid=dict(lr=[1e-4, 3e-4, 1e-3], variant=[{"slice_mode": "chan", "widths": list(DCMA_CAL_WIDTHS)},
                                                                {"slice_mode": "tile", "widths": list(DCMA_CAL_WIDTHS)},
                                                                {"slice_mode": "tile"}, {"slice_mode": "chan"}])),
    # bridge baselines: the same architectures appear in DCMA-Net's tables, so their re-trained values measure the
    # offset between that paper's (unstated) protocol and ours. From scratch, Adam + BCE + Dice as DCMA-Net.
    "deepcrack": dict(model="deepcrack", variant={}, loss="bcedice_ds", opt="adam", wd=0.0, enc_mult=1.0, pretrained=False,
                      grid=dict(lr=[1e-4, 3e-4, 1e-3])),
    "unet0":     dict(model="unet0", variant={}, loss="bcedice", opt="adam", wd=0.0, enc_mult=1.0, pretrained=False,
                      grid=dict(lr=[1e-4, 3e-4, 1e-3])),
}
TIER_B_MODELS = ("unet0",)                     # plain U-Net bridge: ~3x the cost of the others -> strengthening tier
DEFAULT_BS = {"hrsa": 4, "unet": 8, "segformer": 8, "deeplab": 8, "dcma": 8, "deepcrack": 8, "unet0": 4}   # -> Block 57
MIN_TRAIN_BS = {"dcma": 2}   # = models_v3.DCMANet.min_train_bs: BatchNorm after global pooling (ASPP image pool)
# Experiment I's CrackTree configuration, read from the audited crack_arch.py (item 6: "its real s = 2 configuration")
_ct = CA.DATASET_CFG["cracktree"]
EXPI_CT = dict(tversky=[_ct["tv_alpha"], _ct["tv_beta"]], loss_cfg=dict(CA.LOSS_OVERRIDE["cracktree"]),
               scale=float(CA.DATASET_SCALE["cracktree"]))

ALL_EXTRAS = ["photos", "cross", "external", "robust"]


def _bs(key, scale, bs_plan):
    b = int((bs_plan or {}).get(f"{key}@{scale:g}", DEFAULT_BS[key] if scale == 1.0 else max(1, DEFAULT_BS[key] // 4)))
    b = max(b, MIN_TRAIN_BS.get(key, 1))
    while EFF_BATCH % b: b -= 1
    return b, EFF_BATCH // b


def make_spec(group, key, ds, seed, bs_plan=None, variant=None, tag="", eval_=None, keep="C1", **over):
    m = dict(MODELS[key]); m.pop("grid")
    spec = dict(BASE, **m, group=group, dataset=ds, seed=int(seed), epochs=SCHEDULE[ds]["max_epochs"],
                patience=SCHEDULE[ds]["patience"], min_delta=MIN_DELTA)
    if variant is not None: spec["variant"] = variant
    spec.update(over)
    bs, acc = _bs(key, float(spec["scale"]), bs_plan); spec.update(bs=bs, accum=acc)
    spec["pilot_key"] = key; spec.pop("lr", None)
    if key == "dcma" and variant is None: spec["variant"] = None          # filled in by the pilot
    spec["eval"] = dict(eval_ or dict(extras=[], ckpts=["C1", "C2", "C3"]), bs=8 if float(spec["scale"]) == 1.0 else 4)
    spec["keep"] = keep
    spec["id"] = f"{group}__{key}{tag}__{ds}__s{seed}"
    return spec


def pilot_specs(bs_plan=None):
    out = []
    for key, m in MODELS.items():
        names = list(m["grid"]); combos = list(itertools.product(*[m["grid"][k] for k in names]))
        for c in combos:
            d = dict(zip(names, c))
            tag = "_".join(f"{k}{(v if k != 'variant' else v['slice_mode'] + ('-cal' if v.get('widths') else ''))}"
                           for k, v in d.items())
            s = make_spec("pilot", key, PILOT_DS, PILOT_SEED, bs_plan, variant=d.get("variant"), keep="none")
            s.pop("pilot_key"); s.update(d); s.update(epochs=PILOT_EPOCHS, patience=PILOT_PATIENCE, min_delta=PILOT_MIN_DELTA)
            s.update(pilot_of=key, pilot_overrides=names, eval=dict(extras=[], ckpts=[], bs=8))
            s["id"] = f"pilot__{key}__{tag}"
            out.append(s)
    return out


def matrix(bs_plan=None):
    """[(priority, tier, spec)] in training order. Tier A = needed for the submission; Tier B = strengthening."""
    J = []
    add = lambda pr, tier, s: J.append((pr, tier, s))
    for s in pilot_specs(bs_plan): add(*((6, "B") if s["pilot_of"] in TIER_B_MODELS else (0, "A")), s)
    full = dict(extras=ALL_EXTRAS, ckpts=["C1", "C2", "C3"])
    ext = dict(extras=["cross", "external"], ckpts=["C1", "C2", "C3"])
    none = dict(extras=[], ckpts=["C1", "C2", "C3"])
    for seed in SEEDS:                                                    # main controlled benchmark (items 1-3, 6)
        for key in ("hrsa", "dcma", "unet", "segformer", "deeplab", "deepcrack"):
            pr, tier = (1, "A") if seed == 101 else (2, "A") if seed in (202, 303) else \
                       (4, "A") if key in ("hrsa", "dcma") else (6, "B")
            for ds in DATASETS:
                ev = dict(full, measure_photos=(seed == 101))
                add(pr, tier, make_spec("main", key, ds, seed, bs_plan, eval_=ev))
        if seed in (101, 202, 303):                                       # plain U-Net bridge (DeepCrack, CRACK500)
            for ds in ("deepcrack", "crack500"):
                add(6, "B", make_spec("main", "unet0", ds, seed, bs_plan, eval_=dict(ext, measure_photos=False)))
    for seed in SEEDS:                                                    # Experiment I's CrackTree configuration, s = 2
        add(3 if seed in (101, 202, 303) else 4, "A",
            make_spec("s2", "hrsa", "cracktree", seed, bs_plan, eval_=dict(full, measure_photos=(seed == 101)), **EXPI_CT))
    for seed in SEEDS:                                                    # component ablations (CrackMix and seeds 404/505: tier B)
        for ds in DATASETS:
            pr, tier = (3, "A") if seed in (101, 202, 303) and ds != "crackmix" else (7, "B")
            add(pr, tier, make_spec("nohr", "hrsa", ds, seed, bs_plan, variant=dict(hr=False), tag="-nohr", eval_=ext,
                                    keep="C1_s101"))
            add(pr, tier, make_spec("bcedice", "hrsa", ds, seed, bs_plan, tag="-bcedice", eval_=ext, keep="C1_s101",
                                    loss="bcedice"))
            add(pr, tier, make_spec("noasa", "hrsa", ds, seed, bs_plan, variant=dict(asa=False), tag="-noasa", eval_=ext,
                                    keep="C1_s101"))
    for seed in SEEDS[:3]:                                                # stroke-width test by annotation thinning/thickening
        for lm in ("thin", "thick"):
            for v, tag in (({}, ""), (dict(hr=False), "-nohr")):
                add(3, "A", make_spec("width", "hrsa", "deepcrack", seed, bs_plan, variant=v, tag=f"{tag}-{lm}",
                                      eval_=none, keep="C1_s101", lmod=lm))
    for seed in SEEDS[:3]:                                                # decoder components
        for v, tag in ((dict(gate=False), "-nogate"), (dict(up="bilinear"), "-bilinear"), (dict(neck="conv"), "-convneck")):
            for ds in DATASETS:
                pr, tier = (5, "A") if ds in ("deepcrack", "crack500") else (7, "B")
                add(pr, tier, make_spec("decoder", "hrsa", ds, seed, bs_plan, variant=v, tag=tag, eval_=none, keep="C1_s101"))
    for seed in SEEDS[:3]:                                                # Tier B: transfer of the path to a generic decoder,
        for ds in DATASETS:                                               # and the scale effect for other models
            add(7, "B", make_spec("unethr", "unet", ds, seed, bs_plan, variant=dict(hr=True), tag="-hr", eval_=ext,
                                  keep="C1_s101"))
        for key in ("hrsa", "unet", "dcma"):
            add(7, "B", make_spec("s2agn", key, "cracktree", seed, bs_plan, eval_=ext, keep="C1_s101", scale=2.0))
    ids = [s["id"] for _, _, s in J]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    if os.environ.get("V3_SMOKE"):                                        # local smoke tests only (never set on Kaggle)
        import re; sm = json.loads(os.environ["V3_SMOKE"])
        J = [(pr, t, dict(s, epochs=int(sm["epochs"]), patience=int(sm.get("patience", s.get("patience", 0))),
                          min_delta=float(sm.get("min_delta", s.get("min_delta", MIN_DELTA))), pretrained=False))
             for pr, t, s in J if re.search(sm["keep"], s["id"])]
    return J


# ── amendment 1: the compute-limited core (Block 59C) ───────────────────────────────────────────
CORE_MODELS = ("hrsa", "dcma", "unet", "deepcrack")      # ours, the reference method, the same-encoder generic
GENERIC_MODELS = ("segformer", "deeplab")                # baseline and the crack-specific bridge model; optional:
                                                         # the two generic models with the lowest pilot scores


def core_plan(J, include_generic=False, extra_seeds=()):
    """{job id: priority} kept by amendment 1; every other job of the matrix is deferred (kept, not run).
    Seed 101 of every kept model on DeepCrack, CRACK500 and CrackTree first, then CrackMix; optional extra seeds
    (CrackHRSA-Net and DCMA-Net only) after that."""
    models = CORE_MODELS + (GENERIC_MODELS if include_generic else ())
    out = {}
    for _, _, s in J:
        if s["group"] == "pilot":
            if s["pilot_of"] in models: out[s["id"]] = 0
        elif s["group"] == "main":
            key, seed, cm = s.get("pilot_key", s["model"]), int(s["seed"]), s["dataset"] == "crackmix"
            if key in models and seed == 101: out[s["id"]] = 2 if cm else 1
            elif key in ("hrsa", "dcma") and seed in tuple(extra_seeds): out[s["id"]] = 4 if cm else 3
    return out


# ── pre-registered analysis plan ───────────────────────────────────────────────────────────────
BASELINES = ("dcma", "unet", "segformer", "deeplab", "deepcrack")       # unet0 (Tier B) is reported, not tested
PRIMARY = dict(metric="f1", convention="global", rule="T_R1", ckpt="C1", group="main",
               contrasts=[("hrsa", b) for b in BASELINES], datasets=list(DATASETS), correction="holm",
               test="two-sided hierarchical bootstrap (source photographs shared across models, seeds resampled "
                    "within model), B = 10000", tost_margin=0.5)
ARCH_ONLY = dict(metric="f1", convention="global", rule="T_R1", ckpt="C1", correction="holm",
                 contrasts=[("hrsa-bcedice", b) for b in BASELINES], datasets=["deepcrack", "crack500", "cracktree"],
                 note="loss held equal: CrackHRSA-Net trained with the baselines' BCE + Dice (group bcedice) vs. each "
                      "baseline; separates the architecture effect from the loss effect")
SECONDARY = [dict(metric=m, convention=c, rule=r, ckpt="C1") for m in ("f1", "iou", "precision", "recall")
             for c in ("global", "per_image") for r in ("T_R1", "DEF", "ORIG") if not (m == "f1" and c == "global" and r == "T_R1")]
HYPOTHESES = {
    "H1": "Under the controlled protocol (C1, T_R1, global F1) CrackHRSA-Net exceeds each baseline on each dataset.",
    "H2": "The competitor-referenced rule (ORIG) and checkpoint (C3) raise the win tally against DCMA-Net's published "
          "values for every model, not only for CrackHRSA-Net.",
    "H3": "The full-resolution path helps more when annotated strokes are thin: its F1 gain is larger on CrackTree "
          "and on thinned DeepCrack labels than on native or thickened labels.",
    "H4": "The win tally against published values changes across test-window reconstructions with identical counts.",
    "H5": "Rankings on an external dataset never used in development (CFD) agree with the in-domain rankings.",
    "H6": "With the loss held equal (BCE + Dice for every model), CrackHRSA-Net still exceeds each baseline on DeepCrack, "
          "CRACK500 and CrackTree, i.e. the advantage is not only due to the TPCL loss.",
}
B_BOOT = 10000
CONVERGENCE = dict(signal="validation best F1 (better of raw / EMA) per epoch (criterion C1)",
                   rule="early stopping: stop when C1 has not improved by more than MIN_DELTA for `patience` epochs "
                        "(every model alike; amendment 1 schedule); the C1 checkpoint is the best epoch",
                   schedule=SCHEDULE, min_delta=MIN_DELTA, pilot=dict(epochs=PILOT_EPOCHS, patience=PILOT_PATIENCE),
                   action="runs that reach the cap without early stopping are flagged (T14); if more than a quarter of "
                          "the runs of a model x dataset reach the cap, those runs are repeated with a 1.5x cap (same "
                          "seeds, same everything else) as a recorded amendment, and both are reported")


# ── amendment 2 (Block 59D) ─────────────────────────────────────────────────────────────────────
# Track 1, fairness: the registered convergence rule (CONVERGENCE["action"]). With one seed per model and dataset, a
# run that reached its cap is "more than a quarter of the runs", so each such run is repeated with a 1.5x cap.
CAP_REPEAT_FACTOR = 1.5


def cap_repeat_spec(resolved):
    """Repeat of a main run that reached its epoch cap: the identical resolved spec (seed, learning rate, variant,
    patience, min_delta, warm-up, evaluation) with the cap x 1.5 (the cosine schedule spans the new cap)."""
    s = json.loads(json.dumps(resolved)); s.pop("pilot_key", None)
    s.update(group="cap15", epochs=int(round(CAP_REPEAT_FACTOR * int(resolved["epochs"]))), repeat_of=resolved["id"])
    s["id"] = "cap15__" + resolved["id"].split("__", 1)[1]
    return s


# Track 2, improved model (v2): three single-factor candidates, each aimed at one weakness measured in Experiment III,
# trained with seed 101 on DeepCrack, CRACK500 and CrackTree under the same schedule as v1 (CrackMix, their union, only
# in the confirmation). Their test evaluation is held: the choice uses validation data only (V2_RULE, fixed here).
V2_DATASETS = ("deepcrack", "crack500", "cracktree")
V2_SEED = 101
BG_RATIO = 0.25        # B: crack-free windows per epoch = 25 % of the training crops (drawn from the pool each epoch)
BG_MIN_FRAC = 0.05     # B is trained only where the pool holds >= 5 % of the training crops; elsewhere it equals v1
V2_HR_CH = 48          # C: full-resolution path 32 -> 48 channels (64.5 GMACs vs 46.0; DCMA-Net reading 77.4)
V2_CANDIDATES = {
    "A": dict(tag="-bcedice", over=dict(loss="bcedice"),
              what="BCE + Dice (the baselines' loss) instead of TPCL; tests whether TPCL causes the low AUC-PR (= H6)"),
    "B": dict(tag="-bg25", over=dict(bg=dict(source="grid_crackfree", ratio=BG_RATIO)),
              what="adds crack-free windows of the training photographs (25 % per epoch); aims at the false positives "
                   "on whole photographs, which the crack-only crops never show"),
    "C": dict(tag="-hr48", variant=dict(hr_ch=V2_HR_CH),
              what="widens the full-resolution path from 32 to 48 channels; aims at thin cracks (CrackTree)"),
}
V2_EVAL = dict(extras=ALL_EXTRAS, ckpts=["C1", "C2", "C3"], measure_photos=True)   # as main seed 101, once released


def v2_specs(bs_plan, b_datasets):
    """Candidate jobs (group v2): CrackHRSA-Net with one change each; learning rate from CrackHRSA-Net's pilot."""
    out = []
    for c, d in V2_CANDIDATES.items():
        for ds in V2_DATASETS:
            if c == "B" and ds not in b_datasets: continue
            s = make_spec("v2", "hrsa", ds, V2_SEED, bs_plan, variant=d.get("variant"), tag=d["tag"], eval_=V2_EVAL,
                          keep="C1", **d.get("over", {}))
            s["candidate"] = c; out.append(s)
    if os.environ.get("V3_SMOKE"):                                        # local smoke tests only (never set on Kaggle)
        sm = json.loads(os.environ["V3_SMOKE"])
        out = [dict(s, epochs=int(sm["epochs"]), patience=int(sm.get("patience", s["patience"])),
                    min_delta=float(sm.get("min_delta", s["min_delta"])), pretrained=False) for s in out]
    return out


def v2val_spec(target):
    """Validation-only evaluation job of one finished run (no training; started when the run is done)."""
    tag = target["id"].split("__")[1]
    return dict(id=f"v2val__{tag}__{target['dataset']}__s{target['seed']}", group="v2val", model=target["model"],
                dataset=target["dataset"], seed=int(target["seed"]), epochs=0, scale=float(target.get("scale", 1.0)),
                target=target["id"], after=target["id"], eval=dict(bs=8))


V2_RULE = dict(
    datasets=list(V2_DATASETS),
    metrics="validation data only, kept C1 weights of every run (v1 = main CrackHRSA-Net seed 101): F1* = best F1 of the "
            "66 thresholds on the validation crops (global, r = 0; the T_R1 cell), AUC-PR on the validation crops, and "
            "on CRACK500 the F1 on the validation source photographs (stitched) at that T_R1 cell; values rounded to 2 "
            "decimals before comparison",
    non_inferiority=0.5, gain_f1=0.25, keep_f1=-0.25, gain_aucpr=1.0, gain_photo=3.0, tie=0.10,
    text="A candidate QUALIFIES if (i) its F1* is at least v1's - 0.5 on every dataset and (ii) its mean F1* gain over "
         "the three datasets is >= +0.25, or that mean gain is >= -0.25 and either its mean AUC-PR gain is >= +1.0 or its "
         "CRACK500 validation-photograph F1 gain is >= +3.0. The WINNER is the qualifying candidate with the largest "
         "mean F1* gain; candidates within 0.10 of it are decided by the larger mean AUC-PR gain. No qualifying "
         "candidate: v1 stays the model. Two or more qualifying candidates: their combination (all qualifying changes) "
         "is screened next in the same way, and the rule is applied once more to the qualifying candidates and the "
         "combination. B is not trained where it equals v1 (no crack-free windows: DeepCrack; pool < 5 % of the "
         "training crops): there it carries v1's values. The winner is then confirmed on the test sets with new seeds, "
         "against re-trained baselines with the same seeds.")


def v2_select(M):
    """M = {"v1" | candidate: {dataset: dict(f1=, aucpr=, photo_f1=)}} (validation values). Pure function of M and
    V2_RULE -> decision dict."""
    R = V2_RULE; r2 = lambda v: None if v is None else round(float(v), 2); v1 = M["v1"]; rows = {}
    for c in [k for k in M if k != "v1"]:
        m = M[c]
        dF = {d: round(r2(m[d]["f1"]) - r2(v1[d]["f1"]), 2) for d in R["datasets"]}
        dA = {d: round(r2(m[d]["aucpr"]) - r2(v1[d]["aucpr"]), 2) for d in R["datasets"]}
        mF = round(sum(dF.values()) / len(dF), 2); mA = round(sum(dA.values()) / len(dA), 2)
        ph, ph1 = r2(m["crack500"].get("photo_f1")), r2(v1["crack500"].get("photo_f1"))
        dP = round(ph - ph1, 2) if (ph is not None and ph1 is not None) else None
        ni = all(v >= -R["non_inferiority"] for v in dF.values())
        routes = (["F1*"] if mF >= R["gain_f1"] else []) + \
                 (["AUC-PR"] if mF >= R["keep_f1"] and mA >= R["gain_aucpr"] else []) + \
                 (["photographs"] if mF >= R["keep_f1"] and dP is not None and dP >= R["gain_photo"] else [])
        rows[c] = dict(dF=dF, dA=dA, mean_dF=mF, mean_dA=mA, d_photo=dP, non_inferior=ni, routes=routes,
                       qualifies=bool(ni and routes))
    q = [c for c in rows if rows[c]["qualifies"]]
    if not q:
        win = "v1"
    else:
        best = max(rows[c]["mean_dF"] for c in q)
        near = [c for c in q if rows[c]["mean_dF"] >= round(best - R["tie"], 2)]
        win = max(near, key=lambda c: (rows[c]["mean_dA"], rows[c]["mean_dF"]))   # first in A, B, C order on a full tie
    return dict(rows=rows, qualifying=q, winner=win, combination_next=len(q) >= 2)
