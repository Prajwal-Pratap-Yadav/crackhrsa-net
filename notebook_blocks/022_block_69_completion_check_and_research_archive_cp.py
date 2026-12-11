%%phase3 status BLOCK 69
# ═══════ BLOCK 69 — COMPLETION CHECK AND RESEARCH ARCHIVE (CPU; seconds, or ~5-15 min when the archive is built) ═══════
# Every session: decides from the evidence on disk (queue state, every run's result files, the stage ledger, the table
# folders), never from variables of an earlier cell, whether Phase 3 is complete:
#   * every job of the registered plan is done (none open, none failed; deferred = outside the plan by amendment);
#   * every done run has its result files, non-empty and readable, with finite headline metrics;
#   * Blocks 63, 65 and 68 ran without failure on exactly the present results (stage ledger + evidence fingerprint)
#     and wrote new, readable tables with no empty / NaN value except the structural ones listed in STRUCTURAL below.
# Not complete because work is left -> it says exactly what is left (nothing is built; not a failure).
# Complete but any check fails -> "BLOCK 69 GATE: FAIL" with every problem (nothing is built).
# Complete and every check passes -> the research archive /kaggle/working/research_archive_<UTC time>.zip is written
# as <name>.partial, re-opened and verified (CRC of every member, sha256 of every member against the manifest, required
# members, metric rows), and only then renamed; a failure removes the partial file. It is built once per set of results
# (stage ledger): a later Run All only verifies it again.
import os, sys, io, re, csv, json, math, time, glob, shutil, zipfile, hashlib, platform, subprocess, traceback
import importlib, importlib.util
from pathlib import Path
BLOCK = "BLOCK 69"
W = Path("/kaggle/working"); PERSIST = W/"persist"; V3 = PERSIST/"v3"
ARCHIVE_CKPT_BUDGET_GB = 0.5      # fp16 C1 weights packed up to this size (final model first); every one listed with sha256
ARCHIVE_ARRAYS_BUDGET_GB = 1.0    # evaluation arrays (.npz) packed if they fit in this size; otherwise listed with sha256
                                  # (budgets keep the archive downloadable and /kaggle/working small; nothing is deleted)
MIN_FREE_AFTER_GB = 2.0           # free disk that must remain under /kaggle/working after the archive is written
DATASETS = ("deepcrack", "crack500", "cracktree", "crackmix")
# Empty cells that the tables have by construction (anything else empty or NaN is a failure):
#   P-tables: section-header rows (first cell starts with "—") have no numbers;
#   T10 / T10b: the CRACK500 full-photograph columns exist only for datasets that have full photographs.
STRUCTURAL = ("P*: rows whose first cell starts with '—' (section headers)",
              "T10*: columns containing 'photographs' for datasets other than crack500 / crackmix")
fails, notes = [], []


def sha256_file(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()


def missing(v):
    t = str(v).strip().lower()
    return t in ("", "nan", "inf", "-inf", "+inf", "none", "null")


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as f: rows = list(csv.reader(f))
    if not rows: raise ValueError("no header")
    w = len(rows[0])
    for i, r in enumerate(rows[1:], 2):
        if len(r) != w: raise ValueError(f"line {i} has {len(r)} fields, the header {w}")
    return rows[0], rows[1:]


def check_tables(tdir, pdir):
    """Problems of the Block 63 / 65 outputs (list of strings), and notes (empty tables)."""
    probs, tnotes = [], []
    req_t = ["T1_main_benchmark.csv", "T2_paired_differences.csv"]
    req_p = [f"P1_{c}_{d}.csv" for c in ("global", "perimage") for d in DATASETS] + \
            ["P2_f1_summary.csv", "P3_efficiency.csv", "P4_protocol_audit.csv", "P5_bridge_offsets.csv",
             "P6_reported_consistency.csv", "provenance.json"]
    for d, req in ((tdir, req_t), (pdir, req_p)):
        for f in req:
            if not (d/f).is_file() or (d/f).stat().st_size == 0: probs.append(f"{d.name}/{f} missing or empty")
    try:
        json.loads((pdir/"provenance.json").read_text())
    except Exception as e:
        probs.append(f"{pdir.name}/provenance.json unreadable ({type(e).__name__})")
    for d in (tdir, pdir):
        for f in sorted(d.glob("*.csv")):
            try:
                hdr, rows = read_csv(f)
            except Exception as e:
                probs.append(f"{d.parent.name}/{d.name}/{f.name}: unreadable CSV ({e})"); continue
            if not rows:
                (probs if f.name in req_t + req_p else tnotes).append(f"{d.parent.name}/{d.name}/{f.name}: no rows"); continue
            dcol = hdr.index("dataset") if "dataset" in hdr else None
            for i, r in enumerate(rows, 2):
                if f.name.startswith("P") and r and r[0].strip().startswith("—"): continue
                for j, v in enumerate(r):
                    if not missing(v): continue
                    if f.name.startswith("T10") and "photographs" in hdr[j] and dcol is not None \
                            and r[dcol] not in ("crack500", "crackmix"):
                        continue
                    probs.append(f"{d.parent.name}/{d.name}/{f.name} line {i}, column '{hdr[j]}': empty or not finite ({v!r})")
    return probs, tnotes


def v2_tag():
    try:
        fin = json.loads((V3/"prereg"/"V2_SELECTION_FINAL.json").read_text())
        return None if fin["winner"] == "v1" else fin["winner_runs"]["deepcrack"].split("__")[1]
    except Exception:
        return None


def final_metrics(ev):
    """One row per finished run, every value read from its result files (nothing computed but the column selection)."""
    st = json.loads((V3/"queue"/"state.json").read_text()); rows = []
    for jid in ev["done"]:
        s = st[jid]; rd = V3/"runs"/jid
        spec = json.loads(((V3/"queue"/"jobs"/f"{jid}.resolved.json") if (V3/"queue"/"jobs"/f"{jid}.resolved.json").exists()
                           else (V3/"queue"/"jobs"/f"{jid}.json")).read_text())
        r = dict(id=jid, group=s.get("group"), tag=jid.split("__")[1] if jid.count("__") >= 2 else "", model=spec.get("model"),
                 variant=json.dumps(spec.get("variant") or {}, sort_keys=True), dataset=spec.get("dataset"), seed=spec.get("seed"),
                 epochs_cap=spec.get("epochs"), lr=spec.get("lr"), bs=spec.get("bs"), accum=spec.get("accum"),
                 loss=spec.get("loss"), held=bool(s.get("held")), released=bool(s.get("released")))
        if (rd/"train_summary.json").exists():
            t = json.loads((rd/"train_summary.json").read_text())
            r.update(epochs_run=t.get("epochs_run"), train_hours=t.get("train_hours_total"),
                     best_val_f1=t["best"]["bestf1"]["value"], best_epoch=t["best"]["bestf1"].get("epoch"))
        if (rd/"eval"/"summary.json").exists():
            e = json.loads((rd/"eval"/"summary.json").read_text()); c = e["ckpts"]["C1"]; g = c["test"]["rules"]["T_R1"]["global_"]
            r.update(test_P=g["precision"], test_IoU=g["iou"], test_R=g["recall"], test_F1=g["f1"],
                     test_auc_pr=c["test"].get("auc_pr"), val_ods_grid_f1=c["val"]["ods_grid_f1"])
        if (rd/"val_eval.json").exists():
            v = json.loads((rd/"val_eval.json").read_text())
            r.update(valonly_ods_grid_f1=v["crops"]["ods_grid_f1"], valonly_auc_pr=v["crops"]["auc_pr"], target=v.get("target"))
        rows.append(r)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO(); w = csv.DictWriter(buf, cols, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    return buf.getvalue(), rows


def environment():
    """pip freeze, GPU, CUDA, hardware and a whitelist of environment variables (never secrets)."""
    out = {}
    r = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0: raise RuntimeError(f"pip freeze failed: {r.stderr[-300:]}")
    out["environment/pip_freeze.txt"] = r.stdout
    try:
        r = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=120)
        out["environment/nvidia_smi.txt"] = r.stdout or r.stderr
    except OSError:
        out["environment/nvidia_smi.txt"] = "nvidia-smi not available (CPU session)\n"
    import torch
    cpu = ""
    try:
        cpu = sorted({l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")})
    except Exception:
        pass
    av, tot = p3_ram_gb()
    du = shutil.disk_usage(W)
    sysinfo = dict(utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), session=P3_SESSION_ID, python=sys.version,
                   platform=platform.platform(), cpu_model=cpu, cpu_count=os.cpu_count(), ram_total_gb=round(tot, 2),
                   disk_working_total_gb=round(du.total / 2**30, 2), torch=torch.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                   gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   packages={m: getattr(importlib.import_module(m), "__version__", "?") for m in
                             ("numpy", "scipy", "timm", "albumentations", "cv2", "transformers", "huggingface_hub", "safetensors")
                             if importlib.util.find_spec(m)})
    out["environment/system.json"] = json.dumps(sysinfo, indent=1)
    keep = ("HF_HOME", "TORCH_HOME", "PYTHONHASHSEED", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "NCCL_P2P_DISABLE",
            "NCCL_IB_DISABLE", "TOKENIZERS_PARALLELISM", "PYTORCH_CUDA_ALLOC_CONF", "KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_DOCKER_IMAGE")
    envv = {k: os.environ[k] for k in keep if k in os.environ}
    assert not any(re.search(r"(^|_)(TOKEN|SECRET|KEY|PASS|PASSWORD|CREDENTIALS?)(_|$)", k) for k in envv), "secret-like name"
    out["environment/env_vars.json"] = json.dumps(envv, indent=1)
    return out


def data_description():
    """The registered split lists (persist/data/<dataset>.json, build_report.json) are packed as files; here the derived
    validation split (v3lib.splits: grouped, seed 42) and the split sizes are written out."""
    sys.path.insert(0, str(PERSIST/"scripts"))
    import v3lib as V; importlib.reload(V)
    d = {}
    for ds in DATASETS:
        sp = V.splits(ds)
        d[ds] = {k: dict(n=len(v), files=[Path(a).name for a, _ in v]) for k, v in sp.items()}
    return json.dumps(d, indent=1)


def plan_files(ev, stage):
    """(path, name in the archive, tier) of every file to pack; tier 0 = required, 1 = evaluation arrays, 2 = weights."""
    picks = []
    def add(p, arc, tier=0):
        if p.is_file(): picks.append((p, arc, tier))
    def tree(d, arc, pat="*", skip=()):
        if d.is_dir():
            for f in sorted(d.rglob(pat)):
                if f.is_file() and not f.name.endswith(skip) and ".partial" not in f.name and not f.name.endswith(".tmp"):
                    add(f, f"{arc}/{f.relative_to(d).as_posix()}")
    tree(V3/stage["tables"], stage["tables"]); tree(V3/stage["paper_tables"], stage["paper_tables"])
    add(W/stage["records"], f"records/{stage['records']}")
    for jid in sorted(ev["done"] + ev["deferred"]):
        rd = V3/"runs"/jid
        if not rd.is_dir(): continue
        for f in sorted(rd.rglob("*")):
            if not f.is_file() or f.name.endswith((".tmp", ".partial")) or "_tmp/" in f.as_posix(): continue
            if f.suffix in (".pt", ".pth"): continue                       # weights: tier 2 below
            add(f, f"results/runs/{jid}/{f.relative_to(rd).as_posix()}", 1 if f.suffix in (".npz", ".npy") else 0)
    tree(V3/"queue", "configs/queue", "*.json"); tree(V3/"prereg", "configs/prereg")
    for f in sorted(V3.glob("*.json")) + sorted(V3.glob("*.txt")): add(f, f"configs/v3/{f.name}")
    tree(PERSIST/"scripts", "configs/scripts", "*.py")
    tree(V3/"logs", "logs/v3"); tree(V3/"runall", "logs/runall")
    for f in sorted((PERSIST/"logs").glob("*.json")): add(f, f"logs/experiment_I/{f.name}")
    for f in sorted((PERSIST/"data").glob("*.json")): add(f, f"data/{f.name}")
    tree(V3/"recon", "data/recon", "*.json"); tree(V3/"external", "data/external", "*.json")
    tag = v2_tag()
    def prio(f):
        j = f.name.split("__C1")[0]; p = j.split("__")
        return (0 if p[0] == "main" and p[1] in (tag, "hrsa") else 1 if p[0] == "main" else 2,
                0 if j.endswith("s101") else 1, j)
    for f in sorted((V3/"weights").glob("*.pt"), key=prio): add(f, f"checkpoints/weights/{f.name}", 2)
    return picks


def select(picks):
    """Applies the size budgets and the free-disk limit. Returns (chosen, left_out with reasons)."""
    free = shutil.disk_usage(W).free
    req = [p for p in picks if p[2] == 0]; arr = [p for p in picks if p[2] == 1]; wts = [p for p in picks if p[2] == 2]
    size = lambda ps: sum(p[0].stat().st_size for p in ps)
    room = free - MIN_FREE_AFTER_GB * 2**30 - 64 * 2**20
    if size(req) > room:
        raise RuntimeError(f"not enough disk for the archive: {size(req) / 2**30:.2f} GB needed, "
                           f"{max(room, 0) / 2**30:.2f} GB usable (free {free / 2**30:.2f} GB)")
    chosen, out = list(req), []; room -= size(req)
    if arr and size(arr) <= min(room, ARCHIVE_ARRAYS_BUDGET_GB * 2**30):
        chosen += arr; room -= size(arr)
    else:
        out += [(p, f"evaluation arrays total {size(arr) / 2**30:.2f} GB > budget") for p in arr]
    used = 0
    for p in wts:
        b = p[0].stat().st_size
        if used + b <= min(room, ARCHIVE_CKPT_BUDGET_GB * 2**30): chosen.append(p); used += b
        else: out.append((p, "checkpoint size budget"))
    return chosen, out


def readme(stage, ev, members, left_out, tnotes, created):
    tops = {}
    for arc, b in members.items():
        k = arc.split("/")[0] if "/" in arc else "(top level)"; n, s = tops.get(k, (0, 0)); tops[k] = (n + 1, s + b)
    lines = [f"# CrackHRSA-Net Phase 3 — research archive", "",
             f"Created {created} by Block 69 of the Run-All notebook (session {P3_SESSION_ID}). Every file is a copy of a",
             "file written by the Phase-3 runs or blocks, or (marked GENERATED) was written now from those files;",
             "no number was typed in or estimated.", "",
             "## Completion evidence", "",
             f"- jobs finished: {len(ev['done'])}; open: {len(ev['open'])}; failed: {len(ev['failed'])}; "
             f"deferred by amendment (outside the registered plan; any files they left are packed, not counted): {len(ev['deferred'])}",
             f"- evidence fingerprint (sha256 over every job's status and result files): `{ev['fingerprint']}`",
             f"- final analysis: session {stage['session']}, tables `{stage['tables']}`, paper tables `{stage['paper_tables']}`, "
             f"records `{stage['records']}`",
             "- checks passed: result files present, non-empty, readable, finite headline metrics; Blocks 63/65/68 without "
             "failure on these results; tables readable with no empty / NaN value except the structural ones:",
             *[f"  - {s}" for s in STRUCTURAL], ""]
    if tnotes: lines += ["Tables that Blocks 63 / 65 wrote without rows (as written; not filled in here):", *[f"- {t}" for t in tnotes], ""]
    lines += ["## Contents", "", "| folder | files | MB |", "|---|---:|---:|",
              *[f"| {k} | {n} | {s / 2**20:.1f} |" for k, (n, s) in sorted(tops.items())], "",
              "- `results/final_metrics.csv` (GENERATED): one row per finished run, values copied from its result files "
              "(test P / IoU / R / F1 at rule T_R1 on checkpoint C1, global accumulation; best validation F1*; AUC-PR).",
              "- `results/runs/<id>/`: every run's `train_summary.json`, `eval/summary.json` or `val_eval.json`, training logs; "
              "`eval/*.npz` evaluation arrays when they fit the size budget.",
              f"- `{stage['tables']}/`: Block 63 tables T1-T21 (per-dataset results, paired bootstrap differences, ablations, "
              "efficiency, convergence, ...).",
              f"- `{stage['paper_tables']}/`: Block 65 publication tables; the comparison with the values reported in "
              "DCMA-Net's paper (benchmark paper) is in P1 (rows marked †) and P6 (reported-value consistency).",
              "- `records/`: the Block 68 records zip, unchanged.",
              "- `configs/`: queue state, every job spec (raw and resolved: hyperparameters, seed, pilot choice), the "
              "pre-registration and every amendment, the exact scripts; `configs/seeds.csv` (GENERATED).",
              "- `logs/`: session reports, worker logs, cache-repair log, stage ledger, automatic-retry record.",
              "- `data/`: the registered split lists, `data/splits_summary.json` (GENERATED: split sizes and file names, "
              "including the grouped validation split, seed 42), reconstruction / external-set indexes.",
              "- `environment/` (GENERATED in the archiving session): pip freeze, nvidia-smi, system and library versions, "
              "a whitelist of environment variables. Earlier sessions' versions are in their session reports.",
              "- `checkpoints/weights/`: fp16 C1 weights within the size budget; `checkpoints/checkpoints_manifest.csv` lists "
              "every kept weight file with its sha256, packed or not.",
              "- `VALIDATION.json`: what the completion check verified. `MANIFEST.sha256`: sha256 of every other file.", ""]
    if left_out:
        lines += [f"Not packed (size; listed with sha256 in `manifest_not_packed.csv`, still in persist/ on Kaggle): "
                  f"{len(left_out)} file(s), {sum(p[0].stat().st_size for p, _ in left_out) / 2**30:.2f} GB.", ""]
    lines += ["## How to reproduce", "",
              "1. Kaggle notebook, GPU T4 x2, Internet on, the four datasets attached; the scripts of `configs/scripts/` in "
              "`/kaggle/working/persist/scripts/`; library versions as in `environment/` (pinned: timm 1.0.11, "
              "albumentations 1.4.18).",
              "2. Each run: `python train_v3.py --spec <configs/queue/jobs/<id>.resolved.json>`, then "
              "`python eval_v3.py --spec <same>` (the queue, `queue_v3.py`, does exactly this per job).",
              "3. Tables: Blocks 63 and 65 of the Run-All notebook read the run folders and write new table versions.",
              "4. Seeds: `configs/seeds.csv`; augmentation draws are a pure function of (seed, epoch, sample index). Training "
              "uses cudnn.benchmark = True (registered setting), so GPU runs agree within the reported seed spread, not "
              "bit for bit.",
              "5. Integrity: `sha256sum -c MANIFEST.sha256` inside the unpacked folder.", ""]
    return "\n".join(lines)


def build(ev, stage, tnotes):
    created = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    final = W/f"research_archive_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.zip"
    if final.exists(): raise RuntimeError(f"{final.name} exists already (never overwritten)")
    part = final.with_name(final.name + ".partial")
    chosen, left_out = select(plan_files(ev, stage))
    fm_csv, fm_rows = final_metrics(ev)
    seeds = "id,group,dataset,seed\n" + "".join(f"{r['id']},{r['group']},{r['dataset']},{r['seed']}\n" for r in fm_rows)
    ckm = "file,bytes,sha256,packed\n"
    packed = {a for _, a, t in chosen if t == 2}
    for f in sorted((V3/"weights").glob("*.pt")):
        ckm += f"{f.name},{f.stat().st_size},{sha256_file(f)},{'yes' if f'checkpoints/weights/{f.name}' in packed else 'no'}\n"
    gen = {"results/final_metrics.csv": fm_csv, "configs/seeds.csv": seeds, "checkpoints/checkpoints_manifest.csv": ckm,
           "data/splits_summary.json": data_description(), **environment()}
    if left_out:
        gen["manifest_not_packed.csv"] = "path,bytes,sha256,reason\n" + "".join(
            f"{p[0]},{p[0].stat().st_size},{sha256_file(p[0])},{why}\n" for p, why in left_out)
    members = {}
    with zipfile.ZipFile(part, "w", allowZip64=True) as z:
        def put_bytes(arc, data):
            raw = data.encode() if isinstance(data, str) else data
            z.writestr(zipfile.ZipInfo(arc, time.gmtime()[:6]), raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            members[arc] = (len(raw), hashlib.sha256(raw).hexdigest())
        for arc, data in gen.items(): put_bytes(arc, data)
        for src, arc, tier in chosen:
            if arc in members: continue
            zi = zipfile.ZipInfo.from_file(src, arc)
            zi.compress_type = zipfile.ZIP_STORED if src.suffix in (".npz", ".pt", ".zip") else zipfile.ZIP_DEFLATED
            h, n = hashlib.sha256(), 0
            with open(src, "rb") as fi, z.open(zi, "w", force_zip64=True) as fo:
                for b in iter(lambda: fi.read(1 << 20), b""): h.update(b); fo.write(b); n += len(b)
            members[arc] = (n, h.hexdigest())
        validation = dict(created=created, session=P3_SESSION_ID, evidence=dict((k, ev[k]) for k in ("fingerprint", "n_files")),
                          counts=dict(done=len(ev["done"]), open=len(ev["open"]), failed=len(ev["failed"]),
                                      deferred=len(ev["deferred"])), deferred=ev["deferred"],
                          final_analysis={k: v for k, v in stage.items() if k != "history"}, structural_empty=STRUCTURAL,
                          tables_without_rows=tnotes, not_packed=len(left_out))
        put_bytes("VALIDATION.json", json.dumps(validation, indent=1))
        put_bytes("README.md", readme(stage, ev, {a: b for a, (b, _) in members.items()}, left_out, tnotes, created))
        man = "".join(f"{h}  {a}\n" for a, (_, h) in sorted(members.items()))
        z.writestr(zipfile.ZipInfo("MANIFEST.sha256", time.gmtime()[:6]), man, compress_type=zipfile.ZIP_DEFLATED)
    # ── verification of the written file, before it gets its final name ──
    with zipfile.ZipFile(part) as z:
        bad = z.testzip()
        if bad: raise RuntimeError(f"CRC error in {bad}")
        names = set(z.namelist())
        listed = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in z.read("MANIFEST.sha256").decode().splitlines()}
        if names - {"MANIFEST.sha256"} != set(listed): raise RuntimeError("manifest and archive members differ")
        for arc, hx in listed.items():
            h = hashlib.sha256()
            with z.open(arc) as f:
                for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
            if h.hexdigest() != hx: raise RuntimeError(f"sha256 mismatch for {arc}")
        need = ["README.md", "VALIDATION.json", "results/final_metrics.csv", "configs/seeds.csv", "environment/pip_freeze.txt",
                "environment/system.json", "data/splits_summary.json", f"{stage['tables']}/T1_main_benchmark.csv",
                f"{stage['paper_tables']}/P2_f1_summary.csv", f"records/{stage['records']}"]
        lost = [n for n in need if n not in names]
        if lost: raise RuntimeError(f"required members missing: {lost}")
        fm = list(csv.DictReader(io.StringIO(z.read("results/final_metrics.csv").decode())))
        if len(fm) != len(ev["done"]): raise RuntimeError(f"final_metrics.csv has {len(fm)} rows for {len(ev['done'])} runs")
        for r in fm:
            keys = [k for k in ("best_val_f1", "test_P", "test_IoU", "test_R", "test_F1", "valonly_ods_grid_f1") if r.get(k)]
            if not keys: raise RuntimeError(f"final_metrics.csv: no metric for {r['id']}")
            for k in keys:
                if missing(r[k]) or not math.isfinite(float(r[k])): raise RuntimeError(f"{r['id']}: {k} = {r[k]!r}")
    os.replace(part, final)
    fd = os.open(W, os.O_RDONLY); os.fsync(fd); os.close(fd)
    return final, sha256_file(final), len(members) + 1, left_out


try:
    for p in W.glob("research_archive_*.zip.partial"):            # left by an interrupted earlier attempt
        print(f"removing an incomplete archive left by an interrupted run: {p.name}"); p.unlink()
    ev = p3_evidence()
    stage = p3_final_stage()                     # settles a final analysis marked 'running' by the gate (ledger)
    if stage.get("status") == "failed" and stage.get("session") == P3_SESSION_ID:
        fails.append(f"final analysis of this session failed: {stage.get('why')}")
    ledger = p3_ledger_load()
    for p in ev["problems"]: fails.append(f"result files: {p}")
    left = []
    if ev["open"]: left.append(f"{len(ev['open'])} job(s) not finished: {', '.join(ev['open'][:10])}"
                               + (" ..." if len(ev["open"]) > 10 else ""))
    if ev["failed"]: left.append(f"{len(ev['failed'])} job(s) failed: {', '.join(ev['failed'])}")
    if not left and stage.get("status") != "done":
        left.append({None: "the final analysis (Blocks 63, 65, 68) has not run yet: it runs at the next Run All with "
                           ">= 1 h left", "failed": f"the final analysis failed ({stage.get('why')}): it runs again at the next "
                           "Run All", "interrupted": "the final analysis did not finish: it runs again at the next Run All"}
                    .get(stage.get("status"), f"final analysis status {stage.get('status')!r}"))
    elif not left and stage.get("fingerprint") != ev["fingerprint"]:
        left.append(f"results changed after the final analysis of session {stage.get('session')}: it runs again")
    arch = ledger["stages"].get("research_archive") or {}
    if left or fails:
        print("RESEARCH ARCHIVE: not built — Phase 3 is not complete:" if left else "RESEARCH ARCHIVE: not built:")
        for l in left: print(f"  - {l}")
    else:
        tdir, pdir = V3/stage["tables"], V3/stage["paper_tables"]
        probs, tnotes = check_tables(tdir, pdir)
        if not (W/stage["records"]).is_file(): probs.append(f"{stage['records']} missing from /kaggle/working")
        fails += [f"tables: {p}" for p in probs]
        if not fails:
            ap = W/arch.get("file", "-")
            if arch.get("status") == "done" and arch.get("fingerprint") == ev["fingerprint"] and \
                    arch.get("tables") == stage["tables"] and ap.is_file() and sha256_file(ap) == arch.get("sha256"):
                print(f"RESEARCH ARCHIVE: {ap} — already built for exactly these results; sha256 verified again "
                      f"({arch['sha256']})")
            else:
                if arch.get("status") == "done":
                    print(f"note: the earlier archive {arch.get('file')} is "
                          + ("missing or changed" if arch.get("fingerprint") == ev["fingerprint"] else "for earlier results")
                          + " -> a new one is built (the earlier file is not touched)")
                t0 = time.time(); p3_archive_reports()          # every session report so far goes into the archive
                path, zsha, nmem, left_out = build(ev, stage, tnotes)
                rec = dict(status="done", file=path.name, sha256=zsha, bytes=path.stat().st_size, members=nmem,
                           fingerprint=ev["fingerprint"], tables=stage["tables"], paper_tables=stage["paper_tables"],
                           records=stage["records"], session=P3_SESSION_ID, created=time.time(), not_packed=len(left_out))
                p3_ledger_update(lambda d: d["stages"].__setitem__("research_archive", rec))
                print(f"RESEARCH ARCHIVE: {path}\n  {path.stat().st_size / 2**20:.1f} MB, {nmem} files, sha256 {zsha}\n"
                      f"  verified: CRC of every member, sha256 of every member against MANIFEST.sha256, required members, "
                      f"one finite metric row per finished run ({time.time() - t0:.0f} s)")
                if left_out: print(f"  {len(left_out)} large file(s) not packed (size budget; listed with sha256 in "
                                   f"manifest_not_packed.csv)")
                print("  -> download it from the Output panel (/kaggle/working) together with the session report")
except Exception as e:
    traceback.print_exc()
    fails.append(f"{type(e).__name__}: {e}")
    for p in W.glob("research_archive_*.zip.partial"): p.unlink()             # never leave a partial archive
print()
for f in fails: print(f"  FAIL  {f}")
print(f"{BLOCK} GATE: {'FAIL' if fails else 'PASS'}")
