%%phase3 setup BLOCK 00
# ═══════ BLOCK 00 — STORAGE CLEAN-UP (CPU, ~1-2 min; at the start of a session, before Block 61) ═══════
# Frees space in /kaggle/working without touching any result, model, dataset or script.
#   Always removed: __pycache__ and .ipynb_checkpoints folders; stale *.tmp / *.partial files (older than 1 h);
#                   Phase-3 resume snapshots of jobs that are already finished (status "done").
#   Optional, irreversible: Experiment II ablation checkpoints persist/checkpoints/abl_* and ablct_* (all their numbers
#                   are already stored in persist/v2/r1/ablation/; only needed to re-release those ablation models).
#                   DELETE_ABLATION_CHECKPOINTS = "auto": removed only when the free space is below what this session
#                   needs (the workers' 3-GB floor + 0.9 GB per job snapshot still to start + 0.8 GB), or later by
#                   Block 61 when the free space falls below 3.5 GB during training. True: removed now. False: never.
#                   Before removal every file is listed with bytes and sha256 in persist/v3/logs/removed_checkpoints.jsonl.
#   Never touched: Experiment I checkpoints, persist/data, scripts, logs, every .json / .csv / .npz result, Phase-3
#                   weights, held checkpoints of the validation-only runs (v3/held), queue, pre-registration,
#                   labelling package, model caches, /kaggle/input.
# Prints what uses the space before and after. Every deletion is listed in persist/cleanup_log.jsonl.
import os, re, json, time, shutil
from pathlib import Path
ROOT, PERSIST = Path("/kaggle/working"), Path("/kaggle/working/persist")
DELETE_ABLATION_CHECKPOINTS = "auto"    # "auto" / True / False, see above
DRY_RUN = False                         # True: only show what would be removed
GB = 2**30


def size_of(p):
    try:
        if p.is_symlink() or not p.is_dir(): return p.lstat().st_size
    except OSError:
        return 0
    tot = 0
    for dp, dn, fn in os.walk(p, followlinks=False):
        for f in fn:
            try: tot += os.lstat(os.path.join(dp, f)).st_size
            except OSError: pass
    return tot


def show(title, paths, n=12):
    rows = sorted(((size_of(p), p) for p in paths), key=lambda x: -x[0])[:n]
    print(title)
    for s, p in rows: print(f"  {s / GB:7.2f} GB  {p.relative_to(ROOT) if str(p).startswith(str(ROOT)) else p}")


def inside(p, base):
    try: p.resolve().relative_to(base.resolve()); return True
    except ValueError: return False


ABL_RE = re.compile(r"(abl|ablct)_[A-Z]\d+_[A-Za-z0-9_]+_s\d+")


def free_exp2_checkpoints(reason):
    """Removes the Experiment II ablation checkpoint folders if their results are stored; returns (folders, bytes).
    Each file is recorded (path, bytes, sha256) in persist/v3/logs/removed_checkpoints.jsonl before its folder goes."""
    import hashlib
    ck, summ = PERSIST/"checkpoints", PERSIST/"v2"/"r1"/"ablation"/"summary.json"
    if not summ.exists():
        print("  ablation results (persist/v2/r1/ablation/summary.json) not found -> ablation checkpoints kept"); return 0, 0
    dirs = [d for d in sorted(ck.iterdir()) if d.is_dir() and not d.is_symlink() and ABL_RE.fullmatch(d.name)] \
        if ck.is_dir() else []
    rec = PERSIST/"v3"/"logs"/"removed_checkpoints.jsonl"; rec.parent.mkdir(parents=True, exist_ok=True)
    freed, n_dirs = 0, 0
    for d in dirs:
        files = []
        for p in sorted(d.rglob("*")):
            if p.is_file() and not p.is_symlink():
                h = hashlib.sha256()
                with open(p, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
                files.append(dict(file=str(p.relative_to(PERSIST)), bytes=p.stat().st_size, sha256=h.hexdigest()))
        n = sum(x["bytes"] for x in files)
        with open(rec, "a") as fh:
            fh.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), reason=reason,
                                     folder=str(d.relative_to(PERSIST)), files=files)) + "\n")
        shutil.rmtree(d); freed += n; n_dirs += 1
        with open(PERSIST/"cleanup_log.jsonl", "a") as fh:
            fh.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), removed=[dict(
                path=str(d), why=f"Experiment II ablation checkpoint ({reason})", bytes=n)])) + "\n")
    return n_dirs, freed


fails, warns, plan = [], [], []
try:
    du0 = shutil.disk_usage(ROOT)
    print(f"/kaggle/working: {du0.free / GB:.2f} GB free of {du0.total / GB:.2f} GB")
    show("largest entries in /kaggle/working:", [p for p in ROOT.iterdir()])
    if PERSIST.is_dir():
        show("largest entries in persist/:", [p for p in PERSIST.iterdir()])
        if (PERSIST/"checkpoints").is_dir():
            show("largest checkpoint folders:", [p for p in (PERSIST/"checkpoints").iterdir()], 8)
    now = time.time()
    # 1. caches of the Python interpreter and of Jupyter
    for dp, dn, fn in os.walk(ROOT, followlinks=False):
        for d in list(dn):
            if d in ("__pycache__", ".ipynb_checkpoints"):
                plan.append((Path(dp)/d, "cache")); dn.remove(d)
        # 2. stale partial writes (atomic-save leftovers), only inside persist/
        if inside(Path(dp), PERSIST):
            for f in fn:
                p = Path(dp)/f
                if (f.endswith(".tmp") or f.endswith(".partial")) and not p.is_symlink():
                    try:
                        if now - p.lstat().st_mtime > 3600: plan.append((p, "stale partial write"))
                    except OSError: pass
    # 3. resume snapshots of finished Phase-3 jobs (the queue removes them itself; leftovers after a crash)
    qs, rdir = PERSIST/"v3"/"queue"/"state.json", PERSIST/"v3"/"resume"
    if qs.exists() and rdir.is_dir():
        st = json.loads(qs.read_text())
        for d in rdir.iterdir():
            if d.is_dir() and not d.is_symlink() and st.get(d.name, {}).get("status") == "done" \
                    and not st.get(d.name, {}).get("held"):
                plan.append((d, "resume snapshot of a finished job"))
            elif d.is_dir() and not d.is_symlink() and "__registered_partial" in d.name:
                plan.append((d, "snapshot of a run restarted by the amendment"))
    # 4. resume snapshots still needed (jobs in progress / waiting for their evaluation), for the record
    if qs.exists() and rdir.is_dir():
        st = json.loads(qs.read_text())
        rows = sorted(((size_of(d), d.name, st.get(d.name, {}).get("status", "not in the queue")) for d in rdir.iterdir()
                       if d.is_dir()), reverse=True)
        if rows:
            print("resume snapshots (persist/v3/resume):")
            for b, n, s_ in rows[:8]: print(f"  {b / GB:7.2f} GB  {n} ({s_})")
    # guard: never anything outside /kaggle/working, never the protected locations
    protected = [PERSIST/"data", PERSIST/"scripts", PERSIST/"logs", PERSIST/"v3"/"weights", PERSIST/"v3"/"prereg",
                 PERSIST/"v3"/"queue", PERSIST/"v3"/"labeling", PERSIST/"v3"/"held", Path("/kaggle/input")]
    protected += [PERSIST/"checkpoints"/ds for ds in ("deepcrack", "crack500", "cracktree", "crackmix")]
    safe, kept = [], 0
    for p, why in plan:
        if not inside(p, ROOT) or (why != "cache" and any(inside(p, q) for q in protected)):
            kept += 1; continue                                  # protected: left in place
        safe.append((p, why, size_of(p)))
    if kept: print(f"{kept} item(s) in protected locations left untouched")
    tot = sum(b for _, _, b in safe)
    by = {}
    for _, why, b in safe: by[why] = by.get(why, 0) + b
    print(f"\n{'would remove' if DRY_RUN else 'removing'} {len(safe)} item(s), {tot / GB:.2f} GB: " +
          ", ".join(f"{k} {v / GB:.2f} GB" for k, v in by.items()))
    done = []
    if not DRY_RUN:
        for p, why, b in safe:
            try:
                if p.is_dir() and not p.is_symlink(): shutil.rmtree(p)
                else: p.unlink()
                done.append(dict(path=str(p), why=why, bytes=b))
            except FileNotFoundError:
                pass
            except OSError as e:
                warns.append(f"could not remove {p}: {e}")
        if done:
            with open(PERSIST/"cleanup_log.jsonl", "a") as fh:
                fh.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), removed=done)) + "\n")
    # 5. Experiment II ablation checkpoints: "auto" = only when the free space is below what this session needs
    abl = [d for d in (PERSIST/"checkpoints").iterdir() if d.is_dir() and not d.is_symlink() and ABL_RE.fullmatch(d.name)] \
        if (PERSIST/"checkpoints").is_dir() else []
    if abl:
        st = json.loads(qs.read_text()) if qs.exists() else {}
        n_open = sum(s_.get("status") in ("pending", "trained") for s_ in st.values())
        n_prog = sum(s_.get("status") in ("pending", "trained") and (rdir/j).is_dir() for j, s_ in st.items())
        need = 3.0 + 0.9 * max(0, min(2, n_open) - n_prog) + 0.8
        free = shutil.disk_usage(ROOT).free / GB; ab = sum(size_of(d) for d in abl) / GB
        if DELETE_ABLATION_CHECKPOINTS is True or (DELETE_ABLATION_CHECKPOINTS == "auto" and free < need):
            why = ("DELETE_ABLATION_CHECKPOINTS = True" if DELETE_ABLATION_CHECKPOINTS is True else
                   f"{free:.2f} GB free < {need:.1f} GB needed this session")
            if DRY_RUN:
                print(f"\nwould remove {len(abl)} Experiment II ablation checkpoint folders, {ab:.2f} GB ({why})")
            else:
                k, got = free_exp2_checkpoints(why)
                print(f"\nremoved {k} of {len(abl)} Experiment II ablation checkpoint folders, {got / GB:.2f} GB ({why}); "
                      "each file listed with sha256 in persist/v3/logs/removed_checkpoints.jsonl")
        else:
            print(f"\n{len(abl)} Experiment II ablation checkpoint folders ({ab:.2f} GB) kept: "
                  + (f"{free:.2f} GB free >= {need:.1f} GB needed this session (DELETE_ABLATION_CHECKPOINTS = \"auto\")"
                     if DELETE_ABLATION_CHECKPOINTS == "auto" else "DELETE_ABLATION_CHECKPOINTS = False"))
    du1 = shutil.disk_usage(ROOT)
    print(f"/kaggle/working: {du0.free / GB:.2f} GB -> {du1.free / GB:.2f} GB free")
    if du1.free / GB < 4: warns.append("less than 4 GB free: Block 61 guards the disk during training")
except Exception as e:
    fails.append(f"{type(e).__name__}: {e}")
for w in warns: print(f"  WARN  {w}")
for f in fails: print(f"  FAIL  {f}")
print(f"\nBLOCK 00 GATE: {'PASS' if not fails else 'FAIL'}")
