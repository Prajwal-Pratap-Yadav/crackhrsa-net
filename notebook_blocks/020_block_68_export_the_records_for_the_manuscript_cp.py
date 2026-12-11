%%phase3 final BLOCK 68
# ═══════ BLOCK 68 — EXPORT THE RECORDS FOR THE MANUSCRIPT (CPU, < 1 min; read-only; once, after Block 66 in the last session) ═══════
# Packs, without changing anything, the files the paper is written from into ONE zip under /kaggle/working:
#   * persist/v3/prereg/          pre-registration, every amendment, the v2 selections, amendments.log
#   * the newest persist/v3/tables/vNNN/        Block 63 tables (CSV, exact values)
#   * the newest persist/v3/paper_tables/vNNN/  Block 65 paper tables (CSV / Markdown / LaTeX, provenance.json)
#   * every run's train_summary.json and eval/summary.json (JSON only; no weights, no .npz arrays)
#   * queue state, job specs (resolved), bs_plan.json, pilot choices, Experiment I logs/final*.json, worker logs
# Download the zip from the notebook's Output panel (/kaggle/working) and attach it to the chat.
import os, sys, json, time, zipfile, hashlib, shutil
from pathlib import Path
PERSIST = Path("/kaggle/working/persist"); V3 = PERSIST/"v3"
OUT = Path("/kaggle/working")/f"records_{time.strftime('%Y%m%d_%H%M')}.zip"
INCLUDE_EVAL_SUMMARIES = True        # False: leave out the per-run eval/summary.json files (if the zip is too large to attach)
fails, warns = [], []
tmp = OUT.with_name(OUT.name + ".tmp")                 # the zip is written here and renamed only when complete


def newest(d):
    v = sorted(p for p in d.glob("v[0-9][0-9][0-9]") if p.is_dir()) if d.exists() else []
    return v[-1] if v else None


try:
    if not V3.exists(): raise RuntimeError(f"{V3} not found: is the persistence volume attached?")
    free = shutil.disk_usage("/kaggle/working").free / 2**30
    if free < 1.0: raise RuntimeError(f"only {free:.1f} GB free under /kaggle/working: nothing written")
    picks = []                                                    # (file, name in the zip)
    def add_tree(d, pattern="*", exclude=(".npz", ".pth", ".pt", ".npy", ".lock", ".tmp")):
        if d is None or not d.exists(): return 0
        n = 0
        for f in sorted(d.rglob(pattern)):
            if f.is_file() and not f.name.endswith(exclude):
                picks.append((f, f.relative_to(PERSIST).as_posix())); n += 1
        return n
    def add_glob(base, pattern):
        fs = [f for f in sorted(base.glob(pattern)) if f.is_file()] if base.exists() else []
        picks.extend((f, f.relative_to(PERSIST).as_posix()) for f in fs)
        return len(fs)
    counts = {}
    counts["prereg"] = add_tree(V3/"prereg")
    tv, pv = newest(V3/"tables"), newest(V3/"paper_tables")
    counts[f"tables/{tv.name if tv else '-'}"] = add_tree(tv)
    counts[f"paper_tables/{pv.name if pv else '-'}"] = add_tree(pv)
    counts["runs/*/train_summary.json"] = add_glob(V3/"runs", "*/train_summary.json")
    counts["runs/*/val_eval.json"] = add_glob(V3/"runs", "*/val_eval.json")
    counts["runs/*/eval/summary.json"] = add_glob(V3/"runs", "*/eval/summary.json") if INCLUDE_EVAL_SUMMARIES else 0
    counts["queue (state + specs)"] = add_tree(V3/"queue", "*.json")
    counts["v3 top-level json"] = add_glob(V3, "*.json")
    counts["worker logs"] = add_tree(V3/"logs", "*.txt")
    counts["Experiment I logs/final*.json"] = add_glob(PERSIST/"logs", "final*.json")
    if tv is None: warns.append("no Block 63 tables found (run Block 63 first)")
    if pv is None: warns.append("no Block 65 paper tables found (run Block 65 first)")
    if not counts["prereg"]: fails.append("persist/v3/prereg is empty or missing")
    seen, manifest = set(), []
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f, arc in picks:
            if arc in seen: continue
            seen.add(arc); data = f.read_bytes()
            z.writestr(arc, data); manifest.append(dict(file=arc, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
        z.writestr("MANIFEST.json", json.dumps(dict(created=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                                                    files=manifest), indent=1))
    os.replace(tmp, OUT)
    zh = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"written: {OUT}  ({OUT.stat().st_size / 2**20:.2f} MB, {len(manifest)} files)\n  sha256 = {zh}")
    for k, v in counts.items(): print(f"  {k:34s} {v:5d} file(s)")
    if OUT.stat().st_size > 25 * 2**20:
        warns.append("zip larger than 25 MB: if the chat refuses it, set INCLUDE_EVAL_SUMMARIES = False and run this block again")
    print("-> download it from the Output panel (/kaggle/working) and attach it to the chat")
except Exception as e:
    fails.append(f"{type(e).__name__}: {e}")
    if tmp.exists(): tmp.unlink()                      # no partial zip is left behind
print()
for w in warns: print("  WARN ", w)
for f in fails: print("  FAIL ", f)
print(f"BLOCK 68 GATE: {'FAIL' if fails else 'PASS'}")
