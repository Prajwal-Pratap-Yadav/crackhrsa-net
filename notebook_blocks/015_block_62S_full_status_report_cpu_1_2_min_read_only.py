%%phase3 status BLOCK 62S
# ═══════ BLOCK 62S — FULL STATUS REPORT (CPU, ~1-2 min; READ-ONLY: nothing is written, changed or started) ═══════
# Run it alone, at any time when Block 61 is NOT running, and paste the whole output.
# Reports: disk and scripts; the pre-registration chain; the queue; every job of the newest amendment with its training
# progress, resume snapshot and result; stale 'running' flags; failures; the tail of the worker and job logs.
import os, sys, json, time, hashlib, re
sys.dont_write_bytecode = True          # strictly read-only: not even a .pyc cache file is written
from pathlib import Path
sys.path.insert(0, "/kaggle/working/persist/scripts")
import v3lib as V
import queue_v3 as Qm
LOAD_SNAPSHOTS = True        # reads each resume snapshot (last.pt, ~0.3-0.6 GB) on the CPU to check where training resumes
TAIL = 30                    # lines of each worker log
NOW = time.time()


def ago(t):
    if not t: return "-"
    d = NOW - t
    return f"{d / 60:.0f} min ago" if d < 7200 else f"{d / 3600:.1f} h ago" if d < 172800 else f"{d / 86400:.1f} d ago"


def fmt_t(t): return time.strftime("%Y-%m-%d %H:%M", time.gmtime(t)) + " UTC" if t else "-"


def rows_of(jid):
    f = V.RUNS/jid/"train_log.jsonl"; rows = {}
    if f.exists():
        for l in open(f):
            try: r = json.loads(l); rows[int(r["epoch"])] = r
            except Exception: pass
    return rows, f


def c1(r): return max(float(r["raw"]["bestf1"]), float(r["ema"]["bestf1"]))


def test_f1(jid):
    f = V.RUNS/jid/"eval"/"summary.json"
    if not f.exists(): return None
    try: return V.read_json(f)["ckpts"]["C1"]["test"]["rules"]["T_R1"]["global_"]["f1"]
    except Exception: return None


print("=" * 118); print("A. DISK AND SCRIPTS"); print("=" * 118)
print(f"report time: {fmt_t(NOW)} | free under /kaggle/working: {V.free_gb():.1f} GB")
try:
    import torch; print(f"torch {torch.__version__} | CUDA devices: {torch.cuda.device_count()}")
except Exception as e:
    print("torch not importable:", e)
amds = sorted(V.PREREG.glob("AMENDMENT_*.json")) if V.PREREG.exists() else []
last = V.read_json(amds[-1]) if amds else {}
now_h = V.script_hashes()
ref_h = last.get("scripts", {})
for f, h in now_h.items():
    print(f"  {f:14s} {h}  {'= ' + amds[-1].name if ref_h.get(f) == h else ('CHANGED since ' + amds[-1].name) if ref_h else ''}")

print("\n" + "=" * 118); print("B. PRE-REGISTRATION CHAIN"); print("=" * 118)
for f in sorted(V.PREREG.glob("*.json")):
    if f.name.startswith("_"): continue
    r = V.read_json(f)
    print(f"  {f.name:26s} created {r.get('created', '-'):24s} sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")
lf = V.PREREG/"amendments.log"
if lf.exists():
    print("  amendments.log (last 4 lines):")
    for l in lf.read_text().strip().splitlines()[-4:]: print("    " + l[:200])

print("\n" + "=" * 118); print("C. QUEUE"); print("=" * 118)
st = Qm.load_state()
from collections import Counter
print("  status counts:", dict(Counter(s["status"] for s in st.values())))
Qm.status(verbose=False)
stale = [(j, s) for j, s in st.items() if s.get("running")]
print(f"\n  jobs flagged 'running' in the queue file: {len(stale)}")
for j, s in stale:
    alive = False
    try: os.kill(int(s.get("pid") or 0), 0); alive = bool(s.get("pid"))
    except Exception: alive = False
    print(f"    {j:46s} gpu{s.get('worker')} session {s.get('session')} pid {s.get('pid')} (process alive: {alive}) "
          f"picked {ago(s.get('last_pick'))}")
if stale:
    print("    -> left by a session that ended without stopping its workers (browser / laptop closed). Block 61 releases")
    print("       them automatically at its start ('job(s) left running by an earlier session released').")

print("\n" + "=" * 118); print("D. JOBS OF AMENDMENT 6 AND LATER (repeats: reference = the capped original run)"); print("=" * 118)
jobs, ref_of = [], {}                       # amendment 6 and every later amendment (repeats: reference = the capped run)
for a in amds:
    r = V.read_json(a)
    if not (r.get("abl_key") or r.get("cap_rule_key")): continue
    for j in r.get("jobs", []):
        if j not in ref_of: jobs.append(j); ref_of[j] = (r.get("settings_from", {}).get(j) or {}).get("reference")
if not jobs:
    jobs = list(last.get("jobs", [])) or sorted(j for j, s in st.items() if s["status"] not in ("deferred",) and s["group"] != "pilot")
    ref_of = {j: (last.get("settings_from", {}).get(j) or {}).get("reference") for j in jobs}
n_done = n_prog = n_new = n_fail = 0; snaps = {}
print(f"  {'prio':>4s} {'job':46s} {'status':8s} {'epochs':>9s} {'best val F1* (ep)':>18s} {'no-gain':>8s} "
      f"{'log updated':>13s} {'snapshot':>10s}  result / reference")
for j in sorted(jobs, key=lambda x: (st.get(x, {}).get("priority", 99), st.get(x, {}).get("order", 0))):
    s = st.get(j)
    if s is None: print(f"  {'?':>4s} {j:46s} NOT IN QUEUE"); continue
    sp = json.loads((Qm.JOBS/f"{j}.json").read_text()); E = int(sp["epochs"]); pat = int(sp.get("patience", 0))
    rows, lfp = rows_of(j); n = len(rows)
    best = max(rows.items(), key=lambda kv: c1(kv[1])) if rows else None
    es = rows[max(rows)]["es_count"] if rows else None
    snap = V.RESUME/j/"last.pt"; sinfo = "-"
    if snap.exists():
        sinfo = f"{snap.stat().st_size / 2**30:.2f} GB"; snaps[j] = snap
    res = ""
    if s["status"] == "done":
        n_done += 1; t = test_f1(j); rf = test_f1(ref_of[j]) if ref_of.get(j) else None
        ts = V.RUNS/j/"train_summary.json"
        th = V.read_json(ts).get("train_hours_total") if ts.exists() else None
        res = (f"test F1 {t:.2f}" if t is not None else "no eval summary!") + \
              (f" | reference {rf:.2f} (diff {t - rf:+.2f})" if (t is not None and rf is not None) else "") + \
              (f" | {th:.1f} h" if th else "")
    elif s["status"] == "failed": n_fail += 1; res = "FAILED (see E)"
    elif n > 0 or s["status"] == "trained": n_prog += 1; res = "trained, evaluation pending" if s["status"] == "trained" else "in progress"
    else: n_new += 1; res = "not started"
    print(f"  {s['priority']:4d} {j:46s} {s['status']:8s} {n:4d}/{E:<4d} "
          f"{(f'{c1(best[1]):6.2f} ({best[0]})' if best else '-'):>18s} {(f'{es}/{pat}' if es is not None else '-'):>8s} "
          f"{(ago(lfp.stat().st_mtime) if lfp.exists() else '-'):>13s} {sinfo:>10s}  {res}")
print(f"\n  amendment 6 and later: {len(jobs)} jobs | done {n_done} | in progress {n_prog} | not started {n_new} | failed {n_fail}")

if snaps:
    print("\n  resume snapshots (where each interrupted run will continue):")
    for j, f in snaps.items():
        rows, _ = rows_of(j); mx = max(rows) if rows else -1
        line = f"    {j:46s} written {ago(f.stat().st_mtime):>12s}"
        if LOAD_SNAPSHOTS:
            try:
                d = V.torch.load(f, map_location="cpu", weights_only=False)
                ne, nb = int(d.get("next_epoch", -1)), int(d.get("next_batch", 0))
                rs = Qm.JOBS/f"{j}.resolved.json"
                ok = (d.get("spec_hash") == V.spec_hash(json.loads(rs.read_text()))) if rs.exists() else None
                redo = max(0, mx + 1 - ne)
                line += (f" | resumes at epoch {ne}" + (f" batch {nb}" if nb else "") +
                         f" | last logged epoch {mx} -> {redo} epoch(s) redone | early-stop {d.get('es', {}).get('count')}"
                         f" | interrupts so far {d.get('interrupts')} | spec matches: {ok}")
                del d
            except Exception as e:
                line += f" | NOT READABLE ({type(e).__name__}: {e}) -> this run would restart from epoch 0"
        print(line)
orphan = [j for j, s in st.items() if s["status"] in ("pending", "trained") and rows_of(j)[0] and not (V.RESUME/j/"last.pt").exists()
          and not (V.RUNS/j/"train_summary.json").exists()]
if orphan: print(f"\n  WARNING: runs with logged epochs but no snapshot (they restart from epoch 0): {orphan}")

print("\n" + "=" * 118); print("E. FAILURES, RETRIES AND ERRORS (whole queue)"); print("=" * 118)
bad = [(j, s) for j, s in st.items() if s["status"] == "failed" or s.get("attempts") or s.get("history") or s.get("last_error")]
if not bad: print("  none")
for j, s in bad:
    print(f"  {j}: status {s['status']}, attempts {s.get('attempts')}, history {len(s.get('history') or [])}"
          + ("  (finished afterwards: harmless)" if s["status"] == "done" else ""))
    if s.get("last_error") and s["status"] != "done":
        print("    " + "\n    ".join(str(s["last_error"])[-1200:].splitlines()))

print("\n" + "=" * 118); print("F. WORKER LOGS"); print("=" * 118)
for g in (0, 1):
    f = V.V3/"logs"/f"worker_gpu{g}.txt"
    if not f.exists(): print(f"  worker_gpu{g}.txt: none"); continue
    L = f.read_text(errors="replace").splitlines()
    ups = [l for l in L if "worker up" in l][-5:]
    print(f"  worker_gpu{g}.txt: {len(L)} lines, last written {ago(f.stat().st_mtime)}; last session starts:")
    for l in ups: print("    " + l[:150])
    flags = [l for l in L[-400:] if re.search(r"FAILED|STOP|out of memory|paused|exits|deadline|queue empty", l)][-8:]
    if flags:
        print("  last stop / pause / failure lines:")
        for l in flags: print("    " + l[:150])
    print(f"  last {TAIL} lines:")
    for l in L[-TAIL:]: print("    " + l[:150])

print("\n" + "=" * 118); print("G. LOG TAIL OF EVERY STARTED BUT UNFINISHED JOB"); print("=" * 118)
for j in jobs:
    s = st.get(j) or {}
    if s.get("status") == "done": continue
    f = V.RUNS/j/"stdout.txt"
    if not f.exists(): continue
    L = [l for l in f.read_text(errors="replace").splitlines() if l.strip()]
    res = [l for l in L if "RESUMED" in l or "state saved" in l or "Traceback" in l or "Error" in l][-6:]
    ep = [l for l in L if l.lstrip().startswith("ep ")][-4:]
    print(f"  {j}  ({len(L)} lines, last written {ago(f.stat().st_mtime)})")
    for l in res + ep: print("    " + l[:160])

print("\n" + "=" * 118); print("H. SUMMARY"); print("=" * 118)
a6 = any(V.read_json(a).get("abl_key") for a in amds)
print(f"  amendment 6 (Block 59H) applied: {'YES - do not run Block 59H again' if a6 else 'NO'}")
print(f"  amendment 6 and later: {n_done}/{len(jobs)} done, {n_prog} in progress, {n_new} not started, {n_fail} failed")
print(f"  stale 'running' flags: {len(stale)} (harmless; Block 61 releases them)")
print(f"  free disk: {V.free_gb():.1f} GB (workers stop below {Qm.MIN_FREE_GB:.0f} GB)")
print("BLOCK 62S done (read-only; nothing was changed).")
