# ═══════════════════════ BLOCK 55 — queue_v3.py (Phase 3 job queue and GPU workers; amendment-5 version) ═══════════════════════
"""File-locked job queue shared by one worker per GPU. Survives session ends: a job interrupted by the deadline or by
"stop" saves its state (train_v3 exit 7) and is picked up again, from the same batch, in the next session.

  persist/v3/queue/jobs/<id>.json            job spec as created by Block 59 (immutable)
  persist/v3/queue/jobs/<id>.resolved.json   spec with pilot-selected settings filled in (written once, immutable)
  persist/v3/queue/state.json                status per job: pending | running | trained | done | failed | deferred
  (deferred = outside the current plan after an amendment; kept, never run unless a later amendment re-activates it)
  Amendment 2: group "v2" (improved-model candidates) is trained and its C1 weights kept, but its test evaluation is
  HELD (status done + held, checkpoints in v3/held/<id>) until a later block releases it after the selection; group
  "v2val" jobs do no training: a validation-only evaluation of a finished run (spec "target"), started when it is done.

Commands:  worker --gpu G --deadline T --session S  |  reset-stale --session S  |  status
"""
import os, re, sys, json, time, signal, subprocess, argparse, shutil, math
sys.path.insert(0, "/kaggle/working/persist/scripts")
import numpy as np
import v3lib as V

Q = V.QDIR; JOBS = Q/"jobs"; STATE = Q/"state.json"; LOCK = Q/"queue.lock"
EVAL_RESERVE_S = 1800          # no evaluation is started with less than 30 min left (it is redone if killed)
MIN_START_S = 600              # no job is started with less than 10 min left
MIN_FREE_GB = 3.0
HOLD_GROUPS = ("v2",)              # trained now, test evaluation only after release (amendment 2)
VALEVAL_GROUPS = ("v2val",)        # validation-only evaluation of a finished run, no training
PROTECTED_GROUPS = ("cap15", "v2", "v2val")   # added by amendment 2: never deferred by a core-plan re-run (Block 59C)
ENV = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", PYTHONWARNINGS="ignore", NO_ALBUMENTATIONS_UPDATE="1",
           TORCH_CPP_LOG_LEVEL="ERROR", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
           TF_CPP_MIN_LOG_LEVEL="3", HF_HOME=str(V.PERSIST/"cache/huggingface"), TORCH_HOME=str(V.PERSIST/"cache/torch"))
_TV = tuple(int(t) for t in re.findall(r"\d+", V.torch.__version__)[:2])
if _TV >= (2, 1) and "PYTORCH_CUDA_ALLOC_CONF" not in ENV:     # fewer fragmentation OOMs in long runs (torch >= 2.1)
    ENV["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
_STOP = {"hit": False, "child": None}


# ── state ──────────────────────────────────────────────────────────────────────────────────────
def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st):
    Q.mkdir(parents=True, exist_ok=True); tmp = STATE.with_name("state.json.tmp")
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, STATE)


def update(jid, **kw):
    with V.locked(LOCK):
        st = load_state(); st[jid].update(kw); save_state(st)


def add_jobs(items):
    """items: [(priority, spec)]. Idempotent: an existing job must have an identical spec."""
    JOBS.mkdir(parents=True, exist_ok=True); new = 0
    with V.locked(LOCK):
        st = load_state()
        for pr, spec in items:
            f = JOBS/f"{spec['id']}.json"
            if f.exists():
                V.require(V.spec_hash(json.loads(f.read_text())) == V.spec_hash(spec),
                          f"job {spec['id']} already exists with a different spec")
            else:
                f.write_text(json.dumps(spec, indent=1)); new += 1
            if spec["id"] not in st:
                st[spec["id"]] = dict(status="pending", attempts=0, priority=int(pr), order=len(st), group=spec["group"],
                                      model=spec["model"], dataset=spec["dataset"], seed=spec["seed"])
        save_state(st)
    return new


def _started(jid, s):
    return (s["status"] not in ("pending", "deferred") or bool(s.get("running")) or (V.RUNS/jid/"train_log.jsonl").exists()
            or (V.RUNS/jid/"train_summary.json").exists() or (V.RESUME/jid).exists())


def _keep_copy(f):
    """Move f to f.vN (first free N): an amended spec is never deleted."""
    k = 1
    while f.with_name(f"{f.name}.v{k}").exists(): k += 1
    f.rename(f.with_name(f"{f.name}.v{k}"))


def _set_aside(d, tag):
    """Rename folder d to d<tag>N (first free N); returns the new path or None."""
    if not d.exists(): return None
    k = 1
    while d.with_name(f"{d.name}{tag}{k}").exists(): k += 1
    new = d.with_name(f"{d.name}{tag}{k}"); d.rename(new); return new


def apply_plan(active, specs, restart_groups=("main",)):
    """Amendment of the run matrix. specs = {id: spec of the current plan}; active = {id: priority} to run.
    * a job that has not started gets the current spec (the old one is kept as <id>.json.vN);
    * an active job of `restart_groups` whose training started under another spec but has not finished restarts from
      scratch under the current spec (partial log and snapshot set aside as <id>__registered_partialN, not deleted);
    * a pending or trained job outside `active` becomes 'deferred' (kept, not run); a deferred job inside `active`
      becomes runnable again ('trained' if its training had finished, else 'pending');
    * finished jobs (done / failed) and started pilots are never changed.
    Idempotent: a second call with the same arguments changes nothing."""
    JOBS.mkdir(parents=True, exist_ok=True)
    rep = dict(amended=[], deferred=[], reactivated=[], started_unchanged=[], added=[], reprioritised=[], restarted=[])
    with V.locked(LOCK):
        st = load_state()
        for jid, s in st.items():
            if s.get("running"): continue                                   # never touch a job a worker holds
            f, rf = JOBS/f"{jid}.json", JOBS/f"{jid}.resolved.json"
            if jid in active and s["status"] == "deferred":
                s["status"] = "trained" if (V.RUNS/jid/"train_summary.json").exists() else "pending"
                rep["reactivated"].append(jid)
            differs = jid in specs and V.spec_hash(json.loads(f.read_text())) != V.spec_hash(specs[jid])
            started = _started(jid, s)
            if (differs and started and jid in active and s["status"] == "pending" and s["group"] in restart_groups):
                moved = [str(x) for x in (_set_aside(V.RUNS/jid, "__registered_partial"),
                                          _set_aside(V.RESUME/jid, "__registered_partial")) if x]
                s.setdefault("history", []).append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), restarted_by_amendment=True,
                                                        set_aside=moved))
                for k_ in ("t_start", "pid", "session", "worker", "last_pick"): s.pop(k_, None)
                s["attempts"] = 0; rep["restarted"].append(jid); started = False
            if differs and not started:
                _keep_copy(f); f.write_text(json.dumps(specs[jid], indent=1)); rep["amended"].append(jid)
                if rf.exists(): _keep_copy(rf)                    # re-resolved from the amended spec when picked
            elif differs:
                rep["started_unchanged"].append(jid)
            if jid in active:
                if not started and s["priority"] != int(active[jid]):
                    s["priority"] = int(active[jid]); rep["reprioritised"].append(jid)
            elif s["status"] in ("pending", "trained") and s["group"] not in PROTECTED_GROUPS:
                s["status"] = "deferred"; rep["deferred"].append(jid)
        for jid in sorted(set(active) - set(st), key=lambda j: list(specs).index(j) if j in specs else 0):
            V.require(jid in specs, f"{jid}: no spec in the current plan")
            (JOBS/f"{jid}.json").write_text(json.dumps(specs[jid], indent=1)); sp = specs[jid]
            st[jid] = dict(status="pending", attempts=0, priority=int(active[jid]), order=len(st), group=sp["group"],
                           model=sp["model"], dataset=sp["dataset"], seed=sp["seed"]); rep["added"].append(jid)
        save_state(st)
    return rep


# ── pilot resolution (equal tuning budget for every model) ─────────────────────────────────────
def pilot_value(pid):
    f = V.RUNS/pid/"train_summary.json"
    return V.read_json(f)["best"]["bestf1"]["value"] if f.exists() else None


def resolve(spec, st):
    """-> (spec to run, "ready") | (None, "wait") while its pilots are unfinished | (None, "blocked") if all failed."""
    rf = JOBS/f"{spec['id']}.resolved.json"
    if rf.exists(): return json.loads(rf.read_text()), "ready"
    dep = spec.get("after")                                   # amendment 2: a job that needs another one finished
    if dep:
        d_st = st.get(dep, {}).get("status")
        if d_st == "failed": return None, "blocked"
        if d_st != "done": return None, "wait"
    pk = spec.get("pilot_key")
    if not pk: out = spec
    else:
        cands = [j for j, s in st.items() if s["group"] == "pilot" and json.loads((JOBS/f"{j}.json").read_text())
                 .get("pilot_of") == pk]
        V.require(cands, f"{spec['id']}: no pilot jobs for {pk}")
        stats = [st[j]["status"] for j in cands]
        if any(x not in ("done", "failed") for x in stats): return None, "wait"
        if not any(x == "done" for x in stats): return None, "blocked"
        vals = {j: pilot_value(j) for j in cands if st[j]["status"] == "done"}
        V.require(all(v is not None for v in vals.values()), f"{pk}: pilot results missing")
        best_v = max(vals.values())
        win = [j for j in cands if j in vals and vals[j] >= best_v - 1e-9][0]      # tie -> first in grid order
        ps = json.loads((JOBS/f"{win}.json").read_text())
        out = dict(spec); out.pop("pilot_key")
        for k in ps["pilot_overrides"]: out[k] = ps[k]
        out["pilot_choice"] = dict(pilot=win, overrides={k: ps[k] for k in ps["pilot_overrides"]},
                                   val_f1={j: round(v, 3) for j, v in vals.items()},
                                   excluded_failed=[j for j in cands if st[j]["status"] == "failed"])
    rf.write_text(json.dumps(out, indent=1))
    return out, "ready"


# ── running one job ────────────────────────────────────────────────────────────────────────────
def sub(cmd, logf, env):
    with open(logf, "a") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(map(str, cmd[1:]))}\n"); fh.flush()
        p = subprocess.Popen(list(map(str, cmd)), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        _STOP["child"] = p
        while True:
            try:
                return p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if _STOP["hit"] and p.poll() is None and not getattr(p, "_sig", False):
                    p._sig = True
                    try: os.killpg(p.pid, signal.SIGINT)
                    except ProcessLookupError: pass


def tail(f, n=25):
    try: return "".join(open(f, errors="replace").readlines()[-n:])
    except Exception: return ""


def keep_weights(spec):
    """C1 weights (fp16 parameters, fp32 buffers) are kept for the release and re-analysis; C2/C3 are not."""
    import torch
    src = V.RESUME/spec["id"]/"best_bestf1.pt"; dst = V.WEIGHTS/f"{spec['id']}__C1.pt"
    if dst.exists() or not src.exists(): return False
    keep, s101 = spec.get("keep", "C1"), int(spec["seed"]) == 101
    if keep == "none" or (keep == "C1_s101" and not s101) or (V.free_gb() < 5.0 and not s101): return False
    ck = torch.load(src, map_location="cpu", weights_only=False)
    w = {k: (v.half() if v.is_floating_point() and "running_" not in k else v) for k, v in ck["weights"].items()}
    V.WEIGHTS.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".tmp")
    torch.save(dict(weights=w, epoch=ck["epoch"], value=ck["value"], use_ema=ck["use_ema"], crit=ck["crit"],
                    spec_hash=ck["spec_hash"], spec=spec), tmp)
    os.replace(tmp, dst); V._register(dst)
    return True


def run_job(jid, spec, gpu, deadline, session, wlog):
    rd = V.RUNS/jid; rd.mkdir(parents=True, exist_ok=True); logf = rd/"stdout.txt"
    sf = JOBS/f"{jid}.resolved.json"
    env = dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu), V3_DEADLINE=str(deadline))
    py = sys.executable
    st = load_state()[jid]
    if spec["group"] in VALEVAL_GROUPS:                       # validation-only evaluation of a finished run
        wlog(f"[gpu{gpu}] validation-only evaluation {jid}")
        rc = sub([py, V.SCRIPTS/"eval_v3.py", "--spec", sf], logf, env)
        if rc != 0:
            if _STOP["hit"]:
                update(jid, worker=None); return "paused"
            return fail(jid, f"eval exit {rc}", logf, wlog, gpu)
        update(jid, status="done", worker=None, t_end=time.time()); wlog(f"[gpu{gpu}] {jid} done (validation only)")
        return "done"
    if st["status"] != "trained" and not (rd/"train_summary.json").exists():
        wlog(f"[gpu{gpu}] train {jid}")
        rc = sub([py, V.SCRIPTS/"train_v3.py", "--spec", sf], logf, env)
        if rc == 7:
            update(jid, status="pending", worker=None); wlog(f"[gpu{gpu}] {jid} paused (state saved)"); return "paused"
        if rc != 0:
            return fail(jid, f"train exit {rc}", logf, wlog, gpu)
    if spec["group"] == "pilot":
        shutil.rmtree(V.RESUME/jid, ignore_errors=True)
        update(jid, status="done", worker=None, t_end=time.time()); wlog(f"[gpu{gpu}] {jid} done (pilot)"); return "done"
    if spec["group"] in HOLD_GROUPS and not st.get("released"):
        kept = keep_weights(spec)                             # fp16 C1 copy (used by the validation-only evaluation)
        if (V.RESUME/jid).exists() and not (V.HELD/jid).exists():
            V.HELD.mkdir(parents=True, exist_ok=True); os.replace(V.RESUME/jid, V.HELD/jid)   # C1/C2/C3, fp32
        update(jid, status="done", held=True, worker=None, t_end=time.time(), kept_weights=kept)
        wlog(f"[gpu{gpu}] {jid} trained (validation only: its test evaluation is held until the selection)")
        return "done"
    update(jid, status="trained")
    if _STOP["hit"] or time.time() > deadline - EVAL_RESERVE_S:
        update(jid, worker=None); wlog(f"[gpu{gpu}] {jid} trained; evaluation deferred to the next session"); return "paused"
    wlog(f"[gpu{gpu}] evaluate {jid}")
    rc = sub([py, V.SCRIPTS/"eval_v3.py", "--spec", sf], logf, env)
    if rc != 0:
        if _STOP["hit"]:
            update(jid, worker=None); return "paused"
        return fail(jid, f"eval exit {rc}", logf, wlog, gpu)
    kept = keep_weights(spec)
    shutil.rmtree(V.RESUME/jid, ignore_errors=True)
    if st.get("released"): shutil.rmtree(V.HELD/jid, ignore_errors=True)      # evaluated: fp16 C1 copy is kept
    update(jid, status="done", worker=None, t_end=time.time(), kept_weights=kept)
    wlog(f"[gpu{gpu}] {jid} DONE")
    return "done"


RC_HINT = {-9: "killed by the operating system (SIGKILL): usually host RAM exhausted",
           137: "killed by the operating system (SIGKILL): usually host RAM exhausted",
           -11: "segmentation fault in a native library", 1: "Python error: see the traceback below",
           3: "stopped by a check in the training script: see the STOP line below"}


def fail(jid, why, logf, wlog, gpu):
    m = re.search(r"exit (-?\d+)", why)
    if m and int(m.group(1)) in RC_HINT: why = f"{why}: {RC_HINT[int(m.group(1))]}"
    with V.locked(LOCK):
        st = load_state(); s = st[jid]; s["attempts"] += 1; s["worker"] = None
        s["last_error"] = why + "\n" + tail(logf)
        s["status"] = "failed" if s["attempts"] >= 2 else ("trained" if (V.RUNS/jid/"train_summary.json").exists() else "pending")
        save_state(st)
    wlog(f"[gpu{gpu}] {jid} FAILED ({why}); attempt {s['attempts']} -> {s['status']}\n{tail(logf, 12)}")
    return "failed"


def pick(gpu, session, no_eval=False):
    """Next runnable job in (priority, order). no_eval (the last EVAL_RESERVE_S of a session): a job whose training is
    finished and that only waits for its evaluation ('trained') is left for the next session instead of being picked,
    deferred and picked again in a loop (amendment 5; scheduling only, no effect on any training or evaluation)."""
    with V.locked(LOCK):
        st = load_state(); waiting = False
        for jid in sorted(st, key=lambda j: (st[j]["priority"], st[j]["order"])):
            s = st[jid]
            if s["status"] not in ("pending", "trained") or s.get("running"): continue
            if no_eval and s["status"] == "trained": continue
            raw = json.loads((JOBS/f"{jid}.json").read_text())
            spec, how = resolve(raw, st)
            if how == "wait": waiting = True; continue
            if how == "blocked":
                s.update(status="failed", last_error=(f"the run it evaluates ({raw['after']}) failed" if raw.get("after")
                                                      else "every pilot run of this model failed")); continue
            s.update(worker=gpu, session=session, pid=os.getpid(), t_start=s.get("t_start") or time.time(),
                     last_pick=time.time(), running=True)
            save_state(st)
            return jid, spec, waiting
        save_state(st)
        return None, None, waiting


def worker(gpu, deadline, session):
    wl = V.V3/"logs"; wl.mkdir(parents=True, exist_ok=True)
    def wlog(m):
        line = time.strftime("%H:%M:%S ") + m; print(line, flush=True)
        with open(wl/f"worker_gpu{gpu}.txt", "a") as fh: fh.write(time.strftime("%Y-%m-%d ") + line + "\n")
    def on_sig(num, frame):
        _STOP["hit"] = True; c = _STOP["child"]
        if c is not None and c.poll() is None:
            try: os.killpg(c.pid, signal.SIGINT)
            except ProcessLookupError: pass
    signal.signal(signal.SIGINT, on_sig); signal.signal(signal.SIGTERM, on_sig)
    wlog(f"[gpu{gpu}] worker up; deadline in {(deadline - time.time()) / 3600:.2f} h; free disk {V.free_gb():.1f} GB")
    while not _STOP["hit"]:
        if time.time() > deadline - MIN_START_S: wlog(f"[gpu{gpu}] session deadline reached"); break
        if V.free_gb() < MIN_FREE_GB: wlog(f"[gpu{gpu}] STOP: only {V.free_gb():.1f} GB free"); break
        jid, spec, waiting = pick(gpu, session, no_eval=time.time() > deadline - EVAL_RESERVE_S)
        if jid is None:
            if waiting:
                time.sleep(60); continue                   # e.g. main runs waiting for the other GPU's pilots
            n_ev = sum(s["status"] == "trained" and not s.get("running") for s in load_state().values())
            wlog(f"[gpu{gpu}] queue empty" if not n_ev else
                 f"[gpu{gpu}] nothing left to start in this session; {n_ev} trained run(s) wait for their evaluation "
                 f"in the next session")
            break
        try:
            run_job(jid, spec, gpu, deadline, session, wlog)
        finally:
            with V.locked(LOCK):
                st = load_state(); st[jid].pop("running", None); save_state(st)
    wlog(f"[gpu{gpu}] worker exits")


def reset_stale(session):
    """Jobs left 'running' by a previous session (or a dead worker) become runnable again."""
    n = 0
    with V.locked(LOCK):
        st = load_state()
        for jid, s in st.items():
            if s.pop("running", None):
                alive = False
                if s.get("session") == session and s.get("pid"):
                    try: os.kill(int(s["pid"]), 0); alive = True
                    except Exception: alive = False
                if not alive:
                    s["worker"] = None; n += 1
                else:
                    s["running"] = True
        save_state(st)
    return n


def release_held(ids):
    """After the selection: held validation-only runs in `ids` become 'trained', so a worker runs their (test)
    evaluation from the held checkpoints. Returns the released ids."""
    out = []
    with V.locked(LOCK):
        st = load_state()
        for jid in ids:
            s = st.get(jid)
            if s and s.get("held") and s["status"] == "done" and not s.get("running"):
                s.update(status="trained", held=False, released=True, worker=None); out.append(jid)
        save_state(st)
    return out


def retry_failed(pattern):
    """After a fix: failed jobs whose id matches `pattern` (regex; "all" = every failed job) become runnable again.
    Earlier errors are kept in the job's history; a job with finished training resumes at its evaluation."""
    import re
    rx = re.compile(".*" if pattern == "all" else pattern); out = []
    with V.locked(LOCK):
        st = load_state()
        for jid, s in st.items():
            if s["status"] == "failed" and rx.search(jid):
                s.setdefault("history", []).append(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), attempts=s["attempts"],
                                                        error=(s.get("last_error") or "")[-600:]))
                s.update(status="trained" if (V.RUNS/jid/"train_summary.json").exists() else "pending", attempts=0,
                         last_error=None, worker=None)
                out.append(jid)
        save_state(st)
    return out


# ── progress and time estimates ────────────────────────────────────────────────────────────────
# T4, CrackHRSA-Net, s = 1, training + validation per epoch: measured on DeepCrack in the pilots (36.7 s), scaled by
# the number of training crops (240 / 884 / 648 / 1738); model factors from the pilots (DeepCrack, same GPU)
PRIOR_S_PER_EPOCH = {"deepcrack": 37, "crack500": 137, "cracktree": 100, "crackmix": 266}
MODEL_FACTOR = {"hrsa": 1.0, "unet": 0.57, "segformer": 0.47, "deeplab": 0.4, "dcma": 0.95, "deepcrack": 0.35, "unet0": 0.8}


def progress(jid):
    f = V.RUNS/jid/"train_log.jsonl"
    if not f.exists(): return 0, []
    rows = {}
    for l in open(f):
        try: r = json.loads(l); rows[r["epoch"]] = r
        except Exception: pass
    return len(rows), [rows[k]["secs"] for k in sorted(rows)]


def _stop_fraction():
    """Measured fraction of the epoch cap at which finished runs stopped, per (model, dataset); prior otherwise."""
    out = {}
    for f in V.RUNS.glob("*/train_summary.json"):
        try:
            t = V.read_json(f); sp = t["spec"]
            if sp.get("group") == "pilot": continue
            out.setdefault((sp["model"], sp["dataset"]), []).append(t["epochs_run"] / max(1, int(sp["epochs"])))
        except Exception:
            pass
    return {k: float(np.median(v)) for k, v in out.items()}


def status(verbose=True):
    import plan_v3 as P
    st = load_state()
    if not st:
        print("queue is empty (run Block 59)"); return {}
    measured = {}
    for jid, s in st.items():
        n, secs = progress(jid)
        if n >= 3:
            spec = json.loads((JOBS/f"{jid}.json").read_text())
            key = (spec["model"], spec["dataset"], float(spec.get("scale", 1.0)))
            measured.setdefault(key, []).append(float(np.median(secs[1:])))
    frac = _stop_fraction()
    rem_h, rem_ub, rows = 0.0, 0.0, []
    n_def = sum(s["status"] == "deferred" for s in st.values())
    for jid in sorted(st, key=lambda j: (st[j]["priority"], st[j]["order"])):
        s = st[jid]
        if s["status"] == "deferred": continue
        spec = json.loads((JOBS/f"{jid}.json").read_text()); E = int(spec["epochs"])
        n, _ = progress(jid); key = (spec["model"], spec["dataset"], float(spec.get("scale", 1.0)))
        spe = (np.median(measured[key]) if key in measured else
               PRIOR_S_PER_EPOCH[spec["dataset"]] * MODEL_FACTOR.get(spec["model"], 1.0) * float(spec.get("scale", 1.0)) ** 2)
        fr = 0.6 if spec["group"] == "pilot" else frac.get((spec["model"], spec["dataset"]), P.STOP_FRAC_PRIOR[spec["dataset"]])
        done = s["status"] in ("done", "failed")
        left = 0.0 if done else (max(0.0, fr * E - n) * spe / 3600 + (0 if spec["group"] == "pilot" else 0.1))
        ub = 0.0 if done else (max(0, E - n) * spe / 3600 + (0 if spec["group"] == "pilot" else 0.1))
        rem_h += left; rem_ub += ub; rows.append((jid, s, n, E, left))
    groups = {}
    for jid, s, n, E, left in rows:
        g = groups.setdefault((s["priority"], s["group"]), dict(total=0, done=0, failed=0, left=0.0))
        g["total"] += 1; g["done"] += s["status"] == "done"; g["failed"] += s["status"] == "failed"; g["left"] += left
    print(f"{'prio':>4s} {'group':12s} {'done':>9s} {'failed':>6s} {'GPU-h left':>10s}")
    for (pr, gname), g in sorted(groups.items()):
        print(f"{pr:4d} {gname:12s} {g['done']:4d}/{g['total']:<4d} {g['failed']:6d} {g['left']:10.1f}")
    print(f"total GPU-hours left (estimate, T4): {rem_h:.1f} expected (early stopping as measured / as in Experiment I), "
          f"{rem_ub:.1f} if every run reached its epoch cap  ->  ~{rem_h / 2:.1f} h of 2-GPU sessions "
          f"(~{math.ceil(rem_h / 2 / 11.5)} sessions of 11.5 h; at most {math.ceil(rem_ub / 2 / 11.5)})")
    if n_def: print(f"deferred (outside the current plan, kept, not run): {n_def} job(s)")
    n_held = sum(bool(s.get("held")) for s in st.values())
    if n_held: print(f"validation-only runs, trained, test evaluation held until the selection (Block 67): {n_held}")
    if verbose:
        act = [(j, s, n, E) for j, s, n, E, _ in rows if s.get("running") or (s["status"] in ("pending", "trained") and n > 0)]
        if act:
            print("\nin progress:")
            for j, s, n, E in act:
                print(f"  {j:44s} {s['status']:8s} epoch {n}/{E}{'  [running on gpu' + str(s.get('worker')) + ']' if s.get('running') else ''}")
        fl = [(j, s) for j, s, *_ in rows if s["status"] == "failed"]
        for j, s in fl:
            print(f"\nFAILED {j}:\n{s.get('last_error', '')[-1500:]}")
    return dict(groups=groups, remaining_gpu_h=rem_h, remaining_gpu_h_upper=rem_ub, deferred=n_def)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("worker", "reset-stale", "retry-failed", "status"))
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--deadline", type=float, default=float("inf"))
    ap.add_argument("--session", default="manual"); ap.add_argument("--match", default="all"); a = ap.parse_args()
    if a.cmd == "worker": worker(a.gpu, a.deadline, a.session)
    elif a.cmd == "reset-stale": print(f"{reset_stale(a.session)} stale job(s) released")
    elif a.cmd == "retry-failed": print("released:", retry_failed(a.match))
    else: status()


if __name__ == "__main__":
    try:
        main()
    except V.StopBlock as e:
        print(f"STOP: {e}", flush=True); sys.exit(3)
