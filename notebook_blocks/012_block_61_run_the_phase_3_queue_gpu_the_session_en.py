%%phase3 training BLOCK 61
# ═══════ BLOCK 61 — RUN THE PHASE-3 QUEUE (GPU; the session ends RUN_SESSION_H hours after it started, at most 11 h 50 min; resumable) ═══════
# 5 min before the session end (SETTINGS cell: RUN_SESSION_H after the session started), every running job saves its state at the next
# optimizer step and the workers exit; no job starts in the last 10 min and no evaluation in the last 30 min before that (it runs first
# next session). Then this block prints the queue table and ends. Press Stop Session afterwards: an idle session still uses GPU quota.
# The session start is the first kernel start of this session (SETTINGS cell), so a kernel restart does not move the end; workers
# still running from before a kernel restart are detected and never started twice.
# Guards, checked every 20 s while the workers run: free disk below 3.5 GB -> the Experiment II ablation checkpoints are
# removed (Block 00, DELETE_ABLATION_CHECKPOINTS = "auto"; recorded with sha256); free disk below 2 GB, or less than
# 1 GB of RAM available for a minute -> every running job saves its state and the workers stop (nothing is lost; the
# queue continues next session). Disk and RAM are shown in the progress table every 10 min.
# One worker per GPU trains, then evaluates, the next job in priority order (amendment 2: the 1.5x-cap repeats, the
# v2 candidates [trained; test evaluation held] and their validation-only checks; deferred jobs are never run). Job start / finish /
# failure events are echoed as they happen and a progress table every 10 min. Press STOP at any time: running jobs
# save their state within a minute and continue from the same batch next session.
# Every session: Block 1 -> Block 2 -> Block 00 -> Block 50 -> Block 50P -> Block 59I -> this block.
import os, re, sys, json, time, subprocess, signal, importlib
sys.path.insert(0, "/kaggle/working/persist/scripts")
import v3lib as V; importlib.reload(V)
import queue_v3 as Qm; importlib.reload(Qm)
BLOCK = "BLOCK 61"
SESSION_H = min(11 + 50 / 60, float(globals().get("RUN_SESSION_H", 11 + 50 / 60)))   # SETTINGS cell; 11 h 50 min = the longest
END_RESERVE_S = int(globals().get("P3_END_RESERVE_S", 300))     # training stops this long before the session end
PRINT_EVERY_S = 600
RETRY_FAILED = ""            # only after a fix: "all", or a pattern such as "pilot__dcma|main__dcma"
AUTO_RETRY_MAX = 2           # a job failed by a damaged / unreachable weights cache is retried by itself, at most this often
DISK_CLEAN_GB, DISK_STOP_GB, RAM_STOP_GB = 3.5, 2.0, 1.0      # guards, see above
GUARD = globals().setdefault("P3_GUARD_EVENTS", [])             # shown by the END cell


def ram_gb():
    """(available, total) RAM in GB: the SETTINGS cell's container-aware reading, else psutil."""
    f = globals().get("p3_ram_gb")
    if callable(f): return f()
    import psutil; vm = psutil.virtual_memory(); return vm.available / 2**30, vm.total / 2**30


def progress_table():
    st = Qm.load_state(); rows = []
    for jid, s in st.items():
        if s.get("running"):
            n, secs = Qm.progress(jid); spec = json.loads((Qm.JOBS/f"{jid}.json").read_text())
            last = ""
            f = V.RUNS/jid/"train_log.jsonl"
            if f.exists():
                try:
                    r = json.loads(f.read_text().strip().splitlines()[-1])
                    last = (f"val F1* {max(r['raw']['bestf1'], r['ema']['bestf1']):.2f} | no gain for "
                            f"{r.get('es_count', '-')}/{spec.get('patience', '-')} epochs")
                except Exception: pass
            what = ("validation-only evaluation" if spec.get("group") == "v2val" else f"epoch {n} (cap {spec['epochs']}) {last}")
            rows.append(f"    gpu{s.get('worker')} {jid:46s} {s['status']:8s} {what}")
    done = sum(s["status"] == "done" for s in st.values()); act = sum(s["status"] != "deferred" for s in st.values())
    try:
        av, tot = ram_gb(); mem = f" | disk {V.free_gb():.1f} GB free | RAM {tot - av:.1f} of {tot:.1f} GB in use"
    except Exception:
        mem = ""
    return f"{time.strftime('%H:%M')} done {done}/{act}{mem}\n" + "\n".join(rows)


fails, warns = [], []
procs = []
try:
    env = V.bootstrap(BLOCK, need_gpu=True)
    V.require(Qm.STATE.exists(), "queue missing -> run Block 59 first")
    r = subprocess.run([sys.executable, "-c", "import albumentations as a, timm as t; print(a.__version__, t.__version__)"],
                       capture_output=True, text=True, env=Qm.ENV)
    got = tuple(r.stdout.split()[-2:]) if r.returncode == 0 else ("?", "?")
    V.require(got == ("1.4.18", "1.0.11"), f"albumentations/timm are {got} -> run Block 2 first")
    t_start = globals().get("P3_SESSION_T0")                                     # SETTINGS cell: first kernel start
    if not t_start:
        try:
            import psutil; t_start = psutil.Process(os.getpid()).create_time()   # kernel start ~ session start
        except Exception:
            t_start = time.time()
    clock = globals().get("p3_clock") or (lambda t: time.strftime("%H:%M UTC", time.gmtime(t)))
    session_end = t_start + SESSION_H * 3600; deadline = session_end - END_RESERVE_S
    left = (deadline - time.time()) / 3600
    V.require(left > 0.35, f"only {left:.2f} h left in this session")
    session = str(int(t_start))
    print(f"session started {clock(t_start)}; jobs will save their state at {clock(deadline)} ({left:.2f} h from now); "
          f"session end {clock(session_end)}")
    try:                                    # workers started before a kernel restart keep running on their own
        import psutil
        alive = [p.pid for p in psutil.process_iter(["cmdline"]) if p.pid != os.getpid()
                 and any(str(c).endswith("queue_v3.py") for c in (p.info.get("cmdline") or []))
                 and "worker" in (p.info.get("cmdline") or [])]
    except Exception:
        alive = []
    V.require(not alive, f"queue workers started earlier in this session are still running (pid {alive}; was the kernel "
                         f"restarted?): they are not started twice; they save their state and stop by themselves")
    print(f"{Qm.reset_stale(session)} job(s) left 'running' by an earlier session released")
    # Jobs that failed because the pre-trained-weights cache was damaged or unreachable (not because of the experiment)
    # are released for a new attempt: Block 50P has checked and repaired the cache in this session. At most
    # AUTO_RETRY_MAX times per job; each retry is recorded (before it is made) in persist/v3/runall/auto_retry.json.
    ar_f = V.V3/"runall"/"auto_retry.json"
    try:
        ar = json.loads(ar_f.read_text()) if ar_f.exists() else {}
        assert isinstance(ar, dict)
    except Exception as e:
        aside = ar_f.with_name(f"{ar_f.name}.unreadable_{time.strftime('%Y%m%d_%H%M%S')}"); os.replace(ar_f, aside)
        warns.append(f"auto_retry.json unreadable ({type(e).__name__}); kept as {aside.name}; counts start again"); ar = {}
    retried = []
    for jid, s in sorted(Qm.load_state().items()):
        m = p3_env_failure(s.get("last_error")) if s["status"] == "failed" else None
        if not m: continue
        n = len(ar.get(jid, []))
        if n >= AUTO_RETRY_MAX:
            warns.append(f"{jid} failed again because of the weights cache after {n} automatic retries -> left failed: {m[:150]}")
            continue
        ar.setdefault(jid, []).append(dict(session=P3_SESSION_ID, t=time.strftime("%Y-%m-%d %H:%M:%S"), error=m))
        p3_atomic_write(ar_f, json.dumps(ar, indent=1))
        got = Qm.retry_failed("^" + re.escape(jid) + "$")
        V.require(got == [jid], f"automatic retry of {jid} did not release it ({got})")
        retried.append(jid)
        print(f"automatic retry {n + 1}/{AUTO_RETRY_MAX}: {jid} failed because of the weights cache ({m[:140]}) -> pending")
    for jid, s in sorted(Qm.load_state().items()):                 # jobs blocked only because such a run had failed
        mm = re.match(r"the run it evaluates \((.+)\) failed", s.get("last_error") or "") if s["status"] == "failed" else None
        if mm and mm.group(1) in retried:
            print(f"released with it: {Qm.retry_failed('^' + re.escape(jid) + '$')} (waits for {mm.group(1)})")
    if os.environ.get("V3_RETRY_FAILED"): RETRY_FAILED = os.environ["V3_RETRY_FAILED"]   # local smoke tests only
    if RETRY_FAILED:
        print(f"failed jobs released for a new attempt: {Qm.retry_failed(RETRY_FAILED)}")
    ngpu = int(os.environ.get("V3_WORKERS", max(1, env["n_gpu"]))); logs = V.V3/"logs"; logs.mkdir(parents=True, exist_ok=True)
    offs = {g: ((logs/f"worker_gpu{g}.txt").stat().st_size if (logs/f"worker_gpu{g}.txt").exists() else 0) for g in range(ngpu)}
    for g in range(ngpu):
        fh = open(logs/f"worker_gpu{g}_stdout.txt", "a")
        procs.append(subprocess.Popen([sys.executable, str(V.SCRIPTS/"queue_v3.py"), "worker", "--gpu", str(g),
                                       "--deadline", str(deadline), "--session", session],
                                      stdout=fh, stderr=subprocess.STDOUT, env=Qm.ENV, start_new_session=True))
    print(f"{ngpu} worker(s) started\n", flush=True)
    last = time.time(); stopping, cleaned, low_ram = None, False, 0
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(20)
            for g in range(ngpu):
                f = logs/f"worker_gpu{g}.txt"
                if f.exists() and f.stat().st_size > offs[g]:
                    with open(f) as fh: fh.seek(offs[g]); new = fh.read(); offs[g] = fh.tell()
                    for line in new.splitlines():
                        print("  " + line.split(" ", 1)[-1], flush=True)
            if stopping is None:                                         # guards
                free = V.free_gb()
                fx = globals().get("free_exp2_checkpoints")
                if free < DISK_CLEAN_GB and not cleaned and callable(fx) \
                        and globals().get("DELETE_ABLATION_CHECKPOINTS") == "auto":
                    cleaned = True
                    k, got = fx(f"{free:.2f} GB free < {DISK_CLEAN_GB} GB during training")
                    msg = (f"disk guard {time.strftime('%H:%M')}: {free:.1f} GB free -> " +
                           (f"{k} Experiment II ablation checkpoint folders removed ({got / 2**30:.2f} GB; listed in "
                            f"persist/v3/logs/removed_checkpoints.jsonl)" if k else "no Experiment II ablation checkpoints to remove"))
                    print("  " + msg, flush=True); GUARD.append(msg); warns.append(msg); free = V.free_gb()
                try: avail = ram_gb()[0]
                except Exception: avail = float("inf")
                low_ram = low_ram + 1 if avail < RAM_STOP_GB else 0
                why = (f"only {free:.1f} GB of disk free" if free < DISK_STOP_GB else
                       f"only {avail:.1f} GB of RAM available for a minute" if low_ram >= 3 else None)
                if why:
                    msg = (f"guard {time.strftime('%H:%M')}: {why} -> every running job saved its state and the workers "
                           f"stopped early (nothing is lost; the queue continues next session)")
                    print(f"\nGUARD: {why} -> every running job saves its state and the workers stop ...", flush=True)
                    GUARD.append(msg); warns.append(msg)
                    for p in procs:
                        try: os.killpg(p.pid, signal.SIGINT)
                        except ProcessLookupError: pass
                    stopping = time.time()
            elif time.time() - stopping > 240:                           # a worker that does not stop in 4 min
                for p in procs:
                    if p.poll() is None:
                        try: os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        warns.append("a worker had to be killed")
                stopping = float("inf")
            if time.time() - last > PRINT_EVERY_S:
                print(progress_table(), flush=True); last = time.time()
    except KeyboardInterrupt:
        print("\nSTOP requested -> workers save their state (up to ~2 min) ...", flush=True)
        for p in procs:
            try: os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError: pass
        t0 = time.time()
        while any(p.poll() is None for p in procs) and time.time() - t0 < 240: time.sleep(5)
        for p in procs:
            if p.poll() is None: os.killpg(p.pid, signal.SIGKILL); warns.append("a worker had to be killed")
    for g in range(ngpu):                                                   # last events
        f = logs/f"worker_gpu{g}.txt"
        if f.exists() and f.stat().st_size > offs[g]:
            with open(f) as fh: fh.seek(offs[g]); print("\n".join("  " + l.split(" ", 1)[-1] for l in fh.read().splitlines()))
    for g, p in enumerate(procs):                                           # a crashed worker shows its traceback
        if p.returncode not in (0, None, -2, -9, 130):
            f = logs/f"worker_gpu{g}_stdout.txt"
            fails.append(f"worker gpu{g} exited with code {p.returncode}")
            print(f"\n--- worker gpu{g} stdout (last 30 lines) ---\n" + "".join(open(f).readlines()[-30:]))
    print()
    out = Qm.status(verbose=True)
    nf = sum(g["failed"] for g in out.get("groups", {}).values())
    if nf: warns.append(f"{nf} failed job(s): paste the FAILED sections above")
except V.StopBlock as e:
    fails.append(str(e))
V.gate(BLOCK, fails, warns)
