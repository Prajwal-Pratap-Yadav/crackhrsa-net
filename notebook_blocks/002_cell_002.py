# ═══════ SETTINGS — the only cell to edit; then press Run All ═══════
RUN_SESSION_H = 11 + 50 / 60  # the session lasts 11 h 50 min: training stops 5 min earlier, every running job saves its
                              # state, the status is printed, and at 11 h 50 min the report is ready -> press Stop Session
                              # (Kaggle's limit is 12 h; 11 h 50 min is the longest allowed value)
RUN_TRAINING = True           # False: no training this session (status only, plus the final tables if due or forced)
RUN_FINAL_ANALYSIS = "auto"   # "auto": final tables (Blocks 63, 65, 68) once the queue is finished; True: also now; False: never

# ── machinery below: do not edit ──────────────────────────────────────────────────────────────────────────────
# Every block cell starts with  %%phase3 <role> <name>.  Roles: setup (Blocks 1, 2, 00, 50, 50P: always run);
# training (59I, 61: only with RUN_TRAINING and only if every earlier block passed); status (62, 62S, gate, completion
# check, END: always run); final (63, 65, 68: only when the gate cell sets RUN_FINAL, every setup block passed and no
# earlier final block failed in this run).
# A block FAILS when it raises an error or prints '... GATE: FAIL'; the failure is recorded and Run All goes on with
# the blocks that are still allowed. Everything a block prints is also written to the session report (REPORT).
# Every block's outcome is also written, at once and atomically, to the stage ledger persist/v3/runall/ledger.json,
# which survives kernel restarts and session ends; the gate and the completion check read their evidence from the
# ledger and from the result files on disk, never from variables of an earlier run of a cell.
import os, sys, io, re, json, math, time, hashlib, contextlib, traceback
from pathlib import Path
from IPython import get_ipython
from IPython.core.magic import register_cell_magic
P3_MAX_SESSION_H = 11 + 50 / 60   # longest allowed session: 10 min before Kaggle's 12-h limit
P3_END_RESERVE_S = 300            # training stops this long before the session end (state saved, status, report)
RUN_FINAL = False                 # set by the FINAL-ANALYSIS GATE cell
P3_SAFETY_OK = False              # set by the SAFETY CHECK cell; every block is skipped until it is True
P3_LOG = []                       # one entry per block: name, role, outcome (ok / FAIL / skipped), reason
P3_GUARD_EVENTS = []              # disk / RAM guard actions of Block 61, shown by the END cell
P3_NOTES = []                     # ledger / cache-repair notes of this run, shown by the END cell
REPORT = Path("/kaggle/working")/f"session_report_{time.strftime('%Y%m%d_%H%M')}.txt"
_GATE_FAIL = re.compile(r"(?m)^\s*\[?BLOCK [0-9A-Z]+\]? GATE:? FAIL")


def _p3_session_t0():
    """Start of this Kaggle session, as early as the container shows it: the earliest of this kernel's start, its parent
    process (the notebook server) and the container's first process, each counted if it lies within 1 h before this
    kernel's start, and of the first estimate of this session kept in /tmp (which lasts exactly one session; counted
    within 12 h). So a kernel restart does not move the end of the session."""
    cand = {}
    try:
        import psutil
        me = psutil.Process(os.getpid()); k = me.create_time(); cand["kernel start"] = k
        for lab, get in (("notebook server start", me.parent), ("container start", lambda: psutil.Process(1))):
            try:
                pr = get()
                if pr is not None and k - 3600 <= pr.create_time() <= k + 1: cand[lab] = pr.create_time()
            except Exception:
                pass
    except Exception:
        k = time.time(); cand["kernel start"] = k
    f = Path("/tmp/phase3_session_t0")
    try:
        v = float(f.read_text())
        if k - 12 * 3600 < v <= k + 1: cand["first estimate of this session"] = v
    except Exception:
        pass
    lab, t0 = min(cand.items(), key=lambda kv: kv[1])
    try:
        if "first estimate of this session" not in cand: f.write_text(repr(t0))
    except Exception:
        pass
    return t0, lab, k


def p3_ram_gb():
    """(available, total) RAM in GB of this container: the cgroup limit (v2 or v1) minus the memory in use without the
    reclaimable page cache, when such a limit exists; otherwise psutil's view of the machine."""
    import psutil
    vm = psutil.virtual_memory(); avail, tot = vm.available / 2**30, vm.total / 2**30
    def rd(p):
        try: return Path(p).read_text().strip()
        except Exception: return ""
    for lim_f, use_f, stat_f, key in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "inactive_file"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
             "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file")):
        lim, use = rd(lim_f), rd(use_f)
        if not (lim.isdigit() and use.isdigit()): continue
        lim, use = int(lim) / 2**30, int(use) / 2**30
        if not 0 < lim < tot * 1.5: continue                      # no real limit
        inact = 0.0
        for l in rd(stat_f).splitlines():
            k, _, v = l.partition(" ")
            if k == key and v.strip().isdigit(): inact = int(v) / 2**30
        return min(avail, lim - max(0.0, use - inact)), min(tot, lim)
    return avail, tot


def p3_clock(t):
    """A time stamp as UTC and India time (IST, UTC+5:30)."""
    return f"{time.strftime('%H:%M', time.gmtime(t))} UTC = {time.strftime('%H:%M', time.gmtime(t + 5.5 * 3600))} IST"


def p3_hm(h):
    m = int(round(float(h) * 60)); return f"{m // 60} h {m % 60:02d} min"


def p3_archive_reports():
    """Copies every session report into persist/v3/logs/session_reports (part of the Block 68 records zip); never deletes."""
    import glob, shutil
    arch = Path("/kaggle/working/persist/v3/logs/session_reports")
    try:
        arch.mkdir(parents=True, exist_ok=True)
        for f in sorted(glob.glob("/kaggle/working/session_report_*.txt")):
            dst = arch/Path(f).name
            if not dst.exists() or dst.stat().st_size < Path(f).stat().st_size: shutil.copy2(f, dst)
    except Exception as e:
        print(f"  (copy of the session reports failed: {e}; they are still in /kaggle/working)")
    return arch


P3_SESSION_T0, P3_T0_SOURCE, P3_KERNEL_T0 = _p3_session_t0()
P3_SESSION_ID = time.strftime("%Y%m%d_%H%M", time.gmtime(P3_SESSION_T0))   # one id per Kaggle session (kept by restarts)
P3_V3 = Path("/kaggle/working/persist/v3")
P3_DIR = P3_V3/"runall"                   # stage ledger, automatic-retry record, cache inventory (never deleted)
P3_LEDGER = P3_DIR/"ledger.json"


def p3_atomic_write(path, data):
    """Writes the whole file or nothing: a temporary file in the same folder, flushed to disk, then renamed in one step."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    raw = data.encode() if isinstance(data, str) else bytes(data)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with open(tmp, "wb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists(): tmp.unlink()                   # only after a failed write: no partial file is left
    try:
        fd = os.open(path.parent, os.O_RDONLY); os.fsync(fd); os.close(fd)
    except OSError:
        pass


def p3_ledger_load():
    """The stage ledger. One that cannot be read is set aside under a new name (never deleted) and its backup, or a new
    ledger, is used: everything it records can be derived again from the result files, so the worst case is that a
    finished final analysis or research archive is made once more."""
    bak = P3_LEDGER.with_name(P3_LEDGER.name + ".bak")
    for f in (P3_LEDGER, bak):
        if not f.exists(): continue
        try:
            d = json.loads(f.read_text())
            if not (isinstance(d, dict) and d.get("format") == 1 and isinstance(d.get("sessions"), dict)
                    and isinstance(d.get("stages"), dict)):
                raise ValueError("not a phase-3 stage ledger")
            if f is bak: P3_NOTES.append(f"stage ledger restored from its backup {bak.name}")
            return d
        except Exception as e:
            aside = f.with_name(f"{f.name}.unreadable_{time.strftime('%Y%m%d_%H%M%S')}")
            os.replace(f, aside)
            msg = f"stage ledger {f.name} could not be read ({type(e).__name__}: {e}); kept as {aside.name}"
            P3_NOTES.append(msg); print("NOTE: " + msg)
    return {"format": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "sessions": {}, "stages": {}}


def p3_ledger_update(fn):
    """Reads the ledger, applies fn(ledger), keeps the previous version as ledger.json.bak and writes the new one atomically."""
    d = p3_ledger_load(); out = fn(d)
    if P3_LEDGER.exists(): p3_atomic_write(P3_LEDGER.with_name(P3_LEDGER.name + ".bak"), P3_LEDGER.read_bytes())
    p3_atomic_write(P3_LEDGER, json.dumps(d, indent=1, sort_keys=True))
    return out


def p3_session_blocks(ledger, sid):
    """{block name: its last recorded run} for one session of the ledger."""
    out = {}
    for r in (ledger.get("sessions", {}).get(sid) or {}).get("runs", []): out[r["block"]] = r
    return out


def p3_final_stage():
    """The final-analysis stage of the ledger. A run that the gate marked 'running' is settled first: 'done' when Blocks
    63, 65 and 68 of that run all passed (recorded in the ledger after the gate's mark) and each wrote a new output
    (tables/vNNN, paper_tables/vNNN, records_*.zip); 'failed' when one of them failed; 'interrupted' otherwise (for
    example a kernel that died during Block 63). So a finished final analysis is never repeated after a restart, and
    an unfinished one is run again."""
    led = p3_ledger_load(); stage = led["stages"].get("final_analysis") or {}
    if stage.get("status") != "running": return stage
    runs = p3_session_blocks(led, stage["session"]); now = time.time()
    res = {b: runs.get(b) if (runs.get(b) or {}).get("start", 0) >= stage["started"] - 1 else None
           for b in ("BLOCK 63", "BLOCK 65", "BLOCK 68")}
    out = {b: (r or {}).get("outcome") for b, r in res.items()}
    if any(v == "FAIL" for v in out.values()):
        new = dict(stage, status="failed", checked=now,
                   why="; ".join(f"{b} failed: {(res[b] or {}).get('why', '')[:200]}" for b, v in out.items() if v == "FAIL"))
    elif not all(v == "ok" for v in out.values()):
        new = dict(stage, status="interrupted", checked=now, why=f"not every final block finished: {out}")
    else:
        def fresh(root, pre):
            v = sorted(p.name for p in (P3_V3/root).glob("v[0-9][0-9][0-9]") if p.is_dir() and p.name not in set(pre))
            return f"{root}/{v[-1]}" if v else None
        tv, pv = fresh("tables", stage["pre"]["tables"]), fresh("paper_tables", stage["pre"]["paper_tables"])
        rz = sorted(set(p.name for p in Path("/kaggle/working").glob("records_*.zip")) - set(stage["pre"]["records"]))
        miss = [m for m, ok in (("Block 63 passed but wrote no new tables/vNNN", tv), ("Block 65 passed but wrote no new "
                "paper_tables/vNNN", pv), ("Block 68 passed but wrote no new records_*.zip", rz)) if not ok]
        new = (dict(stage, status="failed", checked=now, why="; ".join(miss)) if miss else
               dict(stage, status="done", finished=now, tables=tv, paper_tables=pv, records=rz[-1]))
    p3_ledger_update(lambda d: d["stages"].__setitem__("final_analysis", new))
    msg = {"done": f"final analysis of session {new['session']} completed: {new.get('tables')}, {new.get('paper_tables')}, "
                   f"{new.get('records')}",
           "failed": f"final analysis of session {new['session']} FAILED: {new.get('why')}",
           "interrupted": f"final analysis of session {new['session']} did not finish ({new.get('why')}): it runs again"}
    print(msg[new["status"]])
    return new


# Failures caused by a damaged or unreachable pre-trained-weights cache (not by the experiment). Both parts must match:
# the error names the model cache / hub, and it is a corruption or download error. Block 61 retries such jobs by itself.
_P3_ENV_WHERE = re.compile(r"cache/huggingface|cache/torch|huggingface_hub|hf_hub_download|from_pretrained|timm/models/_hub"
                           r"|load_state_dict_from_hf|load_pretrained")
_P3_ENV_WHAT = re.compile(r"is not a valid JSON file|header too small|Error while deserializing header|invalid JSON in header"
                          r"|Consistency check failed|LocalEntryNotFoundError|OfflineModeIsEnabled|HfHubHTTPError"
                          r"|ConnectionError|ConnectTimeout|ReadTimeout|MaxRetryError|IncompleteRead|ChunkedEncodingError"
                          r"|PytorchStreamReader failed|unexpected EOF|EOFError|incomplete metadata|No such file or directory"
                          r".{0,200}(?:snapshots|blobs)")


def p3_env_failure(text):
    """The line of an error text that shows a pre-trained-weights cache / download failure, or None."""
    t = text or ""
    if not (_P3_ENV_WHERE.search(t) and _P3_ENV_WHAT.search(t)): return None
    for line in reversed(t.splitlines()):
        if _P3_ENV_WHAT.search(line): return line.strip()[:300]
    return _P3_ENV_WHAT.search(t).group(0)


def p3_evidence():
    """Everything the gate and the completion check decide from, read from disk: the queue state and every run's result
    files. Returns dict(open, failed, deferred, done, problems, fingerprint, n_files). A done run must have its result
    files, non-empty and readable, with finite headline metrics; the fingerprint is a sha256 over every job's status and
    the sha256 of each of its result files, so any change of a result changes it."""
    def dig(d, keys):
        for k in keys:
            if not isinstance(d, dict) or k not in d: return None
            d = d[k]
        return d
    qd = P3_V3/"queue"; runs = P3_V3/"runs"
    st = json.loads((qd/"state.json").read_text())
    TR = ("best", "bestf1", "value")
    EV = [("ckpts", "C1", "test", "rules", "T_R1", "global_", k) for k in ("precision", "iou", "recall", "f1")] + \
         [("ckpts", "C1", "val", "ods_grid_f1")]
    out = dict(open=[], failed=[], deferred=[], done=[], problems=[], n_files=0)
    h = hashlib.sha256()
    for jid in sorted(st):
        s = st[jid]; status = s.get("status"); grp = s.get("group") or jid.split("__")[0]
        h.update(f"{jid}|{status}|{bool(s.get('held'))}|{bool(s.get('released'))}\n".encode())
        if status == "deferred": out["deferred"].append(jid); continue
        if status in ("pending", "running", "trained") or s.get("running"): out["open"].append(jid); continue
        if status == "failed": out["failed"].append(jid); continue
        if status != "done": out["problems"].append(f"{jid}: unknown queue status {status!r}"); continue
        out["done"].append(jid)
        if grp == "pilot": req = [("train_summary.json", [TR])]
        elif grp == "v2val": req = [("val_eval.json", [("crops", "ods_grid_f1"), ("crops", "auc_pr")])]
        elif grp == "v2" and not s.get("released"): req = [("train_summary.json", [TR])]      # test evaluation held
        else: req = [("train_summary.json", [TR]), ("eval/summary.json", EV)]
        for fn, keys in req:
            f = runs/jid/fn
            try:
                raw = f.read_bytes()
            except OSError:
                out["problems"].append(f"{jid}: {fn} missing"); continue
            if not raw.strip():
                out["problems"].append(f"{jid}: {fn} is empty"); continue
            out["n_files"] += 1; h.update(f"{jid}|{fn}|{hashlib.sha256(raw).hexdigest()}\n".encode())
            try:
                d = json.loads(raw)
            except Exception as e:
                out["problems"].append(f"{jid}: {fn} is not valid JSON ({type(e).__name__})"); continue
            for k in keys:
                v = dig(d, k)
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    out["problems"].append(f"{jid}: {fn} {'.'.join(k)} = {v!r} (missing or not a finite number)")
    out["fingerprint"] = h.hexdigest()
    return out


class _Tee(io.TextIOBase):
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for t in self.streams:
            try: t.write(s)
            except Exception: pass
        return len(s)
    def flush(self):
        for t in self.streams:
            try: t.flush()
            except Exception: pass


def _p3_skip_reason(role, ns):
    """None: the block runs. Otherwise the reason why it is skipped."""
    if not ns.get("P3_SAFETY_OK"): return "the SAFETY CHECK did not pass"
    bad = [d["name"] for d in ns["P3_LOG"] if d["outcome"] == "FAIL" and d["role"] in ("setup", "training")]
    bad_setup = [d["name"] for d in ns["P3_LOG"] if d["outcome"] == "FAIL" and d["role"] == "setup"]
    if role == "training":
        if not ns.get("RUN_TRAINING", True): return "RUN_TRAINING = False"
        if bad: return f"not started because {', '.join(bad)} failed"
    if role == "final":
        if bad_setup: return f"not run because {', '.join(bad_setup)} failed"
        if not ns.get("RUN_FINAL", False): return "the final analysis is not due in this session"
        bad_final = [d["name"] for d in ns["P3_LOG"] if d["outcome"] == "FAIL" and d["role"] == "final"]
        if bad_final: return f"not run because {', '.join(bad_final)} failed (no export of incomplete tables)"
    return None


def _p3_record(name, role, outcome, why, t_start):
    """Writes one block's outcome to the stage ledger (session P3_SESSION_ID)."""
    def f(d):
        ses = d["sessions"].setdefault(P3_SESSION_ID, dict(t0=P3_SESSION_T0, t0_source=P3_T0_SOURCE, runs=[]))
        ses["runs"].append(dict(block=name, role=role, outcome=outcome, why=(why or "")[:800], start=round(t_start, 1),
                                end=round(time.time(), 1), kernel=round(P3_KERNEL_T0, 1), report=Path(REPORT).name))
    p3_ledger_update(f)


@register_cell_magic
def phase3(line, cell):
    """%%phase3 <setup|training|status|final> <name>"""
    ns = get_ipython().user_ns; words = line.split()
    role = words[0] if words else "status"; name = " ".join(words[1:]) or "block"
    if role not in ("setup", "training", "status", "final"): raise ValueError(f"%%phase3: unknown role {role!r}")
    ns.setdefault("P3_LOG", []); t_start = time.time()
    with open(ns.get("REPORT", REPORT), "a", buffering=1) as fh:
        fh.write(f"\n{'=' * 110}\n{name}   ({time.strftime('%Y-%m-%d %H:%M:%S')} UTC)\n{'=' * 110}\n")
        why = _p3_skip_reason(role, ns)
        if why:
            msg = f"{name}: skipped ({why})"; print(msg); fh.write(msg + "\n"); outcome = "skipped"
        else:
            buf = io.StringIO()
            with contextlib.redirect_stdout(_Tee(sys.stdout, fh, buf)), contextlib.redirect_stderr(_Tee(sys.stderr, fh, buf)):
                res = get_ipython().run_cell(cell, store_history=False)
            e = res.error_before_exec or res.error_in_exec
            if e is not None:
                fh.write("ERROR in this block:\n" + "".join(traceback.format_exception(type(e), e, e.__traceback__)))
            why = f"{type(e).__name__}: {e}" if e is not None else ("GATE: FAIL" if _GATE_FAIL.search(buf.getvalue()) else "")
            outcome = "FAIL" if why else "ok"
            if why:
                msg = f"\n>>> {name}: FAIL ({why[:200]}) -> recorded; the END cell says what to do"
                print(msg); fh.write(msg + "\n")
        ns["P3_LOG"].append(dict(name=name, role=role, outcome=outcome, why=why))
        if not ns.get("P3_SAFETY_OK"): return     # not the persistent Phase-3 notebook: nothing is written there
        try:
            _p3_record(name, role, outcome, why, t_start)
        except Exception as e:                     # not hidden: recorded as a failed setup step (no training, no final tables)
            msg = (f">>> LEDGER: the outcome of {name} could not be written to {P3_LEDGER} ({type(e).__name__}: {e}) -> "
                   f"recorded as a failure; the END cell says what to do")
            print(msg); fh.write(msg + "\n")
            ns["P3_LOG"].append(dict(name="STAGE LEDGER", role="setup", outcome="FAIL", why=f"{type(e).__name__}: {e}"))


print(f"settings: session {p3_hm(min(float(RUN_SESSION_H), P3_MAX_SESSION_H))} | training {RUN_TRAINING} | "
      f"final analysis {RUN_FINAL_ANALYSIS}")
print(f"session report: {REPORT} | session {P3_SESSION_ID} | stage ledger: {P3_LEDGER}")
