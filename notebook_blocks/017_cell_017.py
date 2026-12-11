%%phase3 status FINAL-ANALYSIS GATE
# ═══════ FINAL-ANALYSIS GATE — decides whether Blocks 63, 65 and 68 run in this session ═══════
# "auto": they run once no job is open (pending / trained) and none has failed, unless the stage ledger shows that they
# already ran on exactly the present results (same evidence fingerprint: every job's status and the sha256 of each of
# its result files); True: they run now (again); False: never. They need about 10-45 min, so they run only if at least
# 1 h is left before the session end (SETTINGS). Everything is read from disk (queue state, result files, ledger).
import json, time
from pathlib import Path
_ev = p3_evidence()
_open, _failed = _ev["open"], _ev["failed"]
_bad_setup = [d["name"] for d in P3_LOG if d["role"] == "setup" and d["outcome"] == "FAIL"]
_end = P3_SESSION_T0 + min(float(RUN_SESSION_H), P3_MAX_SESSION_H) * 3600
_left = (_end - time.time()) / 3600
_auto = RUN_FINAL_ANALYSIS == "auto"
_stage = p3_final_stage()                    # a final analysis left "running" by an earlier run is settled first
_current = _stage.get("status") == "done" and _stage.get("fingerprint") == _ev["fingerprint"]
_want = (not _open and not _failed and not _ev["problems"] and not _current) if _auto else bool(RUN_FINAL_ANALYSIS)
RUN_FINAL = bool(_want and _left >= 1.0 and not _bad_setup)
print(f"open jobs: {len(_open)} | failed jobs: {len(_failed)} | finished: {len(_ev['done'])} | deferred by amendment: "
      f"{len(_ev['deferred'])} | time left before the session end ({p3_clock(_end)}): {_left:.1f} h")
print(f"final analysis in the ledger: {_stage.get('status', 'never run')}"
      + (f" (session {_stage.get('session')}, " + ("on the present results)" if _current else "on earlier results)")
         if _stage else ""))
if _failed: print("failed jobs:", ", ".join(_failed))
for _p in _ev["problems"][:10]: print("  result-file problem:", _p)
if RUN_FINAL:
    _v3 = Path("/kaggle/working/persist/v3")
    _pre = dict(tables=sorted(p.name for p in (_v3/"tables").glob("v[0-9][0-9][0-9]")),
                paper_tables=sorted(p.name for p in (_v3/"paper_tables").glob("v[0-9][0-9][0-9]")),
                records=sorted(p.name for p in Path("/kaggle/working").glob("records_*.zip")))
    def _mark(d):
        _old = d["stages"].get("final_analysis") or {}
        _hist = _old.get("history", [])[-20:] + ([{k: v for k, v in _old.items() if k != "history"}] if _old else [])
        d["stages"]["final_analysis"] = dict(status="running", session=P3_SESSION_ID, started=time.time(),
                                             fingerprint=_ev["fingerprint"], forced=not _auto, pre=_pre, history=_hist)
    p3_ledger_update(_mark)
    print("-> the final analysis runs now: Blocks 63, 65, 68 (then the completion check builds the research archive)")
    p3_archive_reports()                     # so that the Block 68 records zip also holds the session reports
elif _want and _bad_setup:
    print(f"-> the final analysis is due but {', '.join(_bad_setup)} failed: it is not run in this session")
elif _want:
    print("-> the final analysis is due but less than 1 h is left: it runs at the start of the next session (Run All there)")
elif _auto and _current and not _open and not _failed:
    print("-> the final analysis has already run on exactly these results: not repeated (the completion check below "
          "verifies its outputs and the research archive)")
elif _auto and _ev["problems"] and not _open and not _failed:
    print(f"-> every job has finished but {len(_ev['problems'])} result-file problem(s) (above): the final analysis waits "
          "(attach the report)")
elif _auto and _failed and not _open:
    print("-> every job has finished but some failed: the final analysis waits (attach the report; "
          "RUN_FINAL_ANALYSIS = True would run it without them)")
elif _auto:
    print(f"-> the final analysis is not due yet ({len(_open)} job(s) open): the next session continues the queue")
else:
    print("-> the final analysis is switched off (RUN_FINAL_ANALYSIS = False)")
