%%phase3 status END
# ═══════ END OF SESSION — summary, what to do now, and a copy of every session report in the persistent records ═══════
import os, glob, time
from pathlib import Path
_zips = sorted(glob.glob("/kaggle/working/records_*.zip"))
print("session summary:")
for _d in P3_LOG:
    print(f"  {_d['name']:22s} {_d['outcome']:8s} {_d['why'][:150]}")
_bad = [_d["name"] for _d in P3_LOG if _d["outcome"] == "FAIL"]
_bad_setup = [_d["name"] for _d in P3_LOG if _d["outcome"] == "FAIL" and _d["role"] == "setup"]
_end = P3_SESSION_T0 + min(float(RUN_SESSION_H), P3_MAX_SESSION_H) * 3600
try:                                         # queue workers still alive (started before a kernel restart)
    import psutil
    _live = [p.pid for p in psutil.process_iter(["cmdline"]) if p.pid != os.getpid()
             and any(str(c).endswith("queue_v3.py") for c in (p.info.get("cmdline") or []))
             and "worker" in (p.info.get("cmdline") or [])]
except Exception:
    _live = []
if P3_GUARD_EVENTS:
    print("\nguards in this session:")
    for _g in P3_GUARD_EVENTS: print("  " + _g)
if P3_NOTES:
    print("\nnotes (stage ledger / weights cache):")
    for _g in P3_NOTES: print("  " + _g)
_stages = p3_ledger_load()["stages"]                   # from disk: the stage ledger
_fa, _ra = _stages.get("final_analysis") or {}, _stages.get("research_archive") or {}
print(f"\nfinal analysis: {_fa.get('status', 'not run yet')}" + (f" (session {_fa.get('session')})" if _fa else ""))
_zip = Path("/kaggle/working")/_ra.get("file", "-")
print("research archive: " + (f"{_zip} ({_ra['bytes'] / 2**20:.1f} MB, sha256 {_ra['sha256']})"
                              if _ra.get("status") == "done" and _zip.is_file() else "not built yet (see BLOCK 69)"))
print(f"\nsession report: {REPORT}")
if _live:
    print(f"QUEUE WORKERS ARE STILL TRAINING (pid {_live}; started before a kernel restart). They save their state and stop by")
    print(f"themselves before the session end ({p3_clock(_end)}). Leave the session running until then, then download the")
    print("session report, attach it to the chat, and press Stop Session.")
elif _bad_setup:
    print(f"NOTHING WAS TRAINED: {', '.join(_bad_setup)} failed.")
    print("1. press Run All once more now (an install or a download may have failed for a moment)")
    print("2. if it fails again: download the session report from the Output panel (/kaggle/working), attach it to the "
          "chat, and press Stop Session")
else:
    if _bad: print(f"failed in this session: {', '.join(_bad)} (details in the report)")
    print("everything of this session is saved in the persistent files.")
    print("1. download the session report from the Output panel (/kaggle/working) and attach it to the chat"
          + (f", together with {Path(_zips[-1]).name}" if RUN_FINAL and _zips else ""))
    if _ra.get("status") == "done" and _zip.is_file() and _ra.get("session") == P3_SESSION_ID:
        print(f"   also download {_zip.name} and keep it: the complete research archive (attach it only if it is small)")
    print(f"2. press Stop Session now (session end {p3_clock(_end)}; Kaggle's limit {p3_clock(P3_SESSION_T0 + 43200)})")
print("every session report is also kept in /kaggle/working/persist/v3/logs/session_reports (copied now; never deleted)")
_ = p3_archive_reports()
