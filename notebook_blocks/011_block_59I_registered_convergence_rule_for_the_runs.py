%%phase3 training BLOCK 59I
# ═══════ BLOCK 59I — REGISTERED CONVERGENCE RULE FOR THE RUNS OF AMENDMENT 6 (CPU, seconds; every session, before Block 61) ═══════
# The rule registered in PREREG.json (plan_v3.CONVERGENCE["action"]): "runs that reach the cap without early stopping are
# flagged (T14); if more than a quarter of the runs of a model x dataset reach the cap, those runs are repeated with a
# 1.5x cap (same seeds, same everything else) as a recorded amendment, and both are reported". With <= 3 seeds per
# model x dataset this means: every capped run of such a pair is repeated.
# This block applies the rule to the finished runs of amendment 6 (and of later amendments), exactly as Block 59D did
# for the main runs (amendment 2): the repeat is the identical resolved spec with the cap x 1.5 (group cap15). A repeat
# that reaches its new cap again is reported as such (no further repeat is registered).
# Queue order after this block: what is open at priorities 1-5 (deferred evaluations, U-Net + crack-free windows,
# U-Net CrackMix seeds), then the repeats (priority 6), then the rest of amendment 6 (ASA ablation 7, U-Net + path on
# DeepCrack 8, SegFormer-B2 9).
# Safe to run every session: it adds only repeats that are not queued yet, and writes an amendment only when it adds one.
import os, sys, json, time, hashlib, importlib
sys.path.insert(0, "/kaggle/working/persist/scripts")
import v3lib as V; importlib.reload(V)
import plan_v3 as P; importlib.reload(P)
import queue_v3 as Qm; importlib.reload(Qm)
BLOCK = "BLOCK 59I"
REPEAT_PRIORITY = 6

fails, warns = [], []
try:
    V.bootstrap(BLOCK)
    amds = sorted(V.PREREG.glob("AMENDMENT_*.json")); recs = [(a, V.read_json(a)) for a in amds]
    A6 = [(a, r) for a, r in recs if r.get("abl_key")]
    V.require(bool(A6), "amendment 6 (Block 59H) not found")
    a6f, a6 = A6[-1]
    st = Qm.load_state()
    try:
        import psutil; this_session = str(int(psutil.Process(os.getpid()).create_time()))
    except Exception:
        this_session = None
    live = []
    for j, s in st.items():
        if not s.get("running"): continue
        alive = False
        try: os.kill(int(s.get("pid") or 0), 0); alive = bool(s.get("pid"))
        except Exception: alive = False
        if alive and (this_session is None or s.get("session") == this_session): live.append(j)
    V.require(not live, f"a worker of this session is running ({live}): stop Block 61 first")

    # runs covered: every job of amendment 6 and of the amendments written by this block
    covered = list(a6["jobs"]) + [j for _, r in recs if r.get("cap_rule_key") for j in r.get("repeat_of", {}).values()]
    pairs = {}
    for j, s in st.items():                                    # every finished run (not a repeat) of the same pairs
        if s["group"] in ("cap15", "pilot", "v2", "v2val") or s["status"] not in ("done", "trained"): continue
        ts = V.RUNS/j/"train_summary.json"
        if not ts.exists(): continue
        pairs.setdefault((s["group"], j.split("__")[1], s["dataset"]), []).append(j)
    a6_pairs = {k for k, v in pairs.items() if any(j in covered for j in v)}
    capped, flagged_only, decisions = [], [], {}
    for k in sorted(a6_pairs):
        runs = pairs[k]
        cv = {j: V.read_json(V.RUNS/j/"train_summary.json")["convergence"] for j in runs}
        cap = [j for j in runs if cv[j].get("stop_reason") == "max_epochs"]
        frac = len(cap) / len(runs)
        decisions[f"{k[0]}|{k[1]}|{k[2]}"] = dict(runs=sorted(runs), capped=sorted(cap), fraction=round(frac, 3),
                                                   repeat=bool(cap) and frac > 0.25)
        if cap and frac > 0.25: capped += [(k, j, cv[j]) for j in cap]
        elif cap: flagged_only += cap
    specs, info = {}, {}
    for k, j, c in capped:
        rid = Qm.JOBS/f"{j}.resolved.json"
        V.require(rid.exists(), f"{j}: resolved spec missing")
        rs = P.cap_repeat_spec(json.loads(rid.read_text()))
        if rs["id"] in st: continue                                          # queued by an earlier run of this block
        specs[rs["id"]] = rs
        info[rs["id"]] = dict(reference=j, cap_from=int(c["max_epochs"]), cap_to=int(rs["epochs"]), best_epoch=int(c["best_epoch"]),
                              gain_last_quarter=round(float(c.get("gain_last_quarter", float("nan"))), 3))
    # target priorities: amendment-6 jobs keep their registered priority up to 5; 6 and above move one down
    pr6 = a6.get("priorities", {})
    active = {}
    for j, s in st.items():
        if s["status"] not in ("pending", "trained"): continue
        if j in pr6: active[j] = int(pr6[j]) if int(pr6[j]) <= 5 else int(pr6[j]) + 1
        elif s["group"] == "cap15": active[j] = REPEAT_PRIORITY
        else: active[j] = s["priority"]
    order = list(specs)
    for j in order: active[j] = REPEAT_PRIORITY
    open_before = sorted(j for j, s in st.items() if s["status"] in ("pending", "trained"))
    rep = Qm.apply_plan(active, specs, restart_groups=())
    st = Qm.load_state()
    lost = [j for j in open_before if st[j]["status"] == "deferred"]
    if lost: fails.append(f"open jobs were deferred: {lost}")
    print("registered convergence rule, per model x dataset of amendment 6 (capped = reached the cap without early stopping):")
    for kk, d in decisions.items():
        print(f"  {kk:44s} runs {len(d['runs'])} capped {len(d['capped'])} ({d['fraction']:.2f}) -> "
              f"{'REPEAT the capped run(s) with a 1.5x cap' if d['repeat'] else ('flag' if d['capped'] else 'nothing')}")
    if order:
        n = len(amds) + 1
        key = hashlib.sha256(json.dumps(sorted((j, V.spec_hash(specs[j])) for j in order)).encode()).hexdigest()[:16]
        rec = dict(amendment=n, created=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                   reason="application of the registered convergence rule (PREREG, plan_v3.CONVERGENCE['action']) to "
                          "finished runs of amendment 6: more than a quarter of the runs of these model x dataset pairs "
                          "reached the epoch cap without early stopping, so each capped run is repeated with a 1.5x cap "
                          "(same seed, same everything else), as amendment 2 did for the main runs. Both runs are reported; "
                          "the comparisons use the repeat (Block 63 USE_CAP_REPEATS). Queue: open priorities 1-5 first, the "
                          "repeats at 6, the rest of amendment 6 moved from 6/7/8 to 7/8/9.",
                   rule=P.CONVERGENCE["action"], decisions=decisions, jobs=order, repeat_of={j: info[j]["reference"] for j in order},
                   settings_from=info, priorities={j: active[j] for j in sorted(active)},
                   spec_hashes={j: V.spec_hash(specs[j]) for j in order}, scripts=V.script_hashes(),
                   previous_amendments={a.name: hashlib.sha256(a.read_bytes()).hexdigest() for a in amds}, cap_rule_key=key,
                   **{k_: sorted(v) for k_, v in rep.items()})
        af = V.write_json(rec, V.PREREG/f"AMENDMENT_{n:02d}.json"); h = hashlib.sha256(af.read_bytes()).hexdigest()
        with open(V.PREREG/"amendments.log", "a") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + f"AMENDMENT {n:02d} (registered convergence rule, amendment-6 runs): "
                     f"{len(order)} repeat(s) with a 1.5x cap; sha256 {h}\n")
        print(f"\nAMENDMENT written: {af}\n  sha256 = {h}\n  -> upload it next to the other amendments")
        print("\nrepeats queued (priority 6):")
        for j in order:
            i = info[j]; print(f"  {j:46s} of {i['reference']} | cap {i['cap_from']} -> {i['cap_to']} | best epoch "
                               f"{i['best_epoch']} | val gain in the last quarter {i['gain_last_quarter']:+.3f}")
    else:
        print("\nno new repeat needed (every capped run of a triggering pair is already queued or none is capped)")
    if flagged_only: print(f"flagged only (pair below the quarter threshold): {flagged_only}")
    if rep.get("reprioritised"): print(f"re-prioritised: {len(rep['reprioritised'])} job(s)")
    print("\nopen jobs, in the order they will run:")
    for j in sorted((j for j, s in st.items() if s["status"] in ("pending", "trained")), key=lambda j: (st[j]["priority"], st[j]["order"])):
        n_, _ = Qm.progress(j); sp = json.loads((Qm.JOBS/f"{j}.json").read_text())
        print(f"  prio {st[j]['priority']}  {j:46s} {st[j]['status']:8s} epoch {n_}/{sp['epochs']}")
    print(); Qm.status(verbose=False)
    if V.free_gb() < 4.0: warns.append(f"only {V.free_gb():.1f} GB free: in Block 00 set DELETE_ABLATION_CHECKPOINTS = True")
except V.StopBlock as e:
    fails.append(str(e))
V.gate(BLOCK, fails, warns)
