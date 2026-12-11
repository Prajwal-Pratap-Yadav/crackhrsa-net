%%phase3 status BLOCK 62
# ═══════ BLOCK 62 — QUEUE STATUS AND LATEST RESULTS (CPU, seconds; any time, any session) ═══════
import sys, json, importlib
sys.path.insert(0, "/kaggle/working/persist/scripts")
import v3lib as V; importlib.reload(V)
import queue_v3 as Qm; importlib.reload(Qm)
if not Qm.STATE.exists():
    print("queue not created yet (Block 59)")
else:
    Qm.status(verbose=True)
    st = Qm.load_state()
    done = sorted([j for j, s in st.items() if s["status"] == "done" and s["group"] != "pilot"],
                  key=lambda j: st[j].get("t_end", 0))
    print("\nlatest completed runs (C1 checkpoint, T_R1 rule, global accumulation):")
    for j in done[-15:]:
        f = V.RUNS/j/"eval"/"summary.json"
        if not f.exists(): continue
        s = V.read_json(f); c = s["ckpts"]["C1"]; g = c["test"]["rules"]["T_R1"]["global_"]; t = s["train"]
        print(f"  {j:46s} val F1* {c['val']['ods_grid_f1']:6.2f} | test P {g['precision']:6.2f} IoU {g['iou']:6.2f} "
              f"R {g['recall']:6.2f} F1 {g['f1']:6.2f} | AUC-PR {c['test']['auc_pr']:6.2f} | best epoch "
              f"{t['convergence']['best_epoch']}/{t['epochs_run']} ({t['convergence'].get('stop_reason', '-')}) | "
              f"{t['train_hours_total']:.1f} h" + (f" | {len(t['oom_events'])} OOM recoveries" if t.get("oom_events") else ""))
    v2 = sorted(j for j, s in st.items() if s["group"] in ("v2", "v2val"))
    if v2:
        print("\nimproved-model screening (amendment 2; VALIDATION values only, test evaluation held):")
        for j in v2:
            s = st[j]
            if s["group"] == "v2":
                n, _ = Qm.progress(j); t = V.RUNS/j/"train_summary.json"
                c1 = f"val F1* (C1) {V.read_json(t)['best']['bestf1']['value']:6.2f}" if t.exists() else f"epoch {n}"
                print(f"  {j:46s} {s['status']:8s}{' held' if s.get('held') else '     '} {c1}")
            else:
                f = V.RUNS/j/"val_eval.json"
                if f.exists():
                    r = V.read_json(f); ph = r.get("photos")
                    print(f"  {j:46s} {s['status']:8s}       val F1* {r['crops']['ods_grid_f1']:6.2f} | AUC-PR "
                          f"{r['crops']['auc_pr']:6.2f}" + (f" | photographs F1 {ph['rules']['T_R1']['global_']['f1']:6.2f}"
                                                            if ph else ""))
                else:
                    print(f"  {j:46s} {s['status']:8s}")
        if all(st[j]["status"] in ("done", "failed") for j in v2): print("  -> all finished: run Block 67 (CPU)")
    pil = sorted(j for j, s in st.items() if s["group"] == "pilot")
    if pil:
        print("\npilots (validation best F1; the winner per model sets its learning rate / variant):")
        for j in pil:
            v = Qm.pilot_value(j); print(f"  {j:40s} {st[j]['status']:8s} {('%.2f' % v) if v is not None else '-'}")
        for rf in sorted(Qm.JOBS.glob("main__*__deepcrack__s101.resolved.json")):
            r = json.loads(rf.read_text()); print(f"  -> {r['model']:10s} uses {r.get('pilot_choice', {}).get('overrides')}")
    print("\ndisk:")
    for d in ("runs", "resume", "held", "weights", "expI", "recon", "external", "labeling"):
        p = V.V3/d
        if p.exists():
            sz = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**30
            print(f"  v3/{d:10s} {sz:6.2f} GB")
    print(f"  free under /kaggle/working: {V.free_gb():.1f} GB")
