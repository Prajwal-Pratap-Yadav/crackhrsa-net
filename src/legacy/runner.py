# ═══════════════════════ BLOCK 6 — runner.py ═══════════════════════
"""Launcher used by the per-dataset training blocks.

Handles manual interruption safely: pressing the notebook stop button raises
KeyboardInterrupt here, and we forward SIGINT to the training process group so
the trainer checkpoints itself before exiting. Nothing is lost.
"""
import os, sys, json, time, signal, subprocess, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

PERSIST = Path("/kaggle/working/persist")
RS = PERSIST/"run_state.json"
MIN_TRAIN = {"deepcrack": 250, "crack500": 900, "cracktree": 700, "crackmix": 1900}

ENV = dict(os.environ, NCCL_P2P_DISABLE="1", NCCL_IB_DISABLE="1", PYTHONUNBUFFERED="1",
           OMP_NUM_THREADS="2", PYTHONWARNINGS="ignore", NO_ALBUMENTATIONS_UPDATE="1",
           TORCH_CPP_LOG_LEVEL="ERROR", TORCH_DISTRIBUTED_DEBUG="OFF", GLOG_minloglevel="2",
           TF_CPP_MIN_LOG_LEVEL="3", HF_HUB_DISABLE_PROGRESS_BARS="1",
           HF_HUB_DISABLE_TELEMETRY="1",
           HF_HOME=str(PERSIST/"cache/huggingface"), TORCH_HOME=str(PERSIST/"cache/torch"))


def _state():
    if RS.exists():
        try: return json.load(open(RS))
        except Exception: pass
    return {"runs": {}}


def _save(st):
    tmp = RS.with_suffix(".tmp"); json.dump(st, open(tmp, "w"), indent=2); os.replace(tmp, RS)


def free_gb():
    s = os.statvfs("/kaggle/working"); return s.f_bavail*s.f_frsize/1e9


def has_ckpt(run):
    d = PERSIST/f"checkpoints/{run}"
    return (d/"last.pth").exists() or (d/"last.pth.bak").exists()


def train_one(dataset, run=None, epochs=0, patience=0, seed=42, ablation="", save_every_s=240):
    run = run or dataset
    st = _state(); st.setdefault("runs", {})
    if st["runs"].get(run, {}).get("status") == "complete":
        print(f"[{run}] already COMPLETE (best {st['runs'][run].get('best',0):+.2f}) — nothing to do")
        return "complete"

    mf = PERSIST/f"data/{dataset}.json"
    if not mf.exists():
        print(f"[{run}] manifest missing — run the dataset-build block first"); return "error"
    n = len(json.load(open(mf))["train"])
    if n < MIN_TRAIN.get(dataset, 1):
        print(f"[{run}] SKIPPED: only {n} train images (need >= {MIN_TRAIN[dataset]})")
        return "error"
    if free_gb() < 5:
        print(f"[{run}] LOW DISK {free_gb():.1f} GB — free space first"); return "error"

    print(f"{'='*72}\n[{run}] {n} train imgs | {'RESUMING' if has_ckpt(run) else 'fresh start'} "
          f"| disk {free_gb():.1f} GB")
    print("Press the stop button any time — it checkpoints and resumes exactly.\n" + "="*72,
          flush=True)
    st["runs"][run] = {"status": "in_progress"}; _save(st)

    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
           "--nproc_per_node=2", "--log_dir", "/tmp/tdlog", "--redirects", "0", "--tee", "0",
           str(PERSIST/"scripts/train.py"), "--dataset", dataset, "--run_name", run,
           "--seed", str(seed), "--save_every_s", str(save_every_s)]
    if epochs:   cmd += ["--max_epochs", str(epochs)]
    if patience: cmd += ["--patience", str(patience)]
    if ablation: cmd += ["--ablation", ablation]

    proc = subprocess.Popen(cmd, env=ENV, start_new_session=True)
    interrupted = False
    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        print("\n>> stop requested — telling the trainer to checkpoint "
              "(allow up to 5 minutes)...", flush=True)
        try: os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except Exception: pass
        try:
            rc = proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            print(">> still running; sending SIGTERM", flush=True)
            try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception: pass
            try: rc = proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                print(">> forcing SIGKILL (mid-epoch checkpoint is still on disk)", flush=True)
                try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception: pass
                rc = -9

    # completion is decided by the trainer's own summary, never by the return
    # code: torchrun remaps a worker sys.exit(7) to rc=1.
    summ = PERSIST/f"logs/{run}_summary.json"
    info = json.load(open(summ)) if summ.exists() else {}
    st = _state(); st.setdefault("runs", {})
    if info.get("complete"):
        st["runs"][run] = {"status": "complete", "best": info.get("best", 0),
                           "epochs": info.get("last_epoch", -1)+1}
        _save(st)
        print(f"\n[{run}] COMPLETE — best val margin {info.get('best',0):+.2f} "
              f"after {info.get('last_epoch',-1)+1} epochs")
        return "complete"
    if has_ckpt(run):
        st["runs"][run] = {"status": "in_progress", "best": info.get("best", 0),
                           "next_epoch": info.get("next_epoch", 0),
                           "reason": "manual stop" if interrupted else info.get("reason", ""),
                           "rc": rc}
        _save(st)
        print(f"\n[{run}] PAUSED at epoch {info.get('next_epoch','?')} — "
              f"re-run this block to continue from exactly here")
        return "paused"
    st["runs"][run] = {"status": "error", "rc": rc}; _save(st)
    print(f"\n[{run}] ERROR rc={rc} and no usable checkpoint")
    return "error"
