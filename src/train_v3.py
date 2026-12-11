# ═══════════════════════ BLOCK 53 — train_v3.py (Phase 3 single-GPU trainer) ═══════════════════════
"""One training job = one JSON spec. Identical pipeline for every model:
RAM-cached crops; crack_arch augmentation with the random state of every sample fixed by (seed, epoch, index), so all
models trained with one seed see the same augmented samples in the same order; AdamW/Adam + linear warm-up + cosine
decay over the epoch cap with EARLY STOPPING (Experiment I's protocol: caps 600/450/500/400, patience 120/90/110/90,
min_delta 0.005, monitored on C1); fp16 autocast (loss in fp32); gradient clipping 1.0; EMA of the weights.
After every epoch the raw and the EMA weights are validated and, per criterion, the better of the two is kept
(ties -> EMA, as train.py):
  bestf1 : max over the 66 thresholds of validation F1 (global accumulation, r = 0)   C1, competitor-free, PRIMARY
  aucpr  : validation AUC-PR                                                            C2, threshold-free
  margin : Experiment I's worst-margin criterion against DCMA-Net's published values     C3, competitor-referenced
A criterion's checkpoint is replaced only when it improves by more than 0.005 (train.py's min_delta).
Robustness: a CUDA out-of-memory error in a training step halves the micro-batch and doubles the gradient accumulation
(effective batch, schedule and sample order unchanged) and redoes the interrupted step; validation halves its batch on
OOM; memory is released after every epoch (gc + empty_cache).
Amendment 2: an optional spec["bg"] (candidate B) adds crack-free windows of the training photographs to every epoch
(v3lib.crackfree_pool / CachedTrainSet); without it the training set is exactly as before.
Resume state: persist/v3/resume/<id>/last.pt, written at an epoch end (at most every `save_every_s` seconds) and at an
optimizer-step boundary when interrupted (SIGINT/SIGTERM or the V3_DEADLINE time) -> exit code 7. A resumed run
continues from the exact batch at which it stopped.
"""
import os, gc, sys, json, time, math, argparse, signal, hashlib
sys.path.insert(0, "/kaggle/working/persist/scripts")
import numpy as np, torch, torch.nn.functional as F
import cv2
import v3lib as V, models_v3 as M
CA = V.CA
_SIG = {"hit": False}


def _on_signal(num, frame):
    _SIG["hit"] = True
    print(f"\n[signal {num}] state will be saved at the next optimizer step, then exit 7", flush=True)


for _s in (signal.SIGTERM, signal.SIGINT):
    try: signal.signal(_s, _on_signal)
    except Exception: pass


def save_atomic(obj, path):
    """tmp file + fsync + atomic rename: an interruption leaves the previous complete file in place."""
    path = os.fspath(path); tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def try_load(path):
    if not os.path.exists(path): return None
    try:
        return torch.load(os.fspath(path), map_location="cpu", weights_only=False)
    except Exception as e:                       # cannot happen with the atomic save unless the disk is damaged
        bad = f"{os.fspath(path)}.unreadable_{int(time.time())}"; os.replace(path, bad)
        print(f"  {path} unreadable ({type(e).__name__}); kept as {bad}; training restarts from epoch 0", flush=True)
        return None


def worker_init(_):
    cv2.setNumThreads(0)


def make_loss(spec, model):
    if spec["loss"] == "tpcl":
        cfg = CA.Config(); a, b = spec.get("tversky", (0.5, 0.5))
        for k, v in (spec.get("loss_cfg") or {}).items():         # e.g. Experiment I's CrackTree loss weights
            V.require(hasattr(cfg, k), f"unknown loss setting {k}"); setattr(cfg, k, v)
        crit = CA.TPCL(cfg, float(a), float(b))
        def f(out, y, orient, ovalid, epoch):
            w_or = cfg.w_orient * max(0.0, 1.0 - epoch / max(1, cfg.orient_anneal_frac * spec["epochs"]))
            return crit(out, y, orient, ovalid, w_or if getattr(model, "asa", False) else 0.0)
        return f, cfg
    if spec["loss"] in ("bcedice", "bcedice_ds"):       # DCMA-Net's loss (its Sec. 3.6); also the generic baselines'
        ws = getattr(model, "WSIDE", None) or getattr(getattr(model, "net", None), "WSIDE", ())   # bcedice_ds: + BCE
        V.require(spec["loss"] == "bcedice" or len(ws) > 0, "bcedice_ds needs a model with side outputs")  # deep supervision
        def f(out, y, orient, ovalid, epoch):
            s = out["seg"]
            L = F.binary_cross_entropy_with_logits(s, y) + CA.dice_loss(s, y)
            if spec["loss"] == "bcedice_ds":
                L = L + sum(w * F.binary_cross_entropy_with_logits(o, y) for w, o in zip(ws, out["side"]))
            return L
        return f, None
    raise ValueError(spec["loss"])


def _f32(out):
    return {k: (v.float() if torch.is_tensor(v) else [t.float() for t in v]) for k, v in out.items()}


@torch.no_grad()
def validate(model, val_ds, dev, bs, ds):
    model.eval(); Mthr = np.zeros((len(V.THRS), 3), np.int64)
    Mtr = np.zeros((len(V.THRS_TRAIN), len(V.RADII_TRAIN), 3), np.int64); h = V.Hist(dev)
    for i0, p, y in V.infer_crops(model, val_ds, dev, bs=bs, workers=2):
        Mthr += V.counts_thr(p, y).sum(0).cpu().numpy()
        Mtr += V.counts_grid(p, y, V.THRS_TRAIN, V.RADII_TRAIN).sum(0).cpu().numpy(); h.update(p, y)
    model.train()
    P, I, R, Fm = V.prf(Mthr[:, 0], Mthr[:, 1], Mthr[:, 2]); k = int(np.argmax(Fm))
    marg, mt, mr = V.train_margin(Mtr, ds)
    c = h.curves()
    return dict(bestf1=float(Fm[k]), bestf1_tau=V.THRS[k], f1_05=float(Fm[V.TI50]), p_05=float(P[V.TI50]),
                r_05=float(R[V.TI50]), aucpr=float(c["auc_pr"]), aucroc=float(c["auc_roc"]), margin=float(marg),
                margin_cell=(mt, mr))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); a = ap.parse_args()
    spec = json.loads(open(a.spec).read()); jid, ds = spec["id"], spec["dataset"]
    out_dir, res_dir = V.RUNS/jid, V.RESUME/jid
    out_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    summ_f = out_dir/"train_summary.json"
    if summ_f.exists():
        print(f"[{jid}] training already complete", flush=True); return 0
    V.require(torch.cuda.is_available() or bool(os.environ.get("V3_ALLOW_CPU")), "no CUDA device")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    deadline = float(os.environ.get("V3_DEADLINE", "inf"))
    logf = out_dir/"train_log.txt"
    def log(m):
        print(m, flush=True)
        with open(logf, "a") as fh: fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")

    seed = int(spec["seed"]); V.seed_all(seed)
    model = M.build(spec, pretrained=bool(spec.get("pretrained", True))).to(dev)
    loss_fn, cfg = make_loss(spec, model)
    need_or = spec["loss"] == "tpcl" and getattr(model, "asa", False) and cfg.w_orient > 0
    sp = V.splits(ds)
    bg = dict(spec.get("bg") or {}); pool, pmeta = None, []
    if bg:                                                  # candidate B (amendment 2): crack-free training windows
        V.require(bg.get("source") == "grid_crackfree" and float(bg.get("ratio", 0)) > 0, f"{jid}: unknown bg setting {bg}")
        pool, pmeta = V.crackfree_pool(ds, sp["train"])
        V.require(len(pool) > 0, f"{jid}: no crack-free windows in the training photographs of {ds}")
    tr_ds = V.CachedTrainSet(sp["train"], need_orient=need_or, lmod=spec.get("lmod"), seed=seed,
                             bg_pool=pool, bg_ratio=float(bg.get("ratio", 0.0)))
    bg_info = (dict(pool=len(pool), per_epoch=tr_ds.n_bg, n_core=tr_ds.n_core,
                    pool_sha256=hashlib.sha256(json.dumps(pmeta).encode()).hexdigest()[:16]) if bg else None)
    va_ds = V.CachedEvalSet(sp["val"], lmod=spec.get("lmod"))
    bs, accum, E = int(spec["bs"]), int(spec["accum"]), int(spec["epochs"])
    EFF = bs * accum                                        # effective batch, constant for the whole run
    patience, min_delta = int(spec.get("patience", 0) or 0), float(spec.get("min_delta", 0.005))
    n = len(tr_ds)
    has_bn = any(isinstance(m_, torch.nn.modules.batchnorm._BatchNorm) for m_ in model.modules())
    min_bs = M.min_train_bs(model)                          # DCMA-Net: 2 (BatchNorm after global pooling)
    V.require(bs >= min_bs, f"{jid}: micro-batch {bs} is below this model's minimum of {min_bs} "
                            f"(BatchNorm after global pooling needs >= 2 samples per training batch)")

    def n_batches(b_):
        k = math.ceil(n / b_)
        return k - 1 if (has_bn and n % b_ == 1 and k > 1) else k     # a 1-sample batch breaks BatchNorm on pooled
    nb = n_batches(bs)                                                 # features: the last sample joins the previous one
    spe = math.ceil(nb / accum)                                        # optimizer steps per epoch (fixes the schedule)
    enc, rest = M.param_groups(model)
    lr, em, wd = float(spec["lr"]), float(spec.get("enc_mult", 1.0)), float(spec.get("wd", 0.0))
    groups = ([{"params": enc, "lr": lr * em}] if enc else []) + [{"params": rest, "lr": lr}]
    opt = (torch.optim.AdamW(groups, weight_decay=wd) if spec.get("opt", "adamw") == "adamw"
           else torch.optim.Adam(groups, weight_decay=wd))
    warm, total = int(spec.get("warmup", 5)) * spe, E * spe           # cosine over the CAP, as Experiment I
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.startswith("cuda"))
    ema = CA.EMA(model, 0.999)
    best = {k: dict(value=-1e9, epoch=-1, use_ema=None) for k in ("bestf1", "aucpr", "margin")}
    es = dict(best=-1e9, count=0, best_epoch=-1, stopped_at=None)     # early stopping on C1 (Experiment I's EarlyStopper)
    start_ep, start_b, run_loss, run_n, interrupts, parts, oom_events = 0, 0, 0.0, 0, 0, [], []
    st = try_load(res_dir/"last.pt")
    if st is not None:
        V.require(st.get("spec_hash") == V.spec_hash(spec), f"{jid}: resume state belongs to a different spec")
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"], dev); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start_ep, start_b = int(st["next_epoch"]), int(st.get("next_batch", 0))
        run_loss, run_n, interrupts = float(st.get("run_loss", 0.0)), int(st.get("run_n", 0)), int(st.get("interrupts", 0))
        best, parts = st["best"], list(st.get("parts", []))
        es, oom_events = dict(st.get("es", es)), list(st.get("oom_events", []))
        bs, accum = int(st.get("bs_cur", bs)), int(st.get("accum_cur", accum)); nb = n_batches(bs)
        log(f"[{jid}] RESUMED at epoch {start_ep} batch {start_b} (micro-batch {bs} x {accum}; early-stop counter "
            f"{es['count']}/{patience}; best {json.dumps({k: round(v['value'], 3) for k, v in best.items()})})")
        del st
    parts.append(dict(start_epoch=start_ep, start_batch=start_b, t=time.strftime("%Y-%m-%d %H:%M:%S"),
                      scripts=V.script_hashes(), torch=torch.__version__,       # code + device of every training part
                      gpu=torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"))
    log(f"[{jid}] {spec['model']} {json.dumps(spec.get('variant') or {})} ds={ds} seed={seed} train={n} val={len(va_ds)} "
        f"bs={bs}x{accum} steps/ep={spe} max_epochs={E} patience={patience} lr={lr} enc_mult={em} wd={wd} "
        f"opt={spec.get('opt')} loss={spec['loss']} scale={spec.get('scale', 1.0)} lmod={spec.get('lmod')} "
        f"params={M.n_params(model) / 1e6:.3f}M dev={dev}"
        + (f" bg={bg_info['per_epoch']}/epoch from {bg_info['pool']} crack-free windows (+{n - bg_info['n_core']} samples)"
           if bg_info else ""))

    def snapshot(next_epoch, next_batch=0):
        save_atomic(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), next_epoch=int(next_epoch), next_batch=int(next_batch),
                         run_loss=run_loss, run_n=run_n, interrupts=interrupts + (1 if next_batch else 0),
                         best=best, es=es, parts=parts, oom_events=oom_events, bs_cur=bs, accum_cur=accum,
                         spec_hash=V.spec_hash(spec)), res_dir/"last.pt")

    def save_best(crit, use_ema, epoch, value):
        if use_ema: ema.apply_to(model)
        w = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
        if use_ema: ema.restore(model)
        save_atomic(dict(weights=w, epoch=epoch, value=value, use_ema=bool(use_ema), crit=crit,
                         spec_hash=V.spec_hash(spec)), res_dir/f"best_{crit}.pt")

    def cleanup():
        gc.collect()
        if dev.startswith("cuda"): torch.cuda.empty_cache()

    last_snap, t_job, vbs = time.time(), time.time(), None
    model.train()
    for epoch in range(start_ep, E):
        g = torch.Generator(); g.manual_seed(seed * 100003 + epoch)
        perm = torch.randperm(n, generator=g).tolist()               # same order for every model with this seed
        b0 = start_b if epoch == start_ep else 0
        if b0 == 0: run_loss, run_n = 0.0, 0
        tr_ds.set_epoch(epoch)
        t0 = time.time(); opt.zero_grad(set_to_none=True)
        while True:                       # one pass over the epoch; repeated from the interrupted step only after an OOM
            batches = [perm[k * bs:(k + 1) * bs] for k in range(nb)]
            if nb * bs < n: batches[-1] = batches[-1] + perm[nb * bs:]
            dl = torch.utils.data.DataLoader(tr_ds, batch_sampler=batches[b0:], num_workers=2, worker_init_fn=worker_init,
                                             pin_memory=dev.startswith("cuda"), persistent_workers=False)
            oom_at, grp = None, (run_loss, run_n)
            for j, b in enumerate(dl):
                i = b0 + j
                if i % accum == 0: grp = (run_loss, run_n)
                x, y = b["image"].to(dev, non_blocking=True), b["mask"].to(dev, non_blocking=True)
                orient = b["orient"].to(dev, non_blocking=True) if "orient" in b else None
                ovalid = b["ovalid"].to(dev, non_blocking=True) if "ovalid" in b else None
                try:
                    with torch.autocast(device_type=dev.split(":")[0], dtype=torch.float16, enabled=dev.startswith("cuda")):
                        out = model(x)
                    loss = loss_fn(_f32(out), y, orient, ovalid, epoch) / accum
                    V.require(bool(torch.isfinite(loss)), f"non-finite loss at epoch {epoch} batch {i}")
                    scaler.scale(loss).backward()
                except torch.cuda.OutOfMemoryError:
                    oom_at = i; break
                run_loss += float(loss.detach()) * accum; run_n += 1
                if (i + 1) % accum == 0 or (i + 1) == nb:
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(model)
                    if (_SIG["hit"] or time.time() > deadline) and (i + 1) < nb:
                        snapshot(epoch, i + 1)
                        log(f"[{jid}] {'signal' if _SIG['hit'] else 'deadline'} in epoch {epoch} at batch {i + 1}/{nb} -> "
                            f"state saved; the run continues from this batch on resume")
                        return 7
                del x, y, out, loss
            if oom_at is None:
                break
            # CUDA out of memory in a forward/backward pass: discard the partial gradient accumulation, halve the
            # micro-batch and double the accumulation (effective batch, schedule and sample order unchanged) and redo
            # the interrupted optimizer step from its first sample.
            x = y = out = loss = orient = ovalid = b = None; del dl
            opt.zero_grad(set_to_none=True); run_loss, run_n = grp; cleanup()
            V.require(bs > min_bs, f"{jid}: CUDA out of memory at epoch {epoch} with micro-batch {bs}, the smallest "
                                   f"this model allows" + (" (BatchNorm after global pooling needs >= 2 samples)"
                                                            if min_bs > 1 else ""))
            s0 = (oom_at // accum) * accum * bs                          # first sample of the interrupted step
            bs_new = max(bs // 2, min_bs)
            while EFF % bs_new: bs_new -= 1
            V.require(bs_new >= min_bs, f"{jid}: no micro-batch >= {min_bs} divides the effective batch {EFF}")
            oom_events.append(dict(epoch=epoch, sample=s0, bs_from=bs, bs_to=bs_new, t=time.strftime("%Y-%m-%d %H:%M:%S")))
            log(f"[{jid}] CUDA out of memory at epoch {epoch}, micro-batch {oom_at}: micro-batch {bs} -> {bs_new}, "
                f"accumulation {accum} -> {EFF // bs_new} (effective batch {EFF} unchanged); the step is redone")
            bs, accum = bs_new, EFF // bs_new; nb = n_batches(bs); b0 = s0 // bs
        tr_s = time.time() - t0
        del dl; cleanup()
        if vbs is None: vbs = int((spec.get("eval") or {}).get("bs", bs))
        vr, vbs = V.oom_fallback(lambda b_: validate(model, va_ds, dev, b_, ds), vbs, log)
        ema.apply_to(model)
        try:
            ve, vbs = V.oom_fallback(lambda b_: validate(model, va_ds, dev, b_, ds), vbs, log)
        finally:
            ema.restore(model); model.train()
        flags = []
        for crit in ("bestf1", "aucpr", "margin"):
            use_ema = ve[crit] >= vr[crit]; val = ve[crit] if use_ema else vr[crit]
            if val > best[crit]["value"] + min_delta:
                save_best(crit, use_ema, epoch, val)
                best[crit] = dict(value=float(val), epoch=epoch, use_ema=bool(use_ema)); flags.append(crit)
        c1 = max(vr["bestf1"], ve["bestf1"])                                # early stopping on the primary criterion
        if c1 > es["best"] + min_delta: es.update(best=float(c1), count=0, best_epoch=epoch)
        else: es["count"] += 1
        stop = patience > 0 and es["count"] >= patience and epoch + 1 < E
        row = dict(epoch=epoch, loss=run_loss / max(1, run_n), lr=sched.get_last_lr()[-1], raw=vr, ema=ve,
                   improved=flags, es_count=es["count"], bs=bs, accum=accum, train_s=round(tr_s, 1),
                   secs=round(time.time() - t0, 1), resumed_batch=b0)
        with open(out_dir/"train_log.jsonl", "a") as fh: fh.write(json.dumps(row) + "\n")
        log(f"ep {epoch:3d}/{E} loss={row['loss']:.4f} | F1* raw {vr['bestf1']:.2f} ema {ve['bestf1']:.2f} | "
            f"AUC-PR {max(vr['aucpr'], ve['aucpr']):.2f} | margin {max(vr['margin'], ve['margin']):+.2f} | "
            f"{row['secs']:.0f}s{' *' + ','.join(flags) if flags else ''} [no gain {es['count']}/{patience}]")
        cleanup()
        if stop:
            es["stopped_at"] = epoch
            log(f"[{jid}] early stop at epoch {epoch}: no C1 gain > {min_delta} for {patience} epochs "
                f"(best {es['best']:.3f} at epoch {es['best_epoch']})")
            break
        if epoch + 1 < E and (_SIG["hit"] or time.time() > deadline):
            snapshot(epoch + 1); log(f"[{jid}] stopped after epoch {epoch} -> state saved"); return 7
        if epoch + 1 < E and time.time() - last_snap > float(spec.get("save_every_s", 600)):
            snapshot(epoch + 1); last_snap = time.time()
    # convergence diagnostics on the primary criterion (better of raw / EMA per epoch)
    rows = {}
    for l in open(out_dir/"train_log.jsonl"):
        r = json.loads(l); rows[r["epoch"]] = r                      # a re-run epoch keeps its last record
    rows = [rows[k] for k in sorted(rows)]
    n_ep = (es["stopped_at"] + 1) if es.get("stopped_at") is not None else E
    V.require([r["epoch"] for r in rows] == list(range(n_ep)), f"{jid}: epoch records {len(rows)} != {n_ep} or not contiguous")
    f1s = np.array([max(r["raw"]["bestf1"], r["ema"]["bestf1"]) for r in rows])
    q = int(0.75 * len(f1s))
    conv = dict(best_epoch=int(np.argmax(f1s)), best=float(f1s.max()),
                stop_reason="early_stop" if es.get("stopped_at") is not None else "max_epochs",
                max_epochs=E, patience=patience, epochs_run=n_ep, epochs_without_gain=int(es["count"]),
                gain_last_quarter=float(f1s.max() - f1s[:q].max()) if q > 0 else float("nan"),
                best_in_last_10pct=bool(np.argmax(f1s) >= int(0.9 * len(f1s))),
                last5_mean=float(f1s[-5:].mean()))
    for crit in best:
        V.require((res_dir/f"best_{crit}.pt").exists(), f"best_{crit}.pt missing")
    V.write_json(dict(spec=spec, spec_hash=V.spec_hash(spec), best=best, convergence=conv, epochs_run=n_ep,
                      hours_last_part=(time.time() - t_job) / 3600, interrupts=interrupts,
                      train_hours_total=float(sum(r["secs"] for r in rows)) / 3600,
                      oom_events=oom_events, bs_final=bs, accum_final=accum,
                      versions=V.env_versions(), scripts=V.script_hashes(), parts=parts,
                      same_code_all_parts=all(p_["scripts"] == parts[0]["scripts"] for p_ in parts),
                      **(dict(bg=bg_info) if bg_info else {})), summ_f)
    for f in ("last.pt", "last.pt.tmp"):
        try: os.remove(res_dir/f)
        except FileNotFoundError: pass
    log(f"[{jid}] TRAINING COMPLETE ({conv['stop_reason']} after {n_ep}/{E} epochs) | "
        + " ".join(f"{k}={v['value']:.3f}@{v['epoch']}" for k, v in best.items())
        + f" | best epoch {conv['best_epoch']}" + (f" | {len(oom_events)} OOM recoveries" if oom_events else ""))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except V.StopBlock as e:
        print(f"STOP: {e}", flush=True); sys.exit(3)
