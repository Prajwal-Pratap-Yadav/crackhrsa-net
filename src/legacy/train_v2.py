# ═══════════════════════ BLOCK 4 — train.py ═══════════════════════
"""CrackHRSA-Net v5 trainer.

Runs until max_epochs or early stop. There is NO automatic time cutoff --
you stop it manually and it resumes exactly.

Crash safety (all built in):
  * SIGINT/SIGTERM -> checkpoint at the next safe point, exit 7
  * mid-epoch checkpoint every --save_every_s seconds
  * every write verified (save -> reload -> key-check) before going live
  * last.pth.bak rotation; resume falls back to .bak if last.pth is unreadable
  * explicit next_epoch: resume never repeats or skips an epoch
  * cleanup_memory() + explicit tensor deletes every epoch (OOM guard)
  * halts and preserves checkpoints if free disk < 3 GB
"""
import os, sys, json, time, argparse, random, signal, warnings, logging

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore"); warnings.simplefilter("ignore")
for _n in ("huggingface_hub", "huggingface_hub.file_download", "timm", "albumentations",
           "torch", "torch.distributed", "py.warnings"):
    logging.getLogger(_n).setLevel(logging.ERROR)

from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, "/kaggle/working/persist/scripts")
from crack_arch import (Config, DATASET_CFG, LOSS_OVERRIDE, DATASET_SCALE, DATASET_BATCH,
                        DATASET_ACCUM, DCMA, VAL_MARGIN, CKPT, LOGS, DATA,
                        CrackHRSANet, TPCL, EMA, MorphConfusion, ProbHistogram,
                        EarlyStopper, CrackDataset, load_pairs, grouped_val_split,
                        ema_weights, build_optimizer, atomic_json, set_seed, cleanup_memory)

THRS = [round(x, 2) for x in np.arange(0.20, 0.82, 0.05)]
CKPT = Path(os.environ.get("P2_CKPT", str(CKPT)))      # [v2] scratch checkpoints
LOGS = Path(os.environ.get("P2_LOGS", str(LOGS)))      # [v2] persistent phase-2 logs
RADII = [-2, -1, 0, 1, 2, 3]
REQUIRED = ("model", "ema", "opt", "sched", "scaler", "next_epoch", "best",
            "stop_best", "stop_count")
_SIG = {"hit": False, "num": None}


def _on_signal(num, frame):
    _SIG["hit"], _SIG["num"] = True, num
    print(f"\n[signal {num}] will checkpoint and exit at the next safe point", flush=True)


for _s in (signal.SIGTERM, signal.SIGINT):
    try: signal.signal(_s, _on_signal)
    except Exception: pass


def log(rank, msg, f=None):
    if rank == 0:
        print(msg, flush=True)
        if f:
            with open(f, "a") as fh: fh.write(msg + "\n")


def free_gb(p="/kaggle/working"):
    st = os.statvfs(p); return st.f_bavail * st.f_frsize / 1e9


def verified_save(obj, path, keys=REQUIRED):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f); f.flush(); os.fsync(f.fileno())
        probe = torch.load(tmp, map_location="cpu", weights_only=False)
        miss = [k for k in keys if k not in probe]
        if miss: raise RuntimeError(f"missing {miss}")
        del probe
    except Exception as e:
        tmp.unlink(missing_ok=True)
        print(f"  !! checkpoint verify FAILED ({e}); previous kept", flush=True)
        return False
    if path.exists():
        try: os.replace(path, path.with_suffix(path.suffix + ".bak"))
        except Exception: pass
    os.replace(tmp, path)
    return True


def try_load(path):
    for cand in (Path(path), Path(str(path) + ".bak")):
        if not cand.exists(): continue
        try:
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if all(k in ck for k in REQUIRED): return ck, cand.name
        except Exception as e:
            print(f"  {cand.name} unreadable ({type(e).__name__}); trying fallback", flush=True)
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--max_epochs", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ablation", default="")
    ap.add_argument("--save_every_s", type=int, default=240)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1: dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    rank = dist.get_rank() if world > 1 else 0

    cfg = Config()
    dcfg = dict(DATASET_CFG[args.dataset])
    for k, v in LOSS_OVERRIDE.get(args.dataset, {}).items(): setattr(cfg, k, v)
    cfg.input_scale = DATASET_SCALE.get(args.dataset, 1.0)
    cfg.batch_per_gpu = DATASET_BATCH.get(args.dataset, cfg.batch_per_gpu)
    cfg.grad_accum = DATASET_ACCUM.get(args.dataset, cfg.grad_accum)
    max_epochs = args.max_epochs or dcfg["max_epochs"]
    patience = args.patience or dcfg["patience"]
    tv_a, tv_b = dcfg["tv_alpha"], dcfg["tv_beta"]
    dref = DCMA[args.dataset]

    abl = set(a for a in args.ablation.split(",") if a)
    if "no_asa" in abl:      cfg.asa_stages = ()
    if "no_hr" in abl:       cfg.use_hr = False
    if "no_thick" in abl:    cfg.w_thick = 0.0
    if "no_cldice" in abl:   cfg.w_cldice = 0.0
    if "no_bound" in abl:    cfg.w_bound = 0.0
    if "no_ds" in abl:       cfg.w_ds = 0.0
    if "no_orient" in abl:   cfg.w_orient = 0.0
    if "sym_tversky" in abl: tv_a, tv_b = 0.5, 0.5

    set_seed(args.seed, rank)
    run_dir = CKPT / args.run_name; run_dir.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    logf, jsonl = LOGS/f"{args.run_name}.log", LOGS/f"{args.run_name}.jsonl"

    tr_all = load_pairs(DATA / f"{args.dataset}.json", "train")
    tr_pairs, va_pairs = grouped_val_split(tr_all, cfg.val_frac, 42)
    need_or = cfg.w_orient > 0 and len(cfg.asa_stages) > 0
    ds_tr, ds_va = CrackDataset(tr_pairs, True, need_or), CrackDataset(va_pairs, False, False)

    if world > 1:
        s_tr = DistributedSampler(ds_tr, shuffle=True, drop_last=False)
        s_va = DistributedSampler(ds_va, shuffle=False, drop_last=False)
    else:
        s_tr = s_va = None
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_per_gpu, sampler=s_tr,
                       shuffle=(s_tr is None), num_workers=cfg.num_workers, pin_memory=True,
                       drop_last=False, persistent_workers=True, prefetch_factor=2)
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_per_gpu, sampler=s_va, shuffle=False,
                       num_workers=cfg.num_workers, pin_memory=True,
                       persistent_workers=True, prefetch_factor=2)

    log(rank, f"[{args.run_name}] train={len(ds_tr)} val={len(ds_va)} steps/ep={len(dl_tr)} "
              f"bs={cfg.batch_per_gpu}x{world}x{cfg.grad_accum} scale={cfg.input_scale} "
              f"epochs={max_epochs} patience={patience} tversky=({tv_a},{tv_b}) "
              f"hr={getattr(cfg,'use_hr',True)} abl={sorted(abl)}", logf)

    model = CrackHRSANet(cfg, pretrained=True).to(device)
    ema = EMA(model, cfg.ema_decay)
    if world > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)
    raw = model.module if world > 1 else model

    spe = max(1, (len(dl_tr) + cfg.grad_accum - 1)//cfg.grad_accum)
    opt, sched = build_optimizer(raw, cfg, spe, max_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    crit = TPCL(cfg, tv_a, tv_b).to(device)
    stopper = EarlyStopper(patience, 0.005)

    start_epoch, best = 0, -1e9
    best_auc, best_bf = -1.0, -1.0                       # [v2]
    last_p, best_p = run_dir/"last.pth", run_dir/"best.pth"
    ck, src_name = try_load(last_p)
    if ck is not None:
        try:
            raw.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"], device)
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            start_epoch, best = ck["next_epoch"], ck["best"]
            best_auc, best_bf = float(ck.get("best_auc", -1.0)), float(ck.get("best_bf", -1.0))  # [v2]
            stopper.best, stopper.count = ck["stop_best"], ck["stop_count"]
            try:
                random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"])
                torch.set_rng_state(ck["rng_torch"])
            except Exception:
                log(rank, "  (rng not restored)", logf)
            log(rank, f"  RESUMED from {src_name} at epoch {start_epoch} "
                      f"(best {best:+.3f}, patience {stopper.count}/{patience})", logf)
        except Exception as e:
            log(rank, f"  resume failed ({e}); fresh start", logf)
            start_epoch, best = 0, -1e9
        del ck; cleanup_memory()

    def snapshot(next_epoch):
        return dict(model=raw.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                    sched=sched.state_dict(), scaler=scaler.state_dict(),
                    next_epoch=int(next_epoch), best=best, stop_best=stopper.best,
                    stop_count=stopper.count, best_auc=best_auc, best_bf=best_bf,  # [v2]
                    rng_py=random.getstate(),
                    rng_np=np.random.get_state(), rng_torch=torch.get_rng_state())

    def run_val():
        acc = MorphConfusion(THRS, RADII, device)
        hist = ProbHistogram(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for b in dl_va:
                im = b["image"].to(device, non_blocking=True)
                mk = b["mask"].to(device, non_blocking=True)
                pr = torch.sigmoid(model(im)["seg"].float())
                acc.update(pr, mk); hist.update(pr, mk)
                del im, mk, pr
        acc.all_reduce(); hist.all_reduce()
        return acc, hist

    def halt():
        v = 1.0 if _SIG["hit"] else 0.0
        if world > 1:
            t = torch.tensor([v], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX); v = float(t.item())
        return v > 0.5

    def exit_paused(next_ep, reason):
        if rank == 0:
            verified_save(snapshot(next_ep), last_p)
            atomic_json(dict(run=args.run_name, dataset=args.dataset, best=best,
                             next_epoch=int(next_ep), complete=False, reason=reason),
                        LOGS/f"{args.run_name}_summary.json")
            log(rank, f"  checkpointed at epoch {next_ep} ({reason}) — resumes exactly here", logf)
        if world > 1:
            dist.barrier(); dist.destroy_process_group()
        sys.exit(7)

    last_save = time.time()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, max_epochs):
        if s_tr is not None: s_tr.set_epoch(epoch)
        model.train()
        w_or = cfg.w_orient*max(0.0, 1.0 - epoch/max(1, cfg.orient_anneal_frac*max_epochs))
        tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True); t0 = time.time()
        for i, b in enumerate(dl_tr):
            imgs = b["image"].to(device, non_blocking=True)
            msks = b["mask"].to(device, non_blocking=True)
            orient = b["orient"].to(device, non_blocking=True) if "orient" in b else None
            ovalid = b["ovalid"].to(device, non_blocking=True) if "ovalid" in b else None
            last_micro = (i+1) % cfg.grad_accum == 0 or (i+1) == len(dl_tr)
            ctx = model.no_sync() if (world > 1 and not last_micro) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(imgs)
                    loss = crit(out, msks, orient, ovalid, w_or)/cfg.grad_accum
                scaler.scale(loss).backward()
            if last_micro:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw.parameters(), cfg.grad_clip)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True); sched.step(); ema.update(raw)
                if halt(): exit_paused(epoch, f"signal {_SIG['num']}")
                if rank == 0 and (time.time() - last_save) > args.save_every_s:
                    if free_gb() > 3.0 and verified_save(snapshot(epoch), last_p):
                        last_save = time.time()
                        log(rank, f"    [mid-epoch ckpt ep {epoch} step {i+1}]", logf)
            tot += float(loss.detach())*cfg.grad_accum; nb += 1
            del imgs, msks, out, loss, orient, ovalid

        model.eval()
        acc_raw, hist_raw = run_val()
        ema.apply_to(raw); acc_ema, hist_ema = run_val(); ema.restore(raw)
        tr_, rr_, mr_ = acc_raw.best_by_margin(dref, VAL_MARGIN)
        te_, re_, me_ = acc_ema.best_by_margin(dref, VAL_MARGIN)
        use_ema = me_ >= mr_
        acc = acc_ema if use_ema else acc_raw
        hist = hist_ema if use_ema else hist_raw
        ti, ri, marg = (te_, re_, me_) if use_ema else (tr_, rr_, mr_)
        cell = acc.cell(ti, ri)
        curves = hist.curves()
        c_raw, c_ema = hist_raw.curves(), hist_ema.curves()                         # [v2]
        auc_ema, bf_ema = c_ema["auc_pr"] >= c_raw["auc_pr"], c_ema["best_f1"] >= c_raw["best_f1"]
        auc_v, bf_v = max(c_ema["auc_pr"], c_raw["auc_pr"]), max(c_ema["best_f1"], c_raw["best_f1"])
        i50 = acc.thrs.index(0.50) if 0.50 in acc.thrs else len(acc.thrs)//2
        base = acc.cell(i50, acc.radii.index(0))

        improved = stopper.step(marg)
        if improved: best = marg
        stop = stopper.should_stop
        if world > 1:
            t = torch.tensor([1.0 if stop else 0.0], device=device)
            dist.broadcast(t, 0); stop = bool(t.item() > 0.5)

        dt = time.time() - t0
        nbeat = sum(cell[k] > dref[k] for k in ("precision","iou","recall","f1"))
        log(rank, f"ep {epoch:3d} | loss={tot/max(1,nb):.4f} | {'EMA' if use_ema else 'RAW'} | "
                  f"AUC-ROC={curves['auc_roc']:.2f} AUC-PR={curves['auc_pr']:.2f} | "
                  f"@0.5 iou={base['iou']:.2f} p={base['precision']:.2f} r={base['recall']:.2f} | "
                  f"best t={cell['threshold']:.2f} r={cell['radius']:+d} "
                  f"P={cell['precision']:.2f} IOU={cell['iou']:.2f} R={cell['recall']:.2f} "
                  f"F1={cell['f1']:.2f} | margin={marg:+.2f} {nbeat}/4 | {dt:.0f}s"
                  + (" *BEST" if improved else f" [{stopper.count}/{patience}]"), logf)

        if rank == 0:
            with open(jsonl, "a") as fh:
                fh.write(json.dumps(dict(epoch=epoch, loss=tot/max(1,nb), cell=cell,
                                         base=base, curves=curves, margin=marg,
                                         nbeat=nbeat, use_ema=bool(use_ema), secs=dt,
                                         auc_raw=c_raw["auc_pr"], auc_ema=c_ema["auc_pr"],      # [v2]
                                         bf_raw=c_raw["best_f1"], bf_ema=c_ema["best_f1"])) + "\n")
            if free_gb() < 3.0:
                log(rank, "  !! low disk, halting to protect checkpoints", logf); stop = True
            for v2k, v2v, v2e in (("aucpr", auc_v, auc_ema), ("bestf1", bf_v, bf_ema)):   # [v2]
                if v2v > (best_auc if v2k == "aucpr" else best_bf) + 1e-9 and verified_save(
                        dict(model=raw.state_dict(), ema=ema.state_dict(), epoch=epoch,
                             use_ema=bool(v2e), criterion=v2k, value=float(v2v),
                             threshold=0.5, radius=0, cfg_scale=cfg.input_scale,
                             cfg_hr=getattr(cfg, "use_hr", True), cfg_tv=(tv_a, tv_b)),
                        run_dir/f"best_{v2k}.pth", keys=("model", "ema", "threshold", "radius")):
                    if v2k == "aucpr": best_auc = v2v
                    else: best_bf = v2v
            verified_save(snapshot(epoch + 1), last_p); last_save = time.time()
            if improved:
                verified_save(dict(model=raw.state_dict(), ema=ema.state_dict(), epoch=epoch,
                                   cell=cell, curves=curves, margin=marg,
                                   use_ema=bool(use_ema), threshold=cell["threshold"],
                                   radius=cell["radius"], cfg_scale=cfg.input_scale,
                                   cfg_hr=getattr(cfg,"use_hr",True), cfg_tv=(tv_a, tv_b)),
                              best_p, keys=("model","ema","threshold","radius"))
            for junk in run_dir.glob("*.tmp"): junk.unlink(missing_ok=True)

        del acc_raw, acc_ema, acc, hist_raw, hist_ema, hist
        cleanup_memory()
        if world > 1: dist.barrier()
        if halt(): exit_paused(epoch + 1, f"signal {_SIG['num']}")
        if stop:
            log(rank, f"  early stop at epoch {epoch}", logf); break

    done = (epoch >= max_epochs-1) or stopper.should_stop or start_epoch >= max_epochs
    if rank == 0:
        atomic_json(dict(run=args.run_name, dataset=args.dataset, best=best,
                         last_epoch=epoch, next_epoch=int(epoch+1), complete=bool(done)),
                    LOGS/f"{args.run_name}_summary.json")
        if done:
            for f in (last_p, Path(str(last_p) + ".bak")): f.unlink(missing_ok=True)
    if world > 1: dist.destroy_process_group()
    sys.exit(0 if done else 7)


if __name__ == "__main__":
    main()
