%%phase3 setup BLOCK 50P
# ═══════ BLOCK 50P — PRE-TRAINED WEIGHTS CHECK (CPU, ~1-3 min; every session, before any training) ═══════
# Why (session of 2026-12-02/03): after the session restart, files of the persisted model cache
# (persist/cache/huggingface) were empty: the ConvNeXt V2 weights ("header too small", repaired by Block 2) and
# nvidia/mit-b2's config.json ("not a valid JSON file"). The Hugging Face hub trusts a file that is already in its cache
# and never checks it again, so every SegFormer job failed in seconds, twice, and the queue marked it failed.
# This block, every session and before any job starts:
#  1. reads every file of the persisted weights caches and checks its content (JSON parses; safetensors header and size
#     agree; zip archives pass their CRC check; no zero-filled or empty file); a repository with a damaged file is
#     removed as a whole (recorded in persist/v3/logs/cache_repair.jsonl) so that it is downloaded again, complete;
#  2. builds, in a separate process with exactly the workers' environment (queue_v3.ENV), every pre-trained model that
#     an open job (or a job failed by a damaged cache, retried by Block 61) needs, loads its weights from the cache and
#     runs one CPU forward pass; up to 3 attempts, the repository being removed and downloaded again between attempts;
#  3. stores the files of each verified repository as plain files (no links into the hub's blob folder; the hub reads
#     them unchanged) and records a content inventory, so that the next session can show whether the persisted copy
#     changed between sessions.
# FAIL (nothing is trained this session) only if a model that open jobs need cannot be loaded after 3 attempts.
import os, sys, json, re, time, shutil, struct, zipfile, hashlib, subprocess, importlib
from pathlib import Path
sys.path.insert(0, "/kaggle/working/persist/scripts")
import v3lib as V; importlib.reload(V)
import queue_v3 as Qm; importlib.reload(Qm)
BLOCK = "BLOCK 50P"
PRETRAINED = ("hrsa", "unet", "segformer", "deeplab")         # models_v3.build(): the models with a pre-trained encoder
REPO_OF = {"hrsa": "timm/convnextv2_tiny.fcmae_ft_in22k_in1k", "unet": "timm/convnextv2_tiny.fcmae_ft_in22k_in1k",
           "segformer": "nvidia/mit-b2", "deeplab": "timm/resnet50.a1_in1k"}   # defaults of models_v3 (a variant may differ)
ATTEMPTS, BUILD_TIMEOUT_S, SIDE = 3, 1200, 256
REPAIR_LOG = V.V3/"logs"/"cache_repair.jsonl"
INVENTORY = V.V3/"runall"/"cache_inventory.json"
fails, warns = [], []


def log_repair(**kw):
    REPAIR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(REPAIR_LOG, "a") as f: f.write(json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)) + "\n")


def zero_head(p, n=4096):
    with open(p, "rb") as f: b = f.read(n)
    return len(b) > 0 and not b.strip(b"\0")


def check_content(p):
    """None if the file's content is intact, else the reason. Follows links."""
    try:
        size = p.stat().st_size
    except OSError as e:
        return f"unreadable or broken link ({type(e).__name__})"
    if size == 0: return "empty (0 bytes)"
    if zero_head(p): return "zero-filled"
    nm = p.name
    with open(p, "rb") as f: head = f.read(16)
    try:
        if nm.endswith(".json") or (head[:1] in (b"{", b"[") and size < 50_000_000):
            json.loads(p.read_bytes().decode("utf-8")); return None
        looks_st = len(head) >= 9 and head[8:9] == b"{" and 0 < struct.unpack("<Q", head[:8])[0] < 100_000_000
        if nm.endswith(".safetensors") or looks_st:
            if size < 8: return "header too small"
            with open(p, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                if not 0 < n <= 100_000_000 or 8 + n > size: return f"invalid safetensors header length {n} (file {size} bytes)"
                hdr = json.loads(f.read(n))
            end = max((int(v["data_offsets"][1]) for k, v in hdr.items() if k != "__metadata__"), default=0)
            return None if 8 + n + end == size else f"truncated: {size} bytes, the header declares {8 + n + end}"
        if head[:4] == b"PK\x03\x04" or nm.endswith((".bin", ".pt", ".pth", ".ckpt")):
            if head[:4] != b"PK\x03\x04":
                return None if head[:1] == b"\x80" else "not a PyTorch file"     # legacy pickle: loaded for real in step 2
            with zipfile.ZipFile(p) as z: bad = z.testzip()
            return f"damaged archive member {bad}" if bad else None
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:120]}"
    return None                                            # other files (README, .gitattributes, ...): non-empty is enough


def hub_dirs():
    """Every hub cache folder in use: the workers' (queue_v3.ENV) and this kernel's, as huggingface_hub resolves them."""
    code = "import huggingface_hub.constants as c, torch.hub as t; print(c.HF_HUB_CACHE); print(t.get_dir())"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(Qm.ENV, CUDA_VISIBLE_DEVICES=""),
                       timeout=300)
    V.require(r.returncode == 0, f"huggingface_hub / torch not importable in the workers' environment: {r.stderr[-400:]}")
    hf_w, th_w = r.stdout.strip().splitlines()[-2:]
    try:
        import huggingface_hub.constants as _c; hf_k = _c.HF_HUB_CACHE
    except Exception:
        hf_k = hf_w
    hubs = list(dict.fromkeys([hf_w, hf_k, str(Path(Qm.ENV["HF_HOME"])/"hub")]))
    print(f"weights caches: workers {hf_w} | this kernel {hf_k} | torch {th_w}")
    for k in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HUB_OFFLINE", "TORCH_HOME", "XDG_CACHE_HOME"):
        if os.environ.get(k) or Qm.ENV.get(k): print(f"  {k}: kernel {os.environ.get(k, '-')} | workers {Qm.ENV.get(k, '-')}")
    return [Path(h) for h in hubs], Path(th_w)/"checkpoints"


def scan(hubs, torch_ck):
    """Content check of every cached file; damaged repositories / files removed. Returns (inventory, n_removed)."""
    inv, removed = {}, 0
    for hub in hubs:
        if not hub.is_dir(): continue
        for repo in sorted(hub.glob("models--*")):
            bad = []
            for f in sorted(repo.rglob("*")):
                rel = f.relative_to(hub).as_posix()
                if f.is_dir() and not f.is_symlink(): continue
                if "/.no_exist/" in f"/{rel}/": continue          # empty markers of absent files, by design
                if f.name.endswith(".incomplete"):
                    bad.append((rel, "partial download left by an earlier session")); continue
                why = check_content(f)
                inv[f"{hub}/{rel}"] = dict(link=f.is_symlink(), bytes=(f.stat().st_size if f.exists() else None), ok=why is None)
                if why: bad.append((rel, why))
            if bad:
                for rel, why in bad: print(f"  damaged cache file: {rel}: {why}")
                lk = hub/".locks"/repo.name
                shutil.rmtree(repo); shutil.rmtree(lk, ignore_errors=True); removed += 1
                log_repair(action="removed repository (downloaded again when needed)", repo=str(repo), files=bad)
                P3_NOTES.append(f"weights cache: {repo.name} was damaged ({bad[0][0]}: {bad[0][1]}) -> removed, downloaded again")
    if torch_ck.is_dir():
        for f in sorted(torch_ck.glob("*")):
            if not f.is_file(): continue
            why = check_content(f)
            inv[str(f)] = dict(link=f.is_symlink(), bytes=f.stat().st_size, ok=why is None)
            if why:
                print(f"  damaged cache file: {f}: {why}"); f.unlink(); removed += 1
                log_repair(action="removed file", file=str(f), why=why)
                P3_NOTES.append(f"weights cache: {f.name} was damaged ({why}) -> removed")
    return inv, removed


def compare_inventory(inv):
    """Files that were intact at the end of the last check and are damaged or missing now (evidence of what a session
    end / restore does to the persisted cache)."""
    try:
        old = json.loads(INVENTORY.read_text())
    except Exception:
        return
    changed = [k for k, v in old.get("files", {}).items() if v.get("ok") and k in inv and not inv[k]["ok"]]
    gone = [k for k, v in old.get("files", {}).items() if v.get("ok") and k not in inv]
    lost_links = [k for k, v in old.get("files", {}).items() if v.get("link") and k in inv and not inv[k]["link"]]
    print(f"cache since the last check ({old.get('t', '?')}): {len(changed)} intact file(s) now damaged, {len(gone)} missing, "
          f"{len(lost_links)} link(s) turned into plain files")
    for k in (changed + gone)[:8]: print(f"    {k}")


def needed_specs(st):
    """One spec per (model, variant) that an open job, or a job failed by a damaged cache, trains with pre-trained weights."""
    need, retry_env = {}, []
    for jid in sorted(st, key=lambda j: (st[j]["priority"], st[j]["order"])):
        s = st[jid]
        if s["status"] == "failed":
            if not p3_env_failure(s.get("last_error")): continue
            retry_env.append(jid)
        elif s["status"] not in ("pending", "running"):
            continue                                   # done / deferred; trained = evaluation only (no pre-trained weights)
        f = Qm.JOBS/f"{jid}.resolved.json"
        spec = json.loads((f if f.exists() else Qm.JOBS/f"{jid}.json").read_text())
        if spec.get("group") in Qm.VALEVAL_GROUPS or not spec.get("pretrained", True) or spec["model"] not in PRETRAINED:
            continue
        if (V.RUNS/jid/"train_summary.json").exists(): continue          # training finished: evaluation only
        key = f"{spec['model']} {json.dumps(spec.get('variant') or {}, sort_keys=True)} scale={spec.get('scale', 1.0)}"
        need.setdefault(key, dict(model=spec["model"], variant=spec.get("variant") or {}, scale=spec.get("scale", 1.0),
                                  pretrained=True, example=jid))
    return need, retry_env


VERIFY = r"""
import sys, json, traceback, torch
sys.path.insert(0, "/kaggle/working/persist/scripts")
import models_v3 as M
specs, side = json.loads(sys.argv[1]), int(sys.argv[2]); out = {}
for key, spec in specs.items():
    try:
        torch.manual_seed(0); m = M.build(spec, pretrained=True).eval()
        with torch.no_grad(): o = m(torch.rand(1, 3, side, side))
        ts = []
        for v in (o.values() if isinstance(o, dict) else [o]): ts += list(v) if isinstance(v, (list, tuple)) else [v]
        fin = all(bool(torch.isfinite(t).all()) for t in ts if torch.is_tensor(t))
        out[key] = dict(ok=fin, params_M=round(sum(p.numel() for p in m.parameters()) / 1e6, 2),
                        err=None if fin else "non-finite output of the forward pass")
        del m
    except Exception as e:
        out[key] = dict(ok=False, err=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2500:])
print("P3VERIFY " + json.dumps(out))
"""


def verify(specs):
    env = dict(Qm.ENV, CUDA_VISIBLE_DEVICES="")              # the workers' environment, on the CPU (the GPUs stay free)
    try:
        r = subprocess.run([sys.executable, "-c", VERIFY, json.dumps(specs), str(SIDE)], capture_output=True, text=True,
                           env=env, timeout=BUILD_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:                 # e.g. a download that hangs: the next attempt starts afresh
        return {k: dict(ok=False, err=f"no result within {BUILD_TIMEOUT_S} s (download or load hangs)") for k in specs}
    line = [l for l in r.stdout.splitlines() if l.startswith("P3VERIFY ")]
    if not line:
        return {k: dict(ok=False, err=f"verification process exit {r.returncode}: {(r.stderr or r.stdout)[-1500:]}")
                for k in specs}
    return json.loads(line[-1][len("P3VERIFY "):])


def repos_in(text, spec, hubs):
    names = set(re.findall(r"(models--[A-Za-z0-9_.\-]+--[A-Za-z0-9_.\-]+)", text or ""))
    v = spec.get("variant") or {}
    repo = v.get("name") if spec["model"] == "segformer" and v.get("name") else REPO_OF.get(spec["model"])
    if spec["model"] == "deeplab" and v.get("enc"): repo = "timm/" + v["enc"]
    if repo: names.add("models--" + repo.replace("/", "--"))
    return [h/n for h in hubs for n in sorted(names) if (h/n).exists()]


def plain_files(repo):
    """Replaces the hub's links snapshots/<rev>/<file> -> blobs/<sha> by the files themselves (a second name of the same
    data, so no extra disk); the hub returns an existing snapshot file as it is, link or not (its own layout on systems
    without links). The blob names are removed afterwards, so a restore that does not keep hard links cannot double the
    space either."""
    links = [f for f in sorted(repo.glob("snapshots/*/**/*")) if f.is_symlink() and f.resolve().is_file()]
    blobs = set()
    for f in links:
        tgt = f.resolve(); tmp = f.with_name(f.name + ".p3tmp")
        if tmp.exists(): tmp.unlink()
        try:
            os.link(tgt, tmp)
        except OSError:
            shutil.copy2(tgt, tmp)
        os.replace(tmp, f)
        if tgt.parent.name == "blobs" and tgt.parent.parent == repo.resolve(): blobs.add(tgt)
    for b in blobs: b.unlink(missing_ok=True)
    return len(links)


try:
    V.require(Qm.STATE.exists(), "queue missing")
    hubs, torch_ck = hub_dirs()
    inv, n_rm = scan(hubs, torch_ck)
    compare_inventory(inv)
    print(f"content check: {len(inv)} cached file(s) read; {n_rm} damaged repositor{'y' if n_rm == 1 else 'ies'} removed")
    st = Qm.load_state()
    need, retry_env = needed_specs(st)
    if retry_env: print(f"jobs failed by a damaged cache (Block 61 retries them): {', '.join(retry_env)}")
    if not globals().get("RUN_TRAINING", True) and need:
        print(f"RUN_TRAINING = False: the {len(need)} pre-trained model(s) of the open jobs are not loaded this session")
        need = {}
    if not need:
        print("no open job trains with pre-trained weights: nothing to load")
    verified = {}
    for attempt in range(1, ATTEMPTS + 1):
        todo = {k: v for k, v in need.items() if k not in verified}
        if not todo: break
        t0 = time.time(); res = verify(todo)
        for k, r in res.items():
            if r.get("ok"):
                verified[k] = r
                print(f"  OK   {k} ({todo[k]['example']}): pre-trained weights loaded, forward pass finite, "
                      f"{r['params_M']}M parameters ({time.time() - t0:.0f} s)")
            else:
                print(f"  attempt {attempt}/{ATTEMPTS} FAILED {k}: {r.get('err')}")
                if r.get("tb"): print("      " + r["tb"].strip().replace("\n", "\n      ")[-1200:])
                if attempt < ATTEMPTS:
                    for d in repos_in((r.get("err") or "") + (r.get("tb") or ""), todo[k], hubs):
                        print(f"      -> {d.name} removed; it is downloaded again"); shutil.rmtree(d, ignore_errors=True)
                        shutil.rmtree(d.parent/".locks"/d.name, ignore_errors=True)
                        log_repair(action="removed repository after a failed load", repo=str(d), error=(r.get("err") or "")[:300])
        if len(verified) < len(need) and attempt < ATTEMPTS: time.sleep(10 * attempt)
    for k in need:
        if k not in verified:
            fails.append(f"{k}: the pre-trained weights could not be loaded after {ATTEMPTS} attempts (see above); jobs that "
                         f"need them would fail -> nothing is trained this session")
    n_plain = 0
    for hub in hubs:
        for repo in (sorted(hub.glob("models--*")) if hub.is_dir() else []):
            if any(check_content(f) for f in repo.glob("snapshots/*/**/*") if f.is_file()): continue
            n_plain += plain_files(repo)
    if n_plain: print(f"{n_plain} cache link(s) replaced by the files themselves")
    inv2, _ = scan(hubs, torch_ck)                        # final state (nothing should be damaged now)
    bad_now = [k for k, v in inv2.items() if not v["ok"]]
    if bad_now: fails.append(f"cache still damaged after the repair: {bad_now[:5]}")
    p3_atomic_write(INVENTORY, json.dumps(dict(t=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), session=P3_SESSION_ID,
                                               files=inv2), indent=1))
except V.StopBlock as e:
    fails.append(str(e))
V.gate(BLOCK, fails, warns)
