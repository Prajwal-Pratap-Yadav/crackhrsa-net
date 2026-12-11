"""Parameter and GMAC counts (PyTorch FlopCounterMode, input 1 x 3 x 384 x 544) of CrackHRSA-Net v1/v2, their
variants without the full-resolution path or ASA, and the ConvNeXt V2 U-Net with and without the path.
CPU only, no weights needed. Usage: python -I tools/measure_cost.py src"""
import sys, torch
sys.path.insert(0, sys.argv[1])
import models_v3 as M
from torch.utils.flop_counter import FlopCounterMode
def cost(m):
    m.eval(); x = torch.zeros(1, 3, 384, 544)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(x)
    return sum(p.numel() for p in m.parameters()) / 1e6, fc.get_total_flops() / 2e9
rows = {}
for name, kw in [("v1 (32-ch path)", dict(hr=True)), ("v1 without path", dict(hr=False)),
                 ("v2 (48-ch path)", dict(hr=True, hr_ch=48)), ("v2 without path", dict(hr=False, hr_ch=48)),
                 ("v2 without ASA", dict(hr=True, hr_ch=48, asa=False))]:
    rows[name] = cost(M.HRSA(pretrained=False, **kw))
    print(f"{name:22s} params {rows[name][0]:.3f} M  GMACs {rows[name][1]:.2f}")
for a, b in [("v1 (32-ch path)", "v1 without path"), ("v2 (48-ch path)", "v2 without path"), ("v2 (48-ch path)", "v2 without ASA")]:
    print(f"{a} - {b}: {rows[a][0]-rows[b][0]:.3f} M, {rows[a][1]-rows[b][1]:.2f} GMACs")
u = M.UNetCNX(pretrained=False); uh = M.UNetCNX(pretrained=False, hr=True)
cu, ch = cost(u), cost(uh); print(f"U-Net {cu[0]:.3f} M {cu[1]:.2f} GMACs | U-Net+path {ch[0]:.3f} M {ch[1]:.2f} GMACs | diff {ch[0]-cu[0]:.3f} M {ch[1]-cu[1]:.2f}")
import timm
enc = timm.create_model("convnextv2_tiny.fcmae_ft_in22k_in1k", pretrained=False, features_only=True, out_indices=(0, 1, 2, 3))
pe, me = cost(enc); print(f"ConvNeXt V2-Tiny encoder alone: {pe:.3f} M, {me:.2f} GMACs")
