# ═══════════════════════ BLOCK 52 — models_v3.py (Phase 3 model zoo) ═══════════════════════
"""Every model returns a dict whose "seg" entry holds full-resolution logits (B,1,H,W).

hrsa        CrackHRSA-Net (crack_arch.CrackHRSANet, unchanged) with optional, explicitly named component
            replacements for the decoder ablations: gate=False (plain skip), up="bilinear" (bilinear x2 + conv
            instead of sub-pixel), neck="conv" (1x1 conv instead of the dense atrous pyramid), hr / asa flags.
unet        ConvNeXt V2-T U-Net: same pre-trained encoder, plain decoder (bilinear x2 + concat + 2 conv-GN-GELU),
            no full-resolution path, no ASA, no boundary gate. hr=True adds crack_arch.HRBranch (UNet + path).
segformer   SegFormer-B2 (HuggingFace transformers, MiT-B2 ImageNet-1k encoder); stride-4 logits upsampled.
deeplab     DeepLabV3+ with a ResNet-50 encoder (timm, output stride 16), ASPP rates 6/12/18.
dcma        DCMA-Net re-implemented from Yan et al., EAAI 148 (2025) 110411 (no public code). Unstated details are
            fixed here and reported: widths (16,32,64,128,128); SK branches = full 3x3/5x5/7x7 convolutions;
            slice path = the 3x4 grid of 128x136 tiles, either processed as a batch by a shared encoder and
            re-assembled ("tile", R = reshape) or stacked on the channel axis and resized ("chan").
deepcrack   DeepCrack of Liu et al., Neurocomputing 338 (2019) 139-153 ("DeepCrack1" in DCMA-Net's tables), following
            the authors' public reference implementation (github.com/yhlleo/DeepSegmentor, deepcrack_networks.py,
            BSD-style licence): VGG-16 layout with BatchNorm (2-2-3-3-3 convolutions, 64-128-256-512-512 channels,
            no bias), a 1x1 side output per stage, bilinear up-sampling (align_corners=True) and a 1x1 fusion of the
            five side outputs; Xavier-normal initialisation (gain 0.02); trained from scratch. Returns the fused
            logits as "seg" and the five side outputs (deep supervision) as "side". 14.72 M parameters.
unet0       The standard U-Net of Ronneberger et al. (2015) as in the common PyTorch implementation (double 3x3
            conv-BN-ReLU, max-pool down, transposed-conv up, 64-1024 channels): 31.04 M parameters, the same count
            DCMA-Net's paper lists for its "UNet" row; trained from scratch.
"""
import sys
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "/kaggle/working/persist/scripts")
import crack_arch as CA

ENCODER = "convnextv2_tiny.fcmae_ft_in22k_in1k"


def _prior(conv, p=-3.0):
    if getattr(conv, "bias", None) is not None: nn.init.constant_(conv.bias, p)


# ───────────────────────── CrackHRSA-Net and its component ablations ─────────────────────────
class PlainSkip(nn.Module):                       # BoundaryGatedSkip without the gate (same output conv)
    def __init__(self, ch):
        super().__init__()
        self.out = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.GroupNorm(min(8, ch), ch), nn.GELU())
    def forward(self, s): return self.out(s)


class BilinearUp(nn.Module):                      # replaces ContentAwareUpsample (sub-pixel) one-for-one
    def __init__(self, cin, cout):
        super().__init__()
        self.expand = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.refine = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                                    nn.GroupNorm(min(8, cout), cout), nn.GELU())
    def forward(self, x):
        return self.refine(self.expand(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)))


class HRSA(nn.Module):
    enc_prefix = "net.backbone."
    def __init__(self, pretrained=True, hr=True, asa=True, gate=True, up="subpixel", neck="dense", scale=1.0, hr_ch=None):
        super().__init__()
        cfg = CA.Config(); cfg.use_hr = bool(hr); cfg.asa_stages = (3, 2) if asa else (); cfg.input_scale = float(scale)
        if hr_ch is not None: cfg.hr_ch = int(hr_ch)     # width of the full-resolution path (default 32; candidate C)
        self.net = CA.CrackHRSANet(cfg, pretrained=pretrained)
        n = self.net
        if not gate:
            for d in (n.dec3, n.dec2, n.dec1): d.skip = PlainSkip(d.skip.out[0].in_channels)
        if up == "bilinear":
            for d in (n.dec3, n.dec2, n.dec1): d.up = BilinearUp(d.up.expand.in_channels, d.up.refine[0].out_channels)
            n.up_s2 = BilinearUp(n.up_s2.expand.in_channels, n.up_s2.refine[0].out_channels)
            n.up_s1 = BilinearUp(n.up_s1.expand.in_channels, n.up_s1.refine[0].out_channels)
        if neck == "conv":
            cin = n.neck.reduce[0].in_channels; cout = n.neck.reduce[0].out_channels
            n.neck = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.GroupNorm(8, cout), nn.GELU())
        self.has_aux = True; self.asa = bool(asa)
    def forward(self, x): return self.net(x)


# ───────────────────────── ConvNeXt V2-T U-Net (optionally + full-resolution path) ─────────────────────────
def conv_gn(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(min(8, cout), cout), nn.GELU())


class UpCat(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__(); self.conv = nn.Sequential(conv_gn(cin + cskip, cout), conv_gn(cout, cout))
    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, s], 1))


class UNetCNX(nn.Module):
    enc_prefix = "backbone."
    def __init__(self, pretrained=True, hr=False):
        super().__init__()
        import timm
        self.backbone = timm.create_model(ENCODER, pretrained=pretrained, features_only=True,
                                          out_indices=(0, 1, 2, 3), drop_path_rate=0.10)
        c = self.backbone.feature_info.channels()                         # 96, 192, 384, 768
        self.center = conv_gn(c[3], 256)
        self.u3, self.u2, self.u1 = UpCat(256, c[2], 256), UpCat(256, c[1], 128), UpCat(128, c[0], 64)
        self.hr = CA.HRBranch(32) if hr else None
        k = 32 if hr else 0
        self.s2 = nn.Sequential(conv_gn(64 + k, 32), conv_gn(32, 32))
        self.s1 = nn.Sequential(conv_gn(32 + k, 32), conv_gn(32, 32))
        self.head = nn.Conv2d(32, 1, 1); _prior(self.head)
        self.has_aux = False
    def forward(self, x):
        f0, f1, f2, f3 = self.backbone(x)
        y = self.u1(self.u2(self.u3(self.center(f3), f2), f1), f0)                       # stride 4
        H, W = x.shape[-2:]
        if self.hr is not None: h1, h2 = self.hr(x)
        y = F.interpolate(y, size=((H + 1) // 2, (W + 1) // 2), mode="bilinear", align_corners=False)
        if self.hr is not None:
            y = F.interpolate(y, size=h2.shape[-2:], mode="bilinear", align_corners=False) if y.shape[-2:] != h2.shape[-2:] else y
            y = torch.cat([y, h2], 1)
        y = self.s2(y)
        y = F.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)
        if self.hr is not None: y = torch.cat([y, h1], 1)
        return {"seg": self.head(self.s1(y))}


# ───────────────────────── SegFormer-B2 ─────────────────────────
MIT_B2 = dict(num_channels=3, num_encoder_blocks=4, depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1],
              hidden_sizes=[64, 128, 320, 512], patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
              num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4], decoder_hidden_size=768,
              drop_path_rate=0.1, num_labels=1)


class SegFormerB2(nn.Module):
    enc_prefix = "net.segformer."
    def __init__(self, pretrained=True, name="nvidia/mit-b2"):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation, SegformerConfig
        from transformers.utils import logging as hfl
        hfl.set_verbosity_error()
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(name, num_labels=1, ignore_mismatched_sizes=True)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(**MIT_B2))
        _prior(self.net.decode_head.classifier); self.has_aux = False
    def forward(self, x):
        lo = self.net(pixel_values=x).logits
        return {"seg": F.interpolate(lo, size=x.shape[-2:], mode="bilinear", align_corners=False)}


# ───────────────────────── DeepLabV3+ (ResNet-50) ─────────────────────────
def cbr(i, o, k=3, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=d * (k // 2), dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ASPPv3(nn.Module):
    def __init__(self, cin, cout=256, rates=(6, 12, 18)):
        super().__init__()
        self.b = nn.ModuleList([cbr(cin, cout, 1)] + [cbr(cin, cout, 3, r) for r in rates])
        self.gap = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cin, cout, 1, bias=False), nn.ReLU(inplace=True))
        self.proj = cbr(cout * (len(rates) + 2), cout, 1)
    def forward(self, x):
        y = [b(x) for b in self.b] + [F.interpolate(self.gap(x), size=x.shape[-2:], mode="bilinear", align_corners=False)]
        return self.proj(torch.cat(y, 1))


class DeepLabV3p(nn.Module):
    enc_prefix = "backbone."
    def __init__(self, pretrained=True, enc="resnet50.a1_in1k"):
        super().__init__()
        import timm
        self.backbone = timm.create_model(enc, pretrained=pretrained, features_only=True, out_indices=(1, 4), output_stride=16)
        cl, ch = self.backbone.feature_info.channels()
        self.aspp, self.low = ASPPv3(ch, 256), cbr(cl, 48, 1)
        self.dec = nn.Sequential(cbr(256 + 48, 256), cbr(256, 256))
        self.head = nn.Conv2d(256, 1, 1); _prior(self.head); self.has_aux = False
    def forward(self, x):
        low, high = self.backbone(x)
        y = F.interpolate(self.aspp(high), size=low.shape[-2:], mode="bilinear", align_corners=False)
        y = self.head(self.dec(torch.cat([y, self.low(low)], 1)))
        return {"seg": F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)}


# ───────────────────────── DCMA-Net (re-implementation) ─────────────────────────
class ResBlock(nn.Module):        # Fig. 5: conv3-BN-ReLU-conv3-BN-ReLU + conv1-BN-ReLU shortcut, summed
    def __init__(self, i, o):
        super().__init__(); self.body = nn.Sequential(cbr(i, o), cbr(o, o)); self.sc = cbr(i, o, 1)
    def forward(self, x): return self.body(x) + self.sc(x)


class ResNetModule(nn.Sequential):  # "each ResNet module consists of two cascaded parts"
    def __init__(self, i, o): super().__init__(ResBlock(i, o), ResBlock(o, o))


class MFE(nn.Module):               # Fig. 4, Eqs. (1)-(2): 1x1, four hierarchical dilated 3x3 (r = 1,3,5,7), 1x1 + skip
    def __init__(self, c):
        super().__init__(); assert c % 4 == 0; q = c // 4
        self.inp = nn.Conv2d(c, c, 1, bias=False)
        self.br = nn.ModuleList([cbr(q, q, 3, d) for d in (1, 3, 5, 7)])
        self.fuse = nn.Conv2d(c, c, 1, bias=False)
    def forward(self, x):
        f = self.inp(x); outs, prev = [], None
        for p, b in zip(torch.chunk(f, 4, 1), self.br):
            prev = b(p if prev is None else p + prev); outs.append(prev)
        return self.fuse(torch.cat(outs, 1)) + f


class ASPPd(nn.Module):             # Fig. 6: 1x1 + four 3x3 (rates 3,5,7,9) + GAP, concat, 1x1-BN-ReLU
    def __init__(self, i, o, rates=(3, 5, 7, 9)):
        super().__init__()
        self.b = nn.ModuleList([cbr(i, o, 1)] + [cbr(i, o, 3, r) for r in rates])
        self.gap = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.out = cbr(o * (len(rates) + 2), o, 1)
    def forward(self, x):
        y = [b(x) for b in self.b] + [F.interpolate(self.gap(x), size=x.shape[-2:], mode="bilinear", align_corners=False)]
        return self.out(torch.cat(y, 1))


class HSwish(nn.Module):
    def forward(self, x): return x * F.relu6(x + 3.0) / 6.0


class CASK(nn.Module):              # Fig. 7, Eqs. (3)-(11)
    def __init__(self, c, cu, r_sk=16, r_ca=32):
        super().__init__()
        self.p12, self.pu = nn.Conv2d(c, c, 1, bias=False), nn.Conv2d(cu, c, 1, bias=False)
        self.sk = nn.ModuleList([cbr(c, c, k) for k in (3, 5, 7)])
        z = max(c // r_sk, 32)
        self.fc1 = nn.Sequential(nn.Linear(c, z), nn.ReLU(inplace=True)); self.fc2 = nn.Linear(z, 3 * c)
        mip = max(8, c // r_ca)
        self.ca = nn.Sequential(nn.Conv2d(c, mip, 1, bias=False), nn.BatchNorm2d(mip), HSwish())
        self.ch, self.cw = nn.Conv2d(mip, c, 1), nn.Conv2d(mip, c, 1)
        self.out = nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.ReLU(inplace=True))
    def forward(self, f1, f2, fu):
        fin = F.relu(self.p12(F.relu(f1 + f2)) + self.pu(fu))                       # Eq. (3)
        fs = [b(fin) for b in self.sk]; mix = fs[0] + fs[1] + fs[2]                  # Eq. (4)
        a = self.fc2(self.fc1(mix.mean((2, 3)))).view(-1, 3, mix.shape[1]).softmax(1)   # Eq. (5)
        o1 = sum(fs[i] * a[:, i, :, None, None] for i in range(3))                   # Eq. (6)
        n, c, h, w = fin.shape
        xh, xw = fin.mean(3, keepdim=True), fin.mean(2, keepdim=True).permute(0, 1, 3, 2)
        y = self.ca(torch.cat([xh, xw], 2)); yh, yw = torch.split(y, [h, w], 2)      # Eqs. (7)-(8)
        o2 = fin * torch.sigmoid(self.ch(yh)) * torch.sigmoid(self.cw(yw.permute(0, 1, 3, 2)))   # Eqs. (9)-(10)
        return self.out(torch.cat([o1, o2], 1))                                      # Eq. (11)


class DCMANet(nn.Module):
    enc_prefix = "__none__"
    min_train_bs = 2      # BatchNorm after global pooling (ASPP image-pooling branch) needs >= 2 samples in training
    def __init__(self, widths=(16, 32, 64, 128, 128), slice_mode="tile", rows=3, cols=4):
        super().__init__(); w = list(widths); self.rows, self.cols, self.mode = rows, cols, slice_mode
        cin_t = 3 if slice_mode == "tile" else 3 * rows * cols
        self.enc_full = nn.ModuleList([nn.Sequential(ResNetModule(3 if i == 0 else w[i - 1], w[i]), MFE(w[i])) for i in range(5)])
        self.enc_tile = nn.ModuleList([nn.Sequential(ResNetModule(cin_t if i == 0 else w[i - 1], w[i]), MFE(w[i])) for i in range(5)])
        self.aspp = ASPPd(2 * w[4], w[4])
        self.cask = nn.ModuleList([CASK(w[i], w[i] if i == 4 else w[i + 1]) for i in range(5)])
        self.dres = nn.ModuleList([ResNetModule(w[i], w[i]) for i in range(5)])
        self.head = nn.Conv2d(w[0], 1, 1); _prior(self.head); self.has_aux = False
    def _tiles(self, x):
        n, c, H, W = x.shape; h, ww = H // self.rows, W // self.cols
        x = x[..., :h * self.rows, :ww * self.cols]
        return x.reshape(n, c, self.rows, h, self.cols, ww).permute(0, 2, 4, 1, 3, 5).reshape(n * self.rows * self.cols, c, h, ww)
    def _untile(self, t, n, size):
        b, c, h, w = t.shape
        y = t.reshape(n, self.rows, self.cols, c, h, w).permute(0, 3, 1, 4, 2, 5).reshape(n, c, self.rows * h, self.cols * w)
        return y if y.shape[-2:] == size else F.interpolate(y, size=size, mode="nearest")
    def forward(self, x):
        n = x.shape[0]; a = x
        b = self._tiles(x)
        if self.mode == "chan":
            b = b.reshape(n, self.rows * self.cols, 3, b.shape[-2], b.shape[-1]).reshape(n, -1, b.shape[-2], b.shape[-1])
        ff, ft = [], []
        for i in range(5):
            if i: a, b = F.max_pool2d(a, 2), F.max_pool2d(b, 2)
            a = self.enc_full[i](a); b = self.enc_tile[i](b); ff.append(a)
            ft.append(self._untile(b, n, a.shape[-2:]) if self.mode == "tile"
                      else F.interpolate(b, size=a.shape[-2:], mode="bilinear", align_corners=False))
        y = self.aspp(torch.cat([ft[4], ff[4]], 1))
        for i in range(4, -1, -1):
            if i < 4: y = F.interpolate(y, size=ff[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.dres[i](self.cask[i](ft[i], ff[i], y))
        y = self.head(y)
        if y.shape[-2:] != x.shape[-2:]:
            y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"seg": y}


# ───────────────── bridge baselines: architectures that also appear in DCMA-Net's tables ─────────────────
class DeepCrackLiu(nn.Module):
    enc_prefix = "__none__"; has_aux = False
    WSIDE = (0.5, 0.75, 1.0, 0.75, 0.5)                 # side-output loss weights of the reference implementation
    def __init__(self, ngf=64):
        super().__init__()
        def block(cin, cout, n):
            L = []
            for i in range(n):
                L += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)]
            return nn.Sequential(*L)
        ch, nb = (ngf, ngf * 2, ngf * 4, ngf * 8, ngf * 8), (2, 2, 3, 3, 3)
        self.stages = nn.ModuleList(); cin = 3
        for c, k in zip(ch, nb): self.stages.append(block(cin, c, k)); cin = c
        self.sides = nn.ModuleList([nn.Conv2d(c, 1, 1, bias=False) for c in ch])
        self.fuse = nn.Conv2d(5, 1, 1, bias=False)
        for m in self.modules():                       # reference init_net(init_type="xavier", init_gain=0.02)
            if isinstance(m, nn.Conv2d): nn.init.xavier_normal_(m.weight, gain=0.02)
            elif isinstance(m, nn.BatchNorm2d): nn.init.normal_(m.weight, 1.0, 0.02); nn.init.zeros_(m.bias)
    def forward(self, x):
        h, w = x.shape[-2:]; f, sides = x, []
        for i, (st, sd) in enumerate(zip(self.stages, self.sides)):
            f = st(F.max_pool2d(f, 2) if i else f)
            o = sd(f)
            sides.append(o if i == 0 else F.interpolate(o, size=(h, w), mode="bilinear", align_corners=True))
        return {"seg": self.fuse(torch.cat(sides, 1)), "side": sides}


class _DC(nn.Sequential):
    def __init__(self, i, o):
        super().__init__(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class _Up(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.up = nn.ConvTranspose2d(i, i // 2, 2, 2); self.conv = _DC(i, o)
    def forward(self, x, y):
        x = self.up(x)
        if x.shape[-2:] != y.shape[-2:]: x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([y, x], 1))


class UNetPlain(nn.Module):
    enc_prefix = "__none__"; has_aux = False
    def __init__(self):
        super().__init__()
        self.inc = _DC(3, 64); self.down = nn.ModuleList([_DC(64, 128), _DC(128, 256), _DC(256, 512), _DC(512, 1024)])
        self.ups = nn.ModuleList([_Up(1024, 512), _Up(512, 256), _Up(256, 128), _Up(128, 64)])
        self.outc = nn.Conv2d(64, 1, 1)
    def forward(self, x):
        f = [self.inc(x)]
        for d in self.down: f.append(d(F.max_pool2d(f[-1], 2)))
        y = f[-1]
        for u, sk in zip(self.ups, f[-2::-1]): y = u(y, sk)
        return {"seg": self.outc(y)}


class Scaled(nn.Module):
    """Input up-sampling by s (as crack_arch's internal scale), logits returned at the input size."""
    def __init__(self, net, s):
        super().__init__(); self.net, self.s = net, float(s)
        self.enc_prefix = "net." + net.enc_prefix; self.has_aux = net.has_aux
        self.min_train_bs = getattr(net, "min_train_bs", 1)
    def forward(self, x):
        if self.s == 1.0: return self.net(x)
        o = self.net(F.interpolate(x, scale_factor=self.s, mode="bilinear", align_corners=False))
        rs = lambda v: F.interpolate(v, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {k: ([rs(t) for t in v] if isinstance(v, (list, tuple)) else rs(v)) for k, v in o.items()}


def build(spec, pretrained=True):
    """spec: dict(model=..., variant={...}, scale=...). Returns the model (CPU, train mode)."""
    m, v, s = spec["model"], dict(spec.get("variant") or {}), float(spec.get("scale", 1.0))
    if m == "hrsa":
        net = HRSA(pretrained=pretrained, scale=s, **v)                  # scale handled inside crack_arch
        return net
    if m == "unet": net = UNetCNX(pretrained=pretrained, **v)
    elif m == "segformer": net = SegFormerB2(pretrained=pretrained, **v)
    elif m == "deeplab": net = DeepLabV3p(pretrained=pretrained, **v)
    elif m == "dcma": net = DCMANet(**v)
    elif m == "deepcrack": net = DeepCrackLiu(**v)
    elif m == "unet0": net = UNetPlain(**v)
    else: raise ValueError(m)
    return Scaled(net, s) if s != 1.0 else net


def param_groups(model):
    pre = getattr(model, "enc_prefix", "__none__"); enc, rest = [], []
    for n, p in model.named_parameters():
        if p.requires_grad: (enc if n.startswith(pre) else rest).append(p)
    return enc, rest


def min_train_bs(model):
    """Smallest training micro-batch the model accepts (1 unless BatchNorm follows a global pooling)."""
    return int(getattr(model, "min_train_bs", 1))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def n_buffers(model):
    return sum(b.numel() for n, b in model.named_buffers() if "num_batches_tracked" not in n)
