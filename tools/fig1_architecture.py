"""Draws Fig. 1 (CrackHRSA-Net architecture) and checks its geometry: every label inside its box, no two boxes
overlapping, no arrow crossing a box, a label or another arrow. Usage: python fig1_architecture.py [out.png]"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 7, "savefig.bbox": "standard"})
W, H, DPI = 7.16, 2.45, 400
p = W / 7; cx = [p / 2 + i * p for i in range(7)]
bw, bh = 0.84, 0.44
yA, yB, yC = 1.92, 1.17, 0.40
ENC = dict(fc="#e9eff8", ec="#3e649b"); DEC = dict(fc="#fcefdf", ec="#b86e1f")
HRS = dict(fc="#ddf2e8", ec="#17784f"); NEU = dict(fc="#ffffff", ec="#333333")

fig = plt.figure(figsize=(W, H), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
boxes, texts, free_texts, arrows, frames = {}, {}, [], [], {}


def box(name, x, y, lines, style, lw=0.8):
    ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.045",
                                fc=style["fc"], ec=style["ec"], lw=lw, zorder=2))
    texts[name] = ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=7, linespacing=1.15, zorder=4)
    boxes[name] = (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)


def arrow(pts, src, dst):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color="#333333", lw=0.8, zorder=3))
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#333333",
                                 shrinkA=0, shrinkB=0, zorder=3))
    arrows.append((pts, src, dst))


box("in", cx[0], yA, ["Input image", "544×384×3"], NEU)
for i, (n, c, s) in enumerate([("s1", 96, "1/4"), ("s2", 192, "1/8"), ("s3", 384, "1/16"), ("s4", 768, "1/32")]):
    box(n, cx[3 + i], yA, [f"Stage {i + 1}", f"{c} ch, {s}"], ENC)
box("nk", cx[6], yC, ["DenseASPP-L", "d = 3, 6, 12, 18", "256 ch, 1/32"], ENC)
box("d3", cx[5], yC, ["Decoder 3", "+ ASA", "256 ch, 1/16"], DEC)
box("d2", cx[4], yC, ["Decoder 2", "+ ASA", "128 ch, 1/8"], DEC)
box("d1", cx[3], yC, ["Decoder 1", "64 ch, 1/4"], DEC)
box("f2", cx[2], yC, ["Up + fuse", "48 ch, 1/2"], DEC)
box("f1", cx[1], yC, ["Up + fuse", "48 ch, 1/1"], DEC)
box("hd", cx[0], yC, ["Seg. head", "P(crack), 1/1"], NEU)
box("h1", cx[1], yB, ["Stem +", "2 blocks", "48 ch, 1/1"], HRS, lw=1.2)
box("h2", cx[2], yB, ["Stride 2 +", "2 blocks", "48 ch, 1/2"], HRS, lw=1.2)
fx0, fx1, fy0, fy1 = cx[1] - bw / 2 - 0.07, cx[2] + bw / 2 + 0.07, yB - bh / 2 - 0.06, yB + bh / 2 + 0.18
ax.add_patch(Rectangle((fx0, fy0), fx1 - fx0, fy1 - fy0, fill=False, ec=HRS["ec"], lw=0.8, ls=(0, (3, 2)), zorder=1))
frames["hr"] = ((fx0, fy0, fx1, fy1), ["h1", "h2"])
free_texts.append(("hr_title", ax.text((fx0 + fx1) / 2, yB + bh / 2 + 0.09, "Full-resolution path", ha="center",
                                       va="center", fontsize=8, color=HRS["ec"], zorder=4), "hr"))
free_texts.append(("enc_title", ax.text((cx[3] + cx[6]) / 2, yA + bh / 2 + 0.14,
                                        "ConvNeXt V2-Tiny encoder (ImageNet-22k pre-trained)", ha="center",
                                        va="center", fontsize=8, color=ENC["ec"], zorder=4), None))
free_texts.append(("skip_lbl", ax.text((cx[4] + cx[5]) / 2, yB, "boundary-\ngated skips", ha="center", va="center",
                                       fontsize=7, linespacing=1.15, color="#333333", zorder=4), None))
L, R, T, B = (lambda n: boxes[n][0]), (lambda n: boxes[n][2]), (lambda n: boxes[n][3]), (lambda n: boxes[n][1])
arrow([(R("in"), yA), (L("s1"), yA)], "in", "s1")
for a, b in (("s1", "s2"), ("s2", "s3"), ("s3", "s4")):
    arrow([(R(a), yA), (L(b), yA)], a, b)
arrow([(cx[6], B("s4")), (cx[6], T("nk"))], "s4", "nk")
for s, d, i in (("s3", "d3", 5), ("s2", "d2", 4), ("s1", "d1", 3)):
    arrow([(cx[i], B(s)), (cx[i], T(d))], s, d)
for a, b in (("nk", "d3"), ("d3", "d2"), ("d2", "d1"), ("d1", "f2"), ("f2", "f1"), ("f1", "hd")):
    arrow([(L(a), yC), (R(b), yC)], a, b)
arrow([(cx[0], B("in")), (cx[0], yB), (L("h1"), yB)], "in", "h1")
arrow([(R("h1"), yB), (L("h2"), yB)], "h1", "h2")
arrow([(cx[1], B("h1")), (cx[1], T("f1"))], "h1", "f1")
arrow([(cx[2], B("h2")), (cx[2], T("f2"))], "h2", "f2")
out = sys.argv[1] if len(sys.argv) > 1 else "fig1_architecture.png"
fig.savefig(out, dpi=DPI)

# ---------------- geometric checks (inches) ----------------
r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
def tb(t):
    e = t.get_window_extent(r); (x0, y0), (x1, y1) = inv.transform([[e.x0, e.y0], [e.x1, e.y1]]); return (x0, y0, x1, y1)
def inter(a, b, g=0.0): return not (a[2] + g <= b[0] or b[2] + g <= a[0] or a[3] + g <= b[1] or b[3] + g <= a[1])
def inside(a, b, pd=0.0): return a[0] >= b[0] + pd and a[1] >= b[1] + pd and a[2] <= b[2] - pd and a[3] <= b[3] - pd
probs = []
probs += [("text outside box", n) for n, t in texts.items() if not inside(tb(t), boxes[n], 0.025)]
nm = list(boxes)
probs += [("boxes overlap", a, b) for i, a in enumerate(nm) for b in nm[i + 1:] if inter(boxes[a], boxes[b], 0.05)]
allt = [(n, tb(t)) for n, t in texts.items()] + [(n, tb(t)) for n, t, _ in free_texts]
probs += [("texts overlap", a[0], b[0]) for i, a in enumerate(allt) for b in allt[i + 1:] if inter(a[1], b[1], 0.02)]
for n, t, fr in free_texts:
    b = tb(t)
    probs += [("free text on box", n, m) for m, bx in boxes.items() if inter(b, bx, 0.02)]
    if fr and not inside(b, frames[fr][0], 0.02): probs.append(("title outside frame", n))
    if not fr: probs += [("free text on frame", n) for f, (fb, _) in frames.items() if inter(b, fb, 0.02)]
for pts, s, d in arrows:
    P = np.array([(a[0] + (b[0] - a[0]) * k / 200, a[1] + (b[1] - a[1]) * k / 200)
                  for a, b in zip(pts[:-1], pts[1:]) for k in range(201)])
    for m, bx in boxes.items():
        q = P if m not in (s, d) else P[np.minimum(np.hypot(*(P - pts[0]).T), np.hypot(*(P - pts[-1]).T)) > 0.01]
        if ((q[:, 0] > bx[0] + 1e-6) & (q[:, 0] < bx[2] - 1e-6) & (q[:, 1] > bx[1] + 1e-6) & (q[:, 1] < bx[3] - 1e-6)).any():
            probs.append(("arrow through box", s, d, m))
    for n, b in allt:
        if ((P[:, 0] > b[0] - 0.01) & (P[:, 0] < b[2] + 0.01) & (P[:, 1] > b[1] - 0.01) & (P[:, 1] < b[3] + 0.01)).any():
            probs.append(("arrow through text", s, d, n))
print("geometry checks:", probs if probs else "all passed")
