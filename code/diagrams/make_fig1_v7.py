"""Build Figure 1 (method) as an editable SVG, then convert it to PDF and PNG.

Every measured value is read from paper/numbers.tex (code/make_numbers.py); nothing is typed into the drawing.
Writes paper/diagrams/fig1_method_v7.svg, .pdf and .png (rsvg-convert, else Inkscape; renders are kept when the SVG
is unchanged). viewBox units are 0.1 mm, so font sizes are real points (1 pt = 3.528 units).

    python code/diagrams/make_fig1_v7.py
"""
from __future__ import annotations

import math

import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", "..", "paper"))
NUMBERS = os.path.join(PAPER, "numbers.tex")
OUTDIR = os.path.join(PAPER, "diagrams")

# --- numbers -------------------------------------------------------------------------------------
N = {}
for line in open(NUMBERS):
    m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
    if m:
        N[m.group(1)] = m.group(2)


def n(key):
    if key not in N:
        raise KeyError(f"numbers.tex has no macro \\{key} - add a producer for it, do not inline")
    return N[key]


def f(key):
    return float(n(key))


PT = 3.528  # 1 pt in viewBox units (0.1 mm)

# --- design system -------------------------------------------------------------------------------
# Hues: lav = non-coding context, pea = coding boundary, min = called gene, cre = ORF features, mut = stop / non-gene
C = {
    "lav": ("#F2ECFB", "#E5DBF6", "#A590D2", "#463668"),
    "pea": ("#FDF1E5", "#FAE4D0", "#DFA269", "#7C4A16"),
    "min": ("#E6F4EB", "#D6EDDF", "#6DB78B", "#1F5138"),
    "cre": ("#FEF9E9", "#FCF1D6", "#DBBE76", "#6A5418"),
    "mut": ("#F6F6F7", "#EFEFF1", "#D2D2D8", "#8E8E97"),
}
INK, SUB, FAINT = "#232326", "#7C7C85", "#B9B9C2"
ARROW = "#9A9AA6"   # every connector
DNA_F, DNA_E = "#EEF2F6", "#B7C2CE"


# Reverse-strand (fill, stroke): a slightly darker tone of the forward hue
_REV = {
    "pea": ("#F6D0AF", "#A6612A"),
    "min": ("#B4DCC4", "#3B7A56"),
    "lav": ("#D3C4EC", "#5F4A99"),
    "mut": ("#DEDEE2", "#6E6E78"),
    "cre": ("#F4E3BC", "#8A6E28"),
}


def strand_ink(hue, rev):
    """(fill, stroke) for a gene arrow, distinguished by tone within one hue family."""
    if rev:
        return _REV.get(hue, (C[hue][2], C[hue][3]))
    return (C[hue][1], C[hue][2])


MIN_PT = 5.0     # smallest font size (pt)
SM = 5.5         # size of every secondary label
ARW = f'<tspan font-size="{1.45 * SM * PT:.2f}"> \u2192 </tspan>'   # layer-spec arrow
IT = lambda v: f'<tspan font-style="italic">{v}</tspan>'   # italic variable


def txt(x, y, s, size=6.0, weight=400, fill=INK, anchor="start", ls=0, style="", opacity=None):
    size = max(size, MIN_PT)
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    w = f' font-weight="{weight}"' if weight != 400 else ""
    l = f' letter-spacing="{ls}"' if ls else ""
    st = f' font-style="{style}"' if style else ""
    op = f' opacity="{opacity}"' if opacity is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size * PT:.2f}"{w}{a}{l}{st} '
            f'fill="{fill}"{op}>{s}</text>')


def mid_baseline(size, descender=False):
    """Baseline offset from a box's vertical center that optically centers one line (descender: text has g, p, y)."""
    _cap, _desc = 0.70, (0.212 if descender else 0.0)
    return (_cap - _desc) / 2 * max(size, MIN_PT) * PT


def card(x, y, w, h, kind, title, micro=None, micro2=None, dashed=False, rx=9, ts=6.1,
         title2=None, lead=15.85):
    """A card: soft gradient panel, thin border, bold title + grey micro-label(s)."""
    _f1, _f2, stroke, tcol = C[kind]
    d = ' stroke-dasharray="7 5"' if dashed else ""
    # no drop shadow: rsvg would rasterize a filtered card body
    g = ['<g class="card">',
         f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
         f'fill="url(#g{kind})" stroke="{stroke}" stroke-width="1.8"{d}/>']
    cx = x + w / 2
    if title2 is not None:
        _L2, _C2 = 1.12 * ts * PT, 0.70 * ts * PT          # baseline-to-baseline; cap height
        _b1 = y + h / 2 - (_L2 + _C2) / 2 + _C2
        g.append(txt(cx, _b1, title, ts, 700, tcol, "middle"))
        g.append(txt(cx, _b1 + _L2, title2, ts, 700, tcol, "middle"))
    elif micro2 is not None:
        g.append(txt(cx, y + h / 2 - 7.5 * PT * 0.42, title, 6.1, 700, tcol, "middle"))
        g.append(txt(cx, y + h / 2 + 2.0 * PT * 0.55, micro, SM, 400, SUB, "middle"))
        g.append(txt(cx, y + h / 2 + 7.4 * PT * 0.60, micro2, SM, 400, SUB, "middle"))
    elif micro is not None:
        _LEAD, _CAPT = lead, 0.70 * 6.1 * PT        # baseline-to-baseline; cap height of the title
        _top = y + h / 2 - (_CAPT + _LEAD) / 2
        g.append(txt(cx, _top + _CAPT, title, 6.1, 700, tcol, "middle"))
        g.append(txt(cx, _top + _CAPT + _LEAD, micro, SM, 400, SUB, "middle"))
    else:
        g.append(txt(cx, y + h / 2 + mid_baseline(ts), title, ts, 700, tcol, "middle"))
    g.append("</g>")
    return "\n".join(g)


def gene_arrow(x0, x1, cy, h, fill, stroke, rev=False):
    hd = min(h * 0.62, abs(x1 - x0) * 0.34)
    if not rev:
        pts = f"{x0},{cy - h / 2} {x1 - hd},{cy - h / 2} {x1},{cy} {x1 - hd},{cy + h / 2} {x0},{cy + h / 2}"
    else:
        pts = f"{x1},{cy - h / 2} {x0 + hd},{cy - h / 2} {x0},{cy} {x0 + hd},{cy + h / 2} {x1},{cy + h / 2}"
    return (f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.4" '
            f'stroke-linejoin="round"/>')


def arrow(x0, y0, x1, y1, col=ARROW, w=1.3, marker="ar"):
    return (f'<path d="M {x0:.1f} {y0:.1f} L {x1:.1f} {y1:.1f}" stroke="{col}" stroke-width="{w}" '
            f'fill="none" marker-end="url(#{marker})" stroke-linecap="round"/>')


def elbow(x0, y0, x1, y1, col=ARROW, w=1.3, marker="ar", mid=None):
    m = mid if mid is not None else (y0 + y1) / 2
    r = 7 if abs(x1 - x0) > 16 else 0          # corner radius, dropped when the run is too short
    sx = 1 if x1 > x0 else -1
    if r:
        d = (f"M {x0:.1f} {y0:.1f} V {m - r:.1f} Q {x0:.1f} {m:.1f} {x0 + sx * r:.1f} {m:.1f} "
             f"H {x1 - sx * r:.1f} Q {x1:.1f} {m:.1f} {x1:.1f} {m + r:.1f} V {y1:.1f}")
    else:
        d = f"M {x0:.1f} {y0:.1f} V {m:.1f} H {x1:.1f} V {y1:.1f}"
    return (f'<path d="{d}" stroke="{col}" stroke-width="{w}" fill="none" '
            f'marker-end="url(#{marker})" stroke-linejoin="round" stroke-linecap="round"/>')


def brace(x0, x1, y, col, depth=13):
    """A brace over a window: arms down to the sequence, center nub up to the label."""
    mx = (x0 + x1) / 2
    r = min(depth, (x1 - x0) / 2)
    nub = depth * 0.42
    return (f'<path d="M {x0:.1f} {y + depth:.1f} q 0 {-depth} {r:.1f} {-depth} '
            f'H {mx - 2:.1f} q 2 0 2 {-nub:.1f} q 0 {nub:.1f} 2 {nub:.1f} '
            f'H {x1 - r:.1f} q {r:.1f} 0 {r:.1f} {depth:.1f}" '
            f'fill="none" stroke="{col}" stroke-width="1.4" stroke-linecap="round"/>')


def panel_label(x, y, letter, title, sub=None):
    o = [txt(x, y, letter, 8.0, 700, INK),  # 8 pt bold, as in the plots
         txt(x + 26, y, title, 6.9, 700, INK)]
    if sub:
        o.append(txt(x + 26, y + 8.6 * PT, sub, 5.1, 400, SUB))
    return "\n".join(o)



BASE_PT = 6.0    # nucleotide glyph size (pt)
CELLW, CELLH = 17, 22


def base_cells(x0, y, n, w, h, kind, seq=None, gap=1.0, codon_ticks=False):
    """A run of nucleotide cells, optionally lettered."""
    f1, _f2, st, tc = C[kind]
    o = []
    for i in range(n):
        x = x0 + i * (w + gap)
        o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="1.2" '
                 f'fill="{f1}" stroke="{st}" stroke-width="0.9"/>')
        if seq and i < len(seq):
            o.append(txt(x + w / 2, y + h / 2 + mid_baseline(BASE_PT), seq[i], BASE_PT, 500, tc,
                         "middle"))
        if codon_ticks and i and i % 3 == 0:
            o.append(f'<line x1="{x - gap / 2:.1f}" y1="{y - 3}" x2="{x - gap / 2:.1f}" '
                     f'y2="{y + h + 3}" stroke="{st}" stroke-width="1.1" opacity="0.75"/>')
    return "\n".join(o)


def feature_strip(x, y, w, h, rows=6, cols=26, hue="lav", seed=7):
    """A schematic feature map (token x channel grid, not real values)."""
    st = C[hue][2]
    o = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" fill="white" '
         f'stroke="{st}" stroke-width="1.1"/>']
    cw, ch = w / cols, h / rows
    v = seed
    for r in range(rows):
        for c in range(cols):
            v = (v * 1103515245 + 12345) % 2147483648
            a = 0.06 + 0.60 * ((v >> 16) % 1000) / 1000.0 * (0.55 + 0.45 * abs(math.sin(c * 0.6 + r)))
            o.append(f'<rect x="{x + c * cw:.2f}" y="{y + r * ch:.2f}" width="{cw:.2f}" '
                     f'height="{ch:.2f}" fill="{st}" opacity="{a:.2f}"/>')
    return "\n".join(o)


def attn_pool(x, y, w, h, hue, heads, label=True, seed=0):
    """Attention pooling as a schematic weight profile (not real attention weights)."""
    st, tc = C[hue][2], C[hue][3]
    o = []
    n = 26
    bw = w / n
    f1, p1 = 0.46 + 0.07 * (seed % 3), 0.9 * seed
    f2, p2 = 0.31 + 0.05 * (seed % 4), 2.1 * seed
    for i in range(n):
        a = 0.62 * abs(math.sin(i * f1 + p1)) ** 2 + 0.38 * abs(math.cos(i * f2 + p2)) ** 3
        a = 0.14 + 0.86 * min(1.0, a)
        bh = h * (0.16 + 0.84 * a)
        o.append(f'<rect x="{x + i * bw:.2f}" y="{y + h - bh:.2f}" width="{bw * 0.68:.2f}" '
                 f'height="{bh:.2f}" rx="1.4" fill="{st}" opacity="{0.34 + 0.56 * a:.2f}"/>')
    o.append(f'<line x1="{x:.1f}" y1="{y + h + 1:.1f}" x2="{x + w:.1f}" y2="{y + h + 1:.1f}" '
             f'stroke="{st}" stroke-width="1.1" opacity="0.5"/>')
    if label:
        o.append(txt(x + w / 2, y - 12, "Attention pooling", SM, 700, tc, "middle"))
        o.append(txt(x + w + 8, y + h, f"{heads} heads", SM, 400, SUB))
    return "\n".join(o)


def vector_col(x, y, w, h, hue, cells=9, seed=3):
    """A pooled embedding drawn as a vertical vector."""
    st = C[hue][2]
    o = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" fill="white" '
         f'stroke="{st}" stroke-width="1.1"/>']
    ch = h / cells
    v = seed
    for i in range(cells):
        v = (v * 1103515245 + 12345) % 2147483648
        a = 0.10 + 0.72 * ((v >> 18) % 1000) / 1000.0
        o.append(f'<rect x="{x:.1f}" y="{y + i * ch:.2f}" width="{w:.1f}" height="{ch:.2f}" '
                 f'fill="{st}" opacity="{a:.2f}"/>')
    return "\n".join(o)



# canvas (viewBox units, 0.1 mm), cropped to content
W, H = 1720, 1348
out = []

# ------------------------------------------------------------------------------------------------
# defs
# ------------------------------------------------------------------------------------------------
grads = "\n".join(
    f'<linearGradient id="g{k}" x1="0" y1="0" x2="0" y2="1">'
    f'<stop offset="0" stop-color="{v[0]}"/><stop offset="1" stop-color="{v[1]}"/></linearGradient>'
    for k, v in C.items())

out.append(f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W / 10:.1f}mm" height="{H / 10:.1f}mm"
     viewBox="0 0 {W} {H}" font-family="Arial, Liberation Sans, Helvetica, sans-serif">
<defs>
{grads}
<linearGradient id="gmap" x1="0" y1="0" x2="1" y2="0">
  <stop offset="0" stop-color="#C9B6EA"/><stop offset="0.5" stop-color="#A590D2"/>
  <stop offset="1" stop-color="#C9B6EA"/></linearGradient>
<filter id="soft" x="-12%" y="-25%" width="124%" height="150%">
  <feDropShadow dx="0" dy="2.2" stdDeviation="2.6" flood-color="#3A3A55" flood-opacity="0.07"/>
</filter>
<marker id="ar" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="4.6" markerHeight="4.6"
        orient="auto-start-reverse">
  <path d="M 0.4 1.2 L 9.2 5 L 0.4 8.8 L 2.4 5 Z" fill="{ARROW}"/></marker>
<marker id="arL" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="5.2" markerHeight="5.2"
        orient="auto-start-reverse">
  <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#A590D2"/></marker>
<pattern id="ticks" width="7" height="10" patternUnits="userSpaceOnUse">
  <rect width="7" height="10" fill="{DNA_F}"/>
  <line x1="0" y1="0" x2="0" y2="10" stroke="{DNA_E}" stroke-width="0.9" opacity="0.8"/></pattern>
</defs>
<rect width="{W}" height="{H}" fill="#FFFFFF"/>''')

# ================================================================================================
# PANEL (a) - what the model reads, and what each encoder does to it
# ================================================================================================
out.append('<g id="panel-a">')
out.append(panel_label(14, 34, "a", "DeepGeneFinder model architecture"))
out.append('<g transform="translate(0,-8)">')   # -8 tightens the gap under the panel title

# --- 1. the candidate ORF and the two windows the model reads -------------------------------------
# inset 26 units inside the lanes (92..1708) at both ends
TX0, TX1, TY, TH = 118, 1682, 105, CELLH       # strip height = cell height: codons sit edge-to-edge
ORF0, ORF1 = 620, 1300
out.append(f'<rect x="{TX0}" y="{TY}" width="{TX1 - TX0}" height="{TH}" rx="{TH / 2:.1f}" '
           f'fill="url(#ticks)" stroke="{DNA_E}" stroke-width="1.1"/>')
out.append(txt(TX0 - 10, TY + TH / 2 + mid_baseline(SM), "5\N{PRIME}", SM, 700, SUB, "end"))
out.append(txt(TX1 + 10, TY + TH / 2 + mid_baseline(SM), "3\N{PRIME}", SM, 700, SUB))
out.append(gene_arrow(ORF0, ORF1, TY + TH / 2, TH + 11, C["pea"][1], C["pea"][2]))
out.append(txt((ORF0 + ORF1) / 2, TY + TH / 2 + mid_baseline(6.0), "ORF", 6.0, 700, C["pea"][3], "middle"))

FRAMES = []
LANES = [(250, ORF0, "lav", "Upstream region", n("ckptUpBp")),
         (ORF0, ORF0 + (ORF0 - 250) * 60 / 90, "pea", "Start region",
          n("ckptStartBp"))]
for x0, x1, kind, title, bp in LANES:
    col, tc = C[kind][2], C[kind][3]
    out.append(f'<rect x="{x0:.1f}" y="{TY}" width="{x1 - x0:.1f}" height="{TH}" fill="{col}" '
               f'opacity="0.24"/>')
    out.append(txt((x0 + x1) / 2, TY - 12, title, 5.9, 700, tc, "middle"))
    # frame around each window, drawn after the ORF arrow so it sits on top
    FRAMES.append(f'<rect x="{x0:.1f}" y="{TY - 5.5:.1f}" width="{x1 - x0:.1f}" height="{TH + 11:.1f}" '
                  f'rx="2.5" fill="none" stroke="{tc}" stroke-width="2.6"/>')
# TAA inside the ORF body, clear of the arrowhead
_hd_orf = min((TH + 11) * 0.62, (ORF1 - ORF0) * 0.34)
_taa_x0 = ORF1 - _hd_orf - (3 * CELLW + 2 * 1.0) + 2
for x0, seq, kind in ((ORF0, "ATG", "pea"), (_taa_x0, "TAA", "pea")):
    out.append(base_cells(x0, TY + (TH - CELLH) / 2, 3, CELLW, CELLH, kind, seq=seq, gap=1.0))
out.extend(FRAMES)
out.append(txt(_taa_x0 + (3 * CELLW + 2) / 2, TY - 12, "Stop", 5.9, 700, C["pea"][3], "middle"))

# ==================================================================================================
# Two lanes, one per encoder
# ==================================================================================================
LY0, LY1 = 176, 600                      # lane top / bottom
LA = (92, 872)                           # upstream lane
LB = (928, 1708)                         # start-site lane
HDRH = 34


def lane(x0, x1, hue, title, config):
    c = C[hue]
    o = [f'<rect x="{x0}" y="{LY0}" width="{x1 - x0}" height="{LY1 - LY0}" rx="13" '
         f'fill="{c[2]}" opacity="0.05"/>',
         f'<rect x="{x0}" y="{LY0}" width="{x1 - x0}" height="{LY1 - LY0}" rx="13" fill="none" '
         f'stroke="{c[2]}" stroke-width="1.1" opacity="0.45"/>',
         # header band, rounded on top only
         f'<path d="M {x0} {LY0 + HDRH} V {LY0 + 13} Q {x0} {LY0} {x0 + 13} {LY0} '
         f'H {x1 - 13} Q {x1} {LY0} {x1} {LY0 + 13} V {LY0 + HDRH} Z" '
         f'fill="{c[2]}" opacity="0.16"/>',
         txt(x0 + 16, LY0 + 22, title, 6.3, 700, c[3]),
         txt(x1 - 16, LY0 + 22, config, SM, 400, SUB, "end")]
    return "\n".join(o)


out.append(lane(*LA, "lav", "Upstream encoder", 'Dilated residual blocks'))
out.append(lane(*LB, "pea", "Start-region encoder", 'Frame-aligned block'))
# lane content offset below the header band
_LANE_TOP = HDRH + 30

# funnel from each window down to its lane
for (wx0, wx1, hue, _t, _bp), (lx0, lx1) in zip(LANES, (LA, LB)):
    out.append(f'<path d="M {wx0:.1f} {TY + TH + 9:.1f} L {wx1:.1f} {TY + TH + 9:.1f} '
               f'L {lx1 - 26:.1f} {LY0:.1f} L {lx0 + 26:.1f} {LY0:.1f} Z" '
               f'fill="{C[hue][2]}" opacity="0.11"/>')

# upstream encoder reach on the track's bp scale: the window plus (RF - 1) / 2 on each side
_bp = (ORF0 - LANES[0][0]) / int(n("ckptUpBp"))                 # track units per bp
_half = (int(n("ckptRF")) - 1) // 2
_ctx_lo, _ctx_hi = -int(n("ckptUpBp")) - _half, -1 + _half       # first / last base the features see
_crx = ORF0 + (_ctx_hi + 1) * _bp                               # right edge of base _ctx_hi
_cby = TY + TH + 17                                             # the bar; the arm rises to 8 under it
_cdx = TX0 + 70                                                 # where the open end turns dashed

# one bp scale for both windows: lane A (90 bp) is 1.5x lane B (60 bp)
NSLOT, NC = 9, 8                                   # cell slots in lane B's window / slots that get letters
_gap_b = 0.8
CW = CELLW + _gap_b                                # cell pitch
SEQW_B = NSLOT * 3 * CELLW + (NSLOT * 3 - 1) * _gap_b

# --- 2. inside lane A: the window, then one residual block, repeated ------------------------------
# One residual block (conv, ReLU, + input; cl1 has no norm), drawn once with x N, as _LocalConvBlock.forward.
UPW = 1.5 * SEQW_B                                 # the 90 bp window at the shared scale
NCELL_A = 40                                       # cells drawn across it, last 3 given to the ellipsis
# gap chosen so NCELL_A cells span UPW exactly
GAP_A = (UPW - NCELL_A * CELLW) / (NCELL_A - 1)
UX0 = LA[0] + ((LA[1] - LA[0]) - UPW) / 2
IY = LY0 + _LANE_TOP
out.append(base_cells(UX0, IY, NCELL_A - 3, CELLW, CELLH, "lav", gap=GAP_A))
out.append(txt(UX0, IY - 6, f'{n("ckptUpBp")} bp', SM, 400, SUB))
out.append(txt(UX0 + (NCELL_A - 3 + 1.5) * (CELLW + GAP_A), IY + CELLH / 2 + mid_baseline(6.6),
               "\N{HORIZONTAL ELLIPSIS}", 6.6, 700, C["lav"][2], "middle"))

# representation row y (lane A's block draws its own connector to it)
FY = LY0 + _LANE_TOP + 170
LCX = (LA[0] + LA[1]) / 2                          # lane A center

# block layout: PAD inside the container, GAP between elements, card height, arc height
PAD, GAP, CARDH, ARCH = 14, 26, 46, 18
NODER, ADR, ANNG = 3.2, 13, 20             # input node / summation node radii, gap before the x N
# card widths: widest rendered line ("k = 7, dilation d" 119.2 u, "ReLU" 51.6 u) plus PAD_X each side
PAD_X = 28
CVW, RLW, ANNW = 119.2 * SM / 5.0 + 2 * PAD_X, 51.6 + 2 * PAD_X, 92 * SM / 5.0
# ANNW: rendered width of "d = 1, 4, 16"
BW = 2 * PAD + 2 * NODER + GAP + CVW + GAP + RLW + GAP + 2 * ADR + ANNG + ANNW
BX0 = LA[0] + ((LA[1] - LA[0]) - BW) / 2
BX1 = BX0 + BW
BY0 = IY + CELLH + 26
SKY = BY0 + PAD                                    # the identity arc
CHY = SKY + ARCH + CARDH / 2                       # the chain's center line
BY1 = CHY + CARDH / 2 + PAD
out.append(f'<rect x="{BX0:.1f}" y="{BY0}" width="{BW:.1f}" height="{BY1 - BY0:.1f}" rx="10" '
           f'fill="none" stroke="{C["lav"][2]}" stroke-width="1.3" stroke-dasharray="6 4"/>')
out.append(arrow(LCX, IY + CELLH + 4, LCX, BY0 - 4))

_ex = BX0 + PAD + NODER                            # input node: where the skip forks off the chain
CVX = _ex + NODER + GAP
RLX = CVX + CVW + GAP
ADX = RLX + RLW + GAP + ADR                        # the summation node
ANNX = ADX + ADR + ANNG
out.append(f'<circle cx="{_ex:.1f}" cy="{CHY}" r="{NODER}" fill="{C["lav"][3]}"/>')
out.append(card(CVX, CHY - CARDH / 2, CVW, CARDH, "lav", "Conv 1D",
                micro=f'{IT("k")} = {n("ckptUpKernel")}, dilation {IT("d")}', lead=19.0))
out.append(card(RLX, CHY - CARDH / 2, RLW, CARDH, "lav", "ReLU", ts=5.6))
out.append(arrow(_ex + NODER + 1, CHY, CVX - 7, CHY))
out.append(arrow(CVX + CVW, CHY, RLX - 7, CHY))
out.append(arrow(RLX + RLW, CHY, ADX - ADR - 7, CHY))
out.append(f'<circle cx="{ADX:.1f}" cy="{CHY}" r="{ADR}" fill="white" stroke="{C["lav"][3]}" '
           f'stroke-width="1.5"/>')
# the + as two strokes: a text glyph sits off center
_pa = ADR * 0.52
out.append(f'<path d="M {ADX - _pa:.1f} {CHY} H {ADX + _pa:.1f} M {ADX:.1f} {CHY - _pa:.1f} V {CHY + _pa:.1f}" '
           f'stroke="{C["lav"][3]}" stroke-width="1.6" stroke-linecap="round" fill="none"/>')
# skip connection from the input node to the summation node
out.append(f'<path d="M {_ex:.1f} {CHY - 6} V {SKY + 7} Q {_ex:.1f} {SKY} {_ex + 10:.1f} {SKY} '
           f'H {ADX - 10:.1f} Q {ADX:.1f} {SKY} {ADX:.1f} {SKY + 7} V {CHY - ADR - 2}" fill="none" '
           f'stroke="{C["lav"][2]}" stroke-width="1.3" marker-end="url(#ar)"/>')
# x N and the dilations
out.append(txt(ANNX, CHY - 3, f'\N{MULTIPLICATION SIGN} {n("ckptUpLayers")}', 6.8, 700, C["lav"][3]))
out.append(txt(ANNX, CHY + 16, f'{IT("d")} = {n("ckptDil")}', SM, 400, SUB))
out.append(arrow(LCX, BY1 + 4, LCX, FY - 15))
LANEA_SRC = None                                   # lane A's connector is drawn here, not in the loop

# --- 3. inside lane B: bases collapsing to codons ---------------------------------------------------
# 60 bp wide at the shared scale; only NC codons are drawn
SX0 = LB[0] + ((LB[1] - LB[0]) - SEQW_B) / 2               # center the sequence in the lane
SYb = LY0 + _LANE_TOP
# sample sequence: ATG at codon 1, GTG at codon 5
_start_seq = "ATGAAACGTTTAGTGGATCCGAAATTGGGCACGTTA"[:NC * 3]
out.append(base_cells(SX0, SYb, NC * 3, CELLW, CELLH, "pea",
                      seq=_start_seq, gap=_gap_b,
                      codon_ticks=True))
out.append(txt(SX0, SYb - 6, f'{n("ckptStartBp")} bp', SM, 400, SUB))
# the window continues past the codons that fit
out.append(txt(SX0 + (NC * 3 + 1.5) * CW, SYb + CELLH / 2 + mid_baseline(6.6), "\N{HORIZONTAL ELLIPSIS}", 6.6, 700,
               C["pea"][2], "middle"))
for c in range(NC):
    x0 = SX0 + c * 3 * CW
    xo = x0 + 3 * CW / 2 - _gap_b / 2                      # center of the 3-cell codon
    codon_end = x0 + 3 * CELLW + 2 * _gap_b
    out.append(f'<path d="M {x0 + 2:.1f} {SYb + CELLH + 1} L {xo:.1f} {SYb + CELLH + 19} L '
               f'{codon_end - 2:.1f} {SYb + CELLH + 1}" fill="none" stroke="{C["pea"][2]}" '
               f'stroke-width="0.9" opacity="0.65"/>')
    out.append(f'<rect x="{xo - 7:.1f}" y="{SYb + CELLH + 19}" width="14" height="14" rx="2" '
               f'fill="{C["pea"][1]}" stroke="{C["pea"][2]}" stroke-width="0.9"/>')

# the triangles are lane B's conv (k = 3, stride 3, no residual, no norm): one output per codon
_SQY = SYb + CELLH + 19 + 7                                # center of the codon-output squares
# label anchored on the last codon square (the ellipsis slot has none)
_LAST_SQ = SX0 + (NC - 1) * 3 * CW + 3 * CW / 2 - _gap_b / 2 + 7
out.append(txt(_LAST_SQ + 12, _SQY + mid_baseline(SM), "Conv 1D", SM, 400, SUB))

# ReLU card as in lane A, centered between the codon outputs and the representation row
LCXB = (LB[0] + LB[1]) / 2
_relu_y = (_SQY + 7 + FY - 15) / 2 - CARDH / 2
out.append(card(LCXB - RLW / 2, _relu_y, RLW, CARDH, "pea", "ReLU", ts=5.6))
out.append(arrow(LCXB, _SQY + 11, LCXB, _relu_y - 4))
out.append(arrow(LCXB, _relu_y + CARDH + 4, LCXB, FY - 15))

# --- 4. representation, identically laid out in both lanes -----------------------------------------
PYb = FY + 70
VYb = PYb + 64
for (lx0, lx1), hue, shape, seed, src in ((LA, "lav", f'{n("ckptTowerDim")} \N{MULTIPLICATION SIGN} {n("ckptUpBp")}', 11,
                                           LANEA_SRC),
                                          (LB, "pea", f'{n("ckptTowerDim")} \N{MULTIPLICATION SIGN} {n("ckptStartCodons")}',
                                           29, None)):
    cx = (lx0 + lx1) / 2
    gw = 400
    out.append(feature_strip(cx - gw / 2, FY, gw, 40, rows=5, cols=26, hue=hue, seed=seed))
    out.append(txt(cx - gw / 2, FY - 7, shape, SM, 400, SUB))
    if src is not None:                          # lane A already drew its own, off the block
        out.append(arrow(cx, src, cx, FY - 15))
    out.append(attn_pool(cx - gw / 2, PYb, gw, 34, hue, n("ckptPoolHeads"), seed=seed))
    out.append(vector_col(cx - 16, VYb, 32, 40, hue, cells=7, seed=seed + 4))
    out.append(txt(cx + 24, VYb + 25, f'{n("ckptTowerDim")}-dim', SM, 700, C[hue][3]))
    out.append(arrow(cx, PYb + 38, cx, VYb - 6))

# --- 5. fusion: three inputs, one decision ----------------------------------------------------------
# concat as one bar whose segment widths are the input dimensions
ROWY = LY1 + 78                              # one row: features, concat, classifier, decision
BARX, BARW, BARH = 620, 460, 26
D_UP = D_ST = int(n("ckptTowerDim"))
D_FT = int(n("ckptFeatDim"))
D_TOT = int(n("ckptClsIn"))
u = BARW / D_TOT
SEG = [(D_FT, "cre"), (D_UP, "lav"), (D_ST, "pea")]

# the scalar ORF features, drawn as a pooled vector labeled on its left
OFX, OFH = 330, 40
OFMID = ROWY - 14 + OFH / 2                  # vertical center of the vector column
out.append(txt(OFX - 14, OFMID - 18, "ORF features", 5.4, 700, C["cre"][3], "end"))
out.append(txt(OFX - 14, OFMID + 9, "GC at codon positions 1/2/3", SM, 400, SUB, "end"))
out.append(txt(OFX - 14, OFMID + 29, "log(length)", SM, 400, SUB, "end"))
out.append(vector_col(OFX, ROWY - 14, 32, OFH, "cre", cells=int(n("ckptNfeat")), seed=23))
out.append(txt(OFX + 42, OFMID + mid_baseline(SM), f'{D_FT}-dim', SM, 700, C["cre"][3]))

# concat, as a segmented bar
x = BARX
for dim, hue in SEG:
    w = dim * u
    out.append(f'<rect x="{x:.1f}" y="{ROWY - BARH / 2:.1f}" width="{w:.1f}" height="{BARH}" '
               f'fill="{C[hue][2]}" opacity="0.55" stroke="none"/>')
    # dimension labels a full line below the bar
    out.append(txt(x + w / 2, ROWY + 34, str(dim), SM, 400, SUB, "middle", ls=0.4))
    x += w
out.append(f'<rect x="{BARX}" y="{ROWY - BARH / 2:.1f}" width="{BARW}" height="{BARH}" rx="3" '
           f'fill="none" stroke="{FAINT}" stroke-width="1.1"/>')

out.append(txt(BARX + BARW / 2, ROWY - BARH / 2 - 10, "Concat", 5.8, 700, INK, "middle"))

MLPX, MLPW = 1150, 286
# layer widths joined by ARW arrows
out.append(card(MLPX, ROWY - 25, MLPW, 50, "lav", "MLP classifier",
                f'{D_TOT}{ARW}{n("ckptClsHidden")}{ARW}{n("ckptClsHiddenTwo")}{ARW}'
                f'{n("ckptClsOut")}', lead=20.5))   # arrows + more lead
GX, GW = 1486, 210
# gene / non-gene boxes share size and type; the gene label centers on the body plus half the head
GBH, GBT = 18, 5.6
_ghd = min(GBH * 0.62, GW * 0.34)
out.append(gene_arrow(GX, GX + GW, ROWY - 3 - GBH / 2, GBH, C["min"][1], C["min"][2]))
out.append(txt(GX + (GW - _ghd / 2) / 2, ROWY - 3 - GBH / 2 + mid_baseline(GBT, True), "Gene",
               GBT, 700, C["min"][3], "middle"))
out.append(f'<rect x="{GX}" y="{ROWY + 3:.1f}" width="{GW}" height="{GBH}" rx="5" fill="#F4F4F6" '
           f'stroke="#E4E4E8" stroke-width="1"/>')
out.append(txt(GX + GW / 2, ROWY + 3 + GBH / 2 + mid_baseline(GBT, True), "Non-gene", GBT, 700,
               C["mut"][3], "middle"))

# each lane enters its own concat segment from above, so no connectors cross
for (lx0, lx1), seg_i in ((LA, 1), (LB, 2)):
    tx = BARX + sum(d for d, _ in SEG[:seg_i]) * u + SEG[seg_i][0] * u / 2
    out.append(elbow((lx0 + lx1) / 2, VYb + 46, tx, ROWY - BARH / 2 - 5, mid=LY1 + 20))
out.append(arrow(OFX + 118, ROWY, BARX - 8, ROWY))
out.append(arrow(BARX + BARW + 10, ROWY, MLPX - 8, ROWY))
out.append(arrow(MLPX + MLPW, ROWY, GX - 8, ROWY))
out.append("</g></g>")

# ================================================================================================
# PANEL (b) - the inference process, drawn in one shared genomic coordinate frame
# ================================================================================================
# every row shares one x axis (contig position)
B = 740                     # panel b's y offset
out.append(f'<g id="panel-b" transform="translate(0,{B})">')
out.append(panel_label(14, 34, "b", "Inference pipeline"))

X0, X1 = 330, 1560          # shared coordinate frame
STAGE = 236                 # right edge of the stage-label column


STAGE_PT = 6.1                          # stage title size
STAGE_LEAD = 7.6 * PT                   # baseline-to-baseline for a two-line stage title


def stage(no, y, title, micro, title2=None, title3=None):
    """A numbered stage marker in the left column, its disc centered on the 1-3 line title."""
    b1 = y - 4                                              # first title baseline
    nlines = 3 if title3 else (2 if title2 else 1)
    cy = b1 - mid_baseline(STAGE_PT) + (nlines - 1) * STAGE_LEAD / 2
    o = [f'<circle cx="{STAGE - 196}" cy="{cy:.1f}" r="13" fill="{C["lav"][1]}" '
         f'stroke="{C["lav"][2]}" stroke-width="1.4"/>',
         txt(STAGE - 196, cy + mid_baseline(5.6), str(no), 5.6, 700, C["lav"][3], "middle"),
         txt(STAGE - 174, b1, title, STAGE_PT, 700, INK),
         txt(STAGE - 174, b1 + STAGE_LEAD, title2, STAGE_PT, 700, INK) if title2 else "",
         txt(STAGE - 174, b1 + 2 * STAGE_LEAD, title3, STAGE_PT, 700, INK) if title3 else "",
         txt(STAGE - 174, b1 + STAGE_LEAD, micro, SM, 400, SUB) if micro else ""]
    return "\n".join(o)


# --- stage 1: the contig and every candidate ORF on both strands ---------------------------------
Y1 = 80
_strip_h1 = CELLH                                  # = cell height: codons fill the strip
out.append(f'<rect x="{X0}" y="{Y1 - _strip_h1 / 2:.1f}" width="{X1 - X0}" height="{_strip_h1}" '
           f'rx="3" fill="url(#ticks)" stroke="{DNA_E}" stroke-width="1.2"/>')
out.append(stage(1, Y1 + 12, "Enumeration", ""))
# candidates: forward above, reverse below
FWD = [(345, 470), (375, 470), (410, 470), (500, 900), (580, 900), (660, 900),
       (990, 1200), (1040, 1200), (1270, 1520)]
REV = [(350, 490), (600, 830), (930, 1150), (1230, 1480)]
for i, (a, b) in enumerate(FWD):
    y = Y1 + 34 + (i % 3) * 15
    out.append(gene_arrow(a, b, y, 11, *strand_ink("pea", False)))
for i, (a, b) in enumerate(REV):
    y = Y1 + 86 + (i % 2) * 15
    out.append(gene_arrow(a, b, y, 11, *strand_ink("pea", True), rev=True))
out.append(txt(X0 - 12, Y1 + mid_baseline(SM), "5\N{PRIME}", SM, 700, SUB, "end"))
out.append(txt(X1 + 12, Y1 + mid_baseline(SM), "3\N{PRIME}", SM, 700, SUB))
out.append(txt(X0, Y1 - CELLH / 2 - 6, "Contig", SM, 400, SUB))
# start codons of the three candidates that share a stop
for cx, cod in ((500, "ATG"), (580, "GTG"), (660, "TTG")):
    out.append(base_cells(cx, Y1 - CELLH / 2, 3, CELLW, CELLH, "pea", seq=cod, gap=0.9))
# their shared stop, placed by its right edge (the ORF end)
out.append(base_cells(900 - (3 * CELLW + 2 * 0.9), Y1 - CELLH / 2, 3, CELLW, CELLH, "mut",
                      seq="TAA", gap=0.9))

# --- stage 2: the non-coding map, computed once --------------------------------------------------
Y2 = 260
# the same feature map as lane A in panel (a), at the same cell scale, but contig-long
MAPH = 42
out.append(feature_strip(X0, Y2 - MAPH / 2, X1 - X0, MAPH, rows=5, cols=78, hue="lav", seed=11))
out.append(f'<rect x="{X0}" y="{Y2 - MAPH / 2}" width="{X1 - X0}" height="{MAPH}" rx="4" '
           f'fill="none" stroke="{C["lav"][2]}" stroke-width="1.5"/>')
out.append(stage(2, Y2 - 2, "Upstream encoding,", "", title2="once per contig"))
out.append(txt(X0, Y2 - 26, f'{n("ckptTowerDim")} \N{MULTIPLICATION SIGN} length \N{MULTIPLICATION SIGN} 2 strands', SM, 400, SUB))

# --- stage 3: slice the map per candidate --------------------------------------------------------
Y3 = 344
# the same three candidates as FWD[3:6] in stage 1, same order
SHARED = [(500, 900), (580, 900), (660, 900)]
# the axis spans 4 kb
WINPX = int(n("ckptUpBp")) * (X1 - X0) / 4000.0
CODONS = ["ATG", "GTG", "TTG"]
out.append(stage(3, Y3 + 42, "Slice and score", ""))
# dashed droplines from the map to each start, drawn first so they pass behind the candidates
for i, (a, _b) in enumerate(SHARED):
    out.append(f'<line x1="{a:.1f}" y1="{Y2 + 21}" x2="{a:.1f}" y2="{Y3 + i * 30 - 9}" '
               f'stroke="{C["lav"][3]}" stroke-width="1.1" stroke-dasharray="5 3"/>')
for i, (a, b) in enumerate(SHARED):
    y = Y3 + i * 30
    out.append(gene_arrow(a, b, y, CELLH, *strand_ink("pea", False)))
    out.append(base_cells(a, y - CELLH / 2, 3, CELLW, CELLH, "pea", seq=CODONS[i], gap=0.9))
    # the same span, highlighted on the map above
    out.append(f'<rect x="{a - WINPX:.1f}" y="{Y2 - 21}" width="{WINPX:.1f}" height="42" fill="{C["lav"][2]}" '
               f'opacity="0.55"/>')
    out.append(f'<rect x="{a - WINPX:.1f}" y="{Y2 - 21}" width="{WINPX:.1f}" height="42" fill="none" '
               f'stroke="{C["lav"][3]}" stroke-width="1.3"/>')
out.append(f'<line x1="900" y1="{Y3 - 14}" x2="900" y2="{Y3 + 74}" stroke="{SUB}" '
           f'stroke-width="1.8"/>')
CY = Y3 + 32
# only the start encoder runs per candidate; the upstream slice and ORF features are swatches
SWX, SEW = 958, 138
FANX = SWX + SEW                               # where all three sources turn toward the concat
out.append(card(SWX, CY + 2, SEW, 46, "pea", "Start-region", ts=SM, title2="encoder"))
out.append(arrow(902, CY + 25, SWX - 7, CY + 25))
for _dy, _kind, _lab in ((-42, "cre", "ORF features"),
                         (-22, "lav", "Upstream features")):
    out.append(f'<rect x="{FANX - 16}" y="{CY + _dy - 5}" width="10" height="10" rx="2" '
               f'fill="{C[_kind][2]}" opacity="0.8" stroke="{C[_kind][3]}" stroke-width="0.9"/>')
    out.append(txt(FANX - 22, CY + _dy + mid_baseline(SM), _lab, SM, 400, INK, "end"))

# concat, the same segmented bar as in panel (a)
CCX, CCW, CCH = 1146, 72, 26
_seg = [(int(n("ckptFeatDim")), "cre"), (int(n("ckptTowerDim")), "lav"),
        (int(n("ckptTowerDim")), "pea")]
_u = CCW / sum(d for d, _ in _seg)
_x = CCX
for _d, _h in _seg:
    out.append(f'<rect x="{_x:.1f}" y="{CY - CCH / 2:.1f}" width="{_d * _u:.1f}" height="{CCH}" '
               f'fill="{C[_h][2]}" opacity="0.60" stroke="none"/>')
    _x += _d * _u
out.append(f'<rect x="{CCX}" y="{CY - CCH / 2:.1f}" width="{CCW}" height="{CCH}" rx="3" '
           f'fill="none" stroke="{FAINT}" stroke-width="1"/>')
out.append(txt(CCX + CCW / 2, CY - CCH / 2 - 7, "Concat", SM, 700, INK, "middle"))
# each curve ends at its own y so the arrowheads stay apart
for _sy, _sx, _ty in ((CY - 42, FANX - 6, CY - 8), (CY - 22, FANX - 6, CY), (CY + 25, SWX + SEW, CY + 8)):
    out.append(f'<path d="M {_sx} {_sy} C {_sx + 18} {_sy}, {CCX - 22} {_ty}, {CCX - 6} {_ty}" '
               f'fill="none" stroke="{ARROW}" stroke-width="1.2" marker-end="url(#ar)"/>')

MPX, MPW = 1240, 156
out.append(card(MPX, CY - 19, MPW, 38, "lav", "MLP classifier", ts=SM))
out.append(arrow(CCX + CCW, CY, MPX - 7, CY))

# start selection: best start per stop, then re-ranking on contigs >= 100 kb
THX, THW = 1414, 138
out.append(card(THX, CY - 23, THW, 46, "cre", "Start", ts=SM, title2="selection"))
out.append(arrow(MPX + MPW, CY, THX - 7, CY))

# --- the tail: one labeled edge from start selection into stage 4 --------------------------------
# a stub: the candidate set is genome-wide, stage 4 turns it into calls
SPX = THX + THW / 2                              # chain center line
TAIL_Y = CY + 23 + 42
Y4 = 470                                         # stage 4's row
out.append(arrow(SPX, CY + 23 + 8, SPX, TAIL_Y))
# label left of the stub, inside X0..X1
out.append(txt(SPX - 10, (CY + 23 + 8 + TAIL_Y) / 2 + mid_baseline(SM), "Candidate ORFs", SM, 400,
               SUB, "end"))

# --- stage 4: resolve to a gene set ----------------------------------------------------------
out.append(stage(4, Y4 - 2, "Overlap resolution,", "", title2="length-dependent", title3="thresholds"))
# accepted calls, in the stage 1 strand tones
for a, b in ((345, 470), (580, 900), (1270, 1520)):
    out.append(gene_arrow(a, b, Y4, 22, *strand_ink("min", False)))
for a, b in ((930, 1150),):
    out.append(gene_arrow(a, b, Y4 + 30, 22, *strand_ink("min", True), rev=True))

# shared coordinate axis, below the lowest call
AY = Y4 + 74
TICKB = AY + 26                              # tick-number baseline, shared with the axis name
out.append(f'<line x1="{X0}" y1="{AY}" x2="{X1}" y2="{AY}" stroke="{FAINT}" stroke-width="1.2"/>')
for k in range(5):
    x = X0 + k * (X1 - X0) / 4
    out.append(f'<line x1="{x:.1f}" y1="{AY}" x2="{x:.1f}" y2="{AY + 7}" stroke="{FAINT}" '
               f'stroke-width="1.2"/>')
    out.append(txt(x, TICKB, f"1.24{k}", SM, 400, SUB, "middle"))
out.append(txt((X0 + X1) / 2, TICKB + 21, "Contig position (Mbp)", SM, 400, SUB, "middle"))

out.append("</g>")

out.append("</svg>")

svg = "\n".join(out)
dst = os.path.join(OUTDIR, "fig1_method_v7.svg")
unchanged = os.path.exists(dst) and open(dst).read() == svg
open(dst, "w").write(svg)  # always rewritten (deterministic)
print(f"wrote {dst}  ({len(svg) / 1024:.0f} KB{', unchanged' if unchanged else ''})")

# --- convert -------------------------------------------------------------------------------------
renders = {fmt: os.path.join(OUTDIR, f"fig1_method_v7.{fmt}") for fmt in ("pdf", "png")}
if unchanged and all(os.path.exists(o) for o in renders.values()):
    print("  renders up to date (SVG unchanged)")
elif shutil.which("rsvg-convert"):
    for fmt, args in (("pdf", ["-f", "pdf"]), ("png", ["-f", "png", "-z", "3"])):
        subprocess.run([shutil.which("rsvg-convert"), *args, "-o", renders[fmt], dst], check=True)
        print(f"  -> {os.path.basename(renders[fmt])}")
elif shutil.which("inkscape"):  # 3x the 96-dpi CSS pixel, as rsvg-convert -z 3
    for fmt, args in (("pdf", []), ("png", ["--export-dpi=288"])):
        subprocess.run([shutil.which("inkscape"), f"--export-type={fmt}", *args,
                        f"--export-filename={renders[fmt]}", dst], check=True, capture_output=True)
        print(f"  -> {os.path.basename(renders[fmt])} (inkscape)")
else:
    raise SystemExit("neither rsvg-convert nor inkscape found: cannot render fig1_method_v7.pdf/.png")
