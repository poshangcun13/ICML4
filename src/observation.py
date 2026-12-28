"""ORHA stimulus examples and vector framework. See README for input locations.
Run with Python 3.10+, reportlab and fontTools. Set TNR_DIR to the directory
containing times.ttf, timesbd.ttf, timesi.ttf and timesbi.ttf when needed.
"""

import argparse
import functools
import hashlib
import math
import os
import random
import re
import zipfile
from pathlib import Path

import pymupdf
from matplotlib import font_manager

from src.sources import BASE, STIM_HASH, STIMULI

HERE = BASE / "figures"


def sources():
    with archive.open("rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == STIM_HASH
    with zipfile.ZipFile(archive) as z:
        for code in (26, 62, 57, 60):
            yield z.read(f"stimuli/{code}.jpg"), code


from io import BytesIO
from math import cos, sin

from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont as ReadFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

W, H = 1627.0, 967.0
S = 486.0 / W
black = "#070707"
white = "#ffffff"
blue = "#cee6fb"
blue2 = "#a5ccf2"
green = "#bdeba8"
gold = "#ffea92"
green2 = "#dff4cd"
grey = "#e6e6e6"
orange = "#ff8400"
link = "#248024"
fontroot = (
    Path(os.environ["TNR_DIR"])
    if os.environ.get("TNR_DIR")
    else Path(font_manager.findfont("Times New Roman", fallback_to_default=False)).parent
)
fonts = {}
for k, f in [("r", "times"), ("b", "timesbd"), ("i", "timesi"), ("bi", "timesbi")]:
    src = str(fontroot / (f + ".ttf"))
    fm.registerFont(TTFont(k, src))
    fonts[k] = ReadFont(src)
maps = {k: v.getBestCmap() for k, v in fonts.items()}
glyphs = {k: v.getGlyphSet() for k, v in fonts.items()}


@functools.lru_cache(None)
def color(col):
    return HexColor(col)


def style(fill=None, stroke=black, w=2):
    if stroke:
        c.setStrokeColor(color(stroke))
        c.setLineWidth(w)
    if fill:
        c.setFillColor(color(fill))
    return dict(stroke=int(bool(stroke)), fill=int(bool(fill)))


def box(x, y, w, h, fc=None, lw=2, ec=black, r=0):
    st = style(fc, ec if lw else None, lw)
    if r:
        c.roundRect(x, y, w, h, r, **st)
    else:
        c.rect(x, y, w, h, **st)


def circ(x, y, r, fc=white, lw=2, ec=black, ry=None):
    ry = r if ry is None else ry
    c.ellipse(x - r, y - ry, x + r, y + ry, **style(fc, ec if lw else None, lw))


def line(x1, y1, x2, y2, lw=2, ec=black):
    style(None, ec, lw)
    c.line(x1, y1, x2, y2)


def path(ps, fc=None, lw=2, ec=black, close=False):
    p = c.beginPath()
    p.moveTo(*ps[0])
    for xy in ps[1:]:
        if len(xy) == 2:
            p.lineTo(*xy)
        else:
            p.curveTo(*xy)
    if close:
        p.close()
    c.drawPath(p, **style(fc, ec if lw else None, lw))


def poly(ps, fc=black, lw=0, ec=black):
    path(ps, fc, lw, ec, True)


def arrow(*pts, lw=2.4, col=black, head=10, wide=None):
    x, y = pts[-1]
    a, b = pts[-2]
    d = math.hypot(x - a, y - b)
    dx, dy = (x - a) / d, (y - b) / d
    w = wide if wide else head * 0.53
    px, py = x - head * dx, y - head * dy
    path(list(pts[:-1]) + [(px + dx, py + dy)], None, lw, col)
    poly([(x, y), (px - dy * w, py + dx * w), (px + dy * w, py - dx * w)], col)


def dot(x, y, r=2.4, fc=black):
    circ(x, y, r, fc, 0)


def dots(x, y, sep=8.7, n=3, vert=False, r=2.45):
    for i in range(n):
        s = (i - (n - 1) / 2) * sep
        dot(x if vert else x + s, y + s if vert else y, r)


def dashed(x, y, w, h, rad=12, lw=1.4):
    c.setDash([8.6, 6.3], 0)
    box(x, y, w, h, None, lw, "#292929", rad)
    c.setDash()


def rule(x, y, x2, y2, lw=1.4):
    c.setDash([8.5, 6.3], 0)
    line(x, y, x2, y2, lw, "#252525")
    c.setDash()


class Pen(BasePen):
    def __init__(self, gs, p):
        super().__init__(gs)
        self.p = p

    def _moveTo(self, p):
        self.p.moveTo(*p)

    def _lineTo(self, p):
        self.p.lineTo(*p)

    def _curveToOne(self, a, b, d):
        self.p.curveTo(*a, *b, *d)

    def _closePath(self):
        self.p.close()


def glyph_run(s, fn, size, x, dy, col):
    if not s:
        return
    for ch in s:
        if ord(ch) not in maps[fn]:
            raise ValueError((ch, fn, s))
    c.setFillColor(color(col))
    if not outline:
        c.setFont(fn, size)
        c.drawString(x, dy, s)
    else:
        c.saveState()
        c.translate(x, dy)
        g = glyphs[fn]
        ratio = size / fonts[fn]["head"].unitsPerEm
        c.scale(ratio, ratio)
        for ch in s:
            gl = g[maps[fn][ord(ch)]]
            if ch != " ":
                p = c.beginPath()
                gl.draw(Pen(g, p))
                c.drawPath(p, stroke=0, fill=1, fillMode=1)
            c.translate(gl.width, 0)
        c.restoreState()


def label(x, y, s, fs=21, fn="r", align="c", mx=None, col=black, rot=0):
    # Tildes enclose italic material. Braces with "_" or "^" form math indices.
    parts = []
    italic = False
    for item in re.split(r"(~|[_^]\{[^}]+\})", s):
        if item == "~":
            italic = not italic
            continue
        if not item:
            continue
        key = ("bi" if fn == "b" else "i") if italic else fn
        dy = 0
        size = fs
        if item.startswith(("_{", "^{")):
            dy = fs * (-0.23 if item[0] == "_" else 0.41)
            item = item[2:-1]
            size = fs * 0.715
            key = "i" if item[0].isalpha() else "r"
        parts.append((item, key, size, dy, fm.stringWidth(item, key, size)))
    w = sum(part[4] for part in parts)
    scale = min(1, mx / w) if mx and w else 1.0
    c.saveState()
    c.translate(x, y)
    c.rotate(-rot)
    c.scale(scale, -1)
    off = {"l": 0, "r": -w, "c": -w / 2}[align]
    for st, key, size, dy, delta in parts:
        glyph_run(st, key, size, off, dy - fs * 0.315, col)
        off += delta
    c.restoreState()
    return w * scale


def hd(x, y, s, limit=None, fs=24.6):
    label(x, y, s, fs, "b", "l", limit)


def row(x, y, w, h, colors, lw=1.85):
    n = len(colors)
    a = w / n
    for j, fc in enumerate(colors):
        box(x + j * a, y, a + 0.07, h, fc, 0)
    box(x, y, w, h, None, lw)
    for j in range(1, n):
        line(x + j * a, y, x + j * a, y + h, lw)


def grid(x, y, w, h, rows, lw=1.9):
    m = len(rows)
    n = len(rows[0])
    a = w / n
    b = h / m
    for i, r in enumerate(rows):
        assert len(r) == n
        for j, fc in enumerate(r):
            box(x + j * a, y + i * b, a + 0.05, b + 0.05, fc, 0)
    box(x, y, w, h, None, lw)
    for j in range(1, n):
        line(x + j * a, y, x + j * a, y + h, lw)
    for i in range(1, m):
        line(x, y + i * b, x + w, y + i * b, lw)


def hatch(x, y, w, h, n=1):
    c.saveState()
    p = c.beginPath()
    p.rect(x, y, w, h)
    c.clipPath(p, stroke=0, fill=0)
    box(x, y, w, h, white, 0)
    for z in range(-30, int(w) + 40, 10):
        line(x + z, y + h, x + z + h, y, 3.9, orange)
    c.restoreState()
    box(x, y, w, h, None, 2)
    for j in range(1, n):
        line(x + j * w / n, y, x + j * w / n, y + h, 2)


def op(x, y, s, r=13):
    circ(x, y, r, white, 1.9)
    if s == "x":
        a = r * 0.49
        line(x - a, y - a, x + a, y + a, 1.9)
        line(x - a, y + a, x + a, y - a, 1.9)
    else:
        line(x - r * 0.55, y, x + r * 0.55, y, 1.9)
        if s == "+":
            line(x, y - r * 0.55, x, y + r * 0.55, 1.9)


def ribbon():
    # Three segments with the same elliptical caps as the reference.
    poly([(16, 35), (1610, 35), (1610, 77), (16, 77)], "#e2e2e2")
    for a, b, f in [(16, 561, "#dedede"), (561, 1090, "#dceeff"), (1090, 1610, "#e5f3db")]:
        box(a, 35, b - a, 42, f, 0)
        circ(a, 56, 10, f, 2, black, 21)
        box(a, 35, b - a, 42, f, 0)
    circ(1610, 56, 9, "#e5f3db", 2, black, 21)
    line(16, 35, 1610, 35, 2)
    line(16, 77, 1610, 77, 2)
    for q in [20, 561, 1089, 1609]:
        line(q, 8, q, 35, 4)
    for lo, hi, x, s, r in [
        (20, 561, 301, "Score regime", "~z~ → − ∞"),
        (561, 1089, 832, "Transition window", "~z~ near 0"),
        (1089, 1609, 1338, "Audit regime", "~z~ → + ∞"),
    ]:
        sw = label(x, 14, s, 26, "b")
        arrow((x - sw / 2 - 15, 20), (lo + 1, 20), lw=4, head=14)
        arrow((x + sw / 2 + 15, 20), (hi - 1, 20), lw=4, head=14)
        label(x, 55, r, 30)
    line(12, 102, 560, 77, 2.15)
    line(1090, 77, 1610, 102, 2.15)
    poly(
        [(35, 102), (63, 102), (63, 936), (71, 936), (49, 961), (27, 936), (35, 936)],
        "#dceefa",
        2.3,
    )
    for y in (102, 564):
        line(10, y, 64, y, 3.6)
    for y1, y2, s in [(105, 562, "Data formation"), (567, 945, "Estimation")]:
        mid = (y1 + y2) / 2
        ww = label(18.6, mid, s, 25, "b", rot=90)
        arrow((21, mid - ww / 2 - 10), (21, y1), lw=4, head=13)
        arrow((21, mid + ww / 2 + 10), (21, y2), lw=4, head=13)


def frames():
    box(74, 101.7, 1537.5, 460.3, None, 2.25)
    box(74, 573, 1537.5, 390, None, 2.25)
    hd(85, 121, "(a) Visual EEG and randomized reporting", 559, 26.7)
    for j in range(3):
        circ(686 + j * 26, 124, 9.1, blue2, 1.8)
    label(762, 125, "Query", 22.5, "r", "l")
    row(874, 113, 74, 24, [green] * 3)
    label(961, 125, "Decoder ~A~", 22.5, "r", "l")
    row(1115, 113, 72, 24, [gold] * 3)
    label(1200, 125, "Decoder ~B~", 22.5, "r", "l")
    hatch(1345, 113, 48, 24)
    label(1409, 125, "Selected bit", 22.5, "r", "l")
    dashed(84.5, 149, 551, 407)
    dashed(90.5, 185, 539, 365, 10, 1.25)
    dashed(645, 149, 418.5, 407)
    dashed(651, 184, 407, 366, 10, 1.25)
    dashed(1072.5, 149, 531, 407)
    dashed(1078, 184, 519, 366, 10, 1.25)
    hd(93, 164, "Pairwise visual decoding")
    hd(657, 164, "Paired errors")
    hd(1086, 164, "Information released")
    hd(87, 591, "(b) Bias control and the Gaussian risk transition", 848, 26.7)
    box(1023, 582, 23, 21, None, 2)
    line(1024, 583, 1045, 602, 1.8)
    line(1024, 602, 1045, 583, 1.8)
    label(1074, 592, "Omitted score", 22, "r", "l")
    op(1294, 593, "x", 11.8)
    label(1327, 592, "Product", 22, "r", "l")
    op(1481, 592, "+", 11.8)
    label(1518, 592, "Sum", 22, "r", "l")
    dashed(85, 615.5, 593, 212, 10)
    dashed(85, 835.5, 593, 119.2, 10)
    dashed(689, 616.2, 498, 338.5)
    dashed(1196, 616.2, 407, 338.5)
    hd(96, 630, "Leave-one-out evidence")
    hd(95, 850, "Capped gates")
    hd(700, 630, "Audit and score fusion")
    hd(1207, 631, "Limiting normalized risk", 364, 24.4)


def headmap(x, y, fc):
    ink = "#161616"
    poly([(x - 8, y - 45), (x, y - 58), (x + 8, y - 45)], white, 1.9)
    for side in (-1, 1):
        circ(x + side * 37, y - 1, 5.7, white, 1.65, ink, 10)
    circ(x, y, 36.8, white, 1.85, ink, 46.5)
    c.saveState()
    p = c.beginPath()
    p.ellipse(x - 35.8, y - 45.3, 71.6, 90.6)
    c.clipPath(p, stroke=0, fill=0)
    circ(x, y + 32, 30.5, fc, 0, ry=26)
    circ(x, y + 33, 20.4, "#95d972" if fc == green else "#ffd653", 0, ry=18)
    c.restoreState()
    for dy, xs in [
        (-35, [-12, 12]),
        (-26, [-23, 0, 23]),
        (-17, [-12, 12]),
        (-9, [-26, 0, 26]),
        (1, [-15, 15]),
        (8, [-24, 0, 24]),
        (16, [-12, 12]),
        (24, [-19, 0, 19]),
        (33, [-9, 9]),
    ]:
        for dx in xs:
            circ(x + dx, y + dy, 1.78, white if dy < 9 else ink, 1.13, ink)


def decoding():
    # Place the original 224 x 224 RGB files as-is, using a square PDF viewport.
    for j, (data, rec) in enumerate(sources()):
        x = 103 + j % 2 * 71.3
        y = 195 + (j // 2) * 71.3
        size = 66.5
        img = ImageReader(BytesIO(data))
        c.saveState()
        c.translate(x, y + size)
        c.scale(1, -1)
        c.drawImage(img, 0, 0, width=size, height=size, preserveAspectRatio=True)
        c.restoreState()
        box(x - 0.6, y - 0.6, size + 1.2, size + 1.2, None, 1.55)
    label(172, 347, "ORHA stimuli", 20)
    arrow((248, 272), (268, 272), head=9, lw=2.15)
    box(302, 220.5, 118.5, 101.6, white, 1.9)
    for i, s in enumerate(["~ch~_{1}", "~ch~_{2}", "~ch~_{M}"]):
        label(294, [234, 265, 312][i], s, 17.4, "r", "r")
    dots(283, 286, 6, 3, True, 1.85)
    rng = random.Random(42)
    for i, tint in enumerate([black, "#ec2428", "#1b49dd"]):
        ys = []
        for j in range(156):
            x = 303.8 + j * 0.742
            t = j * 0.11
            y = (
                237.5
                + i * 34
                + 2.7 * sin(3.4 * t + 0.7 * i)
                + 2.15 * sin(0.81 * t - i)
                + 1.4 * cos(7 * t + 2 * i)
                + rng.gauss(0, 2.1)
            )
            ys.append((x, y))
        c.saveState()
        c.setLineJoin(1)
        path(ys, None, 1.55, tint)
        c.restoreState()
    label(361, 346, "EEG trials", 21)
    arrow((423, 272), (442, 272), head=9, lw=2.15)
    headmap(488, 270, green)
    headmap(580, 270, gold)
    label(535, 345, "Channel subsets", 21)
    arrow((542, 359), (542, 384), (199, 384), (199, 418), head=11, lw=2.55)
    for j, y in enumerate([437, 490]):
        label(134, y, "~μ~_{" + ("U" if j == 0 else "V") + "}", 25, "r", "r")
        row(142.5, y - 11, 76, 22, ([green] if not j else [gold]) * 4)
        dots(237, y)
        label(377, y + 3, "~A~" if not j else "~B~", 23)
        box(399, y - 7 if not j else y - 11, 150, 22.8, white, 2)
        box(
            399,
            y - 7 if not j else y - 11,
            121 if not j else 78,
            22.8,
            "#99d56d" if not j else gold,
            2,
        )
        ay = y + 4.4 if not j else y + 0.4
        line(549.5, ay, 570, ay)
        circ(575, ay, 5.5)
        arrow((580.5, ay), (600, ay), head=9, lw=2)
        label(610, ay - 2, "~U~" if not j else "~V~", 21.5)
    path([(252, 437), (259, 437), (259, 490), (252, 490)], None, 2.1)
    arrow((259, 466), (278, 466), head=9)
    box(280, 433, 59, 66, blue, 2.15)
    label(309.5, 466, "Cosine", 17.6, "r", "c", 51)
    arrow((340, 466), (363, 466), head=10)
    label(193, 526, "Class centroids", 21)
    label(475, 522, "Pairwise scores", 21)


def export(to_paths):
    global c, outline
    outline = to_paths
    name = "observation.pdf"
    pdf = BytesIO()
    c = Canvas(
        pdf,
        pagesize=(W * S, H * S),
        pageCompression=1,
        invariant=1,
        initialFontName="r",
        initialFontSize=10,
    )
    c.setTitle("Visual EEG, randomized reporting and the Gaussian risk transition")
    c.setAuthor("")
    c.setCreator("Scientific artwork")
    c.setSubject(
        "Stimulus examples from ORHA (S26, S62, S57, S60), Haupt, Garrett and Cichy. doi:10.1016/j.cub.2025.03.062. Other data panels are schematic."
    )
    c.setLineJoin(0)
    c.setLineCap(0)
    c.translate(0, H * S)
    c.scale(S, -S)
    ribbon()
    frames()
    decoding()
    paired()
    reporting()
    gates()
    fusion()
    risk()
    c.showPage()
    c.save()
    with pymupdf.open(stream=pdf.getvalue(), filetype="pdf") as doc:
        # Remove the two date keys while preserving all other ReportLab metadata.
        kind, ref = doc.xref_get_key(-1, "Info")
        if kind == "xref":
            # A null value still leaves a key in the PDF dictionary.
            pdf_doc = pymupdf.mupdf.PdfDocument(doc.this)
            info = pymupdf.mupdf.pdf_load_object(pdf_doc, int(ref.split()[0]))
            for key in ("CreationDate", "ModDate"):
                pymupdf.mupdf.pdf_dict_dels(info, key)
        doc.save(HERE / name, garbage=4)

    print(name, (HERE / name).stat().st_size)


def paired():
    # Matrix intensities encode the two binary error indicators, with the
    # product calculated explicitly for the small illustrative output.
    U = [[1, 1, 0, 1, 1], [1, 0, 1, 0, 0], [0, 0, 1, 1, 1], [1, 1, 0, 1, 0]]
    V = [[0, 1, 1, 1, 0], [1, 1, 0, 0, 1], [1, 0, 1, 0, 1], [0, 1, 1, 0, 1]]
    for k, x in enumerate((677, 854)):
        label(x + 83, 198, "Decoder ~" + ("A" if k == 0 else "B") + "~", 20)
        first = green if k == 0 else gold
        a = (U, V)[k]
        for j in range(5):
            circ(x + 36 + (j + 0.5) * 22, 222, 7.5, blue2, 1.75)
        for i in range(4):
            box(x, 236.5 + i * 23, 36, 23, first, 1.65)
            label(
                x + 18,
                248 + i * 23,
                "~" + ("U" if not k else "V") + "~_{" + str(i + 1) + "}",
                17.3,
                "b",
            )
        grid(x + 36, 236.5, 110, 92, [["#a4a4a4" if u else "#ededed" for u in rr] for rr in a], 1.9)
        ax = x + 85 if not k else x + 75
        xx = 819 if not k else 846
        arrow((ax, 329), (ax, 350.5), (xx, 350.5), (xx, 371), lw=2.3, head=9)
    op(832.5, 383.5, "x", 13.3)
    arrow((846, 383.5), (936, 383.5), head=10)
    grid(
        938,
        356,
        96,
        62,
        [[("#5a5a5a" if a * b else white) for a, b in zip(u, v)] for u, v in zip(U, V)],
        1.9,
    )
    label(983, 431, "Joint failures", 19.6, "r", "c", 142)
    rule(658, 436.5, 916, 436.5)
    palette = ["#c7e5fe", "#86b4f4", "#2766cb", "#174792"]
    row(665, 447.5, 180, 22, [palette[j] for j in [0, 1, 0, 2, 0, 2, 0, 3]])
    dots(865, 458.5)
    label(900, 458, "Independent rows", 20, "r", "l", 149)
    rule(657, 482.5, 1054, 482.5)
    for j, x in enumerate((665, 752, 840)):
        row(x, 494.5, 64.7, 18, [palette[0 if j == 0 else j + 1]] * 4)
        path(
            [
                (x + 2, 516),
                (x + 3, 521),
                (x + 29, 521),
                (x + 32.3, 529),
                (x + 35, 521),
                (x + 61.5, 521),
                (x + 63, 516),
            ],
            None,
            1.8,
        )
    dots(922, 503, 7.6)
    label(942, 503, "Query blocks", 19.7, "r", "l", 110)
    label(793, 540, "Matched error rates", 19.1)


AUDIT_INPUTS = ((0, 0), (0, 1), (1, 0), (1, 1))


def audit():
    # The four rows enumerate cases of one trial. Only the binary product is observed.
    hd(1089, 198, "One independent audit", 269, 22.1)
    label(1581, 198, "Only ~X~ = ~UV~ is released", 19.6, "r", "r")
    left = 1100.5
    w = 36.0
    top = 214.0
    dy = 19.3
    xsrc = left + 2 * w
    for k, (name, fc) in enumerate([("U", green), ("V", gold)]):
        x = left + k * w
        box(x, top, w, dy, fc, 1.52)
        label(x + 0.5 * w, top + 0.5 * dy - 0.4, name, 18.2, "bi")
    branches = {0: [], 1: []}
    for j, (u, v) in enumerate(AUDIT_INPUTS):
        y = top + dy * (j + 1)
        branches[u * v].append(y + dy * 0.5)
        for k, val in enumerate((u, v)):
            x = left + k * w
            fc = ("#d8f4c9", "#fff0b2")[k] if val else white
            box(x, y, w, dy, fc, 1.35)
            label(x + 0.5 * w, y + dy * 0.5 - 0.35, str(val), 18.2, "b" if val else "r")
    assert [len(branches[b]) for b in (0, 1)] == [3, 1]
    label(1307, 224, "Trial outcome", 18.3)
    label(1445, 224, "Audit bit", 18.3)
    label(1539, 224, "Probability", 18.3)
    for bit, (y, meaning, fc) in enumerate(
        [(254, "At least one correct", "#e2effb"), (295, "Both wrong", "#ffe7c6")]
    ):
        join = 1213.5
        for ys in branches[bit]:
            path([(xsrc, ys), (1190, ys, 1195, y, join, y)], None, 1.86)
        if len(branches[bit]) > 1:
            dot(join, y, 2.9)
        arrow((join, y), (1229, y), lw=1.94, head=7.65)
        box(1231, y - 14.7, 153, 29.4, fc, 1.65)
        label(1307.5, y, meaning, 18.8, "r", "c", 142)
        arrow((1384.1, y), (1409, y), lw=2, head=8.5)
        box(1411, y - 14.7, 68, 29.4, fc, 1.65)
        label(1445, y, "~X~ = " + str(bit), 20.5, "b")
        label(1539, y, ("1 − ~p~", "~p~")[bit], 21.8)
    rule(1490, 216.5, 1490, 310.8, 1.08)


def reporting():
    audit()
    rule(1088, 321.4, 1591, 321.4)
    hd(1089, 334, "~n~ independent reports", 379, 22.4)
    for i, (key, fc) in enumerate([("~U~", green), ("~V~", gold), ("1{~U~ = ~V~ }", blue)]):
        box(1103.5, 373 + i * 26.45, 82, 26.45, fc, 1.6)
        label(1144.5, 386.4 + i * 26.45, key, 19.2, "r", "c", 77)
        for j in range(4):
            x = 1193 + j * 41.25
            y = 373.2 + i * 28.9
            if i == 0:
                label(x + 16.5, 357, "~t~_{" + str(j + 1) + "}", 20.5)
            if i == [2, 0, 1, 0][j]:
                hatch(x, y, 32.6, 20.8)
            else:
                box(x, y, 32.6, 20.8, fc, 1.9)
    label(1411.5, 395.5, "1/3 each", 20.4)
    arrow((1363, 412.5), (1466, 412.5), head=10, lw=2.2)
    for j in (3, 2, 1, 0):
        box(1469 + j * 7.3, 397 - j * 8.1, 67, 57, "#ededed", 1.8)
    label(1502.5, 416, "Hidden", 18.1, "r", "c", 60)
    label(1502.5, 435, "source", 18.1)
    arrow((1208, 452.5), (1208, 470), (1175, 470), (1175, 487), head=10)
    label(1106, 501, "W", 21, "i")
    row(1126, 489, 81, 25.7, [grey, "#f7f7f7", grey])
    dots(1227, 500)
    arrow((1249, 500), (1281, 500), head=10)
    box(1283, 475.7, 126, 52, blue, 2)
    label(1311, 502, "~Z~ =", 20.7)
    label(1366, 489.6, "3~W~ − 1", 21.1)
    line(1334, 503.6, 1400, 503.6, 1.6)
    label(1366, 515, "2", 20.7)
    arrow((1413, 499), (1445, 499), head=10)
    row(1447, 485.5, 109, 26.6, [green, gold, blue, gold])
    dots(1575, 499, 8.4)
    label(1516, 530, "Signed scores", 20.4)


def gates():
    label(136, 658, "~Z~_{1}", 18.4)
    label(168, 658, "~Z~_{2}", 18.4)
    dots(191, 665, 6.8, r=1.9)
    label(219, 658, "~Z~_{i}", 18.4)
    dots(245, 665, 6.8, r=1.9)
    label(274, 658, "~Z~_{n}", 18.4)
    row(121, 674.5, 51.4, 20.7, [green, gold])
    dots(187, 684, 7.9, r=2.25)
    box(203.5, 674.4, 24.5, 21.8, "#91d277", 1.95)
    dots(243, 684, 7.9, r=2.25)
    box(257.5, 674.4, 28.8, 21.1, gold, 1.8)
    arrow((216, 696), (216, 709.7), lw=2.1, head=8.8)
    # Each diagonal entry is omitted. All retained values are shown by column.
    x = 153.1
    y = 710.5
    w = 124.4
    h = 101.3
    arr = [
        [white if i == j else [green, gold, green, gold, gold][j] for j in range(5)]
        for i in range(5)
    ]
    grid(x, y, w, h, arr, 1.7)
    for j in range(5):
        xc = x + (j + 0.5) * w / 5
        yc = y + (j + 0.5) * h / 5
        line(xc - 7.4, yc - 6.7, xc + 7.4, yc + 6.7, 2)
        line(xc - 7.4, yc + 6.7, xc + 7.4, yc - 6.7, 2)
    path(
        [
            (153, 710.6),
            (145, 710.6, 145, 711.5, 145, 717),
            (145, 755),
            (145, 761, 143, 761, 139, 761),
            (144, 761, 145, 762, 145, 767),
            (145, 804),
            (145, 810, 146, 812, 153, 812),
        ],
        None,
        2.15,
    )
    label(114.9, 748.5, "Omit ~i~", 18.6, "r", "c", 47)
    arrow((286, 749), (321.5, 749), head=10)
    label(373, 673, "1 + ~tZ~_{j}", 20.4)
    pat = ["#efefef", "#dedede", "#c2c2c2", "#f3f3f3"]
    grid(
        325,
        695,
        97.3,
        115.4,
        [[pat[(j * 2 + i + i * j) % 4] for j in range(4)] for i in range(5)],
        1.95,
    )
    arrow((428, 749), (454.5, 749), head=10)
    box(481.5, 627.3, 103.3, 27.5, gold, 1.7)
    label(533, 641, "Budget ~b~", 19.2)
    arrow((533.4, 655), (533.4, 680.3), head=10.4)
    label(638, 666, "~A~_{i}", 20.6)
    for k, (edge, fc) in enumerate(
        [("#1f650c", "#e0f4d6"), ("#e38c07", "#fff1ca"), ("#3882c2", "#d9ebff")]
    ):
        baseline = 711.6 + 40.1 * k
        label(468, baseline - 21, "∏", 21.3)
        label(489, baseline - 18, "~j~≠~i~", 14.3, "r", "c", 23.5)
        # A few illustrative log-concave product profiles.
        points = []
        for j in range(101):
            f = j / 100
            z = (f ** [4, 3, 5][k]) * (1 - f) ** [4, 5, 5][k]
            points.append((499 + 81.5 * f, z))
        mx = max(p[1] for p in points)
        arc = [(xx, baseline - [28.5, 25.5, 24.4][k] * yy / mx) for xx, yy in points]
        path(arc, fc, 1.5, edge)
        arrow((497.5, baseline), (593, baseline), head=7.6, lw=1.45)
    label(526, 810, "Integrate over ~t~", 19.3, "r", "c", 137)
    arrow((595, 749), (620.5, 749), head=10)
    for yy in [685, 710.5, 736.4, 790.3]:
        box(625.5, yy, 24.5, 20.7, blue, 1.85)
    dots(638, 773.7, 7.4, vert=True, r=2.15)
    label(108, 896, "Count", 20, rot=90)
    for j, h0 in enumerate([9, 19, 34, 47, 53, 39, 30, 15, 26, 12]):
        box(128.4 + j * 15.15, 927.5 - h0, 15.15, h0, "#cbcbcb", 1.75)
    arrow((128.5, 927.7), (128.5, 866.2), head=10)
    arrow((126, 927.7), (324.5, 927.7), head=10)
    c.setDash([7, 5])
    line(242.6, 864, 242.6, 929, 1.8)
    c.setDash()
    label(193, 941, "Evidence", 18.4)
    label(244, 941, "1", 18.3)
    dots(297.5, 914, 7.2, r=2.2)
    arrow((313.7, 897.8), (344.2, 897.8), head=10)
    box(348.7, 881, 145.9, 39.5, blue, 1.85)
    label(421.5, 898.6, "~h~_{i} = min(1, ~A~_{i})", 20.4, "r", "c", 134)
    arrow((498.7, 897.8), (527, 897.8), head=10)
    row(530, 886, 98.8, 23.4, [green, "#9ad57e", "#77c15a", green])
    dots(647.7, 896.8)
    label(577, 929, "Gate weights", 20.4)


def reciprocal(x, y, fs=19.3):
    label(x, y - fs * 0.54, "1", fs)
    line(x - fs * 0.38, y, x + fs * 0.38, y, 1.48)
    label(x, y + fs * 0.5, "n", fs, "i")


def rootn(x, y, s=21):
    # Vinculum and check mark for the square root, anchored separately.
    path(
        [
            (x, y + 1),
            (x + s * 0.14, y - 0.085 * s),
            (x + s * 0.32, y + 0.4 * s),
            (x + s * 0.55, y - s * 0.48),
            (x + s * 1.15, y - s * 0.48),
        ],
        None,
        1.5,
    )
    label(x + s * 0.845, y + s * 0.016, "n", s, "i")


def fusion():
    label(702, 668, "Scores ~Z~", 19.8, "r", "l")
    label(707, 702, "Audit ~X~", 19.8, "r", "l")
    row(786.4, 658.5, 98.7, 22, [green, gold, green, gold])
    box(786.4, 694, 23.6, 20.8, grey, 1.95)
    arrow((888.5, 669.3), (910, 669.3), (910, 676.5), (925.5, 676.5), col=link, head=7.6, lw=2.6)
    arrow((810, 704.5), (910, 704.5), (910, 688.3), (925.5, 688.3), head=7.6, lw=2.5)
    op(939, 682.4, "-", 13.8)
    label(1085, 657, "~Z~_{i} − ~X~", 20.6)
    row(1026, 674.7, 106.7, 21.4, [green, gold, green, gold])
    dots(1152.5, 684.5)
    arrow((939, 696.3), (939, 726.2), (876.6, 726.2), (876.6, 750.4), col=link, lw=2.7, head=10.4)
    # The score-minus-audit strip to the right annotates the same difference.
    arrow((954, 682.4), (1016.5, 682.4), lw=1.65, col=link, head=7.5)
    label(716, 762.5, "~h~_{i}", 21.5)
    row(735.5, 753.4, 92, 21.7, [green, "#9ad57e", "#77c15a", green])
    dots(840.7, 763.5, 6, r=2.1)
    arrow((851, 763.5), (863.5, 763.5), head=8)
    op(876.6, 763.8, "x", 13.1)
    arrow((890, 763.8), (916, 763.8), head=9.5)
    hatch(919, 753.5, 71.6, 22, 3)
    dots(1006.6, 764, 7.7, r=2.2)
    arrow((1020.6, 764), (1042.8, 764), head=9)
    box(1046.5, 743.2, 63.4, 41.3, white, 1.9)
    reciprocal(1062.6, 763.8, 18.8)
    label(1084.3, 763.3, "∑", 23.4)
    label(1096.1, 773, "i", 13.6, "i")
    arrow((1114, 764), (1141, 764), head=9.3)
    box(1140.6, 704.3, 29.1, 23, grey, 1.9)
    label(1155.2, 715.6, "~X~", 18.9)
    arrow((1155, 727.7), (1155, 750.5), head=9.2)
    op(1155, 763.8, "+", 13.2)
    arrow((1155, 777), (1155, 799.6), (929.5, 799.6), (929.5, 813.4), head=9.1)
    box(780, 815.3, 297.5, 61.8, blue, 1.95)
    label(846.6, 845, "~S~ = ~X~ +", 22.7)
    reciprocal(904.5, 845.8, 21.7)
    label(933.2, 844.2, "∑", 30)
    label(933.4, 823.8, "n", 15.9, "i")
    label(933.4, 866.8, "~i~=1", 14.4)
    label(1006, 844.5, "~h~_{i}(~Z~_{i} − ~X~ )", 23.2)
    arrow((929.5, 878), (929.5, 903.5), head=10.3)
    box(728.7, 905.5, 186.5, 37.5, green2, 1.98)
    label(822, 923.8, "~T~ = max(0, ~S~ )", 22.5)
    box(949.6, 905.5, 191.6, 37.5, white, 1.98)
    label(1045.4, 924, "0 ≤ ~E~[~T~] − ~p~ ≤ ~b~", 22.4, "r", "c", 177)


# The shaded masses are implied by the asymptotic standard normal limit.
DARK = "#183a59"
AUDIT = "#ffc273"
SCORES = "#8cd3cb"
CUT = "#9c3e13"


def mass(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def threshold(x, y, z):
    # All three small multiples share a single horizontal scale.
    w = 113.6

    def xy(t):
        return x + t * w / 6.4, y - 48 * math.exp(-0.5 * t * t)

    def seg(a, b):
        return [xy(a + (b - a) * j / 88) for j in range(89)]

    cutoff, top = xy(z)
    for a, b, fc in [(-3.2, z, AUDIT), (z, 3.2, SCORES)]:
        poly([(xy(a)[0], y)] + seg(a, b) + [(xy(b)[0], y)], fc)
    c.setLineJoin(1)
    path(seg(-3.2, 3.2), None, 2.15, DARK)
    c.setLineJoin(0)
    line(x - w / 2 - 1, y, x + w / 2 + 1, y, 1.55)
    line(cutoff, y + 3, cutoff, top, 1.95, CUT)
    c.setDash([4, 3])
    line(cutoff, top, cutoff, y - 55, 1.5, CUT)
    c.setDash()
    circ(cutoff, top, 3.0, CUT, 1, white)


def risk():
    # Define the standard normal variable in the heading.
    label(1495.5, 631, "~G~", 19.1)
    path([(1507, 632), (1511, 624, 1515, 638, 1520, 629)], None, 1.5)
    label(1557, 631, "~N~(0, 1)", 19.1)
    # Upper flow: the budget sets z, which sets the limiting normalized risk.
    box(1209, 659, 79, 42, "#fff0b5", 1.7)
    label(1248.5, 670, "Budget", 17.8)
    label(1248.5, 690, "~b~", 21.3)
    arrow((1289, 680), (1307, 680), lw=1.9, head=7.7)
    box(1309, 649, 187, 61, "#d9ecfd", 1.75)
    label(1333.5, 680, "~z~ =", 22.3)
    label(1422.4, 662.8, "log(1/~b~) − ~nK~", 21.15)
    line(1358, 678.4, 1485, 678.4, 1.6)
    label(1406, 694.5, "s", 22, "i")
    rootn(1413.1, 694.1, 20.6)
    arrow((1497.1, 680), (1516.2, 680), lw=1.9, head=7.7)
    box(1518, 659, 72, 42, "#e3f4d9", 1.7)
    label(1554, 679.8, "Φ(~z~)", 24)
    # A single key ties the colored areas to the audit and score branches.
    box(1212, 722, 15.5, 15.5, AUDIT, 1.3)
    label(1235, 729.5, "Audit (~G~ < ~z~)", 18.7, "r", "l")
    box(1414, 722, 15.5, 15.5, SCORES, 1.3)
    label(1437, 729.5, "Scores (~G~ > ~z~)", 18.7, "r", "l")
    edge = "#74828e"
    left, top = 1208, 747.8
    col = (1591 - 1208) / 3
    for j, (z, fc) in enumerate([(-1, "#e9e8e8"), (0, "#dfedff"), (1, "#e6f3e0")]):
        x = left + (j + 0.5) * col
        box(x - 0.5 * col, top, col, 28, fc, 0)
        label(x, top + 13.5, ["~z~ = −1", "~z~ = 0", "~z~ = +1"][j], 20.6)
        threshold(x, 842, z)
        val = mass(z)
        # Each bar is split at the integral of the left tail.
        box(x - 50, 859, 100 * val, 11, AUDIT, 0)
        box(x - 50 + 100 * val, 859, 100 * (1 - val), 11, SCORES, 0)
        line(x - 50 + 100 * val, 859, x - 50 + 100 * val, 870, 1.3)
        box(x - 50, 859, 100, 11, None, 1.2)
        label(x, 890, f"{val:.3f}", 21.5, "b")
    for j in (1, 2):
        line(left + j * col, top, left + j * col, 908, 1.15, edge)
    line(left, top + 28, 1591, top + 28, 1.15, edge)
    box(left, top, 383, 908 - top, None, 1.4, "#43505b")
    label(1399.5, 930, "Tighter bias budget", 19.4)
    line(1214, 930, 1314, 930, 1.7)
    arrow((1484, 930), (1588, 930), lw=1.7, head=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=BASE / "raw")
    archive = parser.parse_args().raw / STIMULI
    HERE.mkdir(exist_ok=True)
    export(True)
