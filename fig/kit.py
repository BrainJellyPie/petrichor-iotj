"""Shared look of the figures.  Width 7.16 in (IEEE text width), Inter 8 to 10 pt.  The scripts read results/figures/fig_data.npz (written by make_data.py) and save their PDF files in the same folder."""

import os, numpy as np, matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm, patches as mp, patheffects as pe
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_hex
from matplotlib.lines import Line2D
from matplotlib.path import Path

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(os.environ.get("ADAGE_OUT", os.path.join(ROOT, "results")), "figures")
DATA = np.load(os.path.join(OUT, "fig_data.npz"))


def truetype(path):
    """Inter often comes with cubic outlines, which matplotlib embeds in a form that PDF checkers flag.  A quadratic copy is kept in matplotlib's cache folder."""
    from fontTools.ttLib import TTFont, newTable
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    out = os.path.join(mpl.get_cachedir(), os.path.basename(path)[:-4] + "-quadratic.ttf")
    if path.lower().endswith(".ttf") or os.path.exists(out):
        return path if path.lower().endswith(".ttf") else out
    f = TTFont(path)
    gs, order, G = f.getGlyphSet(), f.getGlyphOrder(), {}
    for n in order:
        p = TTGlyphPen(None)
        gs[n].draw(Cu2QuPen(p, 0.6, reverse_direction=True))
        G[n] = p.glyph()
    f["loca"] = newTable("loca")
    g = f["glyf"] = newTable("glyf")
    g.glyphOrder, g.glyphs = order, G
    for n in order:
        G[n].recalcBounds(g)
        f["hmtx"][n] = (f["hmtx"][n][0], getattr(G[n], "xMin", 0))
    m = f["maxp"] = newTable("maxp")
    m.tableVersion = 0x00010000
    m.numGlyphs = len(order)
    m.maxZones = 1
    [
        setattr(m, k, 0)
        for k in "maxTwilightPoints maxStorage maxFunctionDefs maxInstructionDefs maxStackElements maxSizeOfInstructions maxComponentElements maxPoints maxContours maxCompositePoints maxCompositeContours maxComponentDepth".split()
    ]
    f["post"].formatType, f["post"].extraNames, f["post"].mapping = 2.0, [], {}
    f["post"].glyphOrder = order
    del f["CFF "]
    f.sfntVersion = "\x00\x01\x00\x00"
    f.save(out)
    return out


FACES = {
    os.path.basename(f)[:-4]: f
    for f in fm.findSystemFonts()
    if os.path.basename(f)[:-4] in ("Inter-Regular", "Inter-Italic", "Inter-SemiBold", "Inter-Bold")
}
if len(FACES) < 4:
    raise SystemExit(
        "Install the Inter typeface (rsms.me/inter) first: another font would change the layout."
    )
fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != "Inter"]
[fm.fontManager.addfont(truetype(f)) for f in FACES.values()]
INK, NAVY, RED, GOLD, PINE, SLATE, PLUM, STONE = (
    "#22303C",
    "#1F4A73",
    "#B5382B",
    "#C28A26",
    "#2E7265",
    "#5F83A3",
    "#7B4F70",
    "#858073",
)
WID = 7.16
HMAX = WID * 9 / 21
T, A, K = 9.2, 8.6, 8.0  # titles, axis labels, ticks and notes (pt); body text is 10 pt
mpl.rcParams.update(
    {
        "font.family": "Inter",
        "font.size": A,
        "axes.titlesize": T,
        "axes.labelsize": A,
        "xtick.labelsize": K,
        "ytick.labelsize": K,
        "legend.fontsize": K,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#5B6670",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 2.0,
        "axes.labelpad": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.handlelength": 2.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.1,
        "legend.labelspacing": 0.2,
        "legend.borderaxespad": 0.0,
        "legend.borderpad": 0.0,
        "pdf.fonttype": 42,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold",
        "mathtext.cal": "Inter",
        "mathtext.sf": "Inter",
        "mathtext.tt": "Inter",
        "mathtext.fallback": "stixsans",
        "axes.axisbelow": True,
    }
)
mix = lambda c, w=0.5, b="#FFFFFF": to_hex(np.array(to_rgb(c)) * (1 - w) + np.array(to_rgb(b)) * w)
dark = lambda c, w=0.22: mix(c, w, "#000000")
DIV = LSC.from_list("div", ["#1F4A73", "#5F8FB0", "#BCD2D9", "#FAF7EE", "#EDCB9F", "#CF7247", "#97302A"])
PALE = LSC.from_list("pale", ["#FBF9F2", "#E3ECEA", "#C2D6DA", "#9DBFCC", "#7BA8BF"])
HEAT = LSC.from_list("heat", ["#FCF8EE", "#F3E2BB", "#E8BF7C", "#D98E55", "#C0573A"])
DASH, DOT = (0, (4, 1.6)), (0, (1.2, 1.3))
OWN = dict(color=NAVY, ls=DASH, marker="o", ms=4.0, mfc="white", mec=NAVY, mew=1.0, lw=1.3)
OURS = dict(color=RED, ls="-", marker="o", ms=4.4, mec="white", mew=0.7, lw=1.9)
LGBM = dict(
    color=SLATE, ls=DOT, marker="D", ms=3.8, mec="white", mew=0.6, lw=1.4
)  # the same mark for the same method in every figure
OWNK, OURSK = dict(OWN), dict(OURS)


def head(ax, s, text, x=0.0, pad=3):
    ax.annotate(
        rf"$\bf{{{s}}}$",
        (x, 1),
        xycoords="axes fraction",
        xytext=(0, pad),
        textcoords="offset points",
        fontsize=10,
        ha="left",
        va="bottom",
        annotation_clip=False,
    )
    ax.annotate(
        text,
        (x, 1),
        xycoords="axes fraction",
        xytext=(11, pad),
        textcoords="offset points",
        fontsize=T,
        ha="left",
        va="bottom",
        annotation_clip=False,
    )


def label(ax, x, y, s, c, ha="left", va="center", w="normal", **k):
    return ax.text(x, y, s, color=c, fontsize=K, fontweight=w, ha=ha, va=va, **k)


def save(fig, name):
    w, h = fig.get_size_inches()
    assert abs(w - WID) < 1e-6 and h <= HMAX, (w, h)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    print(f"{name}: {w:.2f} x {h:.2f} in")


def grad_fill(ax, x, y0, y1, c, a0=0.0, a1=0.8, n=40, z=1):
    y0 = np.broadcast_to(y0, np.shape(x))
    for i in range(n):
        u, w = i / n, (i + 1) / n
        ax.fill_between(
            x,
            y0 + (y1 - y0) * u,
            y0 + (y1 - y0) * w,
            color=c,
            alpha=a0 + (a1 - a0) * (u + w) / 2,
            lw=0,
            zorder=z,
        )


def interval(ax, m, lo, hi, y, c, h=0.30, z=5):
    """95% interval as a white box, mean as the line inside it: both stay visible when the interval is short."""
    ax.add_patch(mp.Rectangle((lo, y - h), hi - lo, 2 * h, fc="white", ec=INK, lw=0.7, zorder=z))
    ax.plot([m, m], [y - h, y + h], color=c, lw=1.4, zorder=z + 1, solid_capstyle="butt")


CTRY = DATA["ctry"]
COUNTRY = [np.where(CTRY == c)[0] for c in np.unique(CTRY)]


def resample(r, n):
    """Stations of n bootstrap samples of whole countries."""
    return [np.concatenate([COUNTRY[c] for c in r.integers(0, len(COUNTRY), len(COUNTRY))]) for _ in range(n)]


def boot(v, r, n=2000):
    assert len(v) == len(CTRY)
    return np.percentile([v[i].mean() for i in resample(r, n)], [2.5, 97.5])


# ---- Equal Earth projection
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796


def ee(lon, lat, lon0=11.0):
    lon = (np.asarray(lon, float) - lon0 + 180) % 360 - 180
    l, p = np.radians(lon), np.radians(np.asarray(lat, float))
    t = np.arcsin(np.sqrt(3) / 2 * np.sin(p))
    t2 = t * t
    t6 = t2**3
    return 2 * np.sqrt(3) * l * np.cos(t) / (3 * (9 * A4 * t6 * t2 + 7 * A3 * t6 + 3 * A2 * t2 + A1)), t * (
        A1 + A2 * t2 + t6 * (A3 + A4 * t2)
    )


def world(ax, lon0=11.0, lat=(-57, 78)):
    la = np.linspace(*lat, 60)
    W_, E_ = ee(np.full(60, lon0 - 179.99), la, lon0), ee(np.full(60, lon0 + 179.99), la[::-1], lon0)
    ex, ey = np.r_[W_[0], E_[0]], np.r_[W_[1], E_[1]]
    clip = mp.Polygon(np.c_[ex, ey], closed=True, fc="#F6F9F9", ec="none", zorder=0)
    ax.add_patch(clip)
    for m in range(-180, 180, 30):
        ax.plot(*ee(np.full(60, lon0 + m + 0.01), la, lon0), color="#E1E7E7", lw=0.35, zorder=0.5)
    for q in (-30, 0, 30, 60):
        ax.plot(
            *ee(np.linspace(lon0 - 179.9, lon0 + 179.9, 200), np.full(200, q), lon0),
            color="#CBD5D5" if q == 0 else "#E1E7E7",
            lw=0.5 if q == 0 else 0.35,
            zorder=0.5,
        )
    i = 0
    for n in DATA["land_n"]:
        r = DATA["land_xy"][i : i + n].astype(float)
        i += n
        lo = (r[:, 0] - lon0 + 180) % 360 - 180
        j = np.diff(lo)
        off = np.r_[0, np.cumsum(-np.sign(j) * (np.abs(j) > 180))]
        un = lo + 360 * off
        for k in np.unique(off):
            s = (
                np.c_[np.clip(un - 360 * k, -179.99, 179.99) + lon0, r[:, 1]]
                if len(np.unique(off)) > 1
                else r
            )
            p = mp.Polygon(
                np.c_[ee(s[:, 0], s[:, 1], lon0)], closed=True, fc="#F0EBDF", ec="#BDB5A2", lw=0.3, zorder=1
            )
            ax.add_patch(p)
            p.set_clip_path(clip)
    ax.set_xlim(ex.min() - 0.01, ex.max() + 0.01)
    ax.set_ylim(ey.min(), ey.max())
    ax.set_aspect("equal")
    ax.axis("off")
    return np.ptp(ex) / np.ptp(ey)
