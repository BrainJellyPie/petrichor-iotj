"""Figure 1: overview of the method.  All curves are schematic."""

from kit import *

r = np.random.default_rng(4)
W_, H_ = 716, 266
fig = plt.figure(figsize=(W_ / 100, H_ / 100))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_)
ax.set_ylim(0, H_)
ax.axis("off")
LO, HL, UP, HU = 3, 119, 144, 119  # lower row, upper row; the units between them carry the two buses


def panel(x, y, w, h, c, title, n=None):
    b = mp.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=5",
        fc=mix(c, 0.95),
        ec=mix(c, 0.45),
        lw=0.8,
        zorder=2,
    )
    ax.add_patch(b)
    im = ax.imshow(
        np.linspace(0, 1, 60)[:, None],
        extent=[x, x + w, y, y + h],
        origin="lower",
        aspect="auto",
        cmap=LSC.from_list("p", [mix(c, 0.97), mix(c, 0.88)]),
        zorder=2.1,
    )
    im.set_clip_path(b)
    if n:
        ax.add_patch(mp.Circle((x + 11, y + h - 10.5), 6.8, fc="white", ec=c, lw=1.1, zorder=6))
        ax.text(
            x + 11,
            y + h - 10.8,
            n,
            ha="center",
            va="center",
            fontsize=K,
            fontweight="bold",
            color=dark(c),
            zorder=7,
        )
    ax.text(
        x + (21 if n else 6),
        y + h - 10.8,
        title,
        ha="left",
        va="center",
        fontsize=T,
        fontweight="semibold",
        color=dark(c, 0.40),
        zorder=7,
    )


def bez(p, q, c, lw=1.0, a=1.0, z=3, bend=0.5, head=None, vert=False):
    (x0, y0), (x1, y1) = p, q
    d, e = (x1 - x0) * bend, (y1 - y0) * bend
    P = Path([p, (x0, y0 + e), (x1, y1 - e), q] if vert else [p, (x0 + d, y0), (x1 - d, y1), q], [1, 4, 4, 4])
    if head and lw > 1.4:
        ax.add_patch(
            mp.FancyArrowPatch(
                path=P,
                arrowstyle="-",
                color="white",
                lw=lw + 1.8,
                zorder=z - 0.1,
                capstyle="butt",
                mutation_scale=1,
            )
        )
    ax.add_patch(
        mp.FancyArrowPatch(
            path=P,
            arrowstyle="-|>,head_length=4.2,head_width=2.2" if head else "-",
            color=c,
            lw=lw,
            alpha=a,
            zorder=z,
            capstyle="butt" if head else "round",
            joinstyle="miter",
            mutation_scale=1,
        )
    )


def path(pts, c, lw=1.5, z=4, rad=5):
    """Orthogonal route with rounded corners; a white edge keeps crossings apart."""
    P, C = [pts[0]], [1]
    for i in range(1, len(pts) - 1):
        a_, b, d = map(np.array, (pts[i - 1], pts[i], pts[i + 1]))
        u, v = (a_ - b) / np.linalg.norm(a_ - b), (d - b) / np.linalg.norm(d - b)
        k = min(rad, np.linalg.norm(a_ - b) / 2, np.linalg.norm(d - b) / 2)
        P += [tuple(b + u * k), tuple(b), tuple(b + v * k)]
        C += [2, 3, 3]
    P.append(pts[-1])
    C.append(2)
    ax.add_patch(
        mp.FancyArrowPatch(
            path=Path(P, C),
            arrowstyle="-",
            color="white",
            lw=lw + 1.8,
            zorder=z - 0.1,
            mutation_scale=1,
            capstyle="butt",
        )
    )
    ax.add_patch(
        mp.FancyArrowPatch(
            path=Path(P, C),
            arrowstyle="-|>,head_length=4.2,head_width=2.3",
            color=c,
            lw=lw,
            zorder=z,
            mutation_scale=1,
            capstyle="butt",
            joinstyle="miter",
        )
    )


def tree(x, y, s, c, seed=0, z=6):
    rr = np.random.default_rng(seed)
    lv = [[(x, y)]]
    for d in (1, 2):
        row = []
        for px, py in lv[-1]:
            for k in (-1, 1):
                q = (px + k * s * 0.62 ** (d - 1) * 0.5, py - s * 0.46)
                ax.plot([px, q[0]], [py, q[1]], color=mix(c, 0.25), lw=0.8, zorder=z)
                row.append(q)
        lv.append(row)
    for d, row in enumerate(lv):
        for q in row:
            ax.add_patch(
                mp.Circle(
                    q,
                    1.7,
                    fc=mix(c, 0.55 if d < 2 else 0.1 if rr.random() < 0.5 else 0.8),
                    ec=c,
                    lw=0.6,
                    zorder=z + 1,
                )
            )


txt = lambda x, y, s, c=INK, fs=K, ha="center", va="center", w="normal", z=8, **k: ax.text(
    x, y, s, color=c, fontsize=fs, ha=ha, va=va, fontweight=w, zorder=z, **k
)
halo = lambda c: [pe.withStroke(linewidth=2.4, foreground=c)]
sm = lambda n, k, seed: np.convolve(
    np.random.default_rng(seed).normal(size=n + 4 * k), np.hanning(2 * k + 1) / k, "same"
)[2 * k : -2 * k]

# ---- the air record and the gauges
x0, w0 = 4, 136
panel(x0, 60, w0, UP + HU - 60, SLATE, "Air at each station")
n = 220
t = np.linspace(0, 1, n)
xs = x0 + 6 + t * (w0 - 12)
X_ = lambda f: x0 + 6 + f * (w0 - 12)
now, end = X_(0.565), X_(0.885)
ax.add_patch(mp.Rectangle((x0 + 6, 76), now - x0 - 6, 152, fc=mix(NAVY, 0.88), ec="none", zorder=2.4))
ax.add_patch(mp.Rectangle((now, 76), end - now, 152, fc=mix(RED, 0.85), ec="none", zorder=2.4))
wetf = np.exp(-(((t - 0.63) / 0.055) ** 2)) + 0.8 * np.exp(-(((t - 0.71) / 0.04) ** 2))
after = 1 / (1 + np.exp(-(t - 0.585) / 0.012)) * np.exp(-np.clip(t - 0.6, 0, 1) / 0.28)
day = np.sin(2 * np.pi * (t * 3.1 - 0.2))
C5 = [
    ("temperature", RED, 0.42 * day - 0.85 * after + 0.10 * sm(n, 5, 1)),
    ("dew-point spread", GOLD, 0.40 * day - 1.05 * after + 0.08 * sm(n, 5, 2) + 0.25),
    ("pressure", NAVY, -1.0 * np.exp(-(((t - 0.60) / 0.16) ** 2)) + 0.10 * sm(n, 9, 3) + 0.35),
    ("wind", PINE, 0.55 * wetf + 0.22 * np.abs(sm(n, 4, 4)) - 0.3),
    ("cloud", SLATE, 1.1 * after + 0.55 * np.exp(-(((t - 0.5) / 0.08) ** 2)) + 0.10 * sm(n, 6, 5) - 0.45),
]
for k, (nm, c, y) in enumerate(C5):
    b = 197.5 - 30.2 * k
    y = np.clip((y - y.min()) / np.ptp(y), 0, 1) * 17 + b
    grad_fill(ax, xs, b - 1, y, c, 0.03, 0.42, 18, z=3)
    ax.plot(xs, y, color=c, lw=1.1, zorder=4)
    txt(x0 + 8, b + 23.6, nm, dark(c, 0.45), ha="left")
ax.plot([now, now], [74, 231], color=INK, lw=1.1, zorder=5)
txt(now, 236.8, "hour $t$")
txt((X_(0) + now) / 2, 68.6, "past: inputs", NAVY)
txt((now + X_(1)) / 2, 68.6, "12 h: label", dark(RED))
panel(x0, LO, w0, 50, NAVY, "A few rain gauges")
for q in r.choice(np.arange(8, 120), 34, replace=False):
    h = r.gamma(1.6, 5.2) * (1 if (q // 14) % 2 else 0.35)
    ax.add_patch(mp.Rectangle((x0 + 6 + q, 8), 2.0, min(h, 23), fc=mix(NAVY, 0.25), ec="none", zorder=4))
ax.plot([x0 + 6, x0 + w0 - 6], [8, 8], color=NAVY, lw=0.8, zorder=5)

# ---- 1. past-rain detector
xr, wr = 158, 194
panel(xr, UP, wr, HU, RED, "Past-rain detector", "1")
cx, cy = xr + 130, 220
WN = [
    "damp, low cloud",
    "small spread",
    "cooler air",
    "covered sky",
    "damp wind",
    "pressure trough",
    "low cloud base",
    "evaporation",
    "small range",
    "dew point rises",
]
wl_ = [1.5, 1.3, 0.7, 1.2, 1.0, 0.5, 1.3, 0.8, 0.7, 0.5]
for i in range(10):
    y = 238.2 - 9.9 * i
    ax.add_patch(
        mp.Circle(
            (xr + 9, y), 2.6, fc=RED if i not in (3, 5, 9) else mix(RED, 0.72), ec=RED, lw=0.6, zorder=6
        )
    )
    txt(xr + 15, y - 0.2, WN[i], ha="left", fs=K - 0.6)
    bez((xr + 95, y), (cx - 13, cy + (4.5 - i) * 1.5), RED, 0.5 + 0.75 * wl_[i], 0.55, 4)
ax.add_patch(mp.Circle((cx, cy), 14.6, fc="white", ec=RED, lw=1.3, zorder=6))
txt(cx, cy, "rain?", dark(RED))
for k in range(2):
    tree(xr + 163.5 + 17.5 * k, 230.5, 14.5, RED, k)
bez((cx + 15, cy), (xr + 153, cy), mix(RED, 0.2), 1.1, head=True, bend=0.4, z=5)
tq = np.linspace(0, 1, 120)
q = np.clip(
    0.95 * np.exp(-(((tq - 0.28) / 0.07) ** 2))
    + 0.7 * np.exp(-(((tq - 0.70) / 0.10) ** 2))
    + 0.05
    + 0.04 * sm(120, 4, 9),
    0,
    1,
)
bx, bw, by = xr + 142, 46, 176
grad_fill(ax, bx + tq * bw, by, by + q * 26, RED, 0.03, 0.50, 18, z=4)
ax.plot(bx + tq * bw, by + q * 26, color=RED, lw=1.2, zorder=5)
ax.plot([bx, bx + bw], [by, by], color=mix(RED, 0.3), lw=0.7, zorder=5)
txt(bx + bw / 2 - 3, 159.5, "hindsight\nlabel $q_t$", dark(RED), linespacing=1.12)
bez((bx + bw / 2 + 5, 213), (bx + bw / 2 + 5, 203), mix(RED, 0.2), 1.1, head=True, vert=True, z=5)

# ---- 2. sayings and recent rain
panel(xr, LO, wr, HL, GOLD, "Weather signs", "2")
Qs = ["Wind in the south", "Salt turns damp", "Calm before storm", "Sun pale to bed"]
gx, gw = xr + 117, 71
for j in range(26):
    ax.add_patch(mp.Rectangle((xr + 149 + j * 0.80, 106.8), 1.0, 8.6, fc=DIV(j / 25), ec="none", zorder=4))
txt(xr + 146.5, 111, "dry", ha="right")
txt(xr + 172, 111, "rain", ha="left")
for k, s in enumerate(Qs):
    y = 95.6 - 12.7 * k
    ax.add_patch(
        mp.FancyBboxPatch(
            (xr + 6, y - 5.4),
            107,
            10.8,
            boxstyle="round,pad=0,rounding_size=2.2",
            fc="white",
            ec=mix(GOLD, 0.45),
            lw=0.6,
            zorder=4,
        )
    )
    txt(xr + 10, y - 0.2, s, ha="left", style="italic")
    G_ = sm(24, 2, 20 + k)
    G_ = G_ / np.abs(G_).max()
    for j in range(24):
        ax.add_patch(
            mp.Rectangle(
                (gx + j * gw / 24, y - 5.0),
                gw / 24 + 0.15,
                10.0,
                fc=DIV(0.5 + 0.40 * G_[j]),
                ec="none",
                zorder=4,
            )
        )
ax.plot([xr + 6, xr + wr - 6], [48.8, 48.8], color=mix(GOLD, 0.5), lw=0.6, zorder=4)
txt(xr + 6, 42.0, "Recent rain", dark(GOLD, 0.45), ha="left", w="semibold", fs=A)
txt(xr + wr - 6, 42.0, "as detected", ha="right")
for k, (lab, seed) in enumerate((("last 12 h", 31), ("12–24 h ago", 32), ("24–36 h ago", 33))):
    y = 29.8 - 10.2 * k
    g_ = np.clip(sm(46, 2, seed) * 0.5 + 0.35, 0, 1)
    txt(xr + 6, y, lab, ha="left")
    for j in range(46):
        ax.add_patch(
            mp.Rectangle(
                (xr + 71 + j * 2.543, y - 4.2), 2.65, 8.4, fc=HEAT(0.05 + 0.85 * g_[j]), ec="none", zorder=4
            )
        )

# ---- 3. shared forecaster
xf, wf = 370, 146
panel(xf, UP, wf, HU, NAVY, "Shared forecaster", "3")
for c, y, lab in ((NAVY, 236.5, "instruments"), (GOLD, 211, "votes"), (RED, 185.5, "recent rain")):
    for j in range(9):
        q = y - 5.2 + j * 1.35
        e = 204 + 4.1 * j + (y - 211) * 0.10
        ax.add_patch(
            mp.PathPatch(
                Path([(xf + 6, q), (xf + 58, q), (xf + 70, q), (xf + 70, e), (xf + 82, e)], [1, 2, 4, 4, 4]),
                fc="none",
                ec=c,
                lw=0.6,
                alpha=0.6,
                zorder=3.5,
                capstyle="butt",
            )
        )
    txt(xf + 6, y - 12.0, lab, dark(c, 0.35), ha="left", path_effects=halo(mix(NAVY, 0.93)))
for k in range(2):
    for j in range(3):
        tree(xf + 93 + 18.2 * j, 241.5 - 25.5 * k, 15.0, NAVY, 10 + 3 * k + j)
txt(xf + 112, 190.5, "one model,")
txt(xf + 112, 179.5, "all stations")
ax.plot([xf + 6, xf + wf - 6], [164.3, 164.3], color=mix(NAVY, 0.6), lw=0.6, zorder=4)
txt(xf + wf / 2, 153.3, "labels $q_t$ of the network")

# ---- 4. climate prior
panel(xf, LO, wf, HL, PINE, "Climate prior", "4")
px, py, pw, ph = xf + 6, 19.5, 79, 80
ax.add_patch(mp.Rectangle((px, py), pw, ph, fc="white", ec=mix(PINE, 0.6), lw=0.6, zorder=3))
P = np.c_[r.uniform(px + 5, px + pw - 5, 50), r.uniform(py + 5, py + ph - 5, 50)]
c0 = np.array([px + 41, py + 42])
w = np.exp(-((np.linalg.norm(P - c0, axis=1) / 19) ** 2))
box = mp.Rectangle((px, py), pw, ph, transform=ax.transData)
for k in range(9, 0, -1):
    q_ = mp.Circle(c0, 3.9 * k, fc=PINE, ec="none", alpha=0.040, zorder=3.4)
    ax.add_patch(q_)
    q_.set_clip_path(box)
for q, ww in zip(P, w):
    if ww > 0.06:
        ax.plot([c0[0], q[0]], [c0[1], q[1]], color=PINE, lw=0.4 + 1.6 * ww, alpha=0.75, zorder=4)
    ax.add_patch(
        mp.Circle(
            q,
            2.1,
            fc=PINE if ww > 0.06 else "white",
            ec=mix(PINE, 0.1 if ww > 0.06 else 0.35),
            lw=0.5,
            zorder=5,
        )
    )
ax.plot(*c0, marker="*", ms=10.5, color=GOLD, mec=INK, mew=0.7, zorder=7)
txt(px + pw / 2, 11.5, "climate space")
for k, (m, s) in enumerate(((0.35, 0.16), (0.62, 0.11), (0.45, 0.20))):
    u = np.linspace(0, 1, 60)
    g_ = np.exp(-0.5 * ((u - m) / s) ** 2)
    gx_, gy = xf + 101.5, 78 - 27.5 * k
    grad_fill(ax, gx_ + u * 40, gy, gy + g_ * 19, PINE, 0.03, 0.42, 14, z=4)
    ax.plot(gx_ + u * 40, gy + g_ * 19, color=PINE, lw=1.0, zorder=5)
    ax.plot([gx_, gx_ + 40], [gy, gy], color=mix(PINE, 0.4), lw=0.6, zorder=5)
    bez((px + pw + 1, py + ph / 2), (gx_ - 1.5, gy + 8), PINE, 0.9, 0.9, 4.5, head=True)
txt(xf + 121, 11.5, "priors")

# ---- 5. local update
xl, wl = 534, 178
panel(xl, UP, wl, HU, PLUM, "Local update", "5")
u = np.linspace(0, 1, 160)
G = lambda m, s: np.exp(-0.5 * ((u - m) / s) ** 2)
bx, bw, by = xl + 8, 162, 182
for m, s, c, h, lab, lx, ly, ls in (
    (0.27, 0.14, PINE, 26, "climate prior", 0.20, 34, DASH),
    (0.76, 0.12, RED, 28, "hindsight", 0.84, 37, (0, (4, 1.2, 1, 1.2))),
    (0.53, 0.07, PLUM, 48, "station", 0.53, 54.5, "-"),
):
    g_ = G(m, s) * h
    grad_fill(ax, bx + u * bw, by, by + g_, c, 0.03, 0.42, 18, z=4)
    ax.plot(bx + u * bw, by + g_, color=c, lw=1.4, ls=ls, zorder=5)
    txt(bx + lx * bw, by + ly, lab, dark(c, 0.3))
ax.plot([bx, bx + bw], [by, by], color=mix(PLUM, 0.4), lw=0.8, zorder=5)
txt(xl + wl / 2, 173.6, "weights $w$ of the inputs $\\varphi_t$")
txt(xl + wl / 2, 157.2, r"$p(w\,|\,q)\,\propto\,p(w\,|\,c)\,\prod_t\, p(q_t\,|\,\varphi_t, w)^{\eta}$")

# ---- 6. what the station says
panel(xl, LO, wl, HL, NAVY, "Warning with signs", "6")
tt = np.linspace(0, 1, 140)
p_ = np.clip(
    0.12
    + 0.75 * np.exp(-(((tt - 0.30) / 0.08) ** 2))
    + 0.62 * np.exp(-(((tt - 0.80) / 0.09) ** 2))
    + 0.05 * sm(140, 4, 77),
    0,
    1,
)
wx, ww_, wy = xl + 8, 162, 73
grad_fill(ax, wx + tt * ww_, wy, wy + p_ * 30, NAVY, 0.03, 0.45, 18, z=4)
ax.plot(wx + tt * ww_, wy + p_ * 30, color=NAVY, lw=1.3, zorder=5)
ax.plot([wx, wx + ww_], [wy, wy], color=mix(NAVY, 0.3), lw=0.8, zorder=5)
ax.plot([wx, wx + ww_], [wy + 14, wy + 14], color=RED, lw=0.9, ls=(0, (3, 2)), zorder=5)
txt(wx + 0.55 * ww_, wy + 20.8, "warn", dark(RED))
for k, (s, v) in enumerate(
    (
        ("Salt turns damp", 0.85),
        ("Clouds float low", 0.66),
        ("West wind, fair", 0.38),
        ("Calm before a storm", -0.42),
        ("Sky full of stars", -0.60),
    )
):
    y = 61.8 - 12.0 * k
    txt(xl + 8, y, s, ha="left", style="italic")
    ax.add_patch(
        mp.Rectangle(
            (xl + 139, y - 4.0), 32 * v, 8.0, fc=mix(RED if v > 0 else NAVY, 0.35), ec="none", zorder=4
        )
    )
ax.plot([xl + 139] * 2, [8, 67.5], color=INK, lw=0.7, zorder=5)

# ---- wiring
B1, B2 = 127.6, 134.4  # lanes of the two buses between the rows
for k in range(8):
    bez((x0 + w0 - 1, 225 - 6.4 * k), (xr + 1, 240 - 11 * k), RED, 0.7, 0.40, 2.6)
bez((x0 + w0, 204), (xr - 1, 207), RED, 1.7, 1.0, 5, head=True)
for k in range(7):
    bez((x0 + w0 - 1, 110 - 5 * k), (xr + 1, 102 - 9.4 * k), GOLD, 0.7, 0.45, 2.6)
bez((x0 + w0, 96), (xr - 1, 78), GOLD, 1.7, 1.0, 5, head=True)
path([(x0 + w0, B1), (xf + 14, B1), (xf + 14, UP - 0.6)], NAVY)  # instruments go straight to the forecaster
path(
    [(xr + 160, UP), (xr + 160, B2), (xl + 20, B2), (xl + 20, UP - 0.6)], RED, rad=3, z=4.4
)  # hindsight labels also reach the local update
path([(x0 + w0, 28), (xr - 12.5, 28), (xr - 12.5, 157), (xr - 1, 157)], NAVY, z=4.6, rad=3)
ax.add_patch(
    mp.Circle((xr - 12.5, B1), 2.5, fc=NAVY, ec="white", lw=0.6, zorder=7)
)  # the gauge record joins that line
bez((xr + wr, 240), (xf - 1, 240), RED, 1.7, 1.0, 5, head=True)
for k in range(7):
    bez((xr + wr - 1, 98 - 7.4 * k), (xf + 1, 221 - 4.6 * k), GOLD, 0.7, 0.45, 2.6)
bez((xr + wr, 76), (xf - 1, 207), GOLD, 1.7, 1.0, 5, head=True)
path([(xf + wf / 2, UP), (xf + wf / 2, LO + HL + 0.6)], NAVY, z=4.8)
bez((xf + wf, 216), (xl - 1, 216), NAVY, 1.7, 1.0, 5, head=True)
for k in range(6):
    bez((xf + wf - 1, 92 - 8.4 * k), (xl + 1, 198 - 4.6 * k), PINE, 0.7, 0.45, 2.6)
bez((xf + wf, 71), (xl - 1, 186), PINE, 1.7, 1.0, 5, head=True)
path([(xl + wl / 2, UP), (xl + wl / 2, LO + HL + 0.6)], PLUM)
save(fig, "fig1_method")
