"""Figure 5: gain by station and by climate for the first selection of three gauge stations."""

from kit import *

D = {k: DATA[k].astype(float) for k in DATA.files if k.startswith("f4")}
H = 2.32
fig = plt.figure(figsize=(WID, H))
ax = fig.add_axes([0.002, 0.125, 0.606, 0.790])
world(ax, lat=(-57, 77))
ax.set_anchor("N")
x, y = ee(D["f4_lon"], D["f4_lat"])
gx, gy = ee(D["f4_gauge_lon"], D["f4_gauge_lat"])
full, base = D["f4_ours"], D["f4_base"]
gain = full - base
size = lambda u: 14 + 1.25 * np.clip(u - 60, 0, 40)
for q in range(len(x)):
    k = np.argmin(np.hypot(x[q] - gx, y[q] - gy))
    mx, my = (x[q] + gx[k]) / 2, (y[q] + gy[k]) / 2 + 0.16 * np.hypot(x[q] - gx[k], y[q] - gy[k])
    t = np.linspace(0, 1, 40)
    ax.plot(
        (1 - t) ** 2 * gx[k] + 2 * t * (1 - t) * mx + t * t * x[q],
        (1 - t) ** 2 * gy[k] + 2 * t * (1 - t) * my + t * t * y[q],
        color=GOLD,
        lw=0.35,
        alpha=0.28,
        zorder=2.2,
    )
o = np.argsort(gain)
up = gain[o] >= 0
s = ax.scatter(
    x[o][up],
    y[o][up],
    c=gain[o][up],
    s=size(full[o][up]),
    cmap=DIV,
    vmin=-15,
    vmax=15,
    lw=0.45,
    ec=mix(INK, 0.35),
    zorder=4,
)
ax.scatter(
    x[o][~up],
    y[o][~up],
    c=gain[o][~up],
    s=size(full[o][~up]),
    marker="s",
    cmap=DIV,
    vmin=-15,
    vmax=15,
    lw=0.45,
    ec=mix(INK, 0.35),
    zorder=4.5,
)
ax.scatter(gx, gy, marker="*", s=170, color=GOLD, ec=INK, lw=0.8, zorder=6)
head(ax, "a", "Gain at 190 test stations", x=0.012, pad=2)
cb = fig.add_axes([0.012, 0.088, 0.262, 0.030])
c = fig.colorbar(s, cax=cb, orientation="horizontal", extend="both", extendfrac=0.035)
c.outline.set_visible(False)
c.set_ticks([-15, -10, -5, 0, 5, 10, 15], labels=["−15", "−10", "−5", "0", "+5", "+10", "+15"])
cb.tick_params(length=0, pad=1)
fig.text(0.284, 0.103, "Gain (points)", fontsize=K, va="center")
kx = fig.add_axes([0.384, 0.012, 0.262, 0.125])
kx.set_xlim(0, 187.6)
kx.set_ylim(0, 30)
kx.axis("off")
kx.scatter([6], [22.5], marker="*", s=105, color=GOLD, ec=INK, lw=0.7, clip_on=False)
kx.text(16, 22.5, "gauge station", fontsize=K, va="center")
for (cx, tx), u in zip(((6, 11), (32, 38.5), (62, 70)), (60, 75, 90)):
    kx.scatter([cx], [7], s=size(u), color="white", ec=INK, lw=0.7, clip_on=False)
    kx.text(tx, 7, u, fontsize=K, va="center")
kx.text(89, 7, "AUROC, ours (%)", fontsize=K, va="center")
ax = fig.add_axes([0.640, 0.163, 0.355, 0.752])
NM = ["Tropical", "Dry", "Mild north", "Mild south", "Snow"]
G = np.linspace(48, 97, 400)
LG = dark(GOLD, 0.12)
for k in range(5):
    m = D["f4_zone"] == k if "f4_zone" in D else None
    b0 = 4 - k
    a, b = base[m], full[m]
    kde = lambda u: np.exp(-0.5 * ((G[:, None] - u[None]) / 2.0) ** 2).mean(1) * 0.70 / 0.17 * 0.8
    da, db = kde(a), kde(b)
    grad_fill(ax, G, b0, b0 + da, GOLD, 0.04, 0.38, 16, z=2 + k)
    ax.plot(G, b0 + da, color=LG, lw=1.1, ls=DASH, zorder=3 + k)
    grad_fill(ax, G, b0, b0 + db, RED, 0.05, 0.42, 16, z=3 + k)
    ax.plot(G, b0 + db, color=RED, lw=1.4, zorder=4 + k)
    ax.plot([a.mean()] * 2, [b0, b0 + 0.20], color=LG, lw=1.7, zorder=9)
    ax.plot([b.mean()] * 2, [b0, b0 + 0.20], color=RED, lw=1.7, zorder=9)
    ax.text(37.0, b0 + 0.37, NM[k], fontsize=K, va="bottom", zorder=10)
    ax.text(37.0, b0 + 0.03, f"n = {m.sum()}", fontsize=K, va="bottom", zorder=10)
ax.set_ylim(-0.06, 5.05)
ax.set_xlim(36.6, 97)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xticks([50, 60, 70, 80, 90])
ax.set_xlabel("AUROC of a station (%)", labelpad=1.5)
head(ax, "b", "Climates", pad=2)
fig.legend(
    handles=[
        Line2D([], [], color=LG, lw=1.2, ls=DASH, label="Forecast + detect"),
        Line2D([], [], color=RED, lw=1.5, label="ours"),
    ],
    loc="lower right",
    bbox_to_anchor=(0.998, 0.925),
    ncols=2,
    columnspacing=0.8,
    handlelength=1.6,
)
save(fig, "fig5_world")
