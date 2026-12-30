"""Figure 2: traces of rain in the air, and transfer of detectors and forecasters."""

from kit import *

D = DATA
H = 2.36
fig = plt.figure(figsize=(WID, H))
Y0, HH = 0.157, 0.752
ZN = ["Tropical", "Dry", "Mild N", "Mild S", "Snow"]
rel = D["f2_hours"]
ax = fig.add_axes([0.0985, Y0, 0.268, HH])
VN = ["Temperature", "Dew-point\nspread", "Dew point", "Cloud", "Cloud base", "Pressure", "Wind"]
g = np.full((41, len(rel)), np.nan)
for i in range(7):
    g[6 * i : 6 * i + 5] = D["f2_trace"][5 * i : 5 * i + 5]
im = ax.imshow(
    np.ma.masked_invalid(g),
    aspect="auto",
    cmap=DIV,
    vmin=-0.9,
    vmax=0.9,
    extent=[rel[0] - 0.5, rel[-1] + 0.5, 41, 0],
    interpolation="nearest",
)
ax.axvline(-0.5, color=INK, lw=1.1)
ax.axvline(11.5, color=INK, lw=0.8, ls=(0, (3, 2)))
ax.set_yticks([6 * i + 2.5 for i in range(7)], VN, linespacing=0.92)
ax.tick_params(axis="y", length=0)
ax.set_xticks([-24, -12, 0, 12, 24, 36], ["−24", "−12", "0", "12", "24", "36"])
ax.set_xlabel("Hours after rain begins")
[ax.spines[s].set_visible(False) for s in ("left", "bottom")]
head(ax, "a", f'Air around {int(D["f2_onsets"]):,} rain onsets')
cb = fig.add_axes([0.3725, Y0, 0.0078, HH])
c = fig.colorbar(im, cax=cb, extend="both", extendfrac=0.035)
c.outline.set_visible(False)
c.set_ticks([-0.8, -0.4, 0, 0.4, 0.8], labels=["−0.8", "−0.4", "0", "0.4", "0.8"])
cb.tick_params(length=0, pad=1.5)
cb.set_title("s.d.", fontsize=K, pad=3, loc="left")
R, F = 100 * D["f2_detector"], 100 * D["f2_forecaster"]
lo, hi = np.floor(min(R.min(), F.min()) / 5) * 5, 95.0
for q, (M, t, l, x) in enumerate(((R, "Detector", "b", 0.500), (F, "Forecaster", "c", 0.658))):
    ax = fig.add_axes([x, Y0 + 0.088, 0.150, HH - 0.088])
    ax.imshow(M, cmap=PALE, vmin=lo, vmax=hi, aspect="auto")
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{M[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=K,
                fontweight="bold" if i == j else "normal",
            )
    ax.set_xticks(range(5), ZN, rotation=32, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(5), ZN if q == 0 else [])
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks(np.arange(-0.5, 5), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", lw=1.4)
    ax.tick_params(which="minor", length=0)
    head(ax, l, t)
    if q == 0:
        ax.set_ylabel("Trained in", labelpad=2)
fig.text(0.654, 0.0135, "Used in", ha="center", fontsize=A)
from scipy.ndimage import gaussian_filter

ax = fig.add_axes([0.868, Y0, 0.127, HH])
cd, P = D["f2_distance"].astype(float), D["f2_pairs"].astype(float)
xx = np.linspace(np.quantile(cd, 0.01), np.quantile(cd, 0.955), 60)
for k, c, ls in ((1, NAVY, DASH), (0, RED, "-")):
    H_, _, _ = np.histogram2d(cd, P[k], bins=[34, 46], range=[[0, xx[-1]], [45, 100]])
    H_ = gaussian_filter(H_, 1.1)
    ax.imshow(
        np.ma.masked_less(H_.T / H_.max(), 0.04),
        origin="lower",
        extent=[0, xx[-1], 45, 100],
        aspect="auto",
        cmap=LSC.from_list("m", [mix(c, 0.94), mix(c, 0.42)]),
        alpha=0.85,
        zorder=1 + (k == 0),
    )
    w = np.exp(-0.5 * ((xx[:, None] - cd[None]) / 0.16) ** 2)
    m = (w * P[k]).sum(1) / w.sum(1)
    ax.plot(xx, m, color="white", lw=3.4, zorder=4)
    ax.plot(xx, m, color=c, lw=1.8, ls=ls, zorder=5)
ax.set_xlim(0, xx[-1])
ax.set_xticks([0, 1, 2])
ax.set_ylim(48, 100)
ax.set_xlabel("Climate distance")
ax.set_ylabel("AUROC (%)", labelpad=1)
label(ax, 0.05 * xx[-1], 97.3, "detector", dark(RED), zorder=6)
label(ax, 0.05 * xx[-1], 51.2, "forecaster", NAVY, zorder=6)
head(ax, "d", "One station", x=-0.12)
save(fig, "fig2_trace")
