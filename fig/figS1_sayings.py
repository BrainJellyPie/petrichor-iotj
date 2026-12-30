"""Figure S-1: support of the sayings."""

from kit import *

D = DATA
H = 2.60
fig = plt.figure(figsize=(WID, H))
Y0, HH = 0.138, 0.782
ax = fig.add_axes([0.193, Y0, 0.400, HH])
lat = D["f6_lat"]
cm = DIV.with_extremes(bad="#E9E6DE")
im = ax.imshow(
    np.ma.masked_invalid(D["f6_support"].astype(float)),
    aspect="auto",
    cmap=cm,
    vmin=-50,
    vmax=50,
    interpolation="nearest",
)
n = len(D["f6_labels"])
ax.set_yticks(range(n), [str(s) for s in D["f6_labels"]], va="center")
ax.tick_params(axis="y", length=0, pad=3)
[s.set_visible(False) for s in ax.spines.values()]
[ax.axhline(i - 0.5, color="white", lw=0.9) for i in range(1, n)]
b = [np.searchsorted(lat, q) - 0.5 for q in (-30, 0, 30, 60)]
ax.set_xticks(b, ["30°S", "0°", "30°N", "60°N"])
[ax.axvline(q, color="white", lw=0.8) for q in b]
ax.set_xlabel("Stations, south to north", labelpad=1.5)
head(ax, "a", "Support for 20 sayings")


def bar(im, pos, m, ends=False):
    cb = fig.add_axes(pos)
    c = fig.colorbar(im, cax=cb, extend="both", extendfrac=0.035 if not ends else 0.08)
    c.outline.set_visible(False)
    tk = [-m, 0, m] if ends else [-m, -m / 2, 0, m / 2, m]
    c.set_ticks(tk, labels=["0" if t == 0 else f"{t:+.0f}".replace("-", "−") for t in tk])
    cb.tick_params(length=0, pad=1.5)
    return cb


bar(im, [0.5985, Y0, 0.0085, HH], 50).set_ylabel("Support (points)", labelpad=0)
a, b_ = D["f6_verdict"], D["f6_record"]
ax = fig.add_axes([0.762, 0.660, 0.232, 0.260])
Hh, _, _ = np.histogram2d(a, b_, bins=44, range=[[-70, 80]] * 2)
ax.imshow(
    np.ma.masked_less(np.sqrt(Hh.T), 0.5),
    origin="lower",
    extent=[-70, 80] * 2,
    cmap=LSC.from_list("q", ["#D8E4E6", "#94B7C2", "#3F6F93", NAVY]),
    aspect="auto",
)
ax.axhline(0, color=STONE, lw=0.5)
ax.axvline(0, color=STONE, lw=0.5)
ax.plot([-70, 80], [-70, 80], color=RED, lw=1.0)
ax.set_xticks([-50, 0, 50], ["−50", "0", "50"])
ax.set_yticks([-50, 0, 50], ["−50", "0", "50"])
ax.set_xlabel("Without gauge", labelpad=0.5)
ax.set_ylabel("Rain record", labelpad=0)
head(ax, "b", f"{len(a):,} pairs", x=-0.27)
ax = fig.add_axes([0.762, Y0, 0.232, 0.275])
C = D["f6_corr"].astype(float)
NM = ["Detector, K = 3", "Detector, K = 0", "LightGBM, K = 3", "Majority", "FlyingSquid", "Snorkel"]
for q, (s, x) in enumerate(zip(NM, C)):
    c = RED if q < 2 else SLATE
    ax.add_patch(mp.Rectangle((0, q - 0.42), x, 0.84, fc=mix(c, 0.76), ec="none", zorder=2))
    ax.plot([x, x], [q - 0.42, q + 0.42], color=c if q < 2 else NAVY, lw=1.7, zorder=3)
    ax.text(0.018, q, s, fontsize=K, va="center", zorder=6)
ax.axvline(C[6], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=5)
ax.set_xlim(0, 1)
ax.set_ylim(5.5, -0.5)
ax.set_yticks([])
ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
ax.set_xlabel("Correlation", labelpad=1)
ax.spines["left"].set_visible(False)
head(ax, "c", "Agreement")
save(fig, "figS1_sayings")
