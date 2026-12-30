"""Figure 4: comparison of the methods for the 190 test stations."""

from kit import *

D = DATA
r = np.random.default_rng(0)
H = 2.46
fig = plt.figure(figsize=(WID, H))
Y0, HH = 0.142, 0.772
SH = {
    "ours K=3": "Ours, K = 3",
    "ours K=0": "Ours, K = 0",
    "Zambretti": "Zambretti (1915)",
    "Sayings, majority": "Sayings, majority",
    "Future-guided learning": "Future-guided learn.",
    "Chronos-Bolt + detect": "Chronos-Bolt + detect",
    "Forecast + detect": "Forecast + detect",
    "Dawid-Skene": "Dawid-Skene",
}
nm, S = [str(x) for x in D["f3_methods"]], D["f3_scores"].astype(float)
keep = [
    i
    for i, x in enumerate(nm)
    if x
    not in (
        "Zambretti",
        "Sayings, majority",
        "Dawid-Skene",
        "Snorkel",
        "FlyingSquid",
        "Relative humidity",
    )
]
nm, S = [nm[i] for i in keep], S[keep]
o = np.argsort(-S.mean(1))
n = len(o)
g = np.linspace(42, 97, 331)
ax = fig.add_axes([0.186, Y0, 0.292, HH])
for q, i in enumerate(o):
    v, c = S[i], RED if nm[i].startswith("ours") else SLATE
    d = np.exp(-0.5 * ((g[:, None] - v[None]) / 1.5) ** 2).sum(1)
    d /= d.max()
    ax.imshow(
        d[None],
        extent=[g[0], g[-1], q - 0.40, q + 0.40],
        cmap=LSC.from_list("d", ["#FFFFFF", mix(c, 0.74), mix(c, 0.40)]),
        vmin=0,
        vmax=1,
        aspect="auto",
        zorder=1,
    )
    interval(ax, v.mean(), *boot(v, r), q, c if c == RED else NAVY)
ax.set_yticks(range(n), [SH.get(nm[i], nm[i]) for i in o], va="center")
[t.set_color(dark(RED)) for t, i in zip(ax.get_yticklabels(), o) if nm[i].startswith("ours")]
ax.tick_params(axis="y", length=0, pad=2)
ax.set_ylim(n - 0.4, -0.6)
ax.set_xlim(46, 94)
ax.set_xticks([50, 60, 70, 80, 90])
ax.set_xlabel("AUROC of a station (%)", labelpad=1.5)
[ax.axvline(x, color="white", lw=0.7, zorder=2) for x in (50, 60, 70, 80, 90)]
ax.axvline(S[0].mean(), color=RED, lw=0.8, ls=(0, (3, 2)), zorder=2.5)
ax.spines["left"].set_visible(False)
head(ax, "a", "All methods, three gauge stations", x=-0.62)
ax = fig.add_axes([0.546, Y0, 0.262, HH])
Ks, C = list(D["f3_K"]), dict(zip([str(x) for x in D["f3_curve_names"]], D["f3_curves"].astype(float)))
x = np.arange(len(Ks))
z0 = S[1].mean()


def curve(m, lab=None, **k):
    y = C[m]
    f = np.isfinite(y)
    ax.plot(x[f], y[f], label=lab, **k)


curve(
    "Forecast + detect",
    "forecast + detect",
    color=GOLD,
    marker="s",
    ms=3.8,
    ls=(0, (5, 1.5)),
    lw=1.3,
    mec="white",
    mew=0.6,
)
curve(
    "Self-training",
    "self-training",
    color=PINE,
    marker="^",
    ms=4.4,
    ls=(0, (3, 1.4)),
    lw=1.3,
    mec="white",
    mew=0.6,
)
curve(
    "Future-guided learning",
    "future-guided",
    color=PLUM,
    marker="v",
    ms=4.4,
    ls=(0, (4, 1.2, 1, 1.2)),
    lw=1.3,
    mec="white",
    mew=0.6,
)
curve("GRU", "GRU", color=STONE, marker="P", ms=4.6, ls=(0, (2, 1)), lw=1.3, mec="white", mew=0.6)
curve("LightGBM", "LightGBM", **LGBM)
curve("local rain record", zorder=5, **OWN)
curve("full", zorder=6, **OURS)
ax.axhline(z0, color=RED, lw=0.9, ls=(0, (1.2, 1.4)), zorder=2)
label(ax, 0, z0 + 0.12, "ours, no gauge", dark(RED), va="bottom", w="normal")
label(ax, 0, C["local rain record"][0] + 0.72, "local rain record", NAVY, va="bottom")
label(ax, 0, C["full"][0] + 0.55, "ours", dark(RED), va="bottom")
ax.set_xticks(x, Ks)
ax.set_xlim(-0.3, 6.3)
ax.set_ylim(66.2, 83.6)
ax.set_yticks([68, 72, 76, 80])
ax.set_xlabel("Gauge stations, K", labelpad=1.5)
ax.set_ylabel("Mean AUROC (%)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
head(ax, "b", "Number of gauge stations")
ax = fig.add_axes([0.832, Y0, 0.157, HH])
d = S[0] - S[nm.index("Forecast + detect")]
d = d[np.argsort(d)]
m = len(d)
ax.barh(np.arange(m), d, height=1.0, color=[mix(RED, 0.32) if q > 0 else NAVY for q in d], lw=0)
ax.axvline(0, color=INK, lw=0.8)
ax.set_ylim(-0.5, m - 0.5)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlim(min(-0.9, d.min()), 15)
ax.set_xticks([0, 5, 10, 15])
ax.set_xlabel("Gain (points)", labelpad=1.5)
head(ax, "c", "By station")
ax.text(
    0.97,
    0.05,
    f"{(d > 0).sum()} of {m}\nabove zero",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=K,
    linespacing=1.15,
)
save(fig, "fig4_compare")
