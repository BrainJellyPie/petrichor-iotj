"""Figure 8: use with a global weather model and economic value."""

from kit import *

D = DATA
r = np.random.default_rng(0)
H = 2.18
fig = plt.figure(figsize=(WID, H))
Y0, HH = 0.165, 0.745
d = D["f7_age"].astype(float)
G = D["f7_age_scores"].astype(float)
m = G.mean(2)  # [age, (model, model + ours, ours, LightGBM, Forecast + detect), station]
ax = fig.add_axes([0.058, Y0, 0.330, HH])
MOD = dict(color=NAVY, ls=DASH, marker="o", ms=4.0, mfc="white", mec=NAVY, mew=1.0, lw=1.3)
BOTH = dict(color=PLUM, ls="-", marker="D", ms=4.0, mec="white", mew=0.6, lw=1.7)
ax.fill_between(d, m[:, 0], m[:, 1], color=mix(PLUM, 0.82), lw=0, zorder=1)
ax.axhline(m[:, 4].mean(), color=GOLD, lw=1.2, ls=(0, (5, 1.5)), zorder=2)
ax.axhline(m[:, 2].mean(), color=RED, lw=1.9, zorder=3)
ax.plot(d, m[:, 0], zorder=4, **MOD)
ax.plot(d, m[:, 1], zorder=5, **BOTH)
o = m[:, 2].mean()
xc = float(np.interp(-o, -m[:, 0], d))
ax.plot(xc, o, "o", ms=8.5, mfc="none", mec=INK, mew=1.0, zorder=6)
ax.plot([xc, xc], [60, o], color=INK, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
label(ax, xc - 0.1, 67.6, f"{xc:.1f} days", INK, w="normal", ha="right")
print("crossing", round(xc, 2))
label(ax, 7.1, m[-1, 1] + 0.7, "both", dark(PLUM), ha="right", va="bottom")
label(ax, 0.1, o - 0.45, "our warning", dark(RED), va="top")
label(ax, 0.1, m[:, 4].mean() - 0.45, "best alternative", dark(GOLD, 0.35), va="top")
label(ax, 3.95, 71.4, "weather\nmodel", NAVY, ha="left", va="center", linespacing=1.1)
ax.set_xlim(-0.25, 7.3)
ax.set_ylim(66.6, 90.4)
ax.set_xticks([0, 1, 2, 3, 5, 7])
ax.set_yticks([70, 75, 80, 85, 90])
ax.set_xlabel("Days since the last forecast was received")
ax.set_ylabel("Mean AUROC (%)", labelpad=1)
head(ax, "a", "When the connection is lost")
ax = fig.add_axes([0.470, Y0, 0.245, HH])
g = np.linspace(-6, 32, 381)
for q in range(len(d)):
    v = G[q, 1] - G[q, 0]
    k = np.exp(-0.5 * ((g[:, None] - v[None]) / 0.7) ** 2).sum(1)
    k /= k.max()
    ax.imshow(
        k[None],
        extent=[g[0], g[-1], q - 0.36, q + 0.36],
        cmap=LSC.from_list("d", ["#FFFFFF", mix(PLUM, 0.74), mix(PLUM, 0.40)]),
        vmin=0,
        vmax=1,
        aspect="auto",
        zorder=1,
    )
    interval(ax, v.mean(), *boot(v, r), q, PLUM, h=0.2)
    ax.text(29.6, q, f"{int((v > 0).sum())}", fontsize=K, ha="right", va="center", zorder=6)
ax.text(29.6, -0.62, "improved", fontsize=K, ha="right", va="bottom")
ax.axvline(0, color=INK, lw=0.8, zorder=2)
ax.set_yticks(range(len(d)), [f"{int(q)}" for q in d])
ax.set_ylim(len(d) - 0.5, -1.15)
ax.set_xlim(-4, 30)
ax.set_xticks([0, 10, 20])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_ylabel("Days since last forecast", labelpad=2)
ax.set_xlabel("Gain over the model (points)")
head(ax, "b", "Gain at 190 stations", x=-0.10)
ax = fig.add_axes([0.800, Y0, 0.190, HH])
al, V = D["f7_ratio"].astype(float), D["f7_value"].astype(float)
grad_fill(ax, al, 0, np.maximum(V[1], 0), RED, 0.02, 0.26, 20, z=2)
ax.axhline(0, color=INK, lw=0.7, zorder=3)
ax.plot(al, V[0], color=NAVY, ls=DASH, lw=1.3, zorder=4)
ax.plot(al, V[1], color=RED, lw=1.9, zorder=5)
ax.plot(al, V[2], color=GOLD, ls=(0, (5, 1.5)), lw=1.4, zorder=4)
ax.set_ylim(-3, 56)
ax.set_yticks([0, 10, 20, 30, 40, 50])
ax.set_xlim(al[0], al[-1])
ax.set_xticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"])
ax.set_xlabel("Cost / loss")
ax.set_ylabel("Value (%)", labelpad=0)
hh = lambda **k: Line2D([], [], **k)
ax.legend(
    handles=[
        hh(color=NAVY, ls=DASH, lw=1.3, label="local rain record"),
        hh(color=RED, lw=1.9, label="ours"),
        hh(color=GOLD, ls=(0, (5, 1.5)), lw=1.4, label="best alternative"),
    ],
    loc="upper right",
    bbox_to_anchor=(1.03, 1.0),
    handlelength=1.8,
)
head(ax, "c", "Value to users", x=-0.08)
save(fig, "fig8_service")
