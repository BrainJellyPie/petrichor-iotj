"""Figure S-2: warnings and accompanying signs for two test stations."""

from kit import *

D = DATA
H = 2.14
fig = plt.figure(figsize=(WID, H))
LB = [str(s) for s in D["f8_labels"]]
n = len(LB)
YT, HT, YB, HB = 0.482, 0.420, 0.172, 0.286
for q, (title, day) in enumerate(
    (("Volkel, Netherlands", "28 June 2023"), ("Bhubaneswar, India", "8 March 2023"))
):
    x0, w = 0.199 + 0.4075 * q, 0.392
    ax = fig.add_axes([x0, YT, w, HT])
    im = ax.imshow(
        D["f8_argue"][q],
        aspect="auto",
        cmap=DIV,
        vmin=-45,
        vmax=45,
        extent=[0, 16, n - 0.5, -0.5],
        interpolation="nearest",
    )
    ax.set_yticks(range(n), LB if q == 0 else [""] * n, va="center")
    ax.tick_params(axis="both", length=0)
    ax.set_xticks([])
    [z.set_visible(False) for z in ax.spines.values()]
    [ax.axhline(k - 0.5, color="white", lw=1.2) for k in range(1, n)]
    head(ax, "ab"[q], title, pad=2.5)
    a = fig.add_axes([x0, YB, w, HB])
    p = D["f8_warning"][q].astype(float)
    x = np.arange(len(p)) / 8
    grad_fill(a, x, 0, p, RED, 0.03, 0.40, 26, z=2)
    a.plot(x, p, color=RED, lw=1.4, zorder=4)
    [
        a.add_patch(mp.Rectangle((h / 24, -0.155), 1 / 24 + 0.004, 0.115, fc=NAVY, ec="none", zorder=5))
        for h in np.where(D["f8_wet"][q] > 0)[0]
    ]
    e = np.diff(np.r_[0, np.nan_to_num(D["f8_rain12"][q]), 0])
    [
        a.axvspan(u / 8, v / 8, color="#DCE4EA", lw=0, zorder=0)
        for u, v in zip(np.where(e == 1)[0], np.where(e == -1)[0])
    ]
    a.set_xlim(0, 16)
    a.set_ylim(-0.17, 1)
    a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if q == 0 else [""] * 3)
    a.set_xticks(range(0, 17, 2), [str(z) if z < 16 or q else "" for z in range(0, 17, 2)])
    a.set_xlabel(f"Days from {day}", labelpad=1.0)
    q or a.set_ylabel("Warning", labelpad=1)
    if q:
        a.get_xticklabels()[-1].set_ha("right")
cb = fig.add_axes([0.012, 0.327, 0.108, 0.042])
c = fig.colorbar(im, cax=cb, orientation="horizontal", extend="both", extendfrac=0.04)
c.outline.set_visible(False)
c.set_ticks([-45, 0, 45], labels=["−45", "0", "+45"])
cb.tick_params(length=0, pad=1.2)
fig.text(0.012, 0.381, "dry", fontsize=K, va="bottom")
fig.text(0.120, 0.381, "rain", fontsize=K, va="bottom", ha="right")
lg = fig.add_axes([0.012, 0.028, 0.115, 0.185])
lg.set_xlim(0, 10)
lg.set_ylim(0, 2)
lg.axis("off")
lg.add_patch(mp.Rectangle((0, 1.12), 1.5, 0.72, fc="#DCE4EA", ec="none"))
lg.text(2.1, 1.48, "rain in 12 h", fontsize=K, va="center")
lg.add_patch(mp.Rectangle((0, 0.20), 1.5, 0.46, fc=NAVY, ec="none"))
lg.text(2.1, 0.43, "hour with rain", fontsize=K, va="center")
save(fig, "figS2_reasons")
