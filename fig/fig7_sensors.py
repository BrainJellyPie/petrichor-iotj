"""Figure 7: other conditions, faulty sensors, and an independent network."""

from kit import *

D = DATA
H = 2.30
fig = plt.figure(figsize=(WID, H))
Y0, HH = 0.155, 0.750
mk = lambda s: Line2D([], [], **{**s, "ls": "none", "ms": 5})
ALT = dict(color=GOLD, ls="none", marker="s", ms=4.6, mec="white", mew=0.6)


def rows(pos, nm, L1, L2, L3, L4, lim, tk):
    ax = fig.add_axes(pos)
    y = np.arange(len(nm))
    for q in y:
        ax.imshow(
            np.linspace(0, 1, 60)[None],
            extent=[L2[q], L3[q], q - 0.13, q + 0.13],
            cmap=LSC.from_list("g", [mix(GOLD, 0.55), mix(RED, 0.45)]),
            aspect="auto",
            zorder=1,
        )
    [ax.plot([q, q], [-0.5, len(nm) - 0.45], color="#E6E2D8", lw=0.6, zorder=0) for q in tk]
    ax.plot(L1, y, zorder=3, **{**LGBM, "ls": "none", "ms": 4.6})
    ax.plot(L2, y, zorder=3, **ALT)
    ax.plot(L3, y, zorder=5, **{**OURS, "ls": "none", "ms": 5.4})
    ax.plot(L4, y, zorder=4, **{**OWN, "ls": "none", "ms": 4.6})
    ax.set_yticks(y, nm)
    ax.set_ylim(len(nm) - 0.45, -0.55)
    ax.set_xlim(*lim)
    ax.set_xticks(tk)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("AUROC (%)")
    return ax


a = D["f6_cond"].astype(float)
ax = rows(
    [0.146, Y0, 0.200, HH - 0.075],
    [str(q) for q in D["f6_cond_names"]],
    *a,
    (63.6, 86.4),
    [65, 70, 75, 80, 85]
)
head(ax, "a", "Other conditions", x=-0.70, pad=3 + 0.075 * H * 72)
fig.legend(
    handles=[mk(LGBM), mk(ALT), mk(OURS), mk(OWN)],
    labels=["LightGBM", "best alternative", "ours", "local rain record"],
    loc="lower center",
    bbox_to_anchor=(0.37, Y0 + HH - 0.068),
    ncols=4,
    handletextpad=0.1,
    columnspacing=1.2,
    handlelength=1.2,
)
b = D["f6_fault"].astype(float)
ax = rows(
    [0.478, Y0, 0.206, HH - 0.075], [str(q) for q in D["f6_fault_names"]], *b, (66.4, 83.4), [70, 75, 80]
)
head(ax, "b", "Faulty sensors", x=-0.57, pad=3 + 0.075 * H * 72)
ax = fig.add_axes([0.762, Y0, 0.230, HH])
C = D["f6_crn"].astype(float)
x = np.arange(C.shape[1])
A_ = dict(color=GOLD, marker="s", ms=3.8, ls=(0, (5, 1.5)), lw=1.3, mec="white", mew=0.6)
ax.plot(x, C[0], **LGBM)
ax.plot(x, C[1], **A_)
ax.plot(x, C[3], **OWN)
ax.plot(x, C[2], **OURS)
ax.set_xticks(x, [str(q) for q in D["f6_crn_K"]])
ax.set_xlim(-0.3, len(x) - 0.7)
ax.set_xlabel("Gauge stations, K")
ax.set_ylabel("Mean AUROC (%)", labelpad=1.5)
lo = np.nanmin(C)
ax.set_ylim(59.4, 78.6)
ax.set_yticks([60, 65, 70, 75])
label(ax, -0.2, 77.6, "local rain record", NAVY, va="center")
label(ax, 1.08, 70.9, "ours", dark(RED), va="center")
label(ax, -0.2, 69.0, "best\nalternative", dark(GOLD, 0.35), va="center", linespacing=1.05)
label(ax, 1.15, C[0][1] - 0.1, "LightGBM", dark(SLATE), va="center")
head(ax, "c", "Independent network")
save(fig, "fig7_sensors")
