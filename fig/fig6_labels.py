"""Figure 6: worth of hindsight labels, contribution of the parts, and other sources of labels."""

from kit import *

D = DATA
r = np.random.default_rng(0)
H = 2.26
fig = plt.figure(figsize=(WID, H))
Y0, HH = 0.165, 0.740


def band(ax, x, a, c):
    lo, hi = np.nanpercentile([np.nanmean(a[i], 0) for i in resample(r, 1000)], [2.5, 97.5], axis=0)
    ax.fill_between(x, lo, hi, color=c, alpha=0.13, lw=0, zorder=1)


ax = fig.add_axes([0.058, Y0, 0.280, HH])
N, M = D["f5_days"], D["f5_alone"].astype(float)
x = np.arange(len(N))
m = np.nanmean(M, 0)
K1 = dict(color=RED, ls=(0, (3, 1.3)), marker="s", ms=3.4, mec="white", mew=0.6, lw=1.2)
K0 = dict(color=RED, ls=DOT, marker="^", ms=4.2, mec="white", mew=0.6, lw=1.2)
band(ax, x, M[:, 0], NAVY)
band(ax, x, M[:, 3], RED)
ax.plot(x, m[1], zorder=3, **K0)
ax.plot(x, m[2], zorder=3, **K1)
ax.plot(x, m[0], zorder=5, **OWN)
ax.plot(x, m[3], zorder=4, **OURS)
d = float(np.interp(m[3, -1], m[0], x))
ax.plot([d, len(N) - 1], [m[3, -1]] * 2, color=INK, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
ax.plot([d, d], [60, m[3, -1]], color=INK, lw=0.8, ls=(0, (2, 1.5)), zorder=2)
ax.plot(d, m[3, -1], "o", ms=8.5, mfc="none", mec=INK, mew=1.0, zorder=6)
print("worth", round(float(np.exp(np.interp(d, x, np.log(N))))), "days")
ax.set_xticks(x, N)
ax.set_xlim(-0.2, len(N) - 0.8)
ax.set_ylim(64.2, 87.4)
ax.set_yticks([65, 70, 75, 80])
label(ax, d + 0.1, 65.2, f"{np.exp(np.interp(d, x, np.log(N))):.0f} days", INK, w="normal")
ax.set_xlabel("Days of labels, station alone")
ax.set_ylabel("AUROC (%)", labelpad=1)
head(ax, "a", "Worth of hindsight labels")
L = lambda s, t: Line2D([], [], label=t, **s)
ax.legend(
    handles=[
        L(OWN, "local rain record"),
        L(OURS, "hindsight, K = 3"),
        L(K1, "hindsight, K = 1"),
        L(K0, "hindsight, K = 0"),
    ],
    loc="upper left",
    bbox_to_anchor=(0.02, 1.0),
)
C = D["f7_change2"].astype(float)
n = len(C)
W1, W2, X0 = 0.054, 0.102, 0.533
c0, c1 = (-9.0, -5.0), (-1.25, 0.30)
for k, (x0, w, lim) in enumerate(((X0, W1, c0), (X0 + W1 + 0.010, W2, c1))):
    ax = fig.add_axes([x0, Y0, w, HH])
    ax.set_xlim(*lim)
    ax.set_ylim(n - 0.45, -0.55)
    for q, (m, lo, hi) in enumerate(C):
        if (m < c0[1]) == (k == 0):
            interval(ax, m, lo, hi, q, RED, h=0.17)
        if k == 1:
            ax.imshow(
                np.linspace(1, 0, 60)[None],
                extent=[max(m, lim[0]), 0, q - 0.32, q + 0.32],
                cmap=LSC.from_list("a", [mix(RED, 0.92), mix(RED, 0.52)]),
                aspect="auto",
                zorder=1,
            )
        elif m < c0[1]:
            ax.add_patch(
                mp.Rectangle((m, q - 0.32), lim[1] - m, 0.64, fc=mix(RED, 0.52), ec="none", zorder=1)
            )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    kw = dict(transform=ax.transAxes, color=INK, clip_on=False, lw=0.8)
    s_ = 0.013
    if k == 0:
        ax.set_yticks(range(n), [str(z) for z in D["f7_parts2"]])
        ax.set_xticks([-8, -6], ["−8", "−6"])
        head(ax, "b", "One part removed", x=-2.85)
        ax.plot([1 - 0.06, 1 + 0.06], [-0.03, 0.03], **kw)
    else:
        ax.set_yticks([])
        ax.axvline(0, color=INK, lw=0.8, zorder=2)
        ax.set_xticks([-1, -0.5, 0], ["−1", "−0.5", "0"])
        ax.set_xlabel("Change in AUROC (points)", x=0.22)
        ax.plot([-0.025, 0.025], [-0.03, 0.03], **kw)

ax = fig.add_axes([0.846, Y0, 0.144, HH])
S = D["f5_source"].astype(float)
nm = [str(q) for q in D["f5_source_names"]]
n = len(nm)
col = [SLATE, PINE, RED, NAVY, PLUM, PLUM]
[ax.plot([q, q], [-0.5, n - 0.45], color="#E6E2D8", lw=0.6, zorder=0) for q in (72, 76, 80)]
for q, v in enumerate(S):
    m = v.mean()
    lo_, hi_ = boot(v, r)
    interval(ax, m, lo_, hi_, q, col[q], h=0.24)
    ax.text(
        hi_ + 0.35 if m < 76 else lo_ - 0.35,
        q,
        f"{m:.1f}",
        fontsize=K,
        ha="left" if m < 76 else "right",
        va="center",
        color=dark(col[q], 0.25),
    )
ax.axvline(D["f5_record"], color=NAVY, lw=1.1, ls=DASH, zorder=2)
ax.text(
    float(D["f5_record"]) - 0.25, -0.86, "local rain record", fontsize=K, color=NAVY, ha="right", va="center"
)
ax.set_yticks(range(n), nm, linespacing=0.95)
ax.set_ylim(n - 0.5, -1.12)
ax.set_xlim(71.2, 82.6)
ax.set_xticks([72, 76, 80])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Mean AUROC (%)")
head(ax, "c", "Source of the labels", x=-0.76)
save(fig, "fig6_labels")
