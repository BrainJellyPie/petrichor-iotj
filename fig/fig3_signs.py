"""Figure 3: signs before rain and a trace after rain."""

from kit import *

D = DATA
H = 1.22
fig = plt.figure(figsize=(WID, H))
Z = D["f3_signs"].astype(float)
lo, la = D["f3_lon"], D["f3_lat"]
x, y = ee(lo, la)
m = 30
for q, name in enumerate(("Before: falling pressure", "Before: west wind", "After: damp air")):
    ax = fig.add_axes([0.004 + 0.3065 * q, 0.012, 0.298, 0.836])
    world(ax, lat=(-56, 74))
    ax.set_anchor("N")
    z = Z[q]
    f = np.isfinite(z)
    w = np.where(f)[0][np.argsort(np.abs(z[f]))]
    for sgn, mk, s in ((1, "o", 15), (-1, "s", 12)):
        u = w[(z[w] >= 0) if sgn > 0 else (z[w] < 0)]
        s_ = ax.scatter(
            x[u],
            y[u],
            c=z[u],
            cmap=DIV,
            vmin=-m,
            vmax=m,
            s=s,
            marker=mk,
            lw=0.35,
            ec=mix(INK, 0.35),
            zorder=4,
        )
    head(ax, "abc"[q], name, pad=2)
cb = fig.add_axes([0.927, 0.085, 0.0095, 0.70])
c = fig.colorbar(s_, cax=cb, extend="both", extendfrac=0.06)
c.outline.set_visible(False)
c.set_ticks([-30, -15, 0, 15, 30], labels=["−30", "−15", "0", "+15", "+30"])
cb.tick_params(length=0, pad=1.5)
fig.text(0.996, 0.93, "Points", fontsize=K, ha="right", va="center")
save(fig, "fig3_signs")
