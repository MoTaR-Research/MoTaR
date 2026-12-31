"""Two thresholds evaluated on the same essays. Counts are paired with rates."""
from results_style import *

d = table("falcon_negative").query("task=='R2'").set_index(["method", "policy", "cohort"])
fig = canvas(COLUMN, 153)
styles = [("crc", "MoTaR", RED, "o", "-"), ("r0", "NTS", "#32aac9", "s", TRACE_DASH)]
for j, (co, lab) in enumerate([("TOEFL", "(a) TOEFL"), ("Hewlett", "(b) US school")]):
    left, width = 31 + 94*j, 90.
    ax = axes(fig, left, 56, width, 80)
    frame(ax, box=True, lw=.55)
    names = ["Max F1", "5% cap"]
    for k, (m, _, c, marker, ls) in enumerate(styles):
        v = d.loc[[(m, u, co) for u in ("F1", "DEV05")]]
        np.testing.assert_allclose(v.fpr, v.fp / v.n, rtol=0, atol=1.e-12)
        y, low, high = v[["fpr", "low", "high"]].to_numpy().T * 100
        assert (low > -1e-12).all() and (high < 71).all()
        # Slight horizontal offset keeps coincident zero intervals separate.
        x = np.array([0, 1]) + (k - .5) * .192
        ax.errorbar(x, y, yerr=np.maximum([y - low, high - y], 0), lw=1.06,
                    linestyle=ls, color=c, marker=marker, mfc=c if not k else "white",
                    mec=c, mew=1, ms=4.25, capsize=2, capthick=.8, elinewidth=.85, zorder=2+k)
        for h, z in enumerate(v.itertuples()):
            xpos = left + (h + .5) * width / 2
            put(fig, xpos+2, 33.5-11.7*k, f"{int(z.fp)}/{int(z.n)}")
            fig.add_artist(Line2D([(xpos-15.5)/fig.W], [(33.5-11.7*k)/fig.H],
                                 transform=fig.transFigure, marker=marker, ms=4, ls="",
                                 mfc=c if not k else "white", mec=c, mew=.9))
    ax.set(xlim=(-.5, 1.5), ylim=(-4.4, 71), xticks=[0, 1], yticks=[0, 20, 40, 60])
    ax.set_xticklabels(names)
    if not j:
        ax.set_ylabel("False positives (%)", labelpad=1.4)
    else:
        ax.tick_params(labelleft=False)
    letter(fig, ax, lab, y=1.4)
key(fig, [Line2D([], [], lw=1.12, color=c, ls=ls, marker=mk, ms=4, mfc=c if i==0 else "white")
          for i, (m, _, c, mk, ls) in enumerate(styles)],
    [s[1] for s in styles], 0, fig.W, 140, spacing=2)
save(fig, "fig_false_alarm")
