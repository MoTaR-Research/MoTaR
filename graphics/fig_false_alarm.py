"""Human essays flagged by thresholds carried over from RAID development, with counts and Wilson intervals."""
from style import *

d = table("falcon_negative").query("task=='R2'").set_index(["method", "policy", "cohort"])
fig = canvas(COLUMN, 156)
ax = axes(fig, 46, 29, 124, 112)
rows = [("TOEFL", "F1", 6.1), ("TOEFL", "DEV05", 4.5), ("Hewlett", "F1", 1.9), ("Hewlett", "DEV05", .3)]
hs = []
for m, lab, c, mk, f, off in [("r0", "NTS", ORANGE, "s", "white", .4), ("crc", "MoTaR", BLUE, "o", BLUE, -.4)]:
    for co, pol, y in rows:
        r = d.loc[(m, pol, co)]
        assert abs(r.fpr - r.fp / r.n) < 1e-12
        ax.plot([100 * r.low, 100 * r.high], [y + off] * 2, color=c, lw=1.5, solid_capstyle="butt")
        h, = ax.plot(100 * r.fpr, y + off, color=c, marker=mk, ms=5.2, mfc=f, mew=1.2, ls="")
        ax.text(93, y + off, f"{int(r.fp)}/{int(r.n)}", ha="right", va="center")
    hs.append((h, lab))
ax.set(xlim=(-3, 72), ylim=(-.6, 8), xticks=[0, 20, 40, 60], yticks=[y for *_, y in rows])
ax.set_yticklabels(["Max F1", "5% cap"] * 2); ax.tick_params(axis="y", length=0, pad=5)
ax.text(1.6, 7.42, "TOEFL essays", ha="left", va="center"); ax.text(1.6, 3.22, "US school essays", ha="left", va="center")
ax.spines["left"].set_visible(False); ax.axvline(0, color=INK, lw=.8, zorder=0)
ax.set_xlabel("Human essays flagged (%)")
legend(fig, ax, [h for h, _ in hs], [l for _, l in hs], 2, handlelength=1.0, gap=2)
save(fig, "fig_false_alarm")
