"""Share of human essays flagged by thresholds carried over from RAID development."""
from style import *

d = table("falcon_negative").query("task=='R2'").set_index(["method", "policy", "cohort"])
fig = canvas(COLUMN, 170)
ax = axes(fig, 62, 29, 152, 124)
rows = [("TOEFL", "F1", "TOEFL,\nmax F1"), ("TOEFL", "DEV05", "TOEFL,\n5% cap"), ("Hewlett", "F1", "US school,\nmax F1"), ("Hewlett", "DEV05", "US school,\n5% cap")]
hs = []
for m, lab, c, mk, f, off in [("r0", "NTS", ORANGE, "s", "white", .18), ("crc", "MoTaR", BLUE, "o", BLUE, -.18)]:
    for i, (co, pol, _) in enumerate(rows):
        r = d.loc[(m, pol, co)]; y = 3 - i + off
        ax.plot([100 * r.low, 100 * r.high], [y, y], color=c, lw=1.4, solid_capstyle="butt")
        h, = ax.plot(100 * r.fpr, y, color=c, marker=mk, ms=5.2, mfc=f, mew=1.2, ls="")
    hs.append((h, lab))
# The spine stands clear of zero, so points at exactly 0% stay visible.
ax.set(xlim=(-6, 72), ylim=(-.5, 3.5), xticks=[0, 20, 40, 60], yticks=[3, 2, 1, 0])
ax.set_yticklabels([r[2] for r in rows], linespacing=.95); ax.tick_params(axis="y", length=0, pad=4)
ax.set_xlabel("Human essays flagged (%)")
legend(fig, ax, [h for h, _ in hs], [l for _, l in hs], 2, handlelength=1.0)
save(fig, "fig_false_alarm")
