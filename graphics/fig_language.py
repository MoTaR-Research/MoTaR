"""HART news. Each hexagon is five AUROCs and their equal-language mean."""
from results_style import *

english = table("all").query("policy=='full' and domain=='news'").set_index(["method","task"])
foreign = table("languages").set_index(["method","calibration","split"])
reported = pd.read_csv(HERE.parent/"protocols"/"published_languages.csv").set_index(["detector","level","language"])
lang = ["en","fr","es","zh","ar"]
legend_order = ["crc","r0","fast","binoculars","irm"]
curves = {
    "crc": ("MoTaR", "#1f77b4", "-", "o", 3.45),
    "r0": ("NTS", "#7f52a5", (0,(4,1.5)), "v", 5.7),
    "fast": ("Fast-DetectGPT", "#ff7f0e", (0,(3,1.5)), "s", 4.4),
    "binoculars": ("Binoculars", "#2ca02c", (0,(4,1.6,1,1.6)), "^", 4.55),
    "irm": ("IRM", "#d62728", (0,(.85,1.4)), "D", 3.5)
}
def values(m, t):
    if m in ("crc","r0"):
        data = [english.loc[(m,t)].auc] + [foreign.loc[(m,t,"X_"+s)].auc for s in lang[1:]]
    else:
        data = [reported.loc[(curves[m][0],int(t[-1]),s)].auroc for s in lang]
    if len(data)!=5 or not np.all((np.asarray(data)>0)&(np.asarray(data)<1)):
        raise ValueError(m)
    # The pooled five-language score cannot be recovered from per-language ranks.
    # This explicitly labeled mean gives the same weight to each language.
    return np.r_[np.mean(data),data]

fig=canvas(TEXT, 145)
radius=41.8
theta=np.arange(6) * np.pi / 3
u,v=np.sin(theta),np.cos(theta)
hs = {}
for i,t in enumerate(("H3","H2","H1")):
    cx,cy=fig.W*(i+.5)/3, 74.3
    ax=axes(fig,cx-radius,cy-radius,2*radius,2*radius)
    ax.set(xlim=(-1,1), ylim=(-1,1), xticks=[],yticks=[])
    ax.set_axis_off()
    for k in range(1,6):
        x,y=k*np.r_[u,u[0]]/5,k*np.r_[v,v[0]]/5
        ax.plot(x,y,ls=(0,(1.35,1.15)),lw=.48,color="#888f94",clip_on=False,zorder=0)
    for name in ("irm","r0","fast","binoculars","crc"):
        lab,col,dash,mk,sz=curves[name]
        f=values(name,t); x,y=u*f,v*f
        line,=ax.plot(np.r_[x,x[0]],np.r_[y,y[0]],ls=dash,marker=mk,
                      color=col,mfc="white" if name in ("r0","fast") else col,
                      mew=.8 if name!="crc" else .35,mec=col if name!="crc" else "white",
                      ms=sz,lw=1.15 if name=="crc" else .94,markevery=list(range(6)))
        hs[name]=line
    for n,s in enumerate(("Mean","English","French","Spanish","Chinese","Arabic")):
        side=0 if n in (0,3) else (1 if n<3 else -1)
        gap=2.5 if side else 7.0
        put(fig,cx+u[n]*radius+side*gap, cy+v[n]*radius+(0 if side else np.sign(v[n])*gap),
            s,ha={0:"center",1:"left",-1:"right"}[side])
    put(fig,cx,cy,"0")
    put(fig,cx,6.7,f"({'abc'[i]}) Level {t[-1]}",
        bbox=dict(boxstyle="round,pad=.12",facecolor=[L3,L2,L1][i],edgecolor="none"))
key(fig,[hs[k]for k in legend_order],[curves[k][0] for k in legend_order],
    0,fig.W,132,spacing=1.4,length=2)
save(fig,"fig_language")
