"""Gaps from the strongest other row, identified separately in each domain and metric."""
from comparisons import *
df=main_rows()
raid=['news','books','wiki','abstracts','reddit','recipes','poetry','reviews']
hart=['arxiv','writing','news','essay']
fig=canvas(TEXT,132)
left=32; sep=9
unit=(fig.W-left-3*sep-3)/20
paints=[BLUE,STEEL]; below=[]
for j,(task,lab) in enumerate(zip(TASKS,LONG)):
    names=raid if not j else hart
    width=unit*len(names)
    x=np.arange(len(names))
    ax=axes(fig,left,48,width,68)
    frame(ax,edge='#687784');ax.spines['bottom'].set_visible(False)
    ax.axhline(0,color=INK,lw=.72,zorder=3)
    for k,metric in enumerate(['auc','f1']):
        mat=grid(df[df.task==task],'domain',names,metric)
        rivals,vals=best_gap(mat)
        xx=x+(k-.5)*.427
        ax.bar(xx,vals,width=.376,color=paints[k],edgecolor=BLUE if k else 'none',lw=.43,zorder=2)
        for a,b,riv in zip(xx,vals,rivals):
            if b>=0: continue
            below.append((task,metric,riv))
            ax.bar(a,b,width=.376,color=ALERT,lw=0,zorder=3)
            ax.annotate(NAM[riv],(a,b),xytext=(0,-2.0),textcoords='offset points',ha='center',va='top',color=ALERT)
    ax.set(ylim=(-7.6,9),xlim=(-.51,len(x)-.49),yticks=[-4,0,4,8])
    headers(ax,x,[dict(arxiv="arXiv",abstracts="Abstr.").get(m,m.capitalize())for m in names])
    if j:
        ax.spines['left'].set_visible(False);ax.tick_params(axis='y',labelleft=False,left=False)
    else:ax.set_ylabel('Gap (pp)',labelpad=1.8)
    letter(fig,ax,f"({'abcd'[j]}) {lab}",1.5)
    left+=width+sep
assert len(below)==3
key(fig,[Patch(fc=BLUE), Patch(fc=STEEL,ec=BLUE,lw=.45),Patch(fc=ALERT)],
    ["AUROC (left)","F1 (right)","Below best alternative"],0,fig.W,119,spacing=1.64,length=1.38)
save(fig,'fig_domains')
