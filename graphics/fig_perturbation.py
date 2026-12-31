"""RAID conditions. Within-condition changes against the leading comparison detector."""

from comparisons import *

d = table("condition_comparison")
attacks = [
    ("none", "None"),
    ("zero_width_space", "Zero-width"),
    ("homoglyph", "Homoglyph"),
    ("whitespace", "Whitespace"),
    ("insert_paragraphs", "Paragraphs"),
    ("perplexity_misspelling", "Misspelling"),
    ("number", "Number"),
    ("alternative_spelling", "Spelling"),
    ("article_deletion", "Deletion"),
    ("upper_lower", "Case"),
    ("paraphrase", "Paraphrase"),
    ("synonym", "Synonym"),
]
panels = [
    ("attack", "(a) Perturbation", attacks),
    ("decoding", "(b) Decoding", [("greedy", "Greedy"), ("sampling", "Sampling")]),
    ("repetition_penalty", "(c) Penalty", [("no", "No"), ("yes", "Yes")]),
]
names = ["crc", "r0", "fast", "binoculars", "temp07", "irm"]
fig = canvas(TEXT, 157)
# The horizontal coordinate only separates methods within a categorical condition.
# Marker centres are at least 3.96 bp apart. The exact AUROC sets y for all dots.
pos=[(34.0,296.4),(338.3,53.2),(400.5,51.4)]
for j, (factor, caption, items) in enumerate(panels):
    x0,w=pos[j]
    ax=axes(fig,x0,51,w,62.5)
    frame(ax)
    cat,short=zip(*items)
    scores=grid(d[d.factor==factor],"group",list(cat),"auc")
    winner,gap=best_gap(scores)
    xs=np.arange(len(items))
    unit=w/len(items)
    dx=3.975/unit
    for i,(name,delta) in enumerate(zip(cat,gap)):
        a=scores.loc[name,names].to_numpy(float)
        low,high=a.min(),a.max()
        assert .35<low<=high<1
        ax.add_patch(Rectangle((i-2.5*dx,low),5*dx,high-low,fc="#e8eff4",ec="none",zorder=0))
        ax.plot([i,i],[low,high],color="#a2b1bc",lw=.69,zorder=1)
    ax.axhline(.50,color='#87929d',ls=(0,(2.35,1.55)),lw=.61,zorder=1)
    for i,m in enumerate(names):
        ms=[3.70,2.97,2.60,3.56,3.42,3.50][i]
        ax.plot(xs+(i-2.5)*dx,scores[m].to_numpy(),marker=MARK[m],mfc='white' if m in ['r0','fast'] else COL[m],
                mec=COL[m],ms=ms,mew=.76 if m in ['r0','fast']else .19,ls='',zorder=3)
    ax.set(ylim=(.35,1.045),yticks=[.4,.6,.8,1],xlim=(-.5,len(items)-.5))
    if not j:ax.set_ylabel("AUROC",labelpad=1.6)
    else:ax.spines['left'].set_visible(False);ax.tick_params(axis='y',labelleft=False,left=False)
    if j!=2:headers(ax,xs,short,34)
    else:
        ax.set_xticks(xs);ax.set_xticklabels(short);ax.tick_params(axis='x',length=0,pad=3.4)
    for i,(name,delta)in enumerate(zip(cat,gap)):
        x=x0+(i+.5)*unit
        rank=int((scores.loc[name]>scores.at[name,"crc"]).sum())+1
        if name=="synonym":assert rank==8 and winner.loc[name]=="fast"
        put(fig,x,120.8,f"{delta:.1f}".replace("-","−"),color=ALERT if delta<0 else BLUE,fontsize=10.0)
        fc=tile_level(ALERT,.115+.041*rank) if rank!=1 else "#dfebf5"
        fig.patches.append(Rectangle(((x-.482*unit)/fig.W,127.2/fig.H),.964*unit/fig.W,11.1/fig.H,
            transform=fig.transFigure,fc=fc,ec="none"))
        put(fig,x,132.72,str(rank))
    letter(fig,ax,caption,1.35)
put(fig,31,132.72,'Rank',ha='right')
put(fig,31,120.8,'Δ',ha='right')
key(fig,[Line2D([],[],color=COL[m],ls="",marker=MARK[m],ms=4.4,mfc='white' if m in ('r0','fast')else COL[m],mew=.86)
    for m in names],["MoTaR","NTS","Fast-DetectGPT","Binoculars","TempTest","IRM"],0,fig.W,143,
    spacing=1.48,length=1.06)
save(fig,"fig_perturbation")
