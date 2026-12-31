"""HART news. Threshold effects and AUROC differences for the same five measured scores."""
from comparisons import *
raw=table('transfer_scores')
methods=['crc','r0','eq7','fastsame','temp07']
assert set(raw.method)==set(methods)
assert raw.set_index(['task','language','method']).index.is_unique
assert (raw.n==2*raw.positive).all()
assert (raw[['tp','fp']].max(axis=1)<=raw.positive).all()
v=raw.set_index(['task','language','method'])
langs=['en','fr','es','zh','ar'];tag=['English','French','Spanish','Chinese','Arabic']
fig=canvas(TEXT,184)
bottom=39.5;h=126.5
for j,task in enumerate(TASKS[1:]):
    left=39.8+139.4*j;w=101
    ax=axes(fig,left,bottom,w,h)
    frame(ax,edge='#647480')
    ax.set(xlim=(-3,103),ylim=(4.5,-.5),yticks=range(5),xticks=[0,25,50,75,100])
    ax.set_yticklabels(tag if not j else ['']*5)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=3.65)
    ax.set_xlabel('Flagged (%)',labelpad=1.48)
    ax.axvline(50,ls=(0,(2,2)),color='#8a95a0',lw=.57,zorder=1)
    mat=raw[raw.task==task].pivot(index='language',columns='method',values='auc').loc[langs,methods]
    best,gap=best_gap(mat)
    for i,l in enumerate(langs):
        if not i%2:ax.axhspan(i-.5,i+.5,fc='#edf2f7',lw=0,zorder=0)
        for k,m in enumerate(methods):
            a=v.loc[task,l,m]
            f=100*a.fp/(a.n-a.positive);t=100*a.tp/a.positive
            y=i+(k-2)*.177
            c=COL[m]
            if f==t==100:
                ax.plot(t,y,marker='x',mew=1.0,color=c,ms=3.6,ls='none')
            else:
                # Displace only in the row direction for near-coincident rates.
                sep=.057 if abs(f-t)<4.4 else 0.
                ax.plot([f,t],[y+sep,y-sep],color=c,lw=.98,solid_capstyle='round')
                ax.plot(f,y+sep,marker='o',mfc='white',mec=c,mew=.79,ms=2.45 if sep else 3.17)
                ax.plot(t,y-sep,marker='o',mfc=c,mec=c,mew=.33,ms=2.62 if sep else 3.62)
        val=gap.loc[l]; x=left+w+15.8; yc=bottom+h-(i+.5)*h/5
        fig.patches.append(Rectangle(((x-12.6)/fig.W,(yc-10.7)/fig.H),25.2/fig.W,21.4/fig.H,
            transform=fig.transFigure,fc=tile_level(BLUE if val>=0 else ALERT,.065+.047*abs(val)),ec='none'))
        put(fig,x,yc,signs(val))
    put(fig,left+w+15.8,bottom-9.05,'Δ',color=MID)
    put(fig,left+63,6.35,f"({'abc'[j]}) HART L{task[-1]}")
key(fig,[Patch(fc=COL[k])for k in methods],['MoTaR','NTS','Joint','Fast (1)','TempTest'],0,280,171.0,length=1.0,spacing=.68)
key(fig,[Line2D([],[],ls='',color=INK,mec=INK,marker=mk,mfc=fc,ms=4.04)for mk,fc in [('o',INK),('o','white'),('x',INK)]],
    ['Recall','FPR','All positive'],280,453,171.0,length=.65,spacing=.86)
save(fig,'fig_language')
