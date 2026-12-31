"""Test operating points at fixed development thresholds, and human-only transfer.
FPR and recall have separate axes and aligned method lanes to display tied rates.
"""
from comparisons import *
from decimal import Decimal, ROUND_HALF_UP
D = table("operating_comparison").query("policy=='DEV05' and method in @KEYS")
assert len(D)==len(TASKS)*len(KEYS)
assert (20*D.dev_fp<=D.dev_n-D.dev_positive).all()
K=D.set_index(['task','method'])
assert K.index.is_unique
co = table('falcon_negative').query('task=="R2"').set_index(['policy','cohort','method'])
assert co.index.is_unique
# All leaders at the transferred development operating points, plus the NTS reference.
methods=["crc","r0","binoculars","temp07"]
assert set(D.loc[D.groupby('task').test_tp.idxmax()].method).issubset(methods)
fig=canvas(TEXT,176)
def mark(m):
    return dict(marker=MARK[m],mec=COL[m],mew=.88,ms=4.08 if m!='temp07' else 4.55,mfc='white' if m=='r0' else COL[m],ls='none',color=COL[m],zorder=4)
def bands(ax,rng,tick,txt):
    frame(ax,edge='#617080')
    ax.spines['left'].set_visible(False)
    ax.set(xlim=rng,xticks=tick,ylim=(3.5,-.5),yticks=range(4))
    ax.set_yticklabels(txt);ax.tick_params(axis='y',length=0,pad=3.5)
    for j in [0,2]:
        ax.axhspan(j-.5,j+.5,color='#edf2f7',lw=0,zorder=-4)
# Lanes map one-to-one between the two plots and follow the legend in reading order.
y=43; ht=113
fpr=axes(fig,32,y,88,ht)
tpr=axes(fig,132,y,96,ht)
bands(fpr,(3.5,6.5),[4,5,6],SHORT)
bands(tpr,(28,72),[30,40,50,60,70],['']*4)
fpr.axvline(5,color='#855641',lw=.83,ls=(0,(3,2)),zorder=1)
for j,task in enumerate(TASKS):
    for i,m in enumerate(methods):
        r=K.loc[task,m]
        f=100*r.test_fp/(r.test_n-r.test_positive);t=100*r.test_tp/r.test_positive
        assert 3.5 < f < 6.5 and 28<t<72
        v=j+(i-1.5)*.205
        fpr.plot([5,f],[v,v],lw=1.2,color=COL[m])
        fpr.plot(f,v,**mark(m))
        tpr.plot(t,v,**mark(m))
fpr.set_xlabel('Test FPR (%)',labelpad=1.95)
tpr.set_xlabel('Recall (%)',labelpad=1.95)
# Four disjoint rows. Only the cap rows show the 5 percent development reference.
err=axes(fig,295,y,119,ht)
bands(err,(-2.5,71.5),[0,20,40,60],['']*4)
order=[('TOEFL','F1'),('TOEFL','DEV05'),('Hewlett','F1'),('Hewlett','DEV05')]
for j,(group,policy) in enumerate(order):
    yc=y+ht-(j+.5)*ht/4
    denom='TOEFL' if group=='TOEFL' else 'US school'
    put(fig,288,yc+5.35,denom,ha='right')
    put(fig,288,yc-5.45,'Max F1' if policy=='F1' else '5% cap',ha='right',fontsize=10.0,color=MID)
    if policy=='DEV05':
        err.plot([5,5],[j-.48,j+.48],ls=(0,(3,2)),color='#855641',lw=.83)
    for i,m in enumerate(methods[:2]):
        a=co.loc[policy,group,m];v=j+(i-.5)*.401
        assert abs(a.fpr-a.fp/a.n)<1e-12
        assert -1e-8<=a.low<=a.fpr+1e-10<=a.high<.70
        err.plot([a.low*100,a.high*100],[v,v],color=COL[m],lw=1.06)
        err.plot([a.low*100,a.high*100],[v,v],marker='|',ms=4.0,mew=.87,color=COL[m],ls='none')
        err.plot(a.fpr*100,v,**mark(m))
        put(fig,434.2,y+ht-(v+.5)*ht/4,f'{int(a.fp)}/{int(a.n)}',color=COL[m])
err.set_xlabel('Essay FPR (%)',labelpad=1.95)
put(fig,117,7.5,'(a) Fixed development thresholds')
put(fig,351,7.5,'(b) Human essays at RAID thresholds')
h=[Line2D([],[],**mark(k))for k in methods]
h.append(Line2D([],[],lw=.85,color='#855641',ls=(0,(3,2))))
key(fig,h,[NAM[k]for k in methods]+['5% dev target'],4,fig.W-3,161,spacing=1.63,length=1.3)
save(fig,'fig_false_alarm')
