"""Independent length bins above; the same texts truncated at three positions below."""
from comparisons import *
d=table('length_comparison')
p=table('capped_curves')
u=table('matched_length').query("condition=='same_long'")
bins=[1,128,256,511];caps=[64,128,256]
fig=canvas(TEXT,190)
left=40.5;gap=9.5
width=(fig.W-left-gap*3-3)/4
focus=['crc','meanstd','fastsame','temp07']
for j,task in enumerate(TASKS):
    x=left+j*(gap+width)
    block=d[d.task==task]
    values=block.groupby('low')
    assert (values.n.nunique()==1).all() and (values.high.nunique()==1).all()
    counts=values.n.first().loc[bins].values
    hi=values.high.first().loc[bins].values
    assert counts.sum()==(8000 if task=='H2' else 4000)
    g=grid(block,'low',bins,'auc')
    ax=axes(fig,x,128,width,45)
    frame(ax,box=True,edge='#8e9aa4')
    ax.axhline(.5,color='#909aa4',lw=.64,ls=(0,(2,1.4)))
    for k,row in enumerate(g.to_numpy()):
        other=row[:-1];ii=other.argmax()
        rest=np.delete(other,ii)
        xx=k-.271
        ax.plot([xx,xx],[rest.min(),rest.max()],lw=1.95,color='#A3B0BD',zorder=1,solid_capstyle='butt')
        ax.plot(xx,np.median(rest),marker="_",ls="",color='#606C78',ms=4.4,mew=.9)
        ax.plot(k,other[ii],marker="^",ms=4.6,mfc="white",mec="#444647",mew=.92,zorder=2)
        ax.plot(k+.253,row[-1],marker='o',ms=4.85,mfc=BLUE,mec='white',mew=.48,zorder=3)
        cx=x+(k+.5)*width/4
        if k in [1,2]:
            put(fig,cx,120.8,f"{bins[k]}–",fontsize=10)
            put(fig,cx,110.65,f"{hi[k]}",fontsize=10)
        else:
            put(fig,cx,115.7,f"<{bins[1]}" if k==0 else str(bins[-1]),fontsize=10)
        put(fig,cx,98.45,str(counts[k]),color=MID,fontsize=10)
    ax.set(xlim=(-.5,3.5),ylim=(.385,1.065),yticks=[.50,.75,1],xticks=[])
    if j: ax.tick_params(labelleft=False,left=False)
    else:
        ax.set_ylabel('AUROC',labelpad=1.35)
        put(fig,x-5,98.45,'n',ha='right',color=MID)
    b=axes(fig,x,28,width,47.5)
    frame(b,box=True,edge='#8e9aa4')
    q=p.query('task==@task')
    assert q.n.nunique()==1 and q.n.iat[0]==sum(counts[2:])
    # The three prefix lengths are categorical. The four lanes keep near ties visible.
    for k in [3,2,1,0]:
        m=focus[k];z=q[q.method==m].sort_values('positions')
        np.testing.assert_array_equal(z.positions,caps)
        if k<2:
            a=u.query('task==@task and method==@m').sort_values('subgroup')
            np.testing.assert_allclose(a.auc,z.auc,atol=1e-11,rtol=0)
        code='r0' if m=='meanstd' else m
        xx=np.arange(3)+(k-1.5)*.135
        b.plot(xx,z.auc,lw=1.03 if k==0 else .89,color=COL[code],ls=DASHES[code],zorder=1)
        b.plot(xx,z.auc,marker=MARK[code],ms=3.9,ls='',mew=.78 if k!=0 else .5,
           mfc='white' if k in (1,2) else COL[code],mec=COL[code],zorder=3)
    b.set(xlim=(-.38,2.38),ylim=(.55,.98),yticks=[.6,.75,.90],xticks=[0,1,2])
    b.set_xticklabels(caps)
    if not j:b.set_ylabel('AUROC',labelpad=1.35)
    else:b.tick_params(labelleft=False,left=False)
    letter(fig,b,f"({'abcd'[j]}) {LONG[j]}",1.4)
key(fig,[Line2D([],[],ls='',mfc='white',mec='#444647',marker='^',ms=4.6),
     Line2D([],[],ls='',color=BLUE,marker='o',ms=4.58),
     Line2D([],[],color='#93a1b0',lw=1.78,marker='|',ms=4,mec=MID)],
    ['Best of 11','MoTaR','Other ten (range and median)'],95,fig.W,177.0,spacing=1.14,length=1.2)
put(fig,3,182.5,'Length bins',color=MID,ha='left')
key(fig,[handle(k,ms=3.43) for k in ['crc','r0','fastsame','temp07']],
    ['MoTaR','NTS (stable)','Fast (1)','TempTest'],98,fig.W,79.8,spacing=1.06,length=1.54)
put(fig,3,85.2,'Fixed prefixes',color=MID,ha='left')
save(fig,'fig_length')
