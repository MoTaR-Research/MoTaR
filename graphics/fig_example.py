"""Equal likelihood and log rank, different cumulative residuals at all three boundaries."""
from comparisons import *
from construction import primary as ex, delta
p, u, rank, res = (ex[s] for s in ['p','edges','rank','res'])
fig=canvas(COLUMN,193)
left,width=33.4,180.9
lim=(-.017,1.019)
a,b="#233947","#735c92"
top=axes(fig,left,136,width,39)
top.set(xlim=lim,ylim=(-.43,2.26),yticks=[1,0],xticks=[])
top.set_yticklabels(["A","B"]);top.tick_params(length=0,pad=2.4)
for sp in top.spines.values():sp.set_visible(False)
for j,label in enumerate(["Mode","2","3","Tail"]):
    col=[MODE,"#596a74","#596a74",TAIL][j]
    fc=["#c1e5e5","#e6eaf0","#dbe1e9","#f6cfdb"][j]
    mid=(u[j]+u[j+1])/2
    top.text(mid,1.48,label,color=col,ha='center',va='bottom')
    for k,y in enumerate((1,0)):
        top.barh(y,p[j],left=u[j],height=.81,color=fc,ec='white',lw=.75)
        count=np.count_nonzero(rank[k]==j+1)
        if count:
            top.plot(mid+(np.arange(count)-(count-1)/2)*.068,[y]*count,ls='',marker=['o','s'][k],
                     ms=5.55,mfc=[a,'white'][k],mec=[a,b][k],mew=1.18)
ax=axes(fig,left,40,width,87)
frame(ax,edge='#556371')
ax.axhline(0,lw=.55,color='#81909b')
aa,bb=[np.r_[0,r,0]for r in res]
xx=np.sort(np.r_[np.linspace(0,1,601),u])
s,t=np.interp(xx,u,aa),np.interp(xx,u,bb)
for sel,color in [(s>t,'#d4eded'),(t>s,'#f8dfeb')]:
    ax.fill_between(xx,s,t,where=sel,color=color,interpolate=True,lw=0,zorder=1)
lines=[]
for k,(row,c,m,ls)in enumerate([(aa,a,'o','-'),(bb,b,'s',TRACE_DASH)]):
    line,=ax.plot(u,row,marker=m,markevery=[1,2,3],ms=4.8,ls=ls,lw=1.28,
               color=c,mfc=c if k==0 else "white",mec='white' if k==0 else c,mew=.75 if k==0 else .95,zorder=4)
    lines.append(line)
for j,(x,v) in enumerate(zip(u[1:-1],delta)):
    k=j+1; c=MODE if v>0 else TAIL
    ax.annotate('',(x,aa[k]),(x,bb[k]),arrowprops=dict(arrowstyle='-|>',lw=1.15,color=c,shrinkA=3,shrinkB=3,mutation_scale=8))
    ax.annotate(signs(v,1),(x,aa[k] if j==2 else (bb[k] if j==1 else (aa[k]+bb[k])/2)),
        xytext=[(-6,0),(-1,4.1),(0,-4.2)][j],textcoords='offset points',ha=['right','center','center'][j],va=['center','bottom','top'][j],color=c)
ax.set(xlim=lim,ylim=(-.56,.46),yticks=[-.4,-.2,0,.2,.4],xticks=u)
ax.set_xticklabels([simplify(v) for v in u])
ax.set_yticklabels(['−.4','−.2','0','.2','.4'])
ax.set_ylabel("Mean residual",labelpad=1.8)
ax.set_xlabel("Cumulative probability",labelpad=1.6)
key(fig,lines,[f"{z}  ({x}, {y})" for z,(x,y) in zip('AB',rank)],0,fig.W,180,spacing=1.8,length=1.78)
def num(v):return f'{v:.3f}'.replace('-','−')
put(fig,fig.W/2,6.9,'NTS  '+num(ex['nts'][0])+' each       MoTaR  '+num(ex['score'][0])+' vs '+num(ex['score'][1]),color=INK)
save(fig,"fig_example")
