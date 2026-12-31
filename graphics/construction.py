"""Constructed logits only. Both controls share the same distribution at all scored positions."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"code"))
from motar import BETA_LOW, BETA_HIGH, DELTA, Config, score_many, rank_residual

def control(r):
    rank = np.array(r, dtype=int)
    batch, n = rank.shape
    z = -np.log(np.arange(1,5))
    p = np.exp(z)/np.exp(z).sum()
    edges = np.r_[0.,np.cumsum(p)]
    ids = (rank-1).ravel()
    mu = p@z
    var = p@(z-mu)**2
    bias = np.log(np.exp(BETA_LOW*z).sum())-np.log(np.exp(BETA_HIGH*z).sum())
    edelta = DELTA*mu - bias
    gap = DELTA*z[rank-1].mean(1) - bias
    nts = (np.abs(gap)-edelta)/(DELTA*np.sqrt(var))
    def fixed(t):return np.full(len(ids),t)
    features = dict(z=z[ids],mu=fixed(mu),var=fixed(var),entropy=fixed(-p@np.log(p)),
        max_tie=fixed(1.),rank_min=ids+1,upper_mass=edges[ids],point_mass=p[ids],
        top1=fixed(p[0]),edelta=fixed(edelta))
    offsets = np.arange(0,len(ids)+1,n)
    uniform = score_many(features,offsets,Config(clock="constant"))
    full = score_many(features,offsets)
    neither = score_many(features,offsets,Config(head_plus=0,head_minus=0,tail_scale=0))
    logp = np.log(p[rank-1])
    w = np.arange(1,2*n,2)**2
    weighted = np.average(logp,axis=1,weights=w)
    avg = logp.mean(1)
    lr = np.log(rank).mean(1)
    lrr = -avg/lr
    res = (rank[:,:,None] <= np.arange(1,4)).mean(1)-edges[1:-1]
    step = -np.diff(z)
    for v in (avg, lr, lrr, nts, neither, res @ step):
        np.testing.assert_allclose(v,v[0],rtol=0,atol=2e-13)
    for t in (0.05,0.7,1,1.4,100):
        v=(z[rank-1]/t-np.log(np.exp(z/t).sum())).mean(1)
        np.testing.assert_allclose(v,v[0],rtol=0,atol=2e-13)
    tail=rank_residual(edges[ids],p[ids]).reshape(batch,n).mean(1)
    return dict(rank=rank, p=p, edges=edges, logP=avg, logRank=lr, lrr=lrr, nts=nts, res=res,
                step=step, tail=tail, weighted=weighted, uniform=uniform, w=w, score=full)

primary=control([[1,4],[2,2]])
delta=np.subtract(*primary['res'])
np.testing.assert_allclose(delta,[.5,-.5,-.5])
assert abs(primary['uniform'][0]-primary['uniform'][1])>.001
assert abs(primary['weighted'][0]-primary['weighted'][1])>.001
secondary=control([[1,1,4,1],[2,1,1,2],[1,4,1,1]])
np.testing.assert_array_equal(np.log2(secondary['rank'])@secondary['w'],[50,50,18])
np.testing.assert_allclose(secondary['weighted'][0],secondary['weighted'][1])
np.testing.assert_allclose(secondary['uniform'][0],secondary['uniform'][2])
assert len(set(np.round(secondary['score'],3)))==3
if __name__ == '__main__':
    for a in (primary,secondary):
        for k,v in a.items():print(k,v)
