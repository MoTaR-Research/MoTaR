"""Display inputs for a four-position window of the RAID development example.

The three signed/positive columns r, m and H² are scaled independently.
The tail column is computed on the observed probability intervals.
The two normalized branch means and the tail mean summarize all 379 positions.
"""
from pathlib import Path
import sys, json
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from motar import Config, rank_residual

D = json.loads(Path(__file__).with_name("display.json").read_text())
CONTEXT, *WORDS = D["words"]
F = {k: np.asarray(D[k], dtype=float) for k in ("rank_min", "point_mass", "upper_mass")}
cfg = Config()
N = D["n"]
Q = np.asarray(D["masses"])[:, 0]
OBSERVED = np.where(F["rank_min"] == 1, 0, 2)


def rows():
    # Mode, intervening mass, observed (when distinct), remaining mass.
    # The stored log normalizer and reduction of vocabulary masses differ
    # by ~1e-7 for the first rank. Use the observed atom for exact boundaries.
    atom=F['point_mass']
    start=F['upper_mass']
    top=np.where(OBSERVED==0,atom,Q)
    between=np.where(OBSERVED==0,0,start-Q)
    a=np.column_stack([top,between,np.where(OBSERVED==0,0,atom),1-start-atom])
    assert np.all(a>=0)
    end=a.cumsum(axis=1);lo=end-a
    idx=(np.arange(len(WORDS)),OBSERVED)
    np.testing.assert_allclose(end[:,-1],1,rtol=0,atol=2e-12)
    np.testing.assert_allclose(lo[idx],start,rtol=0,atol=2e-12)
    np.testing.assert_allclose(a[idx],atom,rtol=0,atol=2e-12)
    return a,lo,end,rank_residual(lo,a,cfg.order)

def values():
    cols = {k: np.asarray(x, dtype=float) for k, x in D["relative"].items()}
    tail = rank_residual(F["upper_mass"], F["point_mass"], cfg.order)
    z = D["reductions"]
    tau = cfg.temperature
    soft = tau * (np.logaddexp(z["forward"] / tau, z["reflected"] / tau) - np.log(2))
    correction = cfg.tail_scale * z["support"]
    return dict(**cols, **z, half=cfg.head_plus * cols["mode"],
                double=cfg.head_minus * cols["mode"], tail=tail,
                soft=soft, correction=correction, score=soft + correction)


def number(x,digits=3):
    return f'{x:.{digits}f}'.replace('-','−')
def labels():
    v=values()
    return {
        'words':[CONTEXT]+WORDS,
        'model':['Falcon','7B','Frozen'],
        'stages':[f'1   RAID input ({N+1} tokens)', '2   Normalized branches and tail', '3  Fusion'],
        'offset':['2ē/a = '+number(v['offset']).replace("0.",".")],
        'scaleF':['÷ '+number(v['scale_forward']),number(v['forward'])],
        'scaleR':['÷ '+number(v['scale_reflected']),number(v['reflected'])],
        'soft':['Soft','maximum',number(v['soft'])],
        'wmean':['¼ × H²-weighted mean',number(v['correction'])],
        'score':['MoTaR',number(v['score'])],
    }

def ranks():
    probs = np.asarray(D["masses"], dtype=float)
    assert probs.shape == (len(WORDS), 5) and (probs > 0).all()
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-14, rtol=0)
    edges = np.c_[np.zeros(len(WORDS)), np.cumsum(probs, axis=1)]
    index = np.searchsorted([1, 2, 5, 20], F["rank_min"])
    row = np.arange(len(WORDS))
    assert np.all(edges[row, index] <= F["upper_mass"] + 2e-6)
    assert np.all(edges[row, index+1] + 2e-6 >= F["upper_mass"] + F["point_mass"])
    return probs, index


P_ROWS = [48,71,94,117]
def p_labels():
    return [f"{x:.3f}".replace("0.",".") for x in F["point_mass"]]
def slots():
    return [('pageicon','excerpt.png',5.2,15.5,21.2,21.2),('frozenicon','frozen.png',38.5,48,38,47.48)]+[
        (f"tray{i}","mass_plate.png",85.9,y+15.5+6.1-44.4/6,44.4,44.4/3)for i,y in enumerate(P_ROWS)]
