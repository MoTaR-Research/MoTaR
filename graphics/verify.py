"""Focused, independent arithmetic checks for the figures and their captions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'graphics'),str(root/'graphics'/'pipeline'),str(root/'code')]
from aggregates import counts_at_budget
from motar import rank_residual,Config
from construction import primary, secondary
import example
def load(name):return pd.read_csv(root/'results'/(name+'.csv'))
np.testing.assert_allclose(primary['score'],[.220808,.644440],rtol=0,atol=1e-6)
np.testing.assert_allclose(secondary['score'],[.118,.434,.025],atol=.0005,rtol=0)
# Independently integrate on each observed atom.
a=example.F['upper_mass']
b=a+example.F['point_mass']
k=Config().order
direct=np.sqrt(2*k+1)/k*(1-(b**(k+1)-a**(k+1))/(b-a))
np.testing.assert_allclose(direct,example.values()['tail'],atol=1e-11,rtol=0)
np.testing.assert_allclose(example.ranks()[0].sum(axis=1),1,rtol=0,atol=1e-12)
assert example.N == 379 and len(example.WORDS) == 4
from xml.etree import ElementTree as ET
score = ET.parse(root/'graphics'/'pipeline'/'fig_pipeline.svg').findall(".//{*}g[@id='text-score']/{*}text")[-1].text
assert example.number(example.values()['score']) == score
assert np.array_equal(example.F['rank_min'],[1,1,5,1])
print('1–3: rank controls, interval integrals and displayed rank intervals agree.')
k=load('location_terms').query("split in ['H_test','R_test']")
assert (k.total.sum(),k.valid.sum(),k['neg'].sum())==(4406987,4406982,793433)
keys=['entropy_native','logp_native','rank_native','lrr_bf16','irm','fast','binoculars','temp07','fastsame','r0','eq7','crc']
tasks=['R2','H3','H2','H1']
def gaps(x,axis,y):
    raw=x[x.method.isin(keys)]
    assert (raw.groupby(axis).size()==len(keys)).all()
    v=raw.pivot(index=axis,columns='method',values=y)
    assert not v.isna().values.any()
    return 100*(v.crc-v.drop(columns='crc').max(axis=1))
a=pd.concat([load('all').query('policy=="full"'),load('dual_operating'),load('native_controls'),load('lrr_bf16')]).query('domain!="ALL"')
assert [(gaps(a,['task','domain'],x)>0).sum() for x in ['auc','f1']]==[19,18]
d=load('family_pairs')
h=d.query('domain=="ALL" and higher=="G-edit" and lower=="H-edit"').set_index('method')
assert int(h.loc['entropy_native','wins'])==1610 and int(h.loc['crc','wins'])==1369
aa=load('ablation_paired').query("statistic=='auc' and reference=='no_mode'").set_index('task')
c=load('contrasts').query("domain=='ALL' and task=='R2'").set_index("label")
assert c.loc["1",'penalty']>c.loc["0",'penalty'] and aa.loc['R2','low']>0
print('4–6: domain wins, family concordance and paired effect agree.')
fp=load('falcon_negative').query('task=="R2" and method in ["r0","crc"]')
assert len(fp)==8
for row in fp.itertuples():
    p=row.fp/row.n; z=1.959963984540054;n=row.n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    w=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    np.testing.assert_allclose([row.fpr,row.low,row.high],[p,mid-w,mid+w],atol=1e-11,rtol=0)
tbl=fp.query("cohort=='TOEFL'").pivot(index='policy',columns='method',values='fp')
assert [tbl.loc[t,'crc']-tbl.loc[t,'r0'] for t in ('F1','DEV05')]==[-4,5]
u=load('operating_comparison').query('policy=="DEV05"')
assert (u.dev_fp*20<=u.dev_n-u.dev_positive).all() and len(u)==48
assert u.set_index('method').groupby('task').test_tp.idxmax().to_dict()==dict(R2='crc',H3='temp07',H2='crc',H1='binoculars')
assert (gaps(load('length_comparison'),['task','low'],'auc')>0).sum()==11
s=load('condition_comparison').query('group=="synonym" and method in @keys').set_index('method').auc
assert len(s)==12 and (s>s.crc).sum()==7 and s.idxmax()=='fast'
np.testing.assert_allclose(100*np.array([s.crc-s.fast,s.crc-s.r0]),[-12.29,10.33],rtol=0,atol=.005)
lng=load('transfer_scores')
assert len(lng)==75
assert set(lng.method)=={'crc','r0','eq7','fastsame','temp07'}
assert (lng.query("task=='H2'").set_index('method').groupby('language').auc.idxmax()=='crc').all()
t=counts_at_budget(np.array([0,1,1,0]),np.array([.9,.9,.8,.2]),1)
assert t[20][2]==t[20][3]==0
print('7–10: Wilson intervals, operating points, locked tie, lengths, attack ranks and measured language comparisons agree.')
