"""Post hoc observable history markers. Never gate a prediction using development outcomes."""
import numpy as np
import p1k_data as data
from p1m import D
from p1m import co,TEST
def read(tag):
    data.verify(tag)
    with np.load(data.path(tag),allow_pickle=False)as f:return f['context']
def rate(x,cost,inertia):
    return dict(n=len(x),bend=int((x[:,8]==1).sum()),high_cost=int((x[:,9]>cost).sum()),
       high_inertia=int((x[:,0]>inertia).sum()),both=int(((x[:,8]==1)&(x[:,0]>inertia)).sum()))
if __name__=='__main__':
    co.verify()
    v=read('valid')
    cost=float(np.quantile(v[:,9],.95));inertia=float(np.quantile(v[:,0],.95))
    tr=np.concatenate([read(tag)for tag in data.TRAIN[:16]])
    rows={'train16':rate(tr,cost,inertia),'valid':rate(v,cost,inertia)}
    for tag in TEST:rows[tag]=rate(read(tag),cost,inertia)
    co.write(D/'reports'/'support.json',dict(code=co.sha(__file__),source=co.sha(D/'state'/'pack.json'),
        scope='exploratory, selected after inspecting the development conditions, no prediction changes',
        cost95=cost,inertia95_normalized=inertia,inertia95_kg_m2=.003+.017*.5*(inertia+1),rows=rows))
