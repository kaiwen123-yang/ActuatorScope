"""Mechanism scores, delayed responses, matched stationary controls and remaining ambiguity.
The evidence and the criterion are distinct; no thresholds are adjusted against these groups.
"""
import sys,os,fcntl,time,subprocess as sp
import numpy as np
from scipy.stats import rankdata
import p1t_score as sc
from p1t_score import d,read,co,D,R,TEST
STABLE=('normal','heavy','far','rest24','rest60','rest92','sticky','rest99','exact')
MOVING=('up','down','friction','spring','joint','clock','combined')
QUIET=('idle_j','idle_f','idle_k','idle_all')
ROLES=('inertia','friction','contact','delay')
def signature():return [co.sha(__file__),*sc.source()]
def binary(y,v):
    pos=y.astype(bool)
    m=int(pos.sum());n=len(v)-m
    assert m*n>0
    return dict(positive=m,negative=n,auc=float((rankdata(v)[pos].sum()-m*(m+1)/2)/(m*n)),
       hit=float((v[pos]>.5).mean()),false_alarm=float((v[~pos]>.5).mean()),brier=float(((v-y)**2).mean()))
def alignment(mode):
    sc.validate(mode)
    data={}
    for k in (*MOVING,*QUIET,*STABLE):
        info=sc.fetch(mode,k,'probability','label')
        v=info['probability'];labels=info['label']
        assert v.shape==labels.shape
        if k in MOVING:
            np.testing.assert_allclose(v[::2,:5],v[1::2,:5],atol=2e-5,rtol=2e-5)
        if k in STABLE:assert not np.any(labels)
        data[k]=(labels,v)
    out={}
    for group,tags in [('movement',MOVING),('idle',QUIET)]:
        scores={}
        for at in (7,13):
            y,p=[np.concatenate([data[k][j][:,at]for k in tags])for j in (0,1)]
            scores[str(at)]={name:binary(y[:,i],p[:,i])for i,name in enumerate(ROLES[:p.shape[-1]])if y[:,i].sum()>0}
        out[group]=scores
    for group,tags in [('isolated',('up','down','friction','spring')),('after_rest',('idle_j','idle_f','idle_k'))]:
        y,p=[np.concatenate([data[k][j][1::2,-1,0]for k in tags])for j in (0,1)]
        out[group]=binary(y,p)
    out['false']={k:dict(rate=(data[k][1][:,-1]>.5).mean(0).tolist(),
        mismatch=np.mean(abs(data[k][1][1::2,-1]-data[k][1][::2,-1]),0).tolist())for k in STABLE}
    return out
def bins(mode,tag):
    raw=d.read(tag,['params'])['params']
    k=112 if tag in MOVING else 160
    samples=k-raw[1::2,16].astype(int)
    assert min(samples)>=1
    name='early'if tag in MOVING else 'late'
    info=sc.fetch(mode,tag,'probability',name)
    v=info['probability'][:,7 if k==112 else 13]
    writes=None if mode in sc.p.LEGACY else sc.col(mode,tag,'write')[1::2,7 if k==112 else 13]
    result={}
    for lo,hi in ((1,4),(5,8),(9,12),(13,16),(17,20),(21,40),(41,66)):
        ix=(samples>=lo)&(samples<=hi)
        if not ix.any():continue
        result[str(lo)+'-'+str(hi)]=dict(n=int(ix.sum()),mrad=float(info[name][ix].mean()),
            confidence=v[1::2][ix].mean(0).tolist(),stable=v[::2][ix].mean(0).tolist(),
            permission=writes[ix].mean(0).tolist()if writes is not None else None)
    assert sum(b['n']for b in result.values())==len(samples)
    return result
def one(mode):
    return dict(source=co.sha(sc.signed(mode)),separation=alignment(mode),
        lags={k:bins(mode,k)for k in (*MOVING,*QUIET)})
def main(follow):
    co.verify()
    with (D/'state'/'directions.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        modes=(*sc.p.LEGACY,*sc.q.PRIMARY,*sc.q.DIAG)
        done={}
        while len(done)<len(modes):
            todo=[k for k in modes if k not in done and sc.signed(k).exists()]
            if not todo:
                if not follow or (sp.run(['tmux','has-session','-t','=as-p1tscore3'],capture_output=True).returncode and not (D/'state'/'scored.json').exists()):raise RuntimeError('missing T scores')
                time.sleep(18);continue
            for k in todo:
                done[k]=one(k)
                print(k,done[k]['separation']['isolated'],done[k]['separation']['after_rest'],flush=True)
        co.write(R/'directions.json',dict(source=signature(),methods=done))
if __name__=='__main__':main('follow'in sys.argv)
