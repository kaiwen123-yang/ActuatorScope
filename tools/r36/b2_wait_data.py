"""Decide once at the first physical proposal: intervene now or release this opportunity.
Targets use genuine recourse under the common physical controller, never the policy's own prediction.
"""
from common import *
import b2_valuebase as v,b2_plant as b,b2_data as data
from concurrent.futures import ThreadPoolExecutor
import sys
DIR=b.HOME/"timing_choice"
DIR.mkdir(exist_ok=True)
def proposals(q,scheme="robust"):
    passed=(q[...,1:]<=1e-8).all(3)&(q[...,0]<-1e-6)
    use=np.where(passed,q[...,0],np.inf).argmin(2)
    good=passed.any(2)
    pick=use+5*np.arange(12)[None]
    seq=np.where(good,pick,60)
    # Stored indices from future time are accessible only after deciding to wait.
    next_=np.minimum.accumulate(seq[:,::-1],axis=1)[:,::-1]
    later=np.column_stack([next_[:,1:],np.full(len(q),60)])
    return np.where(good,pick,-1),np.where(later<60,later,-1)
def target(y,p):
    return np.where(p[:,:,None]<0,0.,np.take_along_axis(y.reshape(len(y),60,9),p[:,:,None].clip(0),axis=1))
def choice(x,candidate):
    take=candidate>=0
    k=take.argmax(1)
    return np.where(take.any(1),x[np.arange(len(x)),k],-1)
def pair(tag,i):
    src=v.f.path(tag,i);f=v.virt.dest(tag,i,9)
    path=DIR/f"{tag}_{i:05d}.npz";stamp=np.array([sha(src),sha(f),sha(Path(__file__))])
    if path.exists():
        with np.load(path) as z:np.testing.assert_array_equal(z["sig"],stamp)
        return
    _,truth,ref,_,worlds,active=v.fileinfo(tag,i)
    # All prefix references must match the no-override policy on the primary member.
    delta=v.centered(truth,ref)
    method=v.candidates(worlds,ref)
    body=method["robust"]
    now,later=proposals(body)
    rows=choice(now,now)
    np.testing.assert_array_equal(rows,v.policy(body))
    yi=target(delta,now);yj=target(delta,later)
    if tag=='pair':
        # The second member of a training pair has a controlled, forced prefix. No optimal stopping
        # labels can be assigned to it using the observed future of that forced path.
        now[1::2]=-1;later[1::2]=-1;yi[1::2]=0.;yj[1::2]=0.
    check(((later<0)|(later//5>np.arange(12)[None])).all(),"causal order")
    save(path,sig=stamp,offer=now,late=later,now_cost=yi,next_cost=yj)
def get(tag):
    n=b.SPLITS["fit" if tag=="pair" else tag][1]
    rows=[]
    for i in range(0,n,32):
        with np.load(DIR/f"{tag}_{i:05d}.npz") as z:
            np.testing.assert_array_equal(z["sig"],[sha(v.f.path(tag,i)),sha(v.virt.dest(tag,i,9)),sha(Path(__file__))])
            rows.append(tuple(z[k]for k in ('offer','late','now_cost','next_cost')))
    return [np.concatenate(r)for r in zip(*rows)]
def main(tag):
    jobs=range(0,b.SPLITS["fit" if tag=="pair" else tag][1],32)
    with ThreadPoolExecutor(6) as pool:list(pool.map(lambda i:pair(tag,i),jobs))
    a,l,y,b0=get(tag)
    if tag=="pair":a,l,y,b0=[z[::2] for z in (a,l,y,b0)]
    i=np.arange(len(a));k=(a>=0).argmax(1)
    event=a[i,k]>=0
    benefit=(y[i,k]-b0[i,k])*event[:,None]
    both=(benefit[:,1:]>=-1e-10).all(1)&(benefit[:,0]>1e-7)
    print(tag,len(i),int(event.sum()),int((event&(l[i,k]>=0)).sum()),int(both.sum()),float(np.where(both,benefit[:,0],0.).mean()),
          np.round(benefit.mean(0),6),flush=True)
if __name__=="__main__":
    verify()
    for tag in sys.argv[1:]:main(tag)
