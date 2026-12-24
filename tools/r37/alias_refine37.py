"""Refine all four P2 groups. Control sequence and noise stay fixed."""
import sys
import numpy as np

from base37 import D, get, load, write, save, sha, sign
from draw37 import P2,basic_paths
import alias37 as a
from table37 import csvfile


def mask(v,tol=1.e-7):
    d=a.differences(v)
    feasible=(d<=1.e-7).all(-1)
    return feasible.any(1)&(d>tol).any((1,3))


def one(tag):
    f=a.FOLDER/(tag+'_alias.npz')
    assert sha(f)==get(f.with_suffix('.json'))['sha']
    old=load(f)
    u=load(basic_paths(tag)[0],'commands')['commands']
    z=load(basic_paths(tag)[1],'param')['param']
    q=load(D/'p2'/(tag+'.npz'),'sequence')['sequence'][...,0]
    check,low,_=a.simulate(z,u,q,8)
    near=mask(old['dense'])
    new=mask(check)
    ids=np.flatnonzero((near|new).any(-1))
    high,_,_=a.simulate(z[ids],u[ids],q[ids],16)
    extra=mask(high)
    result=[]
    for k in [1.e-7,.01,.02,.05,.1]:
        x=mask(old['dense'],k);y=mask(check,k)
        s=mask(old['sampled'],k);t=mask(low,k)
        kept=mask(high,k) if len(ids)>0 else extra
        cnt=lambda v:int(v.any(-1).sum())
        result.append(dict(root=tag,threshold=k,histories=len(z),sample4=cnt(s),sample8=cnt(t),
                  sample_consistent=cnt(s&t),dense4=cnt(x),dense8=cnt(y),
                  dense_union_n=len(ids),dense16_within_union=cnt(kept),
                  dense_consistent=cnt(x[ids]&y[ids]&kept)))
    witness=[]
    for ii,j in enumerate(ids):
        for action in np.flatnonzero(near[j]|new[j]):
            values=[]
            for value,index in ((old['dense'],j),(check,j),(high,ii)):
                diff=a.differences(value[index:index+1])[0,:,action]
                values.append(dict(best=float(diff.max(1).min()),worst=float(diff.max(1).max()),
                                maximum=diff.max(0).tolist(),valid=list(np.flatnonzero((diff<=1.e-7).all(1)).astype(int).tolist())))
            witness.append(dict(group=tag,parent=int(j//2),arm=int(j%2),law=int(action+1),replay=values))
    write(a.FOLDER/f'{tag}_refined.json',dict(data=result,witness=witness,code=sign(__file__,a.__file__)))
    print(tag,len(ids),len(witness),result[0],flush=True)


def collect():
    z=[get(a.FOLDER/f'{tag}_refined.json')for tag in P2]
    csvfile(a.FOLDER/'refined.csv',[row for item in z for row in item['data']])
    write(a.FOLDER/'witnesses.json',[w for item in z for w in item['witness']])


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect()
    else:
        one(sys.argv[1])
