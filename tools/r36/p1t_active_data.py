"""Fresh 6 x 9 x 8 two-decision counterfactuals. Independent namespaces for visible tensors and gold."""
import json,os,sys,time,fcntl
import numpy as np
import p1s_acqdata as old
import p1t_data as d
from p1t_data import D,p,co
REG=co.TOP/'experiments/r36/p1t_acquisition.md'
ROOTS={'pilot':(510250,64,24,'normal'),'ordinary':(510251,1024,24,'normal'),
       'nonlinear':(510252,1024,24,'heavy'),'long':(510253,1024,60,'heavy')}
TEST=tuple(ROOTS)[1:]
G=6;P=9;H=16;K=9
WEIGHTS=np.array([.2,*([.1]*8)])
MECHANISMS=('no_change','inertia','friction','stiffness','clock','together')
PREFIXES=old.SCHEDULE
R=D/'acquisition'
for name in ('visible','packet','gold','model','assumed','read','blind','skipped','decisions','actions','state','reports'):
    (R/name).mkdir(parents=True,exist_ok=True)
def sign():return [co.sha(__file__),co.sha(REG),*old.source(),*d.sign()]
def path(where,tag):return R/where/(tag+'.npz')
def store(where,k,ref,**values):
    f=path(where,k)
    assert not f.with_suffix('.json').exists(),f
    for a in values.values():assert a.dtype.kind in 'ibuf'and np.isfinite(a).all()
    co.save(f,**values)
    co.write(f.with_suffix('.json'),dict(tag=k,where=where,source=ref,sha=co.sha(f)))
def get(where,k,ref=None,keys=None):
    f=path(where,k)
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['tag']==k and meta['where']==where and meta['source']==(ref or sign())and meta['sha']==co.sha(f)
    with np.load(f,allow_pickle=False)as ar:return {k:ar[k]for k in (keys or ar.files)}
def generate(tag):
    seed,n,rest,group=ROOTS[tag]
    assert seed not in [z[0]for z in old.ROOTS.values()]
    marker='p1t_'+tag
    old.ROOTS[marker]=ROOTS[tag]
    try:z,u,f,eps,probes=old.data(marker)
    finally:del old.ROOTS[marker]
    parent=lambda a:np.repeat(a[::old.G],G,axis=0)
    u=parent(u);f=parent(f);eps=parent(eps)
    z=d.extend(z).reshape(n,old.G,23)[:,[0,1,2,3,0,4]].copy()
    delta=np.random.default_rng([seed,453]).integers(2,7,n)*np.where(z[:,0,6]<=9,1,-1)
    z[:,[4,5],22]+=delta[:,None];z[:,4,16]=144
    z=z.reshape(n*G,23)
    probes[:,[3,4,7,8],4:8]=probes[:,[1,2,5,6],:4]
    probes[:,[3,4,7,8],8:11]=0.
    np.testing.assert_array_equal(probes[:,:,8:],np.repeat(probes[:,:1,8:],P,1))
    np.testing.assert_allclose(np.linalg.norm(probes[:,1:5,:8],axis=2),.012*1.5)
    np.testing.assert_allclose(np.linalg.norm(probes[:,5:,:8],axis=2),.043*1.5)
    packets=[];prefix=[];end=[];start=None
    for i in range(P):
        u[:,144:]=np.repeat(probes[:,i],G,axis=0)
        h,y=d.simulate(z,u,f)
        rx=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
        if start is None:start=rx[::G,:144].copy()
        np.testing.assert_array_equal(rx[:,:144],np.repeat(start,G,0))
        packets.append(rx[:,144:].reshape(n,G,H,3))
        prefix.append(h[:,144:,:6].reshape(n,G,H,6))
        end.append(y[:,2,:,:,:6].reshape(n,G,8,10,6))
    obs=np.stack(packets,1)
    np.testing.assert_array_equal(obs[:,3,:,:4],obs[:,0,:,:4])
    records={'visible':dict(u=u[::G,:144],rx=start,plans=f[::G,2],probes=probes),
      'packet':dict(measured=obs),'gold':dict(history=np.stack(prefix,1),final=np.stack(end,1),params=z.reshape(n,G,23))}
    for where,arrays in records.items():
        data={k:v.astype('f')for k,v in arrays.items()}
        if path(where,tag).with_suffix('.json').exists():
            olddata=get(where,tag)
            for k,v in data.items():np.testing.assert_array_equal(v,olddata[k])
        else:store(where,tag,sign(),**data)
    print('READY',tag,n,G,P,8,time.strftime('%T'),flush=True)
def main():
    co.verify()
    with (R/'state'/'inputs.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for k in ROOTS:generate(k)
        co.write(R/'state'/'inputs.json',dict(code=sign(),groups=ROOTS,receipts={
            k:[co.sha(path(where,k))for where in ('visible','packet','gold')]for k in ROOTS}))
if __name__=='__main__':main()
