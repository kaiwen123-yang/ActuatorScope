"""P1S active evidence. Five hidden changes x nine equal durations x eight final actions.
Each first choice has only one observable history. Keep labels away from all first and second choices.
"""
import os,sys,json,fcntl
from pathlib import Path
import numpy as np
from p1s_data import D,co,p,simulate,sample,library,sign
ROOTS={'demo':(410200,64,24,'normal'),'ordinary':(410201,1024,24,'normal'),
        'nonlinear':(410202,1024,24,'heavy'),'long':(410203,1024,60,'heavy')}
TEST=tuple(ROOTS)[1:]
CAUSE=('constant','inertia','friction','gear','joint')
SCHEDULE=('wait','weak_early_pos','weak_early_neg','weak_late_pos','weak_late_neg',
              'strong_early_pos','strong_early_neg','strong_late_pos','strong_late_neg')
T=144
H=16
N=9
G=5
R=D/'acquisition'
for f in ('state','public_input','packet','label','fit','surrogate','decision','post','audit','reports'):
    (R/f).mkdir(parents=True,exist_ok=True)
REG=co.TOP/'experiments/r36/p1s_acquisition.md'
def source():return [co.sha(__file__),co.sha(REG),*sign()]
def save(role,tag,signature,**values):
    f=R/role/(tag+'.npz')
    assert all(v.dtype.kind in 'bifu'and np.isfinite(v).all()for v in values.values())
    assert not f.with_suffix('.json').exists()
    co.save(f,**values)
    co.write(f.with_suffix('.json'),dict(tag=tag,role=role,sha=co.sha(f),version=signature))
def load(role,tag,signature,keys=None):
    f=R/role/(tag+'.npz')
    meta=json.loads(f.with_suffix('.json').read_text())
    assert meta['tag']==tag and meta['role']==role and meta['sha']==co.sha(f)and meta['version']==signature
    with np.load(f,allow_pickle=False)as a:return {k:a[k]for k in (keys or a.files)}
def visible(tag):
    return load('public_input',tag,source())
def pulses(sign):
    out=np.zeros((len(sign),N,H))
    for k,amp in enumerate([.012,.043]):
        for t,start in enumerate([0,7]):
            j=4*k+t*2+1
            out[:,j,start:start+4]=amp*sign*np.array([1.,1.,-.5,0.])
            out[:,j+1]=-out[:,j]
    return out
def data(tag):
    seed,n,rest,group=ROOTS[tag]
    z,u,plans,eps,*_=sample(group,seed,2*n)
    z,u,plans,eps=[x[::2].copy()for x in (z,u,plans,eps)]
    rng=np.random.default_rng([seed,905])
    def u01(a,b):return rng.uniform(a,b,n)
    rise=u01(0,1)<.5
    z[:,0]=np.where(rise,u01(.004,.009),u01(.0145,.019))
    z[:,15]=z[:,0]
    arms=np.repeat(z[:,None],G,1)
    arms[:,1:,16]=T
    arms[:,[1,4],15]=np.where(rise,u01(.015,.0195),u01(.0038,.0095))[:,None]
    factor=np.where(u01(0,1)<.5,u01(1.55,2.25),u01(.3,.6))
    rate=np.where(u01(0,1)<.5,u01(.5,.76),u01(1.3,1.7))
    arms[:,[2,4],18]=np.clip(z[:,4]*factor,.012,.3)[:,None]
    arms[:,[2,4],21]=np.clip(z[:,5]/factor,.03,7.)[:,None]
    arms[:,[3,4],19]=np.clip(z[:,1]*rate,28.,205.)[:,None]
    arms[:,[3,4],20]=np.clip(z[:,2]/rate,.0003,.012)[:,None]
    sgn=np.sign(u[:,-1:])
    u[:,T-rest-7:T-rest]=sgn*rng.choice([-1,1],(n,1))*u01(.052,.11)[:,None]
    u[:,T-rest:T]=0.
    challenge=pulses(sgn)
    challenge[:,:,11:]=u[:,None,155:]
    repeat=lambda x:np.repeat(x,G,axis=0)
    return arms.reshape(-1,22),repeat(u),repeat(plans),repeat(eps),challenge
def generate(tag):
    n=ROOTS[tag][1]
    z,u,plans,eps,pulse=data(tag)
    common=None;packet=[];trace=[];tail=[]
    for j in range(N):
        u[:,T:]=np.repeat(pulse[:,j],G,axis=0)
        hist,y=simulate(z,u,plans)
        if common is None:
            common=hist[:,:T].copy()
            np.testing.assert_array_equal(common,np.repeat(common[::G],G,0))
        np.testing.assert_array_equal(common,hist[:,:T])
        rx=np.rint((hist[:,:,:3]+eps)/p.UNIT)*p.UNIT
        packet.append(rx[:,T:].reshape(n,G,H,3).astype('f'))
        trace.append(hist[:,T:,:6].reshape(n,G,H,6).astype('f'))
        tail.append(y[:,2,:,:,:6].reshape(n,G,8,10,6).astype('f'))
        if tag=='demo'and j==0:
            u2=u.copy();u2[:,155:]*=-1
            h2,_=simulate(z,u2,plans)
            np.testing.assert_array_equal(h2[:,:155],hist[:,:155])
    x=dict(commands=u[::G,:T].astype('f'),rx=rx[::G,:T].astype('f'),pulses=pulse.astype('f'),
           plans=plans[::G,2].astype('f'))
    np.testing.assert_array_equal(rx[:,:T].astype('f'),np.repeat(x['rx'],G,0))
    np.testing.assert_array_equal(plans[:,2],np.repeat(plans[::G,2],G,0))
    np.testing.assert_array_equal(x['pulses'][:,:,11:],np.repeat(x['pulses'][:,:1,11:],N,1))
    vals={'public_input':x,'packet':dict(measured=np.stack(packet,1)),
          'label':dict(prefix=np.stack(trace,1),future=np.stack(tail,1),parameters=z.reshape(n,G,22))}
    for key,a in vals.items():
        if (R/key/(tag+'.json')).exists():
            old=load(key,tag,source())
            for k in a:np.testing.assert_array_equal(a[k],old[k])
        else:save(key,tag,source(),**a)
    print('ALTERNATIVES',tag,n,G,N,8,flush=True)
def main():
    co.verify()
    with (R/'state'/'raw.lock').open('a')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ROOTS:generate(tag)
        co.write(R/'state'/'inputs.json',dict(source=source(),parents=sum(x[1]for x in ROOTS.values()),
            files={tag:{k:co.sha(R/k/(tag+'.npz'))for k in ('public_input','packet','label')}for tag in ROOTS}))
if __name__=='__main__':main()
