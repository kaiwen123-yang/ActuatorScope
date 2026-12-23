"""Unseen timing study. 16 pre-action ticks and a 10-tick movement, two true load outcomes per parent."""
from pathlib import Path
import fcntl,json,time,sys
import numpy as np,torch as t
import p1r_filter as A
import p1r_world as W
import p1r_data as d
import p1n as n
from p1r_data import D,co,p,m,SCALE
from p1r_fit import estimate
ROOTS={'benign':398200,'hard':398201}
N=512
COUNT=5
def signature():return [co.sha(__file__),co.sha(n.__file__),*A.signature()]
def file(tag):return D/'tmp'/('opportunity_'+tag+'.npz')
def read(tag):
    f=file(tag);r=json.loads(f.with_suffix('.json').read_text())
    assert r['sha']==co.sha(f)and r['source']==signature()
    with np.load(f)as ar:return {k:ar[k]for k in ar.files}
def teachers(tag):
    seed=ROOTS[tag];gen=np.random.default_rng(seed)
    temp='normal' if tag=='benign'else 'heavy'
    orig=d.TAGS[temp];d.TAGS[temp]=(seed,N*2)
    try:par,x,_,eps,*_=d.sample(temp)
    finally:d.TAGS[temp]=orig
    par[1::2]=par[::2];x[1::2]=x[::2];eps[1::2]=eps[::2]
    def pair(a):return np.repeat(a,2,0)
    par[:,0]=pair(gen.uniform(.004,.008,N));par[:,15]=par[:,0];par[:,16]=500
    par[1::2,15]=gen.uniform(.015,.019,N);par[1::2,16]=112
    x[:,80:112]=0.
    sign=pair(gen.choice([-1.,1.],N))[:,None]
    goal=sign*pair(gen.uniform(.012,.044,N))[:,None]
    base=sign*pair(gen.uniform(.073,.121,N))[:,None]
    time=np.arange(10)
    # A more assertive initial command is the fallback. Other proposals spend less initial effort.
    task=np.stack([base*np.exp(-time/3.),.73*base*np.exp(-time/3.),
                   .45*base*np.exp(-time/3.),.87*base*np.exp(-time/2.2)-.13*base*((time>=4)&(time<7))],1)
    pulses=np.zeros((2*N,COUNT,16))
    for offset,slot in ((0,1),(8,3)):
        pulses[:,slot,offset:offset+4]=sign*np.array([.043,.043,-.0215,0.])
        pulses[:,slot+1]=-pulses[:,slot]
    labels=[];packets=[]
    for k in range(COUNT):
        u=np.column_stack([x[:,:112],pulses[:,k]])
        h,y=m.simulate(par,u,task)
        if k==0:
            common=h[:,:112]
            np.testing.assert_array_equal(common[::2],common[1::2])
        np.testing.assert_array_equal(common,h[:,:112])
        packets.append(np.rint((h[:,112:128,:3]+eps[:,112:128])/p.UNIT)*p.UNIT)
        labels.append(np.concatenate([np.broadcast_to(h[:,None,112:128,:6],(2*N,4,16,6)),y[...,:6]],2))
    rx=np.rint((common[:,:,:3]+eps[:,:112])/p.UNIT)*p.UNIT
    # Exogenous instructions are supplied by the task. Only one copy of common history per parent.
    return {k:a.astype('f')for k,a in dict(u=x[::2],rx=rx[::2],goal=goal[::2,0],plans=task[::2],
        pulses=pulses[::2],packets=np.stack(packets,1),truth=np.stack(labels,1)).items()}
@t.inference_mode()
def worlds(data):
    assert set(data)=={'u','rx','plans','pulses','goal'}
    u=data['u'].copy();u[:,112:]=0.
    prior=[]
    for kind in ('base','bend'):
        n.select(kind)
        out=estimate({'commands':u[:,:48],'rx':data['rx'][:,:48]})
        prior.append({k:v.cpu().numpy()for k,v in out.items()})
    a,b=prior
    family=(b['score']<a['score']).astype(int)
    z={k:np.stack([a[k],b[k]],1)[np.arange(N),family]for k in a}
    j=np.column_stack([z['par'][:,0,0],np.broadcast_to(W.INERTIA,(N,7))]).astype('f')
    context=np.column_stack([z['coordinates']*2-1,z['par'][:,0,8],family,np.log1p(z['score'])]).astype('f')
    h=np.zeros((N,64,8,6),'f');bank=np.zeros((N,COUNT,4,26,8,6),'f')
    for side,name in enumerate(('base','bend')):
        rows=np.flatnonzero(family==side)
        if not len(rows):continue
        # Batch all four actions with one causal history. Real time has no observation dependence here.
        args=[np.repeat(z[k][rows],4,0)for k in ('par','mass')]+[np.repeat(j[rows],4,0)]
        blank=np.zeros((len(rows)*4,3,4,10),'f')
        for i in range(COUNT):
            x=np.repeat(u[rows],4,0)
            x[:,112:128]=np.repeat(data['pulses'][rows,i],4,0)
            x[:,128:138]=data['plans'][rows].reshape(-1,10)
            pred=W.run(name,*args,x,blank)[:,:,:113].transpose(0,2,1,3)
            if i==0:h[rows]=pred[::4,1:65]
            np.testing.assert_allclose(pred[:,1:65],np.repeat(h[rows],4,0),rtol=1.e-6,atol=1.e-6)
            bank[rows,i]=pred[:,65:91].reshape(len(rows),4,26,8,6)
    for k in (1,2,3):np.testing.assert_array_equal(bank[:,:,0,:16],bank[:,:,k,:16])
    cost=A.evidence(data['rx'][:,48:112],h)
    x,o,mass=A.log_tape(u[:,48:112],data['rx'][:,48:112],h,j,cost)
    return dict(x=x,obs=o,context=context,bank=bank,js=j,init=cost[:,-1],weight=mass[:,-1])
def main():
    co.verify();t.set_num_threads(1)
    with (D/'state'/'opportunity.lock').open('a')as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag in ROOTS:
            target=file(tag)
            if target.with_suffix('.json').exists():read(tag);continue
            values=teachers(tag)
            bank=worlds({k:v for k,v in values.items()if k not in ('truth','packets')})
            co.save(target,**values,**bank)
            co.write(target.with_suffix('.json'),dict(source=signature(),sha=co.sha(target),seed=ROOTS[tag]))
            print('FROZEN',tag,N,flush=True)
if __name__=='__main__':main()
