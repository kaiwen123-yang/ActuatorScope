"""P1P: fresh synthetic parents only. Alternatives of one parent stay in a single split."""
from pathlib import Path
import fcntl,sys,time,json
import numpy as np
import p1m as m
from p1m import co,p
D=co.RUN/'p1p'
for nm in ('state','logs','raw','base','bend','pack','models','resume','reports','pred','scores','tmp'):
    (D/nm).mkdir(exist_ok=True,parents=True)
BLOCK=8192
TRAIN=tuple(f'x{i:02}' for i in range(32))
ORIGINAL=tuple(f'w{i:02}'for i in range(16))
TEST=('mix1','mix2','far','load1','load2','idle1','idle2','exact','normal','coupled')
TAGS={'pilot':(396000,512,0),'valid':(396001,4096,0),'stream':(396002,128,7),
 **{k:(396010+i,BLOCK,0)for i,k in enumerate(TRAIN)},
 **{k:(396050+i,BLOCK,0)for i,k in enumerate(ORIGINAL)},
 **{k:(396100+i,4096 if k.startswith('idle')else 2048,8 if k=='exact'else 4 if k=='coupled'else 0)for i,k in enumerate(TEST)}}
ORDER=('pilot','valid',*TEST,*TRAIN,*ORIGINAL)
def label(tag):return D/'raw'/(tag+'.npz')
def sign():return [co.sha(__file__),co.sha(m.__file__),*p.src()]
def stamp(tag):return [*sign(),tag,*TAGS[tag]]
def read(tag,names=None):
    f=label(tag);rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['sig']==stamp(tag) and rec['sha']==co.sha(f)
    with np.load(f,allow_pickle=False)as a:return {k:a[k]for k in (names or a.files)}
def simulate(tag):
    seed,n,mechanism=TAGS[tag]
    m.TAGS[tag]=TAGS[tag]
    z,x,u,eps,*_=m.sample(tag)
    idx=np.arange(n)
    paired=np.zeros(n,bool);kind=np.zeros(n,int)
    gen=np.random.default_rng([seed,729])
    def U(a,b):return gen.uniform(a,b,n)
    def coins():return gen.choice([-1.,1.],n)
    # high inertia and hardening cross the other perturbations, not just one exact endpoint.
    if tag in TRAIN or tag in ('pilot','valid') or tag.startswith('idle') or tag.startswith('mix') or tag.startswith('load') or tag=='far':
        if tag in TRAIN or tag in ('pilot','valid'):
            paired=idx<n//4
            hard=(idx>=n//4)&(idx<n//2)
            change=(idx>=n//2)&(idx<3*n//4)
            exact=(idx>=3*n//4)&(idx<7*n//8)
            mixed=paired&(U(0,1)<.65)
            hard=hard|mixed|(change&(U(0,1)<.48))
        else:
            paired[:]=tag.startswith('idle')
            hard=np.full(n,tag.startswith(('idle','mix')) or tag=='far' or tag=='load2')
            change=np.full(n,tag.startswith('load'))
            exact=np.zeros(n,bool)
        intense=tag.startswith(('mix','idle'))or tag=='far'
        far=tag=='far'
        def put(mask,i,value):
            z[mask,i]=np.broadcast_to(value,(n,))[mask]
        put(hard,0,U(.0193,.021)if far else U(.016,.019)if intense else U(.013,.0192))
        put(hard,1,U(42,156))
        put(hard,2,U(.006,.010)if intense else U(.003,.0105))
        put(hard,5,U(4.3,6.3)if intense else U(1.5,6.4))
        put(hard,6,np.rint(U(12,18)if intense else U(7,18)))
        put(hard,7,np.rint(U(3,6)if intense else U(0,6)))
        put(hard,8,U(.68,.87)if intense else U(.34,.89))
        put(hard,9,coins()*U(.24,.36)if intense else coins()*U(.08,.37))
        put(hard,10,U(.88,1.15)if far else U(.48,.82)if intense else U(.21,.84))
        put(hard,11,U(.72,.95)if intense else U(.27,.96))
        put(hard,12,U(1.25,1.48)if far else U(.82,1.22)if intense else U(.4,1.23))
        put(hard,13,U(63,70)if far else U(72,92)if intense else U(71,111))
        put(hard,14,U(1.64,1.99)if intense else U(1.6,2.42))
        put(hard,17,U(.013,.022)if intense else U(.005,.023))
        for col in (9,10,11,12,17):put(exact,col,0.)
        put(exact,13,120.);put(exact,14,2.6);put(exact,8,gen.choice([0.,.2,.4,.6,.8],n))
        z[:,15]=z[:,0];z[:,16]=500
        # Upward and downward switches. No reset of mechanical state.
        up=(U(0,1)<.55) if not tag.startswith('load')else np.full(n,tag=='load1')
        put(change,0,np.where(up,U(.004,.010),U(.014,.019)))
        put(change,15,np.where(up,U(.015,.0195),U(.0038,.010)))
        put(change,16,gen.integers(23,45,n))
        kind[hard]=1;kind[change]=2;kind[exact]=3;kind[paired]=4
        if paired.any():
            j=idx[paired]
            leader=j-j%4
            idx[j]=leader
            z[j]=z[leader];x[j]=x[leader];u[j]=u[leader];eps[j]=eps[leader]
            side=np.sign(x[j,-1:])
            short=gen.integers(3,9,n);long=gen.integers(13,21,n)
            if tag=='idle1':short[:]=5;long[:]=17
            if tag=='idle2':short[:]=2;long[:]=24
            duration=np.where(j%4<2,short[leader],long[leader])
            stop=43-duration
            tick=np.arange(48)[None]
            mask=(tick>=stop[:,None]-6)&(tick<stop[:,None])
            amp=U(.055,.111)[leader,None]
            x[j]=np.where(tick>=13,0.,x[j])
            x[j]+=mask*np.where(j[:,None]%2==0,-1.,1.)*side*amp
            x[j,43:]=np.linspace(.2,1,5)*side*U(.015,.094)[leader,None]
    elif tag=='stream':
        z[:,16]=gen.integers(60,147,n)
    return z,x,u,eps,idx,paired,kind
def make(tag):
    f=label(tag)
    if f.with_suffix('.json').exists():read(tag,['commands']);return
    z,x,u,eps,idx,paired,kind=simulate(tag)
    h,y=m.simulate(z,x,u)
    np.testing.assert_array_equal(y[:,1,:2],y[:,3,:2])
    if paired.any():
        assert paired.sum()%4==0
        for data in (z,u,eps,x[:,-5:]):
            q=data[paired].reshape(-1,4,*data.shape[1:])
            assert (q==q[:,:1]).all()
    rx=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
    view=dict(commands=x,rx=rx,valid=np.ones_like(rx),plans=u,truth=y[...,:6],params=z)
    if tag=='stream':view['history']=h
    if tag=='pilot':
        fine=m.simulate(z,x,u,8)[1]
        diff=float(1000*np.mean((fine[...,3]-y[...,3])**2)**.5)
        assert diff<.025
        co.write(D/'reports'/'numerics.json',dict(rms_mrad=diff,n=len(y)))
    co.save(f,group=idx,paired=paired,kind=kind,**{k:a.astype('f')for k,a in view.items()})
    info=dict(sig=stamp(tag),sha=co.sha(f),rows=len(x),parents=len(set(idx)),paired_rows=int(paired.sum()))
    co.write(f.with_suffix('.json'),info)
    print('READY',tag,len(x),info['parents'],flush=True)
def main():
    co.verify()
    with (D/'state'/'generate.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert len(set(a[0]for a in TAGS.values()))==len(TAGS)
        for k in ('stream',*ORDER):make(k)
        from hashlib import sha256
        seen=set()
        for tag in TAGS:
            x=read(tag,['commands'])['commands']
            a=len(seen);seen.update(sha256(row.tobytes()).digest()for row in x)
            assert len(seen)-a==len(x)
        co.write(D/'state'/'generated.json',dict(code=sign(),unique=len(seen),tags={
            tag:json.loads(label(tag).with_suffix('.json').read_text())for tag in TAGS}))
if __name__=='__main__':main()
