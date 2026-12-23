"""Continuous ABC development teachers. One uninterrupted motor, multiple counterfactual cuts."""
import numpy as np
import time,sys,os,fcntl,json,hashlib
from pathlib import Path
import p1m as m
import p1p_data as old
from p1m import co,p
D=co.RUN/'p1r'
for folder in ('state','raw','base','bend','pack','world','logs','tmp','models','pred','reports','resume'):
    (D/folder).mkdir(exist_ok=True,parents=True)
START=48
CUTS=(80,112,160)
T=CUTS[-1]
TRAIN=tuple(f't{i:02}'for i in range(16))
TEST=('normal','heavy','far','up','down','rest24','rest60','exact')
TAGS={'pilot':(398000,512),'valid':(398001,2048),'probe':(398002,2048),
      **{k:(398010+i,4096)for i,k in enumerate(TRAIN)},
      **{k:(398100+i,2048)for i,k in enumerate(TEST)}}
ORDER=('pilot','valid','probe',*TEST,*TRAIN)
SCALE=np.array([.08,3.,1.7,.08,1.5,1.7],dtype='f')
def sign():return [co.sha(__file__),*old.sign()]
def path(tag):return D/'raw'/(tag+'.npz')
def load(tag,fields=None):
    f=path(tag);rec=json.loads(f.with_suffix('.json').read_text())
    assert rec['sha']==co.sha(f) and rec['sig']==[tag,*TAGS[tag],*sign()]
    with np.load(f,allow_pickle=False)as ar:return {k:ar[k]for k in (fields or ar.files)}
def sample(tag):
    seed,n=TAGS[tag]
    parents=n//2
    rng=np.random.default_rng([seed,402]);U=lambda a,b:rng.uniform(a,b,parents)
    pair=lambda x:np.repeat(x,2,axis=0)
    # One shared command/noise stream per pair, one controlled intervention differs.
    if tag in TEST:kind=np.full(parents,TEST.index(tag))
    elif tag=='probe':kind=rng.choice([0,1,3,4],parents,p=[.1,.1,.4,.4])
    else:kind=rng.choice([0,1,3,4,5,7],parents,p=[.32,.16,.12,.12,.18,.10])
    def draw(label,flag,offset):
        # Private generator table, never used as a predictor feature.
        old.TAGS[label]=(seed+offset,parents,flag)
        return old.simulate(label)
    a,x0,*_=draw('baselineR',0,4000)
    b=draw('mixR',0,8000)[0]
    e=draw('exactR',8,12000)[0]
    hard=np.isin(kind,[1,4])|((kind==5)&(U(0,1)<.5))
    z=np.where(hard[:,None],b,a)
    if tag=='far':z=draw('far',0,16000)[0]
    z=np.where((kind==7)[:,None],e,z)
    z[:,16]=500
    z[:,0]=np.where(kind==3,U(.0039,.009),z[:,0])
    z[:,0]=np.where(kind==4,U(.015,.019),z[:,0])
    z[:,15]=z[:,0]
    z=pair(z)
    # For stationary devices vary one physical quantity only. For changed devices
    # twin 0 keeps its load, twin 1 changes inertia after the first forecast ends.
    stationary=(kind==0)|(kind==1)|(kind==2)
    z[1::2,4]=np.where(stationary,z[1::2,4]*.55,z[1::2,4])
    z[1::2,8]=np.where(kind==7,np.where(z[::2,8]>.39,.2,.6),z[1::2,8])
    switch=np.isin(kind,[3,4])
    change=rng.integers(92,112,parents) if tag!='probe' else rng.integers(108,113,parents)
    z[1::2,16]=np.where(switch,change,500)
    z[1::2,15]=np.where(kind==3,U(.015,.0195),np.where(kind==4,U(.0039,.0095),z[1::2,0]))
    t=np.arange(T)[None];c=lambda v:v[:,None]
    cmd=c(U(.025,.085))*np.sin(t*c(U(.23,1.2))+c(U(-1,1)))+c(U(.02,.09))*np.sin(.29*t+c(U(-1,1)))
    cmd[:,:48]=x0
    for cut in CUTS:
        direction=rng.choice([-1,1],parents)
        cmd[:,cut-5:cut]=c(direction*U(.02,.105))*np.linspace(.15,1.,5)
    # Long rest with matched restart. Fixed test gaps 480 and 1200 ms.
    rest=np.isin(kind,[5,6])
    durations=np.where(kind==6,60,np.where(kind==5,24,0))
    if tag not in TEST:durations=np.where(rest,rng.integers(3,49,parents),0)
    joint=pair(cmd)
    if rest.any():
        j=np.flatnonzero(pair(rest))
        gap=pair(durations)[j]
        stop=T-5-gap
        side=np.sign(joint[j,-1:])
        pulse=pair(U(.052,.11))[j,None]
        # Identical prefix and suffix within each pair.
        joint[j]=np.where((t>=stop[:,None]-7)&(t<T-5),0.,joint[j])
        joint[j]+=((t>=stop[:,None]-7)&(t<stop[:,None]))*np.where(j[:,None]%2,1.,-1.)*side*pulse
    plans=[]
    for cut in CUTS:
        sign=np.sign(cmd[:,cut-1:cut]);s=np.arange(10)
        amp=c(U(.014,.085))*sign
        rev=-amp*np.exp(-s/c(U(2.2,4.6)))
        plans.append(pair(np.stack([rev*0,rev,rev*c(U(1.35,1.95)),rev+.82*amp*((s>=2)&(s<5))],1)))
    eps=pair(rng.normal(size=(parents,T,3))*p.SIGMA)
    # The probe study compares a four-tick wait and matched opposing pulses. Fixed before any outcome.
    w=np.zeros((n,3,4));w[:,1]=[.045,.045,-.022,0.]
    w[:,2]=-w[:,1]
    if tag!='probe':
        # Some training windows include the same type of excitation, with random direction.
        which=pair(rng.choice(3,parents))
        mask=pair((U(0,1)<.35)&~rest)
        joint[mask,112:116]=w[np.arange(n),which][mask]
    return z,joint,np.stack(plans,1),eps,pair(kind),pair(durations),w
def make(tag):
    f=path(tag)
    if f.with_suffix('.json').exists():load(tag,['commands']);return
    z,u,plans,eps,kind,rest,probe=sample(tag)
    ticks=[];last=None
    for j,cut in enumerate(CUTS):
        h,y=m.simulate(z,u[:,:cut],plans[:,j])
        if last is not None:np.testing.assert_array_equal(last,h[:,:len(last[0])])
        last=h;ticks.append(y[...,:6])
    rx=np.rint((h[:,:,:3]+eps)/p.UNIT)*p.UNIT
    target=np.stack(ticks,1)
    assert np.array_equal(plans[::2],plans[1::2])
    switch=np.isin(kind[::2],[3,4])
    np.testing.assert_array_equal(rx[::2,:92][switch],rx[1::2,:92][switch])
    np.testing.assert_array_equal(target[::2,0][switch],target[1::2,0][switch])
    np.testing.assert_array_equal(target[:,:,1,:2],target[:,:,3,:2])
    values=dict(commands=u,rx=rx,plans=plans,history=h[:,:,:6],truth=target,group=kind,rest=rest,change=z[:,16])
    if tag=='probe':
        packets=[];labels=[];future=[]
        for i in range(3):
            new=np.concatenate([u[:,:112],probe[:,i]],1)
            g,v=m.simulate(z,new,plans[:,1])
            np.testing.assert_array_equal(g[:,:112],h[:,:112])
            packets.append(np.rint((g[:,-4:,:3]+eps[:,112:116])/p.UNIT)*p.UNIT)
            labels.append(g[:,-4:,:6]);future.append(v[...,:6])
        values.update(probe=probe,probe_rx=np.stack(packets,1),probe_label=np.stack(labels,1),probe_truth=np.stack(future,1))
    if tag=='pilot':
        fine=m.simulate(z,u,plans[:,2],8)[1]
        rms=float(np.sqrt(np.mean((fine[...,3]-target[:,2,:,:,3])**2))*1.e3)
        assert rms<.03
        co.write(D/'reports'/'pilot_mesh.json',dict(n=len(u),rms_mrad=rms,source=sign()))
    co.save(f,**{k:a.astype('f')for k,a in values.items()})
    co.write(f.with_suffix('.json'),dict(sig=[tag,*TAGS[tag],*sign()],sha=co.sha(f),parents=len(u)//2))
    print('READY',tag,len(u)//2,flush=True)
def main():
    co.verify()
    with (D/'state'/'generate.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seen=set()
        for tag in ORDER:
            make(tag)
            history=load(tag,['commands'])['commands'][::2]
            before=len(seen)
            seen.update(hashlib.sha256(x.tobytes()).digest()for x in history)
            assert len(seen)==before+len(history)
        co.write(D/'state'/'generated.json',dict(code=sign(),parents=len(seen),files={k:co.sha(path(k))for k in ORDER}))
if __name__=='__main__':main()
