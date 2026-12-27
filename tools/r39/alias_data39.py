"""Controlled dry-friction / external-torque equivalence. Only the teacher knows the law."""
from base39 import *
from functools import lru_cache
import ctypes as ct
import subprocess as sp
import fcntl
import torch as t
from core38 import SPEC
import sample39 as sample
import probe_data39 as probe
from sample39 import u,fit37
from base37 import SIGMA,UNIT
import probe_screen39 as screen
import laws37
import closed38 as sim
import control_audit38 as audit

F=OUT/"alias"
for f in ("data","kernel","label","state","model","pred","report"):
    (F/f).mkdir(parents=True,exist_ok=True)
PILOT="force_pilot"
TRAIN=tuple("force_train%02d"%j for j in range(16))
VALID=("force_watch0","force_watch1")
TEST=tuple("force_"+k for k in u.KINDS)
ALL=(PILOT,*TRAIN,*VALID,*TEST)
K={PILOT:"unknown"}
SPEC[PILOT]=(3906099,64,160,"alias")
for idx,(names,start) in enumerate(((TRAIN,3906100),(VALID,3906400),(TEST,3906500))):
    for j,name in enumerate(names):
        K[name]=u.KINDS[j if idx==2 else j%2]
        SPEC[name]=(start+j,512,160,"alias")
CUTS=((0,160),(0,168),(1,168))
PHASE=("common","forward","reverse")


def version():
    return {**sample.source(), **signed(__file__,screen.__file__,probe.__file__,audit.__file__,sim.__file__,laws37.__file__)}


def source(kind):
    # Sign of coordinate 23 encodes the teacher branch only. Positive is external.
    text=u.code(kind)
    replace=u.basic.replace_once
    extra="double off=external;"
    if kind in ("standard","variable"):
        extra+="if(external<0)off=-external*clamp(x.w/.04,-1.,1.);"
    else:
        extra+="if(external<0){double r=clamp(x.w/.08,-1.,1.);off=-external*(1.5*r-.5*r*r*r);}"
    text=replace(text,"double slip=abs(x.w)",extra+"\n double slip=abs(x.w)")
    text=replace(text,"*slip-external)/inertia","*slip-off)/inertia")
    text=replace(text,"double im=0,sm=0,ii=0,ss=0,qq=0,meanq=0;","double im=0,sm=0,ii=0,ss=0,qq=0,meanq=0,minw=x.w;")
    text=replace(text,"x=x.plus(a,dt/6)",'''minw=min(minw,min(x.w,min(x.w+.5*dt*a.w,min(x.w+.5*dt*b1.w,x.w+dt*c1.w))));
   x=x.plus(a,dt/6)''')
    text=replace(text,"cost[5]=meanq/n;","cost[5]=min(minw,x.w);")
    return replace(text,"void integrate38(","void integrate_alias(")


@lru_cache(None)
def compiled(kind):
    src=source(kind)
    so=F/"kernel"/(hashlib.sha256(src.encode()).hexdigest()[:20]+".so")
    with (F/"kernel"/"build.lock").open("a")as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if not so.exists():
            tmp=so.with_suffix(".part")
            sp.run(["g++","-O3","-fPIC","-std=c++17","-fopenmp","-ffp-contract=off",
                "-shared","-x","c++","-","-o",str(tmp)],input=src,text=True,check=True)
            tmp.replace(so)
    f=ct.CDLL(str(so)).integrate_alias
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*8
    f.restype=None
    return f


def simulate(kind,z,command,x=None,previous=None,start=0,sub=4):
    n,h=command.shape
    if x is None:
        x=np.zeros((n,10))
        previous=np.zeros(n)
    assert z.shape==(n,31)and x.shape==(n,10)and previous.shape==(n,)and h and sub in (4,8)
    args=[np.ascontiguousarray(a,"d")for a in (z,x,previous,command)]
    arrays=(np.empty((n,10)),np.empty((n,h,10)),np.empty((n,h,6)),np.empty((n,h,10)))
    compiled(kind)(n,h,start,sub,1,*[a.ctypes.data for a in (*args,*arrays)])
    assert all(np.isfinite(a).all()for a in arrays)
    return arrays


def make(tag):
    seed,n,L,_=SPEC[tag]
    rng=np.random.default_rng([390621,seed])
    p,x=u.basic.draw.devices(seed,n,L,rng.random(n)<.35,np.zeros(n,bool))
    p=np.column_stack([np.repeat(p,2,0),np.zeros(n*2)])
    p[:,16]=156
    amplitude=rng.uniform(.04,.15,n)
    amplitude[rng.permutation(n)[:n//8]]=0.
    p[::2,23]=amplitude
    p[1::2,23]=-amplitude
    x[:,130:140]=x[:,129,None]+np.arange(1,11)/10.*(-.112-x[:,129,None])
    x[:,140:148]=-.112
    x[:,148:]=-.112+.010*np.arange(1,13)
    suffix=np.stack((.018+.010*np.arange(8),.018-.014*np.arange(8)))
    plans=np.concatenate((np.broadcast_to(x[:,None],(n,2,L)),np.broadcast_to(suffix,(n,2,8))),2)
    assert abs(plans[:, :,130:]).max()<.15 and abs(np.diff(plans[:,:,129:],axis=-1)).max()<.047
    a=rng.uniform(.025,.082,(n,1))*rng.choice([-1.,1.],(n,1))
    tick=np.arange(20)[None]
    target=(a*(np.clip((tick+1)/6.,0.,1.)-1.7*np.clip((tick-10.)/8.,0.,1.))).astype("f")
    z=u.devices(tag,p,K[tag])
    noise=rng.normal(size=(n,188,3))*SIGMA
    return z,plans,target,noise,amplitude


def paths(tag):
    assert tag in ALL
    return [F/"data"/(tag+suffix) for suffix in (".view.npz",".teacher.npz",".json")]


def calfiles(tag):
    return [F/"data"/(tag+suffix) for suffix in (".cal.npz",".fit.json")]


def generate(tag):
    seed,n,L,_=SPEC[tag]
    k=K[tag]
    z,commands,ref,noise,amp=make(tag)
    previous=np.repeat(commands[:,0,:160],2,0)
    x,y,g,_=simulate(k,z,previous)
    base,raw,grid,_=u.simulate(k,z[::2],previous[::2],grid=True)
    np.testing.assert_array_equal(x[::2],base)
    np.testing.assert_array_equal(y[::2],raw)
    np.testing.assert_array_equal(g[::2,:,:5],grid[:,:,:5])
    identical=(g[::2,156:,5].min(1)>=(.04 if k in u.KINDS[:2]else .08))|(amp==0.)
    confirmed=(x[::2]==x[1::2]).all(1)&(y[::2]==y[1::2]).all((1,2))
    assert np.all(confirmed|~identical)
    nobs=np.repeat(noise,2,axis=0)
    qp,states,physical,lower=[],[],[],[]
    for j in range(2):
        new=np.repeat(commands[:,j,160:],2,0)
        x2,y2,g2,st=simulate(k,z,new,x,previous[:,-1],160)
        np.testing.assert_array_equal(st[:,-1],x2)
        full=np.concatenate((y,y2),1)
        packet=u.basic.ref.receive(full,nobs[:,:168])
        assert np.array_equal(packet[::2,:156],packet[1::2,:156])
        assert np.array_equal(full[::2][amp==0],full[1::2][amp==0])
        qp.append(packet)
        physical.append(full)
        lower.append(np.concatenate([g[...,5],g2[...,5]],1))
        states.append(np.concatenate([x[:,None],st],1))
    packet,raw,floor,hidden=[np.stack(a,1)for a in (qp,physical,lower,states)]
    np.testing.assert_array_equal(packet[:,0,:161],packet[:,1,:161])
    fv,fg,m=paths(tag)
    save(fv,cmd=np.repeat(commands,2,axis=0),packet=packet,ref=np.repeat(ref,2,axis=0))
    save(fg,z=z,x=hidden,tape=raw,noise=nobs[:,168:],minw=floor,load=amp,
         exact=confirmed,certified=identical)
    write(m,dict(source=version(),spec=SPEC[tag],kind=k,parents=n,visible=sha(fv),labels=sha(fg)))
    print(tag,n,k,flush=True)


def get(tag,gold=False):
    v,h,r=paths(tag)
    f=h if gold else v
    record=read(r)
    assert sha(f)==record["labels"if gold else "visible"] and record["source"]==version() and record["spec"]==list(SPEC[tag])
    return load(f)


def calibrate(tag):
    fit37.motor.setup()
    a=get(tag)
    fit=fit37.calibration(a["cmd"][::2,0,:48],a["packet"][::2,0,:48])
    f,r=calfiles(tag)
    compact={"fit_"+key:np.repeat(v,2,0)for key,v in fit.items()if key in ("param","normalized","residual","score")}
    save(f,**compact)
    write(r,dict(source=version(),data=sha(paths(tag)[0]),fit=sha(f)))
    print(tag,len(a["cmd"])//2,flush=True)


def calibration(tag):
    f,r=calfiles(tag)
    assert read(r)==dict(source=version(),data=sha(paths(tag)[0]),fit=sha(f))
    return load(f)


def distinct():
    prior=probe.previous
    seen,insert=prior.all_prior()
    for k in prior.REF:
        z,cmd,_,_,noise,*_=u.basic.design(k)
        y=u.previous.simulate(u.previous.parameters(z,k,"standard")[::2],cmd[::2,:48])[1]
        insert(cmd[::2,:48],u.basic.ref.receive(y,noise[::2,:48]))
    for pat in ("*standard.npz","*vary.npz"):
        for f in sorted((prior.Q/"data").glob(pat)):
            a=load(f,"cmd","packet")
            insert(a["cmd"][::2],a["packet"][::2])
    for k in (u.PILOT,*u.ACTIVE):
        a=u.data(k)
        if k in u.EXAM:
            insert(a["cmd"][0,::2],a["packet"][0,::2])
        else:
            insert(a["cmd"][::4],a["packet"][::4])
    for k in sample.mem.TAGS:
        a=sample.mem.data(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in sample.ALL:
        a=sample.data(k)
        insert(a["cmd"][0,::2],a["packet"][0,::2])
    for k in (probe.PILOT,*probe.TAGS):
        a=probe.view(k)
        insert(a["cmd"][0],a["packet"][0])
    before=len(seen)
    assert before==201632
    for k in ALL:
        a=get(k)
        insert(a["cmd"][::2,0],a["packet"][::2,0])
    assert len(seen)==212960,(len(seen),before)
    write(F/"state/split.json",dict(count=len(seen),initial=before,added=len(seen)-before,
                tags={k:sha(paths(k)[-1])for k in ALL}))
    print(before,len(seen))


def pilot():
    generate(PILOT)
    u0=get(PILOT)
    h=get(PILOT,True)
    print("common",h["exact"].sum(),"cert",h["certified"].sum(),"null",int((h["load"]==0.).sum()))
    for arm in range(2):
        z=h["z"]
        x0=simulate(K[PILOT],z,u0["cmd"][:,arm])[1]
        np.testing.assert_array_equal(h["tape"][:,arm],x0)
        y=simulate(K[PILOT],z,u0["cmd"][:,arm],sub=8)[1]
        q=abs(y-x0).max((0,1))
        print(arm,"gap",q.tolist(),flush=True)
        assert q[3]<.0005 and q[4]<.06
    calibrate(PILOT)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="pilot":
        pilot()
    elif mode=="cal":
        calibrate(sys.argv[2])
    elif mode=="split":
        distinct()
    else:
        generate(mode)
