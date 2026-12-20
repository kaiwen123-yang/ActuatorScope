"""AK60-inspired single-axis interface stresses. No hardware or communication code."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import p17_drive as sim
from p17_drive import OUT, ROOT, hash_file

SEED, N = 18122001,128
HERE = Path(__file__).resolve()
CPP = HERE.parent/"deploy/p18_axis.cpp"
WORK = ROOT/"local/p18"
ROTOR, DIRECT, FINE = np.deg2rad([.1/6,.1,.01])
# Angle least significant bit, receive opportunity spacing (ms), off-catalogue drive.
CASES = dict(legacy=(0.,1,False),rotor=(ROTOR,1,False),direct=(DIRECT,1,False),
             fine=(FINE,1,False),slow=(ROTOR,4,False),outside=(ROTOR,1,True),
             coarse_out=(DIRECT,1,True),slow_out=(ROTOR,4,True))


def config():
    return dict(seed=SEED,parents=N,hardware=False,conditions={k:list(v) for k,v in CASES.items()},
                base=sim.config(),driver=hash_file(HERE),search=hash_file(CPP),
                protocol="37b84fdb506cf1a1f6dadd7a961cb68af47b0696")


def build():
    with patch.object(sim,"SOURCE",CPP):
        e=sim.build()
    e.lib.axis18_init.argtypes=[ct.c_void_p,ct.c_void_p]
    e.lib.axis18_init.restype=ct.c_int
    return e


def observe(tr,u,quant,known,rng,unit,period):
    n,h=u.shape
    age=np.repeat(rng.integers(1,4,size=(n//2,h)),2,axis=0)
    src=np.maximum(np.maximum.accumulate(np.arange(h)-age,axis=1),0)
    src=src[:,np.arange(h)//period*period]
    repeat=np.diff(src,axis=1,prepend=-1)==0
    scales=np.array([unit,.01])
    z=np.repeat(rng.normal(0,.15,(n//2,h,2)),2,axis=0)
    reading=np.rint(tr[:,:,:2]/scales+z)*scales
    a,i=reading[np.arange(n)[:,None],src].transpose(2,0,1)
    unavailable=np.arange(h)<(3 if period==1 else 4)
    a[:,unavailable],i[:,unavailable]=u[:,:1],0.
    repeat[:,unavailable]=True
    return np.stack([u,a,np.diff(a,axis=1,prepend=a[:,:1])*1000,np.full_like(a,.002),
                     repeat,i,np.full_like(a,unit),np.zeros_like(a)],axis=2)


def sample(name,start):
    from p16_shadow import data,disturbance
    import p13_contact_menu as menu
    unit,period,outside=CASES[name]
    orig=menu.hp.independent_design
    default=menu.plant.receive
    def design(pid,seed):
        row=orig(pid,seed)
        if outside:
            r=np.random.default_rng([seed,pid,1801])
            row[1][:,10]=r.uniform(.2,1.,4).repeat(2)
            row[1][:,11]=np.exp(r.uniform(np.log(4.),np.log(26.),4)).repeat(2)
            row[1][:,12]=np.exp(r.uniform(np.log(800.),np.log(14000.),4)).repeat(2)
        return row
    def rx(*args):
        return observe(*args,unit,period) if unit else default(*args)
    with patch.dict(data.SPLITS,{"axis18":(SEED,N)}),patch.object(
            menu.hp,"independent_design",design),patch.object(menu.plant,"receive",rx):
        d,u=data.raw("axis18",start,8)
    s,z=disturbance(d,SEED)
    if unit:
        assert (d["rx"][:,:,7]==0).all() and (d["rx"][:,:,6]==unit).all()
        active=d["rx"][:,:,4]==0
        assert (active[:,np.arange(240)%period!=0]==0).all()
        np.testing.assert_allclose(d["rx"][:,:,5][active]/.01,
                                   np.rint(d["rx"][:,:,5][active]/.01),atol=1e-10)
    v=[d["rx"][:,:,0],d["ref"],s,z,d["params"][:,:10],d["params"][:,13:]]
    digest=hashlib.sha256(b"".join(a.tobytes() for a in v)).hexdigest()
    latent=hashlib.sha256(d["params"].tobytes()+d["cut"].tobytes()).hexdigest()
    return d,u,s,z,digest,latent


class Receiver:
    """Private branch physics. Source indices are only used to deliver delayed packets."""
    def __init__(self,d,i,s,z,unit,period):
        self.x=d["cut"][i:i+1].copy()
        self.p=d["params"][i:i+1]
        self.plan,self.gain=d["plan"][i],d["gain"][i]
        self.angle,self.current=d["rx"][i,-1,[1,5]]
        self.src,self.z,self.period=s,z,period
        self.scale=np.array([unit,.01])
        self.raw=np.empty((200,2))
        self.t,self.last=0,-1

    def step(self,j):
        from p16_shadow import data
        t=self.t
        u=self.plan[j,t:t+17]
        y,end,tr=data.fam.simulate(self.x,self.p,u[None,None],self.gain[j:j+1,None],True)
        self.x=end[:,0]
        self.raw[t:t+len(u)]=tr[0,0,:,:2]
        packet=np.empty((len(u),8))
        for k,cmd in enumerate(u):
            now=t+k
            old=self.angle
            valid=now>=3 and now%self.period==0 and self.src[now]>self.last
            if valid:
                self.last=int(self.src[now])
                assert 0<=self.last<now
                self.angle,self.current=np.rint(self.raw[self.last]/self.scale+self.z[self.last])*self.scale
            packet[k]=[cmd,self.angle,(self.angle-old)*1000,.002,not valid,
                       self.current,self.scale[0],0]
        self.t+=len(u)
        return packet,y[0,0]


def policy(e,rx,plan,gain,ref,pre,method,step):
    from p16_shadow import rt
    pkt=rt.packets(rx[200:],40)
    a,b,c=np.empty((49,200)),np.empty((4,16)),np.empty(4)
    actions,values,last=[],[],0
    with rt.Observer(e,rx[:200],plan,gain,ref,pre,cut=200,signed=False,events=False) as m:
        k=(e.lib.axis18_init(m.ptr,pkt.ctypes.data) if method==8 else
           e.lib.drive17_init(m.ptr,pkt.ctypes.data,method))
        assert k==(200 if method==0 else 240)
        for t in range(0,200,17):
            j=e.lib.drive17_next(m.ptr,t,last,pkt.ctypes.data,4 if method==8 else method,
                                 a.ctypes.data,b.ctypes.data,c.ctypes.data)
            assert 0<=j<49
            if t==0:
                m.ready=True
                f=m.features()
                loss=f["weight"]@(np.sqrt(1.+(f["innovation"]/3.)**2)-1.).mean((1,2))
                pair=j
            last=j//7
            actions.append(last)
            raw,y=step(last)
            values.append(y)
            pkt=rt.packets(raw,len(raw))
    return actions,np.concatenate(values),loss,pair,a


def run(e,name,start):
    from p16_shadow import SelectedPlant,replay
    from p13_data import truth49
    t0=monotonic()
    d,pre,s,z,digest,latent=sample(name,start)
    unit,period,_=CASES[name]
    acts=np.empty((64,3,12),np.uint8)
    y=np.empty((64,3,200))
    loss=np.empty((64,3))
    pairs=np.empty((64,3),np.uint8)
    pred=np.empty((64,3,49,200))
    for i in range(64):
        for col,method in enumerate((0,4,8)):
            if unit:
                obj=Receiver(d,i,s[i],z[i],unit,period)
            else:
                obj=SelectedPlant(d,i)
                obj.source,obj.noise=s[i],z[i]
                obj.stale=np.diff(s[i],prepend=-1)==0
                obj.stale[:3],obj.stale[3]=True,False
            args=[d[k][i] for k in ("rx","plan","gain","ref")]
            row=policy(e,*args,pre[i],method,obj.step)
            acts[i,col],y[i,col],loss[i,col],pairs[i,col],pred[i,col]=row
            if not unit and start==0 and i<2 and col<2:
                old=SelectedPlant(d,i)
                old.source,old.noise=s[i],z[i]
                old.stale=np.diff(s[i],prepend=-1)==0
                old.stale[:3],old.stale[3]=True,False
                choices,track,*_=sim.execute(e,*args,pre[i],method,old.step)
                np.testing.assert_array_equal(track,y[i,col])
                np.testing.assert_array_equal(np.array(choices)//7,acts[i,col])
    ids=np.arange(64)[:,None]
    idx=np.where(loss[:,1:]<=.25*loss[:,:1],[1,2],0)
    chosen=np.concatenate([acts,acts[ids,idx]],1)
    check=replay(d,chosen)
    np.testing.assert_array_equal(check[:,:3],y)
    np.testing.assert_array_equal(check[:,3:],y[ids,idx])
    # Only after the policy trajectories have been fixed.
    truth=truth49(d)*1000
    price=np.sqrt(((truth-1000*d["ref"][:,None])**2).mean(2))
    regret=np.take_along_axis(price,pairs,axis=1)-price.min(1)[:,None]
    err=pred-truth[:,None]
    effect=np.sqrt(((err[:,:,1:]-err[:,:,:1])**2).mean((2,3)))
    scores=1000*np.sqrt(((check-d["ref"][:,None])**2).mean(2))
    out=dict(cost=scores,loss=loss,action=acts,regret=regret,effect=effect,
             valid=(d["rx"][:,:,4]==0).sum(1).astype(np.uint8),
             inputs=np.array([digest]),plant=np.array([latent]))
    assert all(np.isfinite(out[k]).all() for k in ("cost","loss","effect","regret"))
    print(name,start,"PASS",round(monotonic()-t0,2),flush=True)
    return out


def part(name,start,e=None):
    p=WORK/f"{name}_{start}.npz"
    meta=p.with_suffix(".json")
    cfg=dict(config=config(),name=name,start=start)
    if e is not None and not meta.exists():
        result=run(e,name,start)
        with p.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,**result)
        p.with_suffix(".tmp").replace(p)
        meta.write_text(json.dumps(dict(cfg,sha=hash_file(p))))
    assert json.loads(meta.read_text())==dict(cfg,sha=hash_file(p))
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--pilot",action="store_true")
    cli.add_argument("--collect",action="store_true")
    args=cli.parse_args()
    if args.collect:
        out={}
        for name in CASES:
            parts=[part(name,i) for i in range(0,N,8)]
            for k in parts[0]:
                out[name+"_"+k]=np.concatenate([v[k] for v in parts])
        dest=OUT/"p18_axis.npz"
        np.savez_compressed(dest,**out)
        dest.with_suffix(".json").write_text(json.dumps(dict(config(),sha=hash_file(dest)),
                                             indent=2,sort_keys=True)+"\n")
        print("PASS 128 parts")
    else:
        assert 0<=args.worker<args.jobs
        WORK.mkdir(parents=True,exist_ok=True)
        e=build()
        jobs=[(p,i) for i in range(0,8 if args.pilot else N,8) for p in CASES]
        for p,i in jobs[args.worker::args.jobs]:
            part(p,i,e)
