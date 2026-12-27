"""Causal, equal-support histories for motor-side observation updates at 1 kHz."""
from base39 import *
import balance39 as flow
from balance39 import bench,K,J,B,TICKS,CASES

ROOT=OUT/"instant"
for sub in ("fit","held","report","proof"):
    (ROOT/sub).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"
HIST=flow.ROOT/"frozen.json"
CHECK=ROOT/"proof/inputs.json"
VIEWS=bench.VIEWS
NAMES=("drive_mrad","load_mrad","current_A","shaft_Nm")
MODES=("raw","moments","terms","weak","project","blind")
ALL=(*MODES,"ridge","hold")
SET=[(m,s) for s in SEEDS for m in MODES]+[("ridge",0),("hold",0)]
HORIZONS=flow.LAGS[:4]
SCALE=np.array([.01,.01,.5,.4])
PRIOR=np.array([1.,.10]*4)


def source():
    return {**flow.source(),**signed(__file__,SRC/"base39.py",CODE/"tools/r38/core38.py")}


def shard(part,first,labels=False):
    assert (part,first)in CASES
    tag=flow.files(part,first)[2]
    assert read(HIST)["records"][tag.name]==sha(tag)
    x=flow.get(part,first,labels)
    assert set(x)==({"now","reference","terminal_velocity"}if labels else {"history","projections"})
    return x


def audit(x):
    # Recover integer sensor counts, use the exact measurement resolution and
    # recompute each projection from the 100 received rows only.
    h=x["history"]
    y=x["projections"][...,:4,:]
    assert h.shape==(256,5,4,100,8)and y.shape==(256,5,4,4,10)
    maximum=0
    for a in range(0,256,8):
        for i,res in enumerate(bench.RES):
            v=h[a:a+8,i]
            np.testing.assert_array_equal(v[:,:,:,3:5],np.repeat(v[:1,:,:,3:5],8,axis=0))
            assert (v[...,7]==int(i==1)).all()
            if i!=1:
                assert (np.rint(v[...,3]*1000)==2).all()
            for j in range(4):
                fresh=v[0,j,:,4]==0.
                age=np.rint(1000*v[0,j,:,3])
                for r,dt in enumerate(HORIZONS):
                    use=flow.endpoints(fresh,99,dt)
                    maximum=max(maximum,99-int(use[0]))
                    # Recover both clocks from visible tick and allowed age only.
                    clock=use-age[use].astype("d")
                    drive=np.rint(v[:,j,:,1].astype("d")[:,use]/res)*res
                    current=np.rint(v[:,j,:,5].astype("d")[:,use]*100.)*.01
                    law=flow.linear(drive,current,clock)
                    ext=np.broadcast_to([clock[-1]-clock[0],99-clock[-1],len(use)],(8,3))
                    np.testing.assert_allclose(np.column_stack((law,ext)),y[a:a+8,i,j,r],atol=2.e-9,rtol=0.)
    return maximum


def observe(x,mode):
    assert set(x)=={"history","projections"} and mode in ALL
    h=x["history"].reshape(-1,100,8).copy()
    h[:,0,2]=0.
    r=x["projections"][...,:4,:].reshape(-1,4,10)
    missing=h[:,:,4].astype(bool)
    lb=99-np.where(missing,-1,np.arange(100)).max(1)
    assert (lb<99).all()
    a=h[:,-1,1].copy()
    i=h[:,-1,5].copy()
    if mode=="blind":
        h[:,:,5]=0.
        i[:]=0.
    base=np.stack([a,a,i,K*i],-1).astype("d")
    z=np.column_stack([a/.2,i/2.,lb/4.,r[:,0,8]/4.,(h[:,-1,0]-a)/.1])
    q=np.zeros((len(z),4,6))
    if mode not in ("blind","raw","hold","ridge"):
        q[:,:,0]=r[:,:,0]/1.2
        q[:,:,1]=r[:,:,6]/4.
        q[:,:,2]=(r[:,:,7]-np.array(HORIZONS))/2.
        q[:,:,3]=r[:,:,8]/4.
        q[:,:,4]=r[:,:,9]/np.array(HORIZONS)
        if mode=="terms":
            q[:,:,5]=r[:,:,2]/.4
        elif mode in ("weak","project"):
            q[:,:,5]=r[:,:,1]/1.2
    z=np.column_stack([z,q.reshape(len(a),-1)])
    # Uniform fixed scales, no per-view or per-group fitted statistics.
    h[:,:,0]=(h[:,:,0]-a[:,None])/.15
    h[:,:,1]=(h[:,:,1]-a[:,None])/.10
    h[:,:,2]/=5.
    h[:,:,3]=(h[:,:,3]-.002)*1000.
    h[:,:,5]/=2.
    h[:,:,6]/=.001
    assert np.isfinite(h).all()and np.isfinite(z).all()
    return h,z.astype("f"),base


def targets(x):
    assert set(x)=={"now","reference","terminal_velocity"}
    y=np.repeat(x["now"][:,None],5,axis=1).reshape(-1,4)
    aux=x["reference"][...,:4,1:3].reshape(-1,8)
    return y,aux


def views(part,mode,first_only=False):
    assert part in ("train","dev")
    rows=[]
    for p,k in CASES:
        if p==part:
            rows.append(observe(shard(part,k),mode))
            if first_only:
                break
    return tuple(np.concatenate(col) for col in zip(*rows,strict=True))


def teacher(part,first_only=False):
    assert part in ("train","dev")
    rows=[]
    for p,k in CASES:
        if p==part:
            rows.append(targets(shard(part,k,True)))
            if first_only:
                break
    return tuple(np.concatenate(col)for col in zip(*rows,strict=True))


def test():
    x=shard("train",0)
    v={}
    for m in ALL:
        v[m]=observe(x,m)
    for a,b in zip(v["weak"],v["project"]):
        np.testing.assert_array_equal(a,b)
    a=v["weak"][1][:,5:].reshape(-1,4,6).astype("d")
    b=v["terms"][1][:,5:].reshape(-1,4,6).astype("d")
    np.testing.assert_allclose(a[:,:,0]*1.2-B*a[:,:,1]*4.-.4*b[:,:,5],a[:,:,5]*1.2,atol=7.e-7,rtol=0.)
    rng=np.random.default_rng(390065)
    perm=rng.permutation(256)
    changed={k:q[perm].copy()for k,q in x.items()}
    changed["projections"][...,4,:]=np.nan
    changed["history"][...,0,2]=1.e6
    order=np.arange(len(a)).reshape(256,-1)[perm].ravel()
    for m in ALL:
        for lhs,rhs in zip(observe(changed,m),v[m]):
            np.testing.assert_array_equal(lhs,rhs[order])
    changed={k:q.copy()for k,q in x.items()}
    changed["history"][...,5]*=-1.
    changed["projections"][...,:7]*=-1.
    for a,b in zip(observe(changed,"blind"),v["blind"]):
        np.testing.assert_array_equal(a,b)
    print("one shard; latest permitted support (ms)",audit(x),flush=True)


def validate():
    assert read(HIST)["matched"]==40
    limits={}
    for part,k in CASES:
        v=shard(part,k)
        limits[f"{part}_{k:04d}"]=audit(v)
        print(part,k,list(limits.values())[-1],flush=True)
    write(CHECK,dict(source=source(),prior=sha(HIST),limits=limits,rows=len(limits)*256*5*4,
                     windows=len(limits)*256*5*4*4))


if __name__=="__main__":
    if sys.argv[1]=="queue":
        from jobs39 import job,run
        items=[job("support",["instant_data39.py","validate"],[CHECK],sources=[Path(flow.__file__)],
                  inputs=[HIST,OUT/"state/balance.report.json"])]
        run("instantinput",items,dict(cpu=1,gpu=1),check="--check"in sys.argv)
    else:
        {"test":test,"validate":validate}[sys.argv[1]]()
