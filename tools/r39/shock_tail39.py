"""Audit already disclosed tail failures without changing any policy or simulator receipt."""
from base39 import *
import coupling39 as repeated
from math import comb
from jobs39 import job,run
from coupling39 import KINDS,LOOP,SPEC,u,profile,replay,sim,audit

ROOT=OUT/"shock"
ROOT.mkdir(exist_ok=True)
GROUPS=("inertia","friction","transmission","delay")
LIMIT=.25
THRESHOLDS=(.01,.05,.1,LIMIT,.5,1.)
CORE=OUT/"state/coupling.report.json"
CHECK=ROOT/"shock_check.json"
STATIC=[Path(m.__file__)for m in (repeated,replay,u,sim,audit)]


def source():
    return {**repeated.origin(),**signed(__file__,*STATIC)}


def variation(z,k):
    # In this scenario only these four blocks change at the unknown future tick.
    assert z.shape[-1]==31 and (z[:,23]==0.).all()
    p=z.copy()
    if not k&1:
        p[:,15]=p[:,0]
    if not k&2:
        p[:,18]=p[:,4]
        p[:,21]=p[:,5]
    if not k&4:
        p[:,19]=p[:,1]
        p[:,20]=p[:,2]
    if not k&8:
        p[:,22]=p[:,6]
    return p


def account(seq,z,h,v):
    ref=v["ref"][:,:20].astype("d")
    c=sim.costs(seq,ref,h["past"])
    for j in range(seq.shape[1]):
        np.testing.assert_allclose(c[:,j],audit.recompute(seq[:,j],h["past"],ref),atol=1.e-9,rtol=0.)
    d=c-c[:,:1]
    d[:,:,0]*=-1.
    return d,c


def replay_finer(v,h,cmd,kind,sub):
    # The commands are fixed here. This checks integration only, without changing
    # the sensor packets that produced those commands.
    n,k,H=cmd.shape
    rep=lambda a:np.repeat(a,k,0)
    q=cmd.reshape(n*k,H)
    _,y,g,_=u.simulate(kind,rep(h["z"]),q,rep(h["x"]),rep(v["cmd"][:,-1]),160,sub,True)
    result=np.concatenate((q[...,None],y[...,:6],g),-1)
    return result.reshape(n,k,H,13)


def contribution(matrix):
    z=np.empty((len(matrix),4))
    for i in range(4):
        left=[k for k in range(16)if not k&(1<<i)]
        coeff=np.array([1./(4*comb(3,p.bit_count())) for p in left])
        right=[k+(1<<i)for k in left]
        z[:,i]=(matrix[:,right]-matrix[:,left])@coeff
    np.testing.assert_allclose(z.sum(1),matrix[:,-1]-matrix[:,0],atol=1.e-11)
    return z


def cell(tag):
    main=repeated.get(tag,"main")
    natural=repeated.get(tag,"dev")
    delta=main["cost"]-natural["cost"]
    high=delta[...,11]
    p,r,i=np.where(high>LIMIT)
    stats=[]
    for cutoff in THRESHOLDS:
        rows=high>cutoff
        parents=rows.reshape(4,8,512,2).any((0,1,3))
        stats.append(dict(group=tag,case=SPEC[tag][3],cutoff=cutoff,positions=high.size,
              triggers=int(rows.sum()),parents=512,affected=int(parents.sum()),maximum=high.max()))
    results=[]
    timelines=[]
    if not len(p):
        return stats,results,timelines
    assert SPEC[tag][3]=="future"
    v0=repeated.data(tag)
    h0=repeated.data(tag,True)
    for g,kind in enumerate(KINDS):
        k=p==g
        if not k.any():
            continue
        pairs=r[k],i[k]
        ids=(g,*pairs)
        n=k.sum()
        v={key:q[g,i[k]]for key,q in v0.items()}
        h={key:q[g,i[k]]for key,q in h0.items()}
        noise=np.stack([h0["noise"][g,:, :20]]+[repeated.repeat_noise(tag,j)for j in range(1,8)])
        h["noise"]=noise[pairs]
        z=h["z"]
        event=z[:,16].astype(int)-160
        assert ((event>=0)&(event<20)).all()
        before=main["first"][ids]
        final=main["applied"][ids]
        prior=np.arange(20)[None]<=event[:,None]
        plans=np.stack([np.zeros_like(final),final,before,np.where(prior,final,0.),np.where(prior,0.,final)],1)
        y=replay.replay(kind,v,h,plans)
        d,c=account(y,z,h,v)
        np.testing.assert_array_equal(y[:,0,:,0],natural["command"][ids])
        np.testing.assert_array_equal(y[:,1,:,0],main["command"][ids])
        np.testing.assert_allclose(c[:,0],natural["cost"][ids],atol=1.e-9,rtol=0.)
        np.testing.assert_allclose(c[:,1],main["cost"][ids],atol=1.e-9,rtol=0.)
        a=replay_finer(v,h,y[...,:2,:,0],kind,4)
        np.testing.assert_array_equal(a,y[:,:2])
        b=replay_finer(v,h,y[:,:2,:,0],kind,8)
        fine,_=account(b,z,h,v)
        cube=[]
        for code in range(16):
            variant=dict(h,z=variation(z,code))
            tr=replay.replay(kind,v,variant,plans[:,:2])
            np.testing.assert_array_equal(tr[:,:,:,0][:,:,0],y[:,:2,0,0])
            first=(np.arange(20)[None,:]<=event[:,None])
            for side in range(2):
                np.testing.assert_array_equal(tr[:,side,:,0][first],y[:,side,:,0][first])
            e,_=account(tr,variant["z"],variant,v)
            cube.append(e[:,1,11])
            if code==0:
                unshifted=variant["z"].copy()
                unshifted[:,16]=5000.
                none=replay.replay(kind,v,dict(h,z=unshifted),plans[:,:2])
                np.testing.assert_array_equal(tr,none)
        values=np.column_stack(cube)
        np.testing.assert_allclose(values[:,-1],d[:,1,11],atol=1.e-10)
        parts=contribution(values)
        first=(abs(y[:,1,:,0]-y[:,0,:,0])>1.e-7).argmax(1)
        worst=y[:,1,:,11].argmax(1)
        for j,(repeat,row)in enumerate(zip(*pairs,strict=True)):
            details=dict(group=tag,program=kind,parent=int(row//2),arm=int(row%2),noise=int(repeat))
            results.append(dict(**details,onset=int(event[j]),first=int(first[j]),peak_tick=int(worst[j]),
                 mass0=z[j,0],mass1=z[j,15],gear0=z[j,1],gear1=z[j,19],delay0=z[j,6],delay1=z[j,22],
                 choices="-".join(map(str,main["proposal"][ids][j])),base_peak=c[j,0,11],actual_peak=c[j,1,11],
                 rise=d[j,1,11],fine_rise=fine[j,1,11],sample_rise=d[j,1,3],current_rise=d[j,1,9],
                 gain_mrad=d[j,1,0],first_only=d[j,2,11],stop_at_change=d[j,3,11],late_offsets=d[j,4,11],
                 no_change=values[j,0],**dict(zip(GROUPS,parts[j],strict=True)),
                 **{f"subset_{l}":values[j,l]for l in range(16)}))
            for idx in range(20):
                timelines.append(dict(**details,tick=idx,onset=event[j],reference=v["ref"][j,idx],
                      offset=final[j,idx],default_u=y[j,0,idx,0],issued=y[j,1,idx,0],
                      default_tau=y[j,0,idx,5],tau=y[j,1,idx,5],default_peak=y[j,0,idx,11],
                      peak=y[j,1,idx,11],default_current=y[j,0,idx,9],current=y[j,1,idx,9]))
    return stats,results,timelines


def report():
    sizes=[]
    records=[]
    detail=[]
    for tag in LOOP:
        a,b,c=cell(tag)
        sizes+=a
        records+=b
        detail+=c
        print(tag,len(b),flush=True)
    keys=sorted(set((v["group"],v["parent"])for v in records))
    summary=[]
    for tag,parent in keys:
        x=[v for v in records if (v["group"],v["parent"])==(tag,parent)]
        summary.append(dict(group=tag,parent=parent,examples=len(x),drivers=len(set(v["program"]for v in x)),
           start=x[0]["onset"],maximum=max(v["rise"]for v in x),
           **{k:np.mean([a[k]for a in x])for k in ("rise","sample_rise","first_only","stop_at_change","late_offsets",
                   "gain_mrad","no_change",*GROUPS)}))
    assert len(records)==88 and len(keys)==8 and len(detail)==1760
    for name,rows in (("counts",sizes),("points",records),("cases",summary),("paths",detail)):
        export(ROOT/f"shock_{name}.csv",rows)
    write(CHECK,dict(source=source(),origin=sha(CORE),cases=len(keys),trajectories=len(records),
                 max_finer= max(abs(v["rise"]-v["fine_rise"])for v in records)))
    print(max(records,key=lambda v:v["rise"]),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="report":
        report()
    else:
        g=[job("check",["shock_tail39.py","report"],[CHECK,*[ROOT/f"shock_{s}.csv"for s in
                 ("counts","points","cases","paths")]],sources=STATIC,inputs=[CORE])]
        run("shocktail",g,dict(cpu=1,gpu=1),check="--check"in sys.argv)
