"""MX sensitivity to the evaluation boundary. This is a post-hoc diagnostic on the transfer roots.

Full remaining reference is known, not future feedback/noise. No new estimate is fitted here.
"""
from mx_return import *
from mx_flow import verify_graph
from scipy.stats import t as student

STRATEGIES=("old_dense","reject","long","settle","consensus")
# 8 issued corrections, then at least three nominal feedback instants before 550 ms.
ZERO=np.zeros((8,6))
def full_plan(d,index,ph):
    # Direction is assigned by the commanded task. The function does not take the true plant or regime.
    target=schedule("brake",d["q0"],np.zeros((2,6)),0.,400,sign=(-1.)**index)
    h=controller(target,"bank")
    cut=PHASES[ph]
    ff=[]
    for t in range(0,2400,50):
        y=d["obs"][min(t//50,len(d["obs"]))-1] if t else np.r_[d["q0"],h.g.g0/plant.KT]
        cmd=h.act(t,y[:6],y[6:],None)[0]
        if t>cut:ff.append(cmd)
    b=cut+50
    np.testing.assert_allclose(ff[:11],d["base"],atol=1.e-12,rtol=0.)
    return dict(d,base=np.array(ff),ref=target.ref[b::50],xyz=target.target[b:,:3])

def directions_all(D):
    # 3 windows times 25 rows. Generate a shared task direction and a return-to-baseline direction.
    H=np.linalg.norm(D,axis=1)
    t=np.array([0,25,50]);keep=H>1e-6
    keep[t]=True
    G=D/np.maximum(H[:,None],1.e-12)
    A=G[keep]
    vs=[]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        g=linprog(-np.r_[np.zeros(48),1.],np.c_[A,np.ones(len(A))],np.zeros(len(A)),
                  bounds=[(-1.,1.)]*48+[(0.,None)],method="highs",options={"threads":1})
        if not g.success:raise ValueError(g.message)
        margin=g.x[-1]
        if margin>1.e-8:vs.append(g.x[:-1])
        for wt in ([1.,1.,1.],[0.,0.,1.]):
            a=linprog(np.array(wt)@G[t],A,np.full(len(A),-.12*margin),bounds=[(-1.,1.)]*48,
                      method="highs",options={"threads":1})
            if a.success and np.linalg.norm(a.x)>1e-10:vs.append(a.x)
    return vs,margin

def terminal(d,obj,snap,dx):
    # For a check of residual arm state, measure the displacement at the 550ms boundary.
    y=evaluate(dict(d,base=d["base"][:11],ref=d["ref"][:11]),obj,snap,dx)
    return obj.x.copy(),obj.old.copy()

def select_all(values,bank):
    val=np.stack(values)
    test=(val[:,:,:,1:]<=val[:,:1,:,1:]+1.e-7).all((0,2,3))
    gain=(val[:,:1,:,0]-val[:,:,:,0]).min((0,2))
    idx=np.argmax(np.where(test&(gain>1.e-7),gain,0.))
    return bank[idx]

def plans(d,l,prior):
    selected=4 if bool(l["k"]) else 2
    q=l["parameters"]
    # Independently forecast over all three horizons under the estimated mechanism.
    obj,st=world(d,q[selected],bool(l["k"]))
    run=lambda v:evaluate(d,obj,st,v.reshape(8,6))
    ref=run(ZERO)
    count=1
    filtered=select_all([np.stack([ref,run(prior)])],[ZERO,prior]);count+=1
    sens=np.stack([((run(v)-run(-v))/(2*GAP)).reshape(-1)for v in np.eye(48)*GAP],1)
    count+=96
    vectors,margin=directions_all(sens)
    bank=[ZERO]
    for v in vectors:
        for scale in DELTAS:bank.append(v.reshape(8,6)*scale)
    coarse=np.stack([ref]+[run(v)for v in bank[1:]]);count+=len(bank)-1
    first=select_all([coarse],bank)
    # Restrict rechecks to predicted feasible points. Unchanged action always survives.
    ok=((coarse[:,:,1:]<=ref[None,:,1:]+1.e-7).all((1,2))&
         (coarse[:,:,0]<ref[None,:,0]-1.e-7).all(1))
    ok[0]=True
    tight=[v for v,x in zip(bank,ok) if x]
    obj.sub=4
    fine=np.stack([run(v) for v in tight]);count+=len(tight)
    best=select_all([coarse[ok],fine],tight)
    # A neural warm-start and a recent-only nominal fit challenge the best model when supported.
    votes=[coarse[ok],fine]
    for member in (1,3):
        if l["residuals"][member]>2*l["residuals"][selected]+.02:continue
        z,pre=world(d,q[member],False)
        votes.append(np.stack([evaluate(d,z,pre,v) for v in tight]));count+=len(tight)
    safe=select_all(votes,tight)
    return np.stack([prior,filtered,first,best,safe]),margin,count

def propose_block(start,out):
    first=verify(DIR/"transfer"/f"p{start}")
    alt=verify(DIR/"transfer"/f"lock{start}")
    candidate=verify(DIR/"return"/f"fit{start}")
    prev=np.load(candidate/"chosen.npz")["choices"]
    a=[];g=[];count=0
    with np.load(first/"inputs.npz")as f,np.load(alt/"lock.npz")as w:
        for j in range(B_X):
            for ph in range(2):
                for rid,mode in enumerate(REGIMES):
                    ix=(j*2+ph)*4+rid
                    ctx=full_plan(read_case(f,start+j,ph,mode),start+j,ph)
                    y,u,c=plans(ctx,{k:w[k][ix]for k in ("k","parameters","residuals")},prev[ix,-1])
                    a.append(y);g.append(u);count+=c
                    plant.robot.cache_clear()
            print(j+start,len(a),flush=True)
    save(out/"actions.npz",u=np.stack(a),margin=np.array(g))
    result(dict(calls=count,n=B_X))

def score_block(start,out):
    folder=verify(DIR/"transfer"/f"p{start}")
    actions=np.load(dep(f"fit{start}")/"actions.npz")["u"]
    ref=verify(DIR/"return"/f"actual{start}")
    with (ref/"ret.csv").open() as f:
        check={(int(v["parent"]),int(v["phase"]),v["mode"]):v for v in csv.DictReader(f) if v["label"]=="dense"}
    rows=[]
    with np.load(folder/"inputs.npz")as f,np.load(folder/"ground.npz")as g:
        for j in range(B_X):
            i=start+j
            for ph in range(2):
                for r,mode in enumerate(REGIMES):
                    ix=(j*2+ph)*4+r
                    d=read_case(f,i,ph,mode)
                    x,eta=after_data(d,i,ph,mode)
                    truth=read_case(g,i,ph,mode)
                    np.testing.assert_array_equal(full_plan(d,i,ph)["base"],x["base"])
                    arms=[create(x["q0"],truth["theta"],mode,s) for s in (2,4)]
                    memo=truth["state"],truth["queue"]
                    def run(u):return np.stack([evaluate(x,obj,memo,u,eta) for obj in arms])
                    base=run(ZERO)
                    for name,u in zip(STRATEGIES,actions[ix]):
                        changed=np.any(abs(u)>0)
                        v=run(u) if changed else base
                        gain=base[:,:,0]-v[:,:,0]
                        extra=v[:,:,1:]-base[:,:,1:]
                        bad=(extra>1.e-7).any((0,2))
                        strict=(gain>1.e-7).all(0)&~bad
                        groups=extra.reshape(2,3,4,6)
                        if name=="old_dense":
                            q=check[i,ph,mode]
                            np.testing.assert_allclose(gain[0],[float(q[k])for k in ("gain200","gain550","gain_tail")],
                                                       rtol=0,atol=1.e-10)
                            assert int(q["win_tail"])==int(strict.all())
                        row=dict(parent=i,phase=ph,mode=mode,method=name,changed=int(changed),
                            gain200=gain[0,0],gain550=gain[0,1],gain_tail=gain[0,2],worse=int((gain< -1.e-7).any()),
                            win200=int(strict[0]),win550=int(strict[:2].all()),win_all=int(strict.all()),
                            bad=int(bad.any()),plus5=int((extra>.05*base[:,:,1:]+1.e-7).any()))
                        for k,b in enumerate(("Irms","Trms","Ipeak","Tpeak")):
                            row["worst_"+b]=max(0.,groups[:,:,k].max())
                            row["bad_"+b]=int(groups[:,:,k].max()>1.e-7)
                        rows.append(row)
            plant.robot.cache_clear()
    export(out/"rows.csv",rows)
    result(dict(n=B_X,rows=len(rows)))

def summary_all(out):
    rows=[];n=0
    for i in range(0,N_X,B_X):
        with (dep(f"test{i}")/"rows.csv").open() as f:rows+=list(csv.DictReader(f))
        n+=json.loads((dep(f"fit{i}")/"result.json").read_text())["calls"]
    assert len(rows)==N_X*8*5
    stats=[];effects=[]
    for mode,name in __import__("itertools").product(REGIMES,STRATEGIES):
        a=lambda key:[v for v in rows if v["mode"]==mode and v["method"]==key]
        x=a(name);b=a("old_dense")
        assert [(r["parent"],r["phase"]) for r in x]==[(r["parent"],r["phase"]) for r in b]
        values=lambda items,k:np.array([float(row[k])for row in items])
        r=dict(mode=mode,method=name,n=len(x))
        for k in list(x[0])[4:]:
            z=values(x,k)
            r[k]=z.mean() if k.startswith("gain") else (z.max() if k.startswith("worst") else int(z.sum()))
            if name!="old_dense" and k in ("gain_tail","win_all","bad","worse"):
                d=(z-values(b,k)).reshape(-1,2).mean(1)
                effects.append(dict(mode=mode,method=name,metric=k,n=len(d),diff=d.mean(),
                                    se=d.std(ddof=1)/np.sqrt(len(d))))
        stats.append(r)
    for v in effects:
        h=student.ppf(1-.025/len(effects),v["n"]-1)*v["se"]
        v.update(low=v["diff"]-h,high=v["diff"]+h)
    export(out/"horizon.csv",stats);export(out/"horizon_pairs.csv",effects)
    result(dict(calls=n,comparisons=len(effects),rows=len(rows),roots=N_X))

def plan():
    verify_graph("return",True)
    source=XFILES+("mx_transfer.py","mx_transfer_score.py","mx_longid.py","mx_return.py",
                   DIR/"return/summary/done.json")
    jobs={f"fit{i}":Task("mx_horizon.py",("plan",i),files=source) for i in range(0,N_X,B_X)}
    lock=tuple(jobs)
    for i in range(0,N_X,B_X):jobs[f"test{i}"]=Task("mx_horizon.py",("check",i),lock)
    jobs["summary"]=Task("mx_horizon.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary_all(out)
    elif sys.argv[1]=="plan":propose_block(int(sys.argv[2]),out)
    else:score_block(int(sys.argv[2]),out)
