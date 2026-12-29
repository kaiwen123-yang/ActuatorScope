"""Re-solve on previously examined MX13 cases. Compare 4 or 8 editable references.

Only estimated dynamics and observed logs reach the optimizer. Scoring extends to
the end of the nominal movement (not used as a target for the 550 ms optimizer).
"""
from mx_transfer import *
from scipy.optimize import linprog,OptimizeWarning
import warnings

OPTIONS_R=("old","filter","four","eight","dense")
# All 96 original root IDs and all regime/time pairs are included.
def evaluate(d,sim,state,change,noise=None):
    sim.restore(state)
    prev=d["u"][-1]
    tr=[]
    for j,(r,b) in enumerate(zip(d["ref"],d["base"])):
        q=sim.x[12:18] if noise is None else sim.x[12:18]+noise[j]
        raw=b+.18*(r-q)
        if j<len(change):raw+=change[j]
        prev,_=clip_command(raw,prev,d["q0"])
        tr.append(sim.step(prev,ENV))
    y=np.concatenate(tr)
    def subs(n):
        v=y[:n]
        er=np.linalg.norm(v[:,44:47]-d["xyz"][:n],axis=1)
        return np.r_[1000*rms(er),rms(v[:,24:30],0),rms(v[:,32:38],0),v[:,59:71].max(0)]
    return np.stack([subs(200),subs(550),subs(len(y))])

def after_data(d,i,ph,mode):
    # Restore the frozen strong feedback path using only measured history and planned goals.
    tr=schedule("brake",d["q0"],np.zeros((2,6)),0.,400,sign=(-1.)**i)
    h=controller(tr,"bank")
    base=[];cut=PHASES[ph];begin=cut+50
    for t in range(0,2400,50):
        y=d["obs"][min(t//50,len(d["obs"]))-1] if t else np.r_[d["q0"],h.g.g0/plant.KT]
        cmd,_,_=h.act(t,y[:6],y[6:],None)
        if t>=begin:base.append(cmd)
    np.testing.assert_allclose(base[:11],d["base"],rtol=0,atol=1.e-12)
    x=dict(d,base=np.array(base),ref=tr.ref[begin::50],xyz=tr.target[begin:,:3])
    eta=np.random.default_rng([ROOT_X,i,412]).normal(size=(48,12))*CHANNEL
    if mode=="exact":eta*=0.
    return x,eta[begin//50:,:6]

def path_bank(G,dims):
    """Maximal guaranteed first-order descent in box; then target improvement at 20% margin."""
    # Costs for both windows, including recovery.
    B=G[:,:dims]
    norms=np.linalg.norm(B,axis=1)
    scaled=B/np.maximum(norms[:,None],1.e-12)
    active=norms>1.e-6
    active[[0,25]]=True
    A=scaled[active]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        a=linprog(-np.r_[np.zeros(dims),1.],np.c_[A,np.ones(len(A))],np.zeros(len(A)),
               bounds=[(-1.,1.)]*dims+[(0.,None)],method="highs",options={"threads":1})
        assert a.success
        margin=a.x[-1]
        z=linprog(scaled[0]+scaled[25],A,np.full(len(A),-.2*margin),bounds=[(-1.,1.)]*dims,
                  method="highs",options={"threads":1})
    return [a.x[:-1],z.x] if z.success else [a.x[:-1]]

def select(costs,patches):
    # Maximize the smaller absolute improvement over the two horizons, all moments separate.
    val=np.stack(costs)
    gain=val[:,:1,:,0]-val[:,:,:,0]
    accept=(val[:,:,:,1:]<=val[:,:1,:,1:]+1.e-7).all((0,2,3))
    u=gain.min((0,2))
    idx=np.argmax(np.where(accept&(u>1.e-7),u,0.))
    return patches[idx]

def solve_for(d,lock):
    shift=bool(lock["k"])
    z=lock["parameters"][4 if shift else 2]
    model,state=world(d,z,shift)
    def run(c):
        return evaluate(d,model,state,c.reshape(-1,6))[:2]
    original=np.zeros((8,6));original[:4]=lock["u"][4]
    z0=np.zeros((8,6))
    old=run(z0)
    test=issue(d,model,state,z0[:4],length=11)
    np.testing.assert_allclose(old,test,atol=1.e-10,rtol=0)
    G=np.stack([((run(h)-run(-h))/(2*GAP)).ravel()for h in np.eye(48)*GAP],axis=1)
    n=97
    selected=[original]
    for dims in (24,48):
        bank=[z0]
        vectors=path_bank(G,dims)
        for v in vectors:
            for step in DELTAS:
                patch=np.zeros(48)
                patch[:dims]=v*step
                bank.append(patch.reshape(8,6))
        records=np.stack([old,*[run(p)for p in bank[1:]]]);n+=len(bank)-1
        chosen=select([records],bank)
        selected.append(chosen)
    worst=[z0]+[decay*c for c in selected[1:] for decay in (1.,.5,.25) if np.any(c)]
    model.sub=4
    refined=np.stack([run(p)for p in worst])
    model.sub=2
    nominal=np.stack([run(p)for p in worst]);n+=2*len(worst)
    chosen=select([nominal,refined],worst)
    screen=select([np.stack([old,run(original)])],[z0,original]);n+=1
    return np.stack([original,screen,selected[1],selected[2],chosen]),n

def estimates(start,out):
    root=DIR/"transfer"
    h=verify(root/f"p{start}")
    b=verify(root/f"lock{start}")
    count=0;choices=[]
    with np.load(h/"inputs.npz")as f,np.load(b/"lock.npz")as a:
        for i in range(start,start+B_X):
            for ph in range(2):
                for j,mode in enumerate(REGIMES):
                    d=read_case(f,i,ph,mode)
                    v=((i-start)*2+ph)*4+j
                    w,k=solve_for(d,{h:a[h][v]for h in ("k","parameters","u")})
                    choices.append(w);count+=k
                    plant.robot.cache_clear()
            print(i,flush=True)
    save(out/"chosen.npz",choices=np.array(choices))
    result(dict(n=B_X,calls=count))

def assess_cases(start,out):
    p=verify(DIR/"transfer"/f"p{start}")
    u=np.load(dep(f"fit{start}")/"chosen.npz")["choices"]
    refpath=verify(DIR/"transfer"/f"play{start}")
    with (refpath/"transfer_rows.csv").open()as h:
        reference={(int(r["parent"]),int(r["phase"]),r["mode"],r["scope"]):r
                      for r in csv.DictReader(h) if r["method"]=="library"}
    rows=[]
    with np.load(p/"inputs.npz")as f,np.load(p/"ground.npz")as a:
        for i in range(start,start+B_X):
            for ph in range(2):
                for j,mode in enumerate(REGIMES):
                    d=read_case(f,i,ph,mode)
                    true=read_case(a,i,ph,mode)
                    info,noise=after_data(d,i,ph,mode)
                    np.testing.assert_array_equal(true["noise"],noise[:11])
                    arms=[create(d["q0"],true["theta"],mode,sub)for sub in (2,4)]
                    run=lambda c:np.stack([evaluate(info,obj,(true["state"],true["queue"]),c,noise)for obj in arms])
                    base=run(np.zeros((8,6)))
                    idx=((i-start)*2+ph)*4+j
                    for label,action in zip(OPTIONS_R,u[idx]):
                        y=run(action) if np.any(action) else base
                        gains=base[:,:,0]-y[:,:,0]
                        charges=(y[:,:,1:]>base[:,:,1:]+1.e-7).any((0,2))
                        gt=(y[:,:,1:]>base[:,:,1:]*1.05+1.e-7).any()
                        wins=(gains>1.e-7).all(0)&~charges
                        if label=="old":
                            for n,key in enumerate(TAGS):
                                r=reference[i,ph,mode,key]
                                np.testing.assert_allclose(gains[:,n],[float(r["gain"]),float(r["fine_gain"])],
                                    rtol=0,atol=1.e-10)
                                assert bool(wins[n])==bool(int(r["win"]))
                        rows.append(dict(parent=i,phase=ph,mode=mode,label=label,changed=int(np.any(action)),
                            gain200=gains[0,0],gain550=gains[0,1],gain_tail=gains[0,2],
                            win200=int(wins[0]),win550=int(wins[:2].all()),win_tail=int(wins.all()),
                            extra550=int(charges[:2].any()),extra_tail=int(charges.any()),above5=int(gt),
                            worse=int(np.any(gains< -1.e-7))))
    export(out/"ret.csv",rows)
    result(dict(parent=B_X,rows=len(rows)))

def summarize(out):
    rows=[];trials=0
    for i in range(0,N_X,B_X):
        with (dep(f"actual{i}")/"ret.csv").open()as h:rows.extend(list(csv.DictReader(h)))
        trials+=json.loads((dep(f"fit{i}")/"result.json").read_text())["calls"]
    assert len(rows)==N_X*8*len(OPTIONS_R)
    stats=[];cmp=[]
    for mode in REGIMES:
        for label in OPTIONS_R:
            xx=lambda name:sorted([r for r in rows if r["mode"]==mode and r["label"]==name],
                         key=lambda r:(int(r["parent"]),int(r["phase"])))
            a=xx(label);b=xx("old")
            col=lambda k,items:np.array([float(r[k])for r in items])
            report=dict(mode=mode,label=label,n=len(a))
            for m in list(a[0])[4:]:
                v=col(m,a)
                report[m]=v.mean() if m.startswith("gain") else int(v.sum())
                if label!="old" and m in ("gain200","gain550","gain_tail","win550","win_tail","extra_tail","above5"):
                    diff=(v-col(m,b)).reshape(-1,2).mean(1)
                    cmp.append(dict(mode=mode,label=label,metric=m,n=len(diff),effect=diff.mean(),
                         se=diff.std(ddof=1)/np.sqrt(len(diff))))
            stats.append(report)
    for row in cmp:
        w=student.ppf(1-.025/len(cmp),N_X-1)*row["se"]
        row.update(low=row["effect"]-w,high=row["effect"]+w)
    export(out/"ret_mean.csv",stats)
    export(out/"ret_pair.csv",cmp)
    result(dict(roots=N_X,rows=len(rows),comparisons=len(cmp),calls=trials))

def plan():
    verify_graph("transfer",True)
    files=XFILES+("mx_transfer.py","mx_transfer_score.py","mx_longid.py",DIR/"transfer/summary/done.json")
    tasks={f"fit{i}":Task("mx_return.py",("fit",i),files=files)for i in range(0,N_X,B_X)}
    fit=tuple(tasks)
    for i in range(0,N_X,B_X):tasks[f"actual{i}"]=Task("mx_return.py",("actual",i),fit)
    tasks["summary"]=Task("mx_return.py",("summary",),tuple(tasks))
    return tasks

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    cmd=sys.argv[1]
    if cmd=="summary":summarize(out)
    elif cmd=="fit":estimates(int(sys.argv[2]),out)
    else:assess_cases(int(sys.argv[2]),out)
