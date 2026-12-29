"""Robust suffix repair from both observed and counterfactual prefixes. No switch oracle."""
from mx_dxjump import *
EVENTFILES=JFILES+("mx_dxjump.py","dx_event.py",DIR/"dxjump/cut/done.json")
def custom():
    text=source_jump()
    old="for(int i=0;i<6;++i)p.kp[i]=p0.kp[i]*input[21];"
    place="const int ms=50*n+m;"
    assert text.count(old)==text.count(place)==1
    return text.replace(old,"").replace("input=plan+22*n","input=plan+23*n").replace(place,
        place+"\n            for(int i=0;i<6;++i)p.kp[i]=p0.kp[i]*(ms>=input[22]?input[21]:1.);")

@lru_cache(None)
def event_fn():
    text=custom()
    flags=["-O3","-march=native","-mprefer-vector-width=512","-fno-math-errno","-fno-trapping-math",
           "-ffp-contract=fast","-std=c++17","-Werror","-Wall","-Wextra","-fPIC","-shared"]
    key=hashlib.sha256((text+str(flags)).encode()).hexdigest()[:22]
    root=ROOT/"kernel";root.mkdir(exist_ok=True,parents=True)
    path=root/("event"+key+".so")
    with (root/"build.lock").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix(f".temp{os.getpid()}")
            sp.run(["g++",*flags,"-x","c++","-","-o",str(tmp)],input=text,text=True,check=True)
            tmp.replace(path)
    fn=ct.CDLL(str(path)).bundle
    fn.argtypes=library_fast().argtypes;fn.restype=ct.c_int
    return fn

def roll(spec,co,profile,law,target=None,B=None,sub=2):
    p,h=spec
    shock,ratio=profile
    n=len(law);start=1 if target is not None else n
    x,u=[np.copy(a,order="C")for a in h]
    assert p.shape==(128,)and co.shape==(N,CELLS)and x.shape==(42,)and u.shape==(6,)
    assert 0.<ratio<2. and n<=T and law.shape==(n,13)
    a=np.zeros((n,23));a[:,:13]=law;a[:,21]=ratio;a[:,22]=shock-CUT
    out=np.empty((n,12))
    score=J=region=None
    if target is not None:
        assert target.shape==(50*L,3)and n==T
        score=np.empty((3,25))
    if B is not None:
        assert target is not None and B.shape==(L,8)
        a[1:,13:21]=B
        J=np.empty((3,25,48));region=np.zeros((L*5,12,49))
    def addr(v):
        if v is None:return None
        assert v.dtype==np.float64 and v.flags.c_contiguous
        return v.ctypes.data
    rc=event_fn()(48 if B is not None else 0,addr(p),addr(co[P:P+n]),addr(a),n,start,sub,5,
                  *[addr(v)for v in (x,u,target,None,out,score,J,region,None)])
    if rc:raise ArithmeticError(rc)
    return dict(obs=out,score=score,J=J,region=region)

def fine(co,spec,tape,y,coarse):
    t,k=coarse
    input0=schedule_open(tape[:-1])
    def predict(t,g):return roll(spec,co,(int(t),float(g)),input0)["obs"]
    def score(o):return np.mean(((y[2:]-o[2:])/TOL)**2)
    old=predict(t,k)
    candidates=[(score(old),t,k)]
    # Refine the onset and size using the realized command sequence only.
    for r in (25,10,4,1):
        for dt in (-r,0,r):
            x=np.clip(t+dt,800,990)
            a=predict(x,k);b=predict(x,k+.001)
            D=((b[2:]-a[2:])/(.001*TOL)).ravel()
            err=((y[2:]-a[2:])/TOL).ravel()
            new=float(np.clip(k+D@err/(D@D+.1),.60,1.40))
            candidates.append((score(predict(x,new)),int(x),new))
        _,t,k=min(candidates)
    return (t,k),min(candidates)[0]

def anchor_loss(d,co,spec,post,command,tape,measure):
    # Innovations are shared in the matched past. They may include model discrepancy.
    # Extrapolate none of them past the most recently received packet.
    law=next_law(d,command)
    law[:SEEN+1]=schedule_open(tape)
    old=roll(spec,co,post,law,d["xyz"],recovery_basis())
    residual=measure[:,:6]-old["obs"][:SEEN,:6]
    counter=next_law(d,EMPTY)
    counter[1:SEEN+1,:6]-=.18*residual
    goal=roll(spec,co,post,counter,d["xyz"])["score"]
    delta=old["score"]-goal
    return dict(delta=delta,J=old["J"],spec=spec,post=post,goal=goal)

def proposed_repair(d,co,bank,command,tape,require_unanimous=True):
    # Early 200ms are immutable. Require both remaining windows under every member.
    original=np.stack([w["delta"][1:]for w in bank])
    old=admissible(original)
    if (old.any()if require_unanimous else old.all()):return command.copy(),"retain"
    B=recovery_basis()
    D=np.vstack([w["J"][1:].reshape(50,-1)for w in bank])
    norm=np.linalg.norm(D,axis=1);keep=norm>1.e-6
    A=D[keep]/norm[keep,None]
    slack=-original.ravel()
    plan0=schedule_open(tape)
    best=command
    value=0.
    for dose in (.00035,.00012,.00004):
        b=slack[keep]/(dose*norm[keep])
        opt=lin(np.r_[np.zeros(48),-1.],np.column_stack([A,np.ones(len(b))]),b,
                [(-1.,1.)]*48+[(None,3.)])
        if opt is None:continue
        direction=B@opt[:-1].reshape(8,6)
        for ratio in (1.,.40):
            action=command+dose*ratio*direction
            assert np.array_equal(command[:SEEN],action[:SEEN])
            law=next_law(d,action);law[:SEEN+1]=plan0
            outcomes=[]
            for w in bank:
                pred=roll(w["spec"],co,w["post"],law,d["xyz"])["score"]
                diff=pred[1:]-w["goal"][1:]
                if not admissible(diff):break
                outcomes.append(float(-diff[:,0].max()))
            else:
                # Keep the best worst-window improvement across both models.
                q=min(outcomes)
                if q>value:value=q;best=action
    if best is command:return command.copy(),"no_joint_repair"
    return best.copy(),"new"

def post_options(d,co,specs,k,command,tape,y,gate):
    tests=[detect(co,s,tape,y)for s in specs]
    seen=[score>gate for p,score,cost in tests]
    coarse=[p for p,score,cost in tests]
    actions=[command]
    if seen[k]:
        actions.append(repair(d,co,specs[k],coarse[k],command,tape))
    else:actions.append(command)
    if all(seen) and (coarse[0][1]-1.)*(coarse[1][1]-1.)>0:
        refined=[fine(co,s,tape,y,p)[0]for s,p in zip(specs,coarse)]
        bank=[anchor_loss(d,co,s,r,command,tape,y)for s,r in zip(specs,refined)]
        solo,_=proposed_repair(d,co,[bank[k]],command,tape)
        agree,code=proposed_repair(d,co,bank,command,tape)
        actions.extend((solo,agree))
    else:
        code="no_evidence";refined=[STABLE,STABLE];actions.extend((command,command))
    return dict(controls=np.stack(actions),decision=np.asarray(("no_evidence","retain","no_joint_repair","new").index(code)),
                observed=np.array(seen),coarse=np.array(coarse),refined=np.array(refined))
