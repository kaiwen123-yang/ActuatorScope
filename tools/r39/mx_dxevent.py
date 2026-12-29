"""New parents: falsify suffix repair, keeping the old multi-model plan as a live option."""
import json
from dx_event import *
ROOT_E=4015701
COUNT_E=96
BLOCK_E=3
OPEN=("stable_only","both_signs")
STRATS=("retain","coarse","single_fine","protected")
LABELS=tuple(f"{k}_{q}"for k in OPEN for q in STRATS)

def seal(i,out):
    f=nets(verify(DIR/"dxguard2/weights"))["paired"]
    rows=[]
    for j in range(i,i+BLOCK_E):
        c=prefix9(ROOT_E,j,*attributes(j))
        d=c[0]
        specs,k,co,m=information_models(d,f)
        bank=[world_jump(d,co,s,p)for p in FAMILY1 for s in specs]
        actions=np.stack([decide_joint(d,co,worlds)[0]for worlds in (bank[:2],bank)])
        rows.append(dict(a=actions,k=k,p=np.stack([s[0]for s in specs]),x=np.stack([s[1][0]for s in specs]),
                         prev=np.stack([s[1][1]for s in specs])))
        plant.robot.cache_clear()
    save(out/"early.npz",**pack(rows))
    result(dict(first=i,parents=BLOCK_E))

def late(i,out):
    p=dict(np.load(dep(f"a{i}")/"early.npz"))
    gate=json.loads(verify(DIR/"dxjump/cut").joinpath("result.json").read_text())["threshold"]
    records=[]
    for j in range(i,i+BLOCK_E):
        row=at(p,j-i)
        c=prefix9(ROOT_E,j,*attributes(j))
        d=c[0];co=compile_geo(d)
        specs=[(row["p"][k],(row["x"][k],row["prev"][k]))for k in range(2)]
        for scenario0 in setting(ROOT_E,j):
            env=altered(c,scenario0)
            noise0=noise(ROOT_E,j)[P+1:P+SEEN+1,6:]
            for a in row["a"]:
                tape,y=prefix_measure(env,a,noise0)
                r=post_options(d,co,specs,int(row["k"]),a,tape,y,gate)
                assert np.all(r["controls"][:,:SEEN]==a[None,:SEEN])
                records.append(r)
        plant.robot.cache_clear()
    a={k:v.reshape(BLOCK_E,4,2,*v.shape[1:])for k,v in pack(records).items()}
    for value in a.values():np.testing.assert_array_equal(value[:,0],value[:,3])
    save(out/"late.npz",**a)
    result(dict(first=i,n=BLOCK_E,gate=gate))

def apply_late(i,out):
    controls=np.load(dep(f"b{i}")/"late.npz")["controls"]
    rows=[]
    for j in range(i,i+BLOCK_E):
        ctx=prefix9(ROOT_E,j,*attributes(j))
        for g,profile in enumerate(setting(ROOT_E,j)):
            x=altered(ctx,profile)
            u=controls[j-i,g].reshape(-1,L,6)
            y=response_views(*x,np.concatenate([EMPTY[None],u]))
            pre=y[:,1:,0].reshape(2,2,4,25)
            assert np.all(pre==pre[:,:,:1])
            rows.append(y)
        plant.robot.cache_clear()
    a=np.stack(rows).reshape(BLOCK_E,4,2,len(LABELS)+1,4,25)
    save(out/"real.npz",real=a)
    result(dict(first=i,n=BLOCK_E))

def complete(out):
    def array(group,name,key):
        return np.concatenate([np.load(dep(f"{group}{i}")/name)[key]for i in range(0,COUNT_E,BLOCK_E)])
    y=array("c","real.npz","real")
    a=array("b","late.npz","controls")
    z=array("b","late.npz","decision")
    change=array("b","late.npz","refined")
    event=np.stack([setting(ROOT_E,j)for j in range(COUNT_E)])
    export(out/"scores.csv",scores(y,LABELS,CHANGES))
    val=[]
    for i,f in enumerate(CHANGES):
        for g,q in enumerate(OPEN):
            ok=admissible(y[:,i,:,1+4*g:5+4*g]-y[:,i,:,:1]).all(1)
            detected=z[:,i,g]>0
            for j,strat in enumerate(STRATS[1:],1):
                changed=(abs(a[:,i,g,j]-a[:,i,g,0])>1e-12).any((1,2))
                val.append(dict(event=f,controller=q,update=strat,n=COUNT_E,agreed_event=int(detected.sum()),
                     keep_feasible=int(sum(z[:,i,g]==1)),no_joint=int(sum(z[:,i,g]==2)),
                     changed=int(changed.sum()),rescued=int(sum(ok[:,j]&~ok[:,0])),lost=int(sum(ok[:,0]&~ok[:,j])),
                     onset_mae_ms=float(abs(change[detected,i,g,:,0]-event[detected,i,0,None]).mean())if detected.any()and i in (1,2)else "",
                     gain_mae=float(abs(change[detected,i,g,:,1]-event[detected,i,1,None]).mean())if detected.any()and i in (1,2)else ""))
    export(out/"repair.csv",val)
    result(dict(seed=ROOT_E,n=COUNT_E,events=CHANGES,plans=OPEN,suffix=STRATS,signs="same signed rise or drop"))
def plan():
    verify_graph("dxjump",True)
    jobs={}
    for i in range(0,COUNT_E,BLOCK_E):
        jobs[f"a{i}"]=Task("mx_dxevent.py",("seal",i),files=EVENTFILES)
        jobs[f"b{i}"]=Task("mx_dxevent.py",("adapt",i),(f"a{i}",))
        jobs[f"c{i}"]=Task("mx_dxevent.py",("apply",i),(f"b{i}",))
    jobs["summary"]=Task("mx_dxevent.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":complete(out)
    else:{"seal":seal,"adapt":late,"apply":apply_late}[k](int(sys.argv[2]),out)
