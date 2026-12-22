"""E26 extended trials. Do not change any E26D decision on the basis of its observed result."""
from common import *
import engine26 as e, tether26 as w, sense26 as s, control26 as p, validate26 as v, score26 as r
from concurrent.futures import ProcessPoolExecutor
import sys
E=e.ROOT/"long"
E.mkdir(exist_ok=True)
VIEWS=("long","release","lag")
CASES=[("fixed","B"),("line","B"),("team","B"),("team","plain"),("team","gn3"),
       ("team","irls"),("team","nominal"),("team","random"),("team","geom")]
def sig():return np.array([sha(Path(__file__)),sha(Path(r.__file__)),*p.sig()])

def evaluate(sim,d,cmd,axis,kind):
    if kind=="long":
        cmd=np.concatenate([cmd[:3100],np.repeat(cmd[3099:3100],8000,0),cmd[3100:]])
    wire=np.r_[axis,w.KSPRING,w.DAMPING]
    release=3100 if kind=="release" else len(cmd)
    delay=s.a.DELAY_MS+int(kind=="lag")
    y=sim.run(d,cmd,4,wire=wire,release=release,delay=delay)
    # Use complete held window. Preserve every loading and recovery sample.
    if kind!="long":return w.evaluate(sim,y,axis)
    end=len(cmd)-1000
    short=np.vstack([y[:3100],y[end:]])
    vals=w.evaluate(sim,short,axis)
    F=y[1100:end,45];C=np.cumsum(np.r_[0.,F])
    vals[:4]=[((C[20:]-C[:-20])/20).min(),F.min(),F.mean(),y[:,45].max()]
    a=s.a
    I=y[:,24:30]
    i=abs(I).max(0)/a.IMAX;torque=abs(y[:,30:36]).max(0)/a.CAP
    rms=(np.mean(I[1100:end]**2,0)**.5)/a.IMAX
    vals[4:7]=[i.max(),torque.max(),rms.max()]
    z=y[:,42:45]-sim.nominal.tip0
    vals[7:10]=[np.linalg.norm(z,axis=1).max()*1000,np.linalg.norm(z-(z@axis)[:,None]*axis,axis=1).max()*1000,y[:,46].max()]
    q=y[:,12:18];lim=sim.model.jnt_range
    vals[10]=np.any((q<lim[:,0])|(q>lim[:,1]))
    vals[11]=(abs(y[:,36:42])>a.CAP).any(1).mean()
    vals[15]=(I**2).sum(0).max()*.001
    vals[16]=np.maximum.reduce([i,torque,rms/.78]).argmax()
    return vals

def trial(job):
    mode,j=job
    path=E/f"{mode}_{j}.npz"
    source=p.ROOT/f"{mode}_{j:04d}.npz"
    identity=np.array([*VERSION,sha(source)])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],identity),"late trial")
        return
    with np.load(source) as raw:pack={k:raw[k] for k in raw.files}
    mass,q,n,d,_,_=s.parent(p.ROOTS[mode],j)
    sim=e.Simulator(mass,q)
    cache={};out={}
    for menu,model in CASES:
        rows=[];chosen=[]
        for seed in SEEDS:
            idx,_=r.decision(pack,p.MENUS[menu],model,seed,.02)
            chosen.append(idx)
            if idx<0:rows.append(np.zeros((3,len(w.COLUMNS))));continue
            if idx not in cache:
                cmd=w.schedule(sim,pack["poses"][idx//9],n,pack["levels"][idx%9])[0]
                base=pack["actual"].reshape(-1,17)[idx]
                ans=np.stack([evaluate(sim,d,cmd,n,k) for k in VIEWS])
                np.testing.assert_allclose(ans[1,:3],base[:3],atol=1.e-8,rtol=1.e-8)
                cache[idx]=ans
            rows.append(cache[idx])
        out[menu+"_"+model]=np.stack(rows)
        out[menu+"_"+model+"_pick"]=np.array(chosen)
    save(path,sig=identity,**out)

def score():
    result={}
    for mode in p.ROOTS:
        files=[np.load(E/f"{mode}_{i}.npz") for i in range(p.N)]
        check(all(np.array_equal(z["sig"][:-1],VERSION) for z in files),"code")
        saved=np.load(p.ROOT/f"scores_{mode}_0.02.npz")
        for mi,case in enumerate(VIEWS):
            rows={};means={};pairs={}
            for menu,model in CASES:
                key=menu+"_"+model
                a=np.stack([z[key] for z in files],1)[:,:,mi]
                ids=np.stack([z[key+"_pick"] for z in files],1)
                np.testing.assert_array_equal(ids,saved[key][:,:,7])
                passed=w.feasible(a)
                x=np.stack([a[:,:,0]*passed,passed],2)
                rows[key]=x
                accepted=ids>=0
                means[key]=dict(effective_N=x[:,:,0].mean(),pass_fraction=passed.mean(),seed_N=x[:,:,0].mean(1).tolist(),
                 failures=(~passed).sum(1).tolist(),exits_above_3p5=(a[:,:,13]>3.5).sum(1).tolist(),
                 average_selected=a[accepted].mean(0).tolist() if accepted.any() else None)
            for k in rows:
                if k=="team_B":continue
                v=(rows["team_B"]-rows[k])[:,:,0].mean(0)
                bs=np.random.default_rng(368095).integers(0,len(v),(8000,len(v)))
                pairs[k]=dict(gain=v.mean(),ci=np.quantile(v[bs].mean(1),[.025,.975]).tolist(),
                    improve=int((v>1e-6).sum()),worse=int((v< -1e-6).sum()))
            result[mode+"_"+case]=dict(table=means,over=pairs)
    report("e26e",groups=result,parents_each=p.N,metrics=w.COLUMNS)
if __name__=="__main__":
    verify();VERSION=sig()
    if "score" not in sys.argv:
        e.compile_engine()
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
            for k,_ in enumerate(pool.map(trial,[(tag,j) for j in range(p.N) for tag in p.ROOTS])):
                if (k+1)%16==0:print("tested",k+1,flush=True)
    score()
