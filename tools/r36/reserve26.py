"""E26J: independent 10 s evaluation of the two-scenario planner, with/without added predicted exit reserve."""
from common import *
import dual26 as h, hold26 as hh
from concurrent.futures import ProcessPoolExecutor
import sys
ROOT=h.e.ROOT/"reserve"
ROOT.mkdir(exist_ok=True)
N=96
SEED=368008
def sig():return np.array([sha(Path(__file__)),*hh.signature()])
def prepare():
    file=ROOT/"input.npz"
    if file.exists():
        check(np.array_equal(np.load(file)["sig"],sig()),"source");return
    h.e.compile_engine()
    with ProcessPoolExecutor(14) as pool:rows=list(pool.map(prefix,range(N)))
    x={k:np.stack([v[k] for v in rows]) for k in rows[0]}
    pred=h.v.estimate(x,("observed",),("plain","B","random"))["observed"]
    save(file,sig=sig(),obs=x["observed"],**pred)

def prefix(i):
    h.SEED=SEED
    return h.prefix(i)

def allowed(a,extra):
    ok=h.w.feasible(a,.02)
    if extra:ok=ok&(a[...,8]<=23)&(a[...,13]<=3.15)
    return ok

def select(reg,menu,forecast,extra):
    idx=(menu[:,None]*9+np.arange(9)).flatten()
    idx=idx[allowed(reg[idx],extra)]
    for k in idx[np.argsort(-reg[idx,0],kind="stable")]:
        if allowed(forecast(k),extra):return int(k)
    return -1

def trial(i):
    path=ROOT/f"{i:03d}.npz"
    code=np.array([*VERSION,sha(ROOT/"input.npz")])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],code),"restore");return
    mass,q,axis,teacher,hist,_=h.s.parent(SEED,i)
    sim=h.e.Simulator(mass,q)
    with np.load(ROOT/"input.npz") as a:
        check(np.array_equal(a["sig"],VERSION),"history")
        est={k:a[k][i] for k in a.files if k not in ("obs","sig","ls")}
        est["gn3"]=h.v.nonlinear(sim,hist,a["obs"][i],a["ls"][i])
    cmd,geom,poses,levels=h.p.candidates(sim,axis,SEED,i)
    choices={};calls={};pred={}
    for key,value in est.items():
        d=value.reshape(2,6)
        normal=h.p.forward(sim,d,cmd,axis,2).reshape(81,17)
        cache={}
        def forecast(k):
            if k not in cache:cache[k]=h.contingent(sim,d,cmd[k],axis,2)
            return cache[k]
        choices[key]=np.array([[select(normal,menu,forecast,b) for b in (False,True)] for menu in h.p.MENUS.values()])
        calls["calls_"+key]=np.array(len(cache))
        pred["pred_"+key]=np.array([[[normal[k],forecast(k)] if k>=0 else np.zeros((2,17)) for k in row] for row in choices[key]])
    # No teacher outcome enters the choice for either budget.
    truth={};result={}
    for key,idx in choices.items():
        scores=np.zeros((3,2,2,16))
        for pos,j in np.ndenumerate(idx):
            if j<0:continue
            if j not in truth:truth[j]=hh.extend(sim,cmd[j],teacher,axis)
            scores[pos]=truth[j]
        result[key]=scores
    save(path,sig=code,**result,**calls,**pred,**{"selected_"+k:z for k,z in choices.items()})

def score():
    a=[np.load(ROOT/f"{i:03d}.npz") for i in range(N)]
    code=np.array([*VERSION,sha(ROOT/"input.npz")])
    check(all(np.array_equal(b["sig"],code) for b in a),"identity")
    data={};table={}
    for method in h.MODELS:
        keys=[method+"_"+str(u) for u in SEEDS] if method in ("B","plain","random") else [method]*3
        x=np.array([[b[k] for b in a] for k in keys])
        ind=np.array([[b["selected_"+k] for b in a] for k in keys])
        check(x.shape==(3,N,3,2,2,16) and np.isfinite(x).all(),"shape")
        for j,m in enumerate(h.p.MENUS):
            for l,variant in enumerate(("base","reserve")):
                y=x[:,:,j,l];pick=ind[:,:,j,l]
                ok=h.w.feasible(y);both=ok.all(2)
                value=both*y[:,:,0,0];key=m+"_"+method+"_"+variant
                data[key]=np.stack([value,both,pick],2)
                table[key]=dict(effective_N=value.mean(),seeds=value.mean(1).tolist(),success=both.mean(),
                    withheld=(pick<0).mean(),normal_success=ok[:,:,0].mean(),normal_N=(ok[:,:,0]*y[:,:,0,0]).mean(),
                    exit_success=ok[:,:,1].mean(),failure_ids=np.where((~both).any(0))[0].tolist(),
                    failures=(~both).sum(1).tolist(),max_v=y[:,:,1,13].max(),max_lateral_mm=y[:,:,:,8].max(),
                    speed_fail=int((y[:,:,1,13]>3.5).any(0).sum()),top_level=((pick%9==8)&both).mean(),
                    by_history={name:value[:,k::3].mean() for k,name in enumerate(h.TAGS)})
    pairs={}
    for mode in ("base","reserve"):
        for ref in ("fixed_B","line_B","team_plain","team_gn3","team_irls","team_random","team_nominal"):
            diff=data["team_B_"+mode]-data[ref+"_"+mode]
            v=diff[:,:,0].mean(0)
            rng=np.random.default_rng(368098)
            pairs[mode+"_over_"+ref]=dict(mean=v.mean(),ci=np.quantile(v[rng.integers(0,N,(10000,N))].mean(1),[.025,.975]).tolist(),
                better=int((v>1e-6).sum()),worse=int((v< -1e-6).sum()),changed=int((diff[:,:,2]!=0).any(0).sum()),
                passed_only=float(np.where((data["team_B_"+mode][:,:,1]>0)&(data[ref+"_"+mode][:,:,1]>0),diff[:,:,0],0).mean()))
    for method in h.MODELS:
        k="team_"+method+"_"
        v=(data[k+"reserve"]-data[k+"base"])[:,:,0].mean(0)
        rng=np.random.default_rng(368098)
        pairs[method+"_extra"]=dict(mean=v.mean(),ci=np.quantile(v[rng.integers(0,N,(10000,N))].mean(1),[.025,.975]).tolist(),
           better=int((v>1e-6).sum()),worse=int((v< -1e-6).sum()))
    save(ROOT/"scores.npz",sig=code,**data)
    report("e26j",seed=SEED,parents=N,hold_s=10,table=table,pairs=pairs)
if __name__=="__main__":
    verify();VERSION=sig()
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="score":score()
    else:
        h.e.compile_engine()
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",19))) as pool:
            for i,_ in enumerate(pool.map(trial,range(N))):
                if (i+1)%4==0:print("reserved",i+1,flush=True)
        score()
