"""E26H. Independent dual-exit control benchmark. One irrevocable pre-load action, contingent exit only."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import sys
import engine26 as e, sense26 as s, validate26 as v, score26 as r, control26 as p
import tether26 as w, drop26 as dr, jointnet as n

ROOT=e.ROOT/"dual"
ROOT.mkdir(exist_ok=True)
SEED=368007;N=96
TAGS=("clean","burst","stale")
MODELS=("nominal","irls","gn3","B","plain","random")
def sig():return np.array([sha(Path(__file__)),*dr.sig()])

def prefix(j):
    # Within each measurement condition the parity alternates, balancing payload.
    mode=TAGS[j%3]
    p.ROOTS[mode]=SEED
    row=p.pre((mode,j))
    row["observed"]=row.pop(mode)
    return row

def prepare():
    dest=ROOT/"est.npz"
    if dest.exists():
        check(np.array_equal(np.load(dest)["sig"],sig()),"old estimate");return
    e.compile_engine()
    with ProcessPoolExecutor(12) as ex:rows=list(ex.map(prefix,range(N)))
    data={k:np.stack([z[k] for z in rows]) for k in rows[0]}
    preds=v.estimate(data,("observed",),("plain","B","random"))["observed"]
    save(dest,**preds,obs=data["observed"],sig=sig())

def contingent(sim,params,cmd,axis,sub):
    wire=np.r_[axis,w.KSPRING,w.DAMPING]
    transient=sim.run(params,cmd[:3101],sub,wire=wire,release=3100)
    h=transient[3099:3101]
    packets=np.column_stack([h[:,45],np.rint(h[:,:6]/.0005)*.0005,np.rint(h[:,24:30]/.01)*.01])
    u=dr.response(sim,cmd,packets,5)
    z=sim.run(params,u,sub,wire=wire,release=3100)
    np.testing.assert_array_equal(z[:3101],transient)
    return w.evaluate(sim,z,axis)

def choose(normal,menu,drop):
    valid=w.feasible(normal,.02)
    ids=(menu[:,None]*9+np.arange(9)).flatten()
    accepted=ids[valid[ids]]
    ranking=accepted[np.argsort(-normal[accepted,0],kind="stable")]
    if not len(ranking):return (-1,-1)
    for j in ranking:
        # Rejected normal plans cannot improve the chosen score. Short-circuit by exact rank.
        if w.feasible(drop(j),.02):return (ranking[0],j)
    return ranking[0],-1

def trial(j):
    path=ROOT/f"{j:03d}.npz"
    identity=np.array([*CODE,sha(ROOT/"est.npz")])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],identity),"cache")
        return
    mass,q,axis,teacher,hist,_=s.parent(SEED,j)
    sim=e.Simulator(mass,q)
    with np.load(ROOT/"est.npz") as a:
        check(np.array_equal(a["sig"],CODE),"input")
        est={k:a[k][j] for k in a.files if k not in ("obs","sig","ls")}
        est["gn3"]=v.nonlinear(sim,hist,a["obs"][j],a["ls"][j])
    cmd,geom,poses,levels=p.candidates(sim,axis,SEED,j)
    choices={};calls={};scores={};preds={}
    for method,d in est.items():
        params=d.reshape(2,6)
        normal=p.forward(sim,params,cmd,axis,2).reshape(81,-1)
        cache={}
        def probe(idx):
            if idx not in cache:cache[idx]=contingent(sim,params,cmd[idx],axis,2)
            return cache[idx]
        choices[method]=np.array([choose(normal,menu,probe) for menu in p.MENUS.values()])
        calls[method]=len(cache)
        preds[method]=np.array([[normal[h,0] if h>=0 else 0 for h in line] for line in choices[method]])
    # Teacher is called after selections are complete. Normal and emergency execute the very same plan.
    truth={}
    for method,ix in choices.items():
        v0=np.zeros((*ix.shape,2,len(w.COLUMNS)))
        for index,h in np.ndenumerate(ix):
            if h<0:continue
            if h not in truth:
                normal=w.run(sim,teacher,cmd[h],axis,4)
                emergency=contingent(sim,teacher,cmd[h],axis,4)
                np.testing.assert_allclose(normal[:3],emergency[:3],atol=1e-10)
                truth[h]=np.stack([normal,emergency])
            v0[index]=truth[h]
        scores[method]=v0
    save(path,sig=identity,**scores,**{"selected_"+k:x for k,x in choices.items()},
         **{"visits_"+k:np.array(v) for k,v in calls.items()},**{"pred_"+k:x for k,x in preds.items()})

def score():
    files=[np.load(ROOT/f"{i:03d}.npz") for i in range(N)]
    code=np.array([*CODE,sha(ROOT/"est.npz")])
    check(all(np.array_equal(z["sig"],code) for z in files),"source")
    tables={};paired={};data={}
    for method in MODELS:
        keys=[method+"_"+str(s0) for s0 in SEEDS] if method in ("B","plain","random") else [method]*3
        raw=np.array([[f[k] for f in files] for k in keys])
        picks=np.array([[f["selected_"+k] for f in files] for k in keys])
        check(raw.shape==(3,N,3,2,2,17) and np.isfinite(raw).all(),"shape")
        for mi,menu in enumerate(p.MENUS):
            for pi,policy in enumerate(("original","guard")):
                plan=picks[:,:,mi,pi]
                x=raw[:,:,mi,pi]
                ok=w.feasible(x)&(plan>=0)[:,:,None]
                accept=ok.all(-1)
                value=accept*x[:,:,0,0]
                name=menu+"_"+method+"_"+policy
                data[name]=np.stack([value,accept,plan],-1)
                tables[name]=dict(effective_N=value.mean(),normal_N=(ok[:,:,0]*x[:,:,0,0]).mean(),
                   normal_pass=ok[:,:,0].mean(),exit_pass=ok[:,:,1].mean(),pass_both=accept.mean(),
                   withheld=(plan<0).mean(),seed_N=value.mean(1).tolist(),fail_counts=(~accept).sum(1).tolist(),
                   fail_ids=np.where((~accept).any(0))[0].tolist(),mean_release_v=x[:,:,1,13].mean(),
                   peak_release_v=x[:,:,1,13].max(),per_condition=[value[:,j::3].mean() for j in range(3)])
    def compare(a,b):
        v=data[a]-data[b];gain=v[:,:,0].mean(0)
        ids=np.random.default_rng(368107).integers(N,size=(10000,N))
        return dict(gain_N=gain.mean(),ci=np.quantile(gain[ids].mean(1),[.025,.975]).tolist(),
          wins=int((gain>1e-6).sum()),losses=int((gain< -1e-6).sum()),changes=int((v[:,:,2]!=0).any(0).sum()),
          success_change=v[:,:,1].mean(),seed_N=v[:,:,0].mean(1).tolist())
    for k in ("fixed_B_guard","line_B_guard","team_plain_guard","team_gn3_guard","team_random_guard",
              "team_irls_guard","team_nominal_guard","team_B_original"):
        paired[k]=compare("team_B_guard",k)
    save(ROOT/"scores.npz",sig=CODE,**data)
    report("e26h",parents=N,seed=SEED,table=tables,B_team_guard_over=paired,conditions=TAGS)
if __name__=="__main__":
    verify();CODE=sig()
    if sys.argv[1]=="prepare":prepare()
    elif sys.argv[1]=="score":score()
    else:
        e.compile_engine()
        with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",18))) as ex:
            for i,_ in enumerate(ex.map(trial,range(N))):
                if (i+1)%4==0:print("complete",i+1,flush=True)
        score()
