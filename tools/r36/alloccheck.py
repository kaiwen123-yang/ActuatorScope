"""E25V. Freeze E25 decisions. Replay finer timesteps; diagnostics with matched action counts."""
from common import *
import allocation as loc, sixplant as a
from concurrent.futures import ProcessPoolExecutor
import sys

ROOT=a.ROOT/"refine25"
ROOT.mkdir(exist_ok=True)
LABELS=("hold","line_reserve","all_reserve","matched","all_strict")
STOPS=(145,170,195)
def version():return np.array([sha(Path(__file__)),*loc.sig()])
def one(i):
    src=loc.ROOT/f"{i:03d}.npz"
    path=ROOT/src.name
    sig=np.array([*version(),sha(src)])
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],sig),"stale");return
    q,F,d=a.sample(loc.SEED,i)
    with np.load(src) as z:
        check(np.array_equal(z["sig"],loc.sig()),"source")
        out=[];gain=[]
        for j,mass in enumerate(a.LOADS):
            robot=a.Plant(mass,q,d)
            bank=z["pred"][j];choice=z["picks"][j]
            ranked=choice[loc.NAMES.index("all_reserve")]
            gain.append((bank[:,0,0]-bank[:,ranked,0]).min())
            result=[]
            for stop in STOPS:
                memo={};rows=[]
                for name in LABELS:
                    k=int(choice[loc.NAMES.index(name if name!="matched" else "all_reserve")])
                    if k not in memo:memo[k]=loc.replay(robot,z["menu"][j,k],F*z["factor"],stop,8)
                    rows.append(memo[k])
                result.append(rows)
            out.append(result)
        save(path,sig=sig,data=np.array(out),gain=np.array(gain),picks=z["picks"])

def score():
    files=[np.load(ROOT/f"{i:03d}.npz") for i in range(loc.N)]
    pre=[np.load(loc.ROOT/f"{i:03d}.npz") for i in range(loc.N)]
    check(all(np.array_equal(a["sig"][:-1],version()) and a["sig"][-1]==sha(loc.ROOT/f"{i:03d}.npz") for i,a in enumerate(files)),"files")
    y,rank,picks=[np.stack([f[key] for f in files]) for key in ("data","gain","picks")]
    check(y.shape==(128,2,3,5,27) and np.isfinite(y).all(),"scores")
    original=np.stack([f["truth"] for f in pre])
    results={};delta=[];failures={}
    ix=np.arange(loc.N)
    draws=np.random.default_rng(367171).integers(loc.N,size=(4096,loc.N))
    for j,mass in enumerate(("free","payload")):
        kline=picks[:,j,loc.NAMES.index("line_reserve")]
        count=int((kline!=0).sum())
        check(count==(10 if j==0 else 34),"budget")
        top=np.argsort(-rank[:,j],kind="stable")[:count]
        check((rank[top,j]>0).all(),"only changed")
        activate=np.zeros(loc.N,bool);activate[top]=True
        for l,stop in enumerate(STOPS):
            table={};actual={}
            held=y[:,j,l,0]
            for b,name in enumerate(LABELS):
                now=y[:,j,l,b].copy()
                if name=="matched":
                    now[~activate]=held[~activate]
                    selected=np.where(activate,picks[:,j,loc.NAMES.index("all_reserve")],0)
                else:selected=picks[:,j,loc.NAMES.index(name)]
                if stop in loc.STOPS:
                    previous=original[ix,j,loc.STOPS.index(stop),selected]
                    delta.append(np.abs(previous-now).max(0))
                actual[name]=now
                diff=now-held
                allowance=loc.RHO*(loc.CAP-held[:,9:21]).clip(min=0)
                exceed=(diff[:,9:21]>allowance+1.e-7).any(1)
                ratio=diff[:,1]>1.e-7;cost=diff[:,0]>1.e-7
                table[name]=dict(changed=int((selected>0).sum()),means=now.mean(0).tolist(),
                   cost_up=int(cost.sum()),load_up=int(ratio.sum()),outside=int(exceed.sum()),
                   local_peaks_up=int((diff[:,9:21]>1.e-7).any(1).sum()),over40=int((now[:,3]>40).sum()),
                   worst_ratio=float(diff[:,1].max()),worst_over_budget=float((diff[:,9:21]-allowance).max()))
                if name in ("all_reserve","matched"):
                    failures[f"{mass}_{stop}_{name}"]=dict(cost=ix[cost].tolist(),ratio=ix[ratio].tolist(),budget=ix[exceed].tolist())
            pairs={}
            for name,control in (("matched","line_reserve"),("matched","hold"),("all_reserve","line_reserve"),("all_reserve","hold")):
                change=actual[control][:,0]-actual[name][:,0]
                pairs[name+"_over_"+control]=dict(gain=change.mean(),ci=np.quantile(change[draws].mean(1),[.025,.975]).tolist(),
                          improved=int((change>1e-7).sum()),worse=int((change< -1e-7).sum()))
            results[f"{mass}_{stop}"]=dict(table=table,pairs=pairs)
    report("e25v",results=results,seed=loc.SEED,parents=loc.N,columns=json.loads((OUT/"e25.json").read_text())["columns"],
          max_integration_gap=np.max(delta,0).tolist(),failures=failures)

if __name__=="__main__":
    verify()
    if "score" not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",14))) as pool:
            for j,_ in enumerate(pool.map(one,range(loc.N))):
                if (j+1)%16==0:print("checked",j+1,flush=True)
    score()
