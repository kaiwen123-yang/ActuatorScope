"""Check concentration and dominance as the number of continuous worlds increases."""
from common import *
import b2_plant as b,b2_pointscore as ps,b2_develop as dev,b2_screen as scr
from concurrent.futures import ProcessPoolExecutor
def summarize(pair):
    mode,count=pair
    x=dev.refdata("dev")
    tv=x["truth"];base=tv[:,0];inc=x["actual"][:,-1]
    rows=[]
    for seed in dev.SEEDS:
        path=scr.location("dev",seed,mode,count)
        with np.load(path) as t:
            check(t['sig'][:len(scr.source())].tolist()==scr.source(),"signature")
            forecast=t['cleanIS'];ess=t["ess_cleanIS"]
        act=dev.act(forecast);y=tv[np.arange(len(tv)),act]
        diff=forecast[:,:,:5]-tv[:,:,:5]+tv[:,:1,:5]
        rows.append((y,act,ess,np.sqrt(np.mean(diff*diff,1))))
    y,choices,ess,e=map(np.stack,zip(*rows))
    lv=dev.levels(y,base,inc)
    lv.update(change_across_seeds=int(np.any(choices!=choices[0],0).sum()),avg_ess=float(ess.mean()),
              below_two=float((ess<2.).mean()),effect=e.mean((0,1)).tolist())
    return mode,str(count),lv
if __name__=="__main__":
    verify()
    tasks=[(m,k) for m in ("physical","joint") for k in (16,64,128,512)]
    with ProcessPoolExecutor(6) as pool:values=list(pool.map(summarize,tasks))
    table={name:{k:d for m,k,d in values if m==name}for name in ("physical","joint")}
    report("b2_budget",table=table,parents=2048,root=380011,signature=scr.source(),source=sha(Path(__file__)))
    for m,k,z in values:print(m,k,z["mean"][0],z["risk"],z["effect"][0],z['avg_ess'],z["below_two"])
