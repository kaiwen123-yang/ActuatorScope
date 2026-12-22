"""Pair complete receding-horizon trajectories by parent rather than by timestamp."""
from common import *
import b2_recede as r,b2_model as net,b2_plant as b,b2_data as data,b2_points as pt
import b2_confirm as compare
import abc_score as bootstrap
import sys
IDX=[0,1,2,3,4,6,7,8,9]
def load(tag,variant,seed,count):
    src=[*r.sig(),*([sha(net.target(variant,seed))] if variant not in ("base","physics") else [])]
    rows={}
    for i in range(0,b.SPLITS[tag][1],32):
        x=r.path(tag,i,variant,seed,count)
        with np.load(x) as f:
            np.testing.assert_array_equal(f["sig"],[*src,sha(data.data_path(tag,i)),sha(pt.path(tag,i)),sha(net.feat.path(tag,i))])
            for key in f:
                if key!="sig":rows.setdefault(key,[]).append(f[key])
    return {k:np.concatenate(v) for k,v in rows.items()}
def allrows(tag,variants,count,seeds):
    pack={}
    for v in ('base',*variants):
        rows=[load(tag,v,s,count) for s in (seeds[:1] if v=="base" else seeds)]
        for mode in r.controls(v):
            name=mode if v=="base" else v+"_"+mode
            pack[name]={k:np.stack([x[mode+"_"+k]for x in rows]) for k in ('actions','ess','score','fine','forecast')}
            q=pack[name]
            check((q["actions"]<5).all(),"bad plan")
            if mode=="hold":check((q["actions"]==0).all(),"anchor")
            dv=q["forecast"]
            check((dv[:,:,:,r.online.BUDGET]<=1.01e-7).all(),"predicted increase")
            check((dv[:,:,:,0]<=1.e-7).all(),"predicted adverse move")
    return pack
def aggregate(tag,variants,count,seeds):
    pack=allrows(tag,variants,count,seeds)
    x={k:v["score"][...,IDX] for k,v in pack.items()}
    fine={k:v["fine"][...,IDX] for k,v in pack.items()}
    summary={};pairs={}
    w=bootstrap.draws(b.SPLITS[tag][1])
    for k,y in x.items():
        item=compare.report_card(y.mean(0),x["hold"].mean(0))
        item["seed_costs"]=y.mean(1).tolist()
        item["refined"]=fine[k].mean((0,1)).tolist()
        item["raise_share"]=float(((y-x['hold'])[:,:,1:]>1.e-10).any(-1).mean())
        item["ess"]=pack[k]["ess"].mean((0,1)).tolist()
        item["change"]=(pack[k]["actions"]!=0).mean((0,1)).tolist()
        summary[k]=item
    tests=[("hold","fixed"),("fixed","refit"),("interval_lock","interval"),("fixed","interval"),("refit","interval")]
    for v in variants:
        tests.extend([(v+"_lock",v+"_particle"),(v+"_particle",v+"_move")])
        for name in ("particle","move"):
            for ref in ('refit','interval'):tests.append((ref,v+"_"+name))
            if v!="joint" and "joint" in variants:tests.append((v+"_"+name,"joint_"+name))
    for a,c in tests:
        d=compare.contrast(x[a].mean(0),x[c].mean(0),w)
        d["gain_refined"]=(fine[a]-fine[c]).mean((0,1)).tolist()
        d["any_up_by_seed"]=((x[c]-x[a])[:,:,1:]>1e-10).any(-1).sum(1).tolist()
        diff=(pack[a]["actions"]!=pack[c]["actions"])
        d["first_different"]=np.bincount(np.where(diff.any(2),diff.argmax(2),12).ravel(),minlength=13).tolist()
        pairs[a+"__"+c]=d
    report("b2_live_"+tag,program=r.sig(),score=sha(Path(__file__)),seed_ids=list(seeds),
           parents=b.SPLITS[tag][1],count=count,columns=[b.FIELDS[i] for i in IDX],table=summary,contrasts=pairs)
    print(tag,[(k,round(v["avg"][0],5),round(v["raise_share"],5)) for k,v in summary.items()])
if __name__=="__main__":
    verify();tag=sys.argv[1]
    aggregate(tag,sys.argv[2:] or ["physics","joint","plain"],64,data.SEEDS[:1] if tag=="pilot" else data.SEEDS)
