"""One irrevocable hand-off decision made only at the FIRST disagreement, before the two histories split."""
from common import *
import b3_filter as update,b3_roll as flow,b3_judge as judge,b2_plant as b,abc_score as bs
import sys
MODELS=("joint","matched","profile","tempered")
def branch(prior,alternative,price,formula="all"):
    n=len(prior)
    diff=prior!=alternative
    tick=diff.argmax(1)
    row=np.arange(n)
    # Gather forecasts at the first disagreement and never compare future scores across divergent histories.
    q=price[row,tick]
    predicted=q[row,alternative[row,tick],:9]-q[row,prior[row,tick],:9]
    valid=(predicted[:,0]<-1.e-7)
    if formula=="all":valid&=(predicted[:,1:]<=1.e-10).all(-1)
    elif formula!="tracking":raise ValueError(formula)
    return valid&diff.any(1),np.where(diff.any(1),tick,-1)
def values(src):
    return (src["truth"],src["fine"],src["moves"],(src["moves"]!=src["base"]).sum(1))
def read(tag,i):
    with np.load(flow.path(tag,"avg",12,i))as base:
        np.testing.assert_array_equal(base["sig"],flow.sig(tag,i,"avg",12))
        anchor=base["moves"]
        seats={"avg":values(base)};count={}
        for mode in MODELS:
            key=update.name(mode,"avg",8,0,0)
            with np.load(update.path(tag,i,key))as alt:
                np.testing.assert_array_equal(alt["sig"],update.sig(tag,i,key,mode,update.seedset(0)))
                later=alt["moves"];forecast=alt["price"]
                policies=values(alt)
                for guard in ("all","tracking"):
                    use,first=branch(anchor,later,forecast,guard)
                    ix=np.arange(12)[None]>np.where(first<0,11,first)[:,None]
                    fake=later.copy();fake[ix]=0
                    cost=forecast.copy();cost[ix]=np.nan
                    selection,ticks=branch(anchor,fake,cost,guard)
                    np.testing.assert_array_equal(use,selection);np.testing.assert_array_equal(ticks,first)
                    # Verify equal received observations and commands up to this cut.
                    prefix=np.arange(60)[None]<36+2*np.where(first<0,12,first)[:,None]
                    np.testing.assert_array_equal(alt["packets"][prefix],base["packets"][prefix])
                    name=mode+"_"+guard
                    seats[name]=tuple(np.where(use[:,None],x,y)if x.ndim==2 else np.where(use,x,y)
                                      for x,y in zip(policies,seats["avg"]))
                    count[name]=np.stack([use,first],axis=1)
    return seats,count
def run(tag):
    verify();check(tag in ("dev","cal"),"seen groups")
    n=b.SPLITS[tag][1]
    parts,cuts=zip(*[read(tag,i)for i in range(0,n,32)])
    rows=judge.join(parts)
    weights=bs.draws(n).astype(float)
    metrics={k:judge.describe(q)for k,q in rows.items()}
    counts={k:np.concatenate([d[k]for d in cuts])for k in cuts[0]}
    save(update.ROOT/f"{tag}_exchange.npz",**counts)
    tests={}
    for key in rows:
        if key=="avg":continue
        q=judge.compare(rows["avg"],rows[key],weights)
        np.testing.assert_equal(q["episodes"],int(counts[key][:,0].sum()))
        tests[key+"_vs_avg"]=q
        r=q["contrast"]
        if key.endswith("_all"):
            print(tag,key,q["episodes"],r["trade"],q["individual_higher"],r["groups_meeting_direction"],
                 np.round([r["gain"][0],r["lo"][0],r["hi"][0]],6),q["simultaneous"]["supported"],flush=True)
    for compare in ("matched_all","profile_all","tempered_all"):
        tests["joint_all_vs_"+compare]=judge.compare(rows[compare],rows["joint_all"],weights)
    report("b3_switch_"+tag,root=b.SPLITS[tag][0],parents=n,methods=metrics,pairs=tests,
           code=[*update.source(),sha(Path(judge.__file__)),sha(Path(__file__))])
if __name__=="__main__":
    for tag in sys.argv[1:]:run(tag)
