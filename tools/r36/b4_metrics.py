"""Same-controller estimates, intervals and tails. Keep conditional point vs world aggregation distinct."""
from common import *
import b4_live as live,b3_judge as judge,b2_plant as b,b3_compare as prev,abc_score as bs
import sys
def one(tag,i,model,rule,width=8,salt=0,seed=0):
    args=(model,rule,width,salt,seed)
    with np.load(live.path(tag,i,*args))as x:
        np.testing.assert_array_equal(x["sig"],live.stamp(tag,i,*args))
        return x["truth"],x["fine"],x["moves"],(x["base"]!=x["moves"]).sum(1)
def merged(tag,i,rules,models):
    out=judge.direct(tag,i)
    out["limited"]=prev.read(tag,i,("joint","avg",8,0,0,0))
    for m in models:
        for r in rules:out[m+"_"+r]=one(tag,i,m,r)
    return out
def compare(tag,rule,models):
    verify();check(tag in ("dev","cal"),"development")
    pos=judge.get(tag,lambda tag,i:merged(tag,i,[rule],models))
    n=b.SPLITS[tag][1];w=bs.draws(n).astype(float)
    trials=[k+"_"+rule for k in models]
    key=trials[0]
    pairs=[(k,"avg12")for k in trials]
    pairs.extend([(k,"point12")for k in trials])
    pairs.extend([(k,key)for k in trials[1:]])
    if "joint" in models:
        pairs.extend([("joint_"+rule,k) for k in ("limited","refit","low12","robust12")])
        if "matched" in models:pairs.append(("joint_"+rule,"matched_"+rule))
    summary={k:judge.describe(x)for k,x in pos.items()}
    result={}
    for k,ref in pairs:
        q=judge.compare(pos[ref],pos[k],w)
        result[k+"_vs_"+ref]=q;r=q["contrast"]
        print(tag,k,ref,np.round([r["gain"][0],r["lo"][0],r["hi"][0]],6),
              r["trade"],r["groups_meeting_direction"],q["simultaneous"]["supported"],flush=True)
    mark="_".join([rule,*models])
    report("b4_compare_"+tag+"_"+mark,root=b.SPLITS[tag][0],parents=n,rule=rule,models=models,
           methods=summary,pairs=result,code=[*live.src(),sha(Path(judge.__file__)),sha(Path(__file__))])
def aggregate(tag,models):
    verify();check(tag in ("dev","cal"),"development")
    n=b.SPLITS[tag][1];w=bs.draws(n).astype(float)
    results={}
    for m in models:
        pos=judge.get(tag,lambda tag,i:{r:one(tag,i,m,r)for r in ("point","avg","interval")})
        for trial,ref in (("avg","point"),("interval","point"),("avg","interval")):
            res=judge.compare(pos[ref],pos[trial],w)
            results[m+"_"+trial+"_vs_"+ref]=res
            q=res["contrast"]
            print(tag,m,trial,ref,np.round([q["gain"][0],q["lo"][0],q["hi"][0]],6),
                  q["trade"],q["groups_meeting_direction"],res["simultaneous"]["supported"],flush=True)
    report("b4_aggregation_"+tag,root=b.SPLITS[tag][0],parents=n,models=models,pairs=results,
           code=[*live.src(),sha(Path(judge.__file__)),sha(Path(__file__))])
if __name__=="__main__":
    tag,rule,*models=sys.argv[1:]
    if rule=="aggregate":aggregate(tag,models)
    else:compare(tag,rule,models)
