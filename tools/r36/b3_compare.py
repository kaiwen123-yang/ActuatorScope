"""Paired evaluations of all autonomous decisions. The analyst reads actions only after execution."""
from common import *
import b3_filter as update,b3_zone_score as zone,b3_judge as judge,b2_plant as b,abc_score as bs
import sys
OPTIONS={
  "main":[(k,"avg",8,0,0,0)for k in ("joint","matched","profile","tempered")],
  "ablate":[(k,"avg",8,0,0,0)for k in ("joint","likelihood","effect","no_cells","gru","wrong","static")],
  "update":[("joint","avg",8,0,0,0),("joint","avg",8,1,0,0),("profile","avg",8,1,0,0),
            ("profile","avg",8,0,0,0),("direct","avg",8,0,0,0),("prior","avg",8,0,0,0)],
  "seed":[("joint","avg",8,0,s,0)for s in (0,4101,4102,4103)],
  "risk":[(k,"robust",8,0,0,0)for k in ("joint","matched","profile","tempered")],
  "resolution":[(k,"avg",16,0,0,0)for k in ("joint","matched","profile","tempered")]}
def read(tag,i,spec,fields=False):
    key,kind,w,held,seed,salt=spec
    label=update.name(*spec)
    with np.load(update.path(tag,i,label)) as q:
        np.testing.assert_array_equal(q["sig"],update.sig(tag,i,label,key,update.seedset(seed)))
        if fields:
            return q["distribution"],q["effective_cells"]
        return q["truth"],q["fine"],q["moves"],(q["base"]!=q["moves"]).sum(1)
def controller_id(spec):
    key,kind,w,held,seed,salt=spec
    return key+("_lock" if held else "")+(str(seed) if seed else "")
def panel(tag,i,specs):
    physical=zone.region(tag,i)
    for spec in specs:physical[controller_id(spec)]=read(tag,i,spec)
    return physical
def evaluation(tag,key):
    verify()
    check(tag in ("dev","cal"),"development")
    specs=OPTIONS[key]
    opts=[controller_id(s)for s in specs]
    n=b.SPLITS[tag][1]
    matrix=judge.get(tag,lambda tag,i:panel(tag,i,specs))
    summaries={k:judge.describe(x)for k,x in matrix.items()}
    diagnosis={}
    for label,spec in zip(opts,specs):
        signal,count=[np.concatenate(a)for a in zip(*[read(tag,i,spec,True)for i in range(0,n,32)])]
        diagnosis[label]=dict(averages=signal.mean(0,dtype=float).tolist(),effective_cells=count.mean(0,dtype=float).tolist())
    references=["point12","avg12","robust12","low12","volume","refit",opts[0]]
    w=bs.draws(n).astype(float);out={}
    for comp in references:
        for k in opts:
            if k==comp:continue
            if k!=opts[0] and comp not in ("avg12",opts[0]):continue
            q=judge.compare(matrix[comp],matrix[k],w)
            out[k+"_vs_"+comp]=q
            r=q["contrast"]
            print(tag,k,comp,np.round([r["gain"][0],r["lo"][0],r["hi"][0]],6),r["trade"],
                q["individual_higher"],r["groups_meeting_direction"],q["simultaneous"]["supported"],flush=True)
    report("b3_"+key+"_"+tag,root=b.SPLITS[tag][0],parents=n,variants=specs,
           summaries=summaries,pairs=out,diagnostics=diagnosis,code=[*update.source(),sha(Path(judge.__file__)),sha(Path(__file__))])
if __name__=="__main__":evaluation(*sys.argv[1:3])
