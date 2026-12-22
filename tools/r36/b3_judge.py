"""Whole-episode closed-loop scores. Preserve strong policy controls and tails."""
from common import *
import b3_roll as execute,b2_plant as b,b2_fork as f,b2_valuebase as v,b2_reprice as fine
import b2_confirm as stats,abc_score as bs
import sys
OPTIONS=(("point",12),("low",12),("avg",12),("robust",2),("robust",12))
def base(tag,i):
    with np.load(f.path(tag,i)) as z,np.load(fine.path(tag,i)) as r,np.load(v.virt.dest(tag,i,9)) as h:
        np.testing.assert_array_equal(z["sig"],f.stamp(tag,i))
        np.testing.assert_array_equal(r["sig"],[*f.src(),sha(Path(fine.__file__)),sha(f.path(tag,i))])
        np.testing.assert_array_equal(h["sig"],[*v.virt.signature(),"9",sha(f.path(tag,i))])
        price=v.candidates(h['y'][...,:9].astype(float),z['default'].astype(int))["robust"]
        key=v.policy(price)
        rows=np.arange(len(key));a=key//5;k=key%5
        update=lambda y,orig:np.where((key<0)[:,None],orig,y[rows,a,k])
        plans=z["actions"];route=update(z["suffix"],plans)
        raw=z["actual"]
        y=update(z["response"],raw)
        hi=update(r["outcomes"],r["baseline"])
        cmd=f.inputs(tag,i)
        d,latent,ref,_,_,step,_=cmd
        _,_,plain,_=b.run(d,latent,ref,np.zeros((len(d),1,24)),sub=4)
        _,_,dense,_=b.run(d,latent,ref,np.zeros((len(d),1,24)),sub=8)
        return {"refit":(raw,r["baseline"],plans,np.zeros(len(key),int)),
                "single":(y,hi,route,(key>=0).astype(int)),
                "nominal":(plain[:,0],dense[:,0],np.zeros_like(plans),np.zeros(len(key),int))}
def direct(tag,i):
    q=base(tag,i)
    for mode,cap in OPTIONS:
        with np.load(execute.path(tag,mode,cap,i)) as z:
            np.testing.assert_array_equal(z["sig"],execute.sig(tag,i,mode,cap))
            changes=(z["base"]!=z["moves"]).sum(1)
            check((changes<=cap).all(),"interventions")
            if mode=="robust":np.testing.assert_array_equal(changes>0,q["single"][-1]>0)
            q[mode+str(cap)]=(z["truth"],z["fine"],z["moves"],changes)
    return q
def get(tag,fn):
    return join([fn(tag,i)for i in range(0,b.SPLITS[tag][1],32)])
def join(parts):
    return {k:tuple(np.concatenate(p)for p in zip(*[q[k]for q in parts]))for k in parts[0]}
def describe(values):
    y,h,actions,times=values;n=len(y)//6
    worst=np.sort(y[:,0])[-int(np.ceil(.05*len(y))):]
    return dict(average=y.mean(0).tolist(),by_case=y.reshape(n,6,14).mean(0).tolist(),
        events=np.bincount(times,minlength=13).tolist(),step_count=int((actions!=0).sum()),
        refined=h.mean(0).tolist(),worst_5pct=float(worst.mean()),quantiles=np.quantile(y[:,0],[.5,.95,.99,1]).tolist())
def compare(ref,trial,weights):
    y,hi,a,n=ref;m,dense,k,n1=trial
    l=y[:,v.IDX];r=m[:,v.IDX]
    gains=l-r
    high=(gains[:,1:]< -1.e-10).any(1)
    rising=((dense-hi)[:,v.IDX[1:]]>1.e-10).any(1)
    adverse=r[:,0]-l[:,0]
    q=stats.contrast(l,r,weights)
    return dict(contrast=q,simultaneous=stats.simultaneous(l,r,weights),
       individual_higher=int(high.reshape(-1,6).any(1).sum()),harm_by_case=high.reshape(-1,6).sum(0).tolist(),
       bigger_by_metric=(gains[:,1:]< -1.e-10).sum(0).tolist(),commands=int((a!=k).sum()),
       episodes=int((a!=k).any(1).sum()),regressions=int((adverse>1.e-7).sum()),
       regressions_1mrad=int((adverse>1).sum()),worst=float(adverse.max()),
       refined=(hi-dense).mean(0)[v.IDX].tolist(),fine_higher=int(rising.sum()))
def run(tag):
    verify();check(tag in ("dev","cal"),"development")
    results=get(tag,direct)
    pn=b.SPLITS[tag][1]
    weights=bs.draws(pn).astype(float)
    out={k:describe(x)for k,x in results.items()}
    contrasts={}
    for reference in ("nominal","refit","single","point12","robust12"):
        for key in results:
            if key==reference or key in ("nominal","refit") or (key=="single" and reference not in ("refit","nominal")):continue
            z=compare(results[reference],results[key],weights)
            contrasts[key+"_vs_"+reference]=z
            q=z["contrast"]
            if reference=="single" or key=="robust12":
                print(tag,key,reference,np.round([q['gain'][0],q["lo"][0],q["hi"][0]],5),q["trade"],q["groups_meeting_direction"],z["simultaneous"]["supported"],flush=True)
    report("b3_closed_"+tag,root=b.SPLITS[tag][0],parents=pn,methods=out,pairs=contrasts,code=[*execute.src(),sha(Path(__file__))])
if __name__=="__main__":
    for tag in sys.argv[1:]:run(tag)
