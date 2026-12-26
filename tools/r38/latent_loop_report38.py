"""Reconstruct the stated closed-loop contrasts from independently executed trajectories."""
from collections import defaultdict
import time,sys
import numpy as np
from core38 import D,SRC,DOC,SPEC,read,write,load,sha,checked,signed
from latent_data38 import N,POLICY
from latent_loops38 import ROOT,PLAN,design,check,paths,planner
from after38 import wait_stage
from control_audit38 import recompute
from closed38 import advance,begin,EPS,COST_NAMES,export
from loop_report38 import pairtest,METRICS

PRIMARY=("point","nodiff","neural","history","signals","blind4","joint","gru","equal","weighted")
INTERACT=("point","nodiff","neural","joint","gru","hot")
OUT=N/"results"
LABELS=(*COST_NAMES,"violate")
REVERSE=("violate","harm",*COST_NAMES[1:])


def baseline(tag):
    v=checked(tag,"visible",("cmd","packet","ref"))
    h=checked(tag,"teacher",("x","z","noise","past"))
    ref=v["ref"][:,:20].astype("d")
    x=advance(tag,begin(v,h),ref,h["z"],h["noise"][:,:20],np.zeros((len(ref),1,20),"f"))[0][:,0]
    return x,h["past"],ref,recompute(x,h["past"],ref)


def row(tag,k,lag,menu,layer,dev):
    f,g,meta=paths(k,tag,lag,menu,layer)
    check(f,g,meta)
    note=read(meta)
    x=load(f,"trace","decision","query_seconds")
    y=load(g)
    b,h,ref,v=dev
    measured=recompute(x["trace"],h,ref)
    d=measured-v
    d[:,0]*=-1.
    np.testing.assert_allclose(y["total"],d,atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(y["marginal"].sum(1),d,atol=1.e-9,rtol=0.)
    np.testing.assert_array_equal(x["trace"][:,:lag],b[:,:lag])
    issue=abs(x["trace"][:,:,0]-b[:,:,0])>EPS
    fork=np.where(issue.any(1),issue.argmax(1),-1)
    np.testing.assert_array_equal(fork,y["fork"])
    assert np.max(x["decision"][:,:,3:7])<=EPS+1.e-8
    event=(y["total"][:,1:]>EPS).any(1)
    active=fork>=0
    win=d[:,0]
    both=lambda v:v.reshape(-1,2).mean(1)
    one=lambda v:v.reshape(-1,2).any(1).astype(float)
    q={label:both(d[:,i])for i,label in enumerate(COST_NAMES)}
    q.update(gain_mrad=both(win),base_track_mrad=both(v[:,0]),actual_mrad=both(measured[:,0]),
        eligible_mrad=both(np.where(event,0.,win)),violate=one(event),harm=one(win< -EPS),
        trigger=one(active),affected=one(event&active),over01=one((d[:,1:]>.01).any(1)),
        changed_arms=both(active),changed_bad=both(event&active),invisible=one(event&~active),
        sample_event=one((d[:,1:5]>EPS).any(1)),whole_event=one((d[:,5:9]>EPS).any(1)),
        grid_event=one((d[:,9:]>EPS).any(1)),
        amendments=both((y["first"]>=0).sum(1)),
        local_bad=both(((y["marginal"][:,:,1:]>EPS).any(-1)&(y["first"]>=0)).sum(1)))
    return q,(note["wall_s"],float(x["query_seconds"].mean())),float(abs(y["total"]-d).max())


def summarize(tag,key,parts):
    m,lag,menu,layer=key
    v={k:np.stack([r[0][k]for r in parts])for k in parts[0][0]}
    assert len(parts)==len(planner.MODELS[m]) and all(np.isfinite(z).all()for z in v.values())
    n=SPEC[tag][1]
    assert v["gain_mrad"].shape==(len(parts),n)
    mu={k:x.mean() for k,x in v.items()}
    den=2*n*len(parts)
    report=dict(group=tag,model=m,lag=lag,menu=menu,layer=layer,parents=n,seeds=len(parts),arms=den,**mu)
    g=v["gain_mrad"].mean(0)
    report.update(worst_mrad=g.min(),worst_parent=int(g.argmin()),
        tail_mrad=np.sort(g)[:int(np.ceil(.05*n))].mean(),
        changed=int(round(den*mu["changed_arms"])),bad=int(round(den*mu["changed_bad"])),
        conditional_arm=mu["changed_bad"]/mu["changed_arms"] if mu["changed_arms"] else "",
        conditional_parent=mu["affected"]/mu["trigger"] if mu["trigger"] else "",
        replacements=int(round(den*mu["amendments"])),bad_replacements=int(round(den*mu["local_bad"])),
        sum_seconds=sum(a[1][0] for a in parts),mean_request_batch_s=np.mean([a[1][1] for a in parts]))
    return report,v


def tables(tag,data,out):
    def single(bucket,case,opponent,method,op,labels,family):
        m,lag,menu,layer=method
        for k in labels:
            d=data[method][k]-data[op][k]
            pairtest(out[bucket],tag,m,opponent,lag,case,k,d*(-1. if k in REVERSE else 1.),family)
    for lag in (1,4):
        for opp in planner.ALL:
            if opp=="belief":
                continue
            bucket="fixed_"+str(lag) if opp in PRIMARY else "other"
            single(bucket,"fixed_sample",opp,("belief",lag,"fixed","sample"),
                   (opp,lag,"fixed","sample"),LABELS,840)
        for opp in planner.DENSE:
            if opp!="belief":
                single("native","mean_dir_native",opp,("belief",lag,"mean_dir","native"),
                       (opp,lag,"mean_dir","native"),LABELS,1848)
        for layer,menus in [("sample",("fixed","contrast","stencil")),("native",("fixed",))]:
            for op in menus:
                single("changes",layer+"_mean_dir",op,("belief",lag,"mean_dir",layer),
                       ("belief",lag,op,layer),METRICS,540)
        for menu in ("fixed","mean_dir"):
            single("changes",menu+"_native","sample",("belief",lag,menu,"native"),
                   ("belief",lag,menu,"sample"),METRICS,540)
        for op in INTERACT:
            for k in ("gain_mrad","eligible_mrad","violate"):
                diff=lambda q:data[q,lag,"mean_dir","sample"][k]-data[q,lag,"fixed","sample"][k]
                values=(diff("belief")-diff(op))*(-1 if k in REVERSE else 1)
                pairtest(out["search"],tag,"belief",op,lag,"mean_dir_vs_fixed_sample",k,values,216)
    for lag,menu,layer in planner.variants("belief"):
        if lag==1:
            single("changes",menu+"_"+layer+"_one","four",("belief",1,menu,layer),
                   ("belief",4,menu,layer),METRICS,540)


def check_design():
    g=design()
    out=defaultdict(list)
    for tag in POLICY:
        fake={(v["name"],lag,menu,layer):dict.fromkeys((*LABELS,*METRICS),np.zeros((
               len(planner.MODELS[v["name"]]),SPEC[tag][1]))) for v in g.values()
               for lag,menu,layer in v["variants"]}
        tables(tag,fake,out)
    validate(out)
    print("contrast counts",{k:len(a)for k,a in out.items()})


def validate(out):
    assert {k:len(a)for k,a in out.items()}==dict(fixed_1=840,fixed_4=840,other=840,native=1848,
                                                  changes=540,search=216)
    for name,entries in out.items():
        keys={(a["group"],a["other"],a["lag"],a["contrast"],a["metric"]) for a in entries}
        assert len(keys)==len(entries)


def report():
    note=read(ROOT/"verified.json")
    graph=read(PLAN)
    assert note["graph"]==sha(PLAN) and graph==design()
    for k,h in note["sources"].items():
        assert h==sha(ROOT/"status"/(k+".json"))
    totals=[]
    out=defaultdict(list)
    gap=0.
    for tag in POLICY:
        dev=baseline(tag)
        parts=defaultdict(list)
        for k,v in sorted(graph.items()):
            for lag,menu,layer in v["variants"]:
                ans=row(tag,k,lag,menu,layer,dev)
                parts[v["name"],lag,menu,layer].append(ans)
                gap=max(gap,ans[2])
        data={}
        assert len(parts)==140
        for key,group in parts.items():
            result,data[key]=summarize(tag,key,group)
            totals.append(result)
        tables(tag,data,out)
        print("scored",tag,len(totals),gap,flush=True)
    validate(out)
    assert sum(r["arms"] for r in totals)==2433024
    out["control"]=totals
    hashes={}
    for key,items in out.items():
        path=OUT/("latent_loop_"+key+".csv")
        export(path,items)
        hashes[path.name]=sha(path)
    write(OUT/"latent_loop.json",dict(program=sha(__file__),source=sha(ROOT/"verified.json"),tables=hashes,
          rows={k:len(v)for k,v in out.items()},max_gap=gap,parents=3072,arms=2433024))
    print("verified",gap,{k:len(v)for k,v in out.items()})


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        check_design()
    else:
        if sys.argv[1:]==["after"]:
            wait_stage("latentloops")
        report()
