"""First and last intervention are selected before any counterfactual outcome is inspected."""
from wm_joint import FILES,OPTIONS,make,models,play,sw_sample,packseq,np
from mx_wgtrial import (DIR,dep,Task,result,verify,load_control,weigh,episode,joint_contact,tag,adjust,export,
                  tables,json,os,sys,Path)
ROOTS=(4280031,4280032)
GRID=tuple((r,i)for r in ROOTS for i in range(72))
F=FILES+("mx_wmtrial.py",)
def build(r,i,out):
    m,ws,*banks=models();s=sw_sample(r,i)
    q=packseq([make(r,i,s,m,w[0],*banks)for w in ws])
    np.savez(out/"planned.npz",**q)
    result(dict(root=r,parent=i,methods=OPTIONS,gap=float(q["disagreement"].max())))
def test(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    d=dict(np.load(dep(tag(r,i))/"planned.npz"))
    vals=[];count=0;matches=[]
    for j,w in enumerate(ws):
        block=[]
        for rep in (0,1):
            for den in (2,4):
                memo={};clocks={};rows=[]
                for h,(u,z)in enumerate(zip(d["u"][j],d["z"][j])):
                    origin=u.tobytes();key=(origin,z.tobytes())
                    if key not in memo:
                        a,cmd=play(s,m,w[0],r,i,u,z,den,rep)
                        if h==0:
                            start=cmd[:18]
                            if not j and den==2:
                                original=episode(s,m,w[0],r,i,rep=rep)
                                matches.append(max(abs(a-original["y"]).max(),abs(cmd-original["cmd"]).max()))
                        np.testing.assert_array_equal(start,cmd[:18])
                        if origin in clocks:np.testing.assert_array_equal(clocks[origin],cmd[:30])
                        else:clocks[origin]=cmd[:30]
                        if den==2:np.testing.assert_array_equal(cmd[:25],d["cmd"][j,h])
                        memo[key]=a;count+=1
                    rows.append(memo[key])
                block.append(rows)
        vals.append(block)
    assert max(matches)<1.e-8 and np.isfinite(vals).all()
    np.savez(out/"scored.npz",y=vals)
    result(dict(root=r,parent=i,calls=count,checks=len(matches),matching=float(max(matches))))
def report(out):
    pp=[];y=[];traces=[]
    for r,i in GRID:
        k=tag(r,i);p=dep("x"+k)
        pp.append(dict(np.load(dep(k)/"planned.npz")))
        y.append(np.load(p/"scored.npz")["y"]);traces.append(json.loads((p/"result.json").read_text()))
    d=packseq(pp);y=np.stack(y);idx=OPTIONS.index
    tests=[("primary",t)for t in OPTIONS[1:]if t!="primary"]
    tests.extend([(a,"late_risk")for a in ("original_switch","calibrated_switch","task_switch","primary_switch","task","abstain")])
    v=tables(out,"joint",y,OPTIONS,tests,{"all":list(range(1,len(OPTIONS))),"gated":[idx(s)for s in
            ("primary","task","primary_switch","original_switch","lower","reach") ]})
    adjust(out,"m3")
    movement=[];large=[];tbl=[];split=[]
    for j,k in enumerate(OPTIONS):
        u=d["u"][:,:,j];z=d["z"][:,:,j]
        assert u.shape==(144,3,49,6)and z.shape==(144,3,39,6)
        y0=abs(u).max((-2,-1))>1.e-10;z0=abs(z).max((-2,-1))>1.e-10
        q=u.copy();q[:,:,10:]+=z
        changed=abs(q-d["u"][:,:,1]-np.pad(d["z"][:,:,1],((0,0),(0,0),(10,0),(0,0)))).max((-2,-1))>1.e-10
        movement.append(dict(method=k,n=144,histories=432,early=y0.sum(),late=z0.sum(),both=(y0&z0).sum(),
              different=changed.sum(),parents=y0.any(1).sum(),dose_mrad=abs(q).max((-2,-1)).mean()*1000.))
        for h in np.flatnonzero(v["large"][:,j]):
            large.append(dict(root=GRID[h][0],parent=GRID[h][1],method=k,minimum_N=v["min_slide_N"][h,j]))
    for i,name in enumerate(("raw","estimated","joint_task","information_raw","joint_information")):
        a=d["gain"][...,i]
        tbl.append(dict(mode=name,n=144,histories=432,eligible=(a>0.).sum(),threshold=(a>.01).sum(),
                   systems=(a>.01).any(1).sum(),all_models=(a>.01).all(1).sum(),peak_N=a.max()))
    rng=np.random.default_rng(63411)
    W=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for _ in ROOTS])/144.
    for m in ("task","joint","large","over5","slide_N","full_N"):
        for b,b0 in (("task","task_masked"),("late_risk","late_masked")):
            get=lambda k:v[m][:,idx(k)].astype(float)
            net=get("primary")-get(b)
            other=get("primary_masked")-get(b0)
            extra=(get("primary")-get("primary_masked"))-(get(b)-get(b0))
            assert abs(net-other-extra).max()<1.e-8
            for name,q in (("net",net),("masked",other),("information",extra)):
                lo,hi=np.quantile(W@q,[.025,.975])
                split.append(dict(metric=m,reference=b,part=name,n=len(q),value=q.mean(),low=lo,high=hi))
    for k,z in (("movements",movement),("eligibility",tbl),("prices",split)):export(out/(k+".csv"),z)
    if large:export(out/"large.csv",large)
    result(dict(n=len(y),methods=len(OPTIONS),calls=sum(t["calls"]for t in traces),logical=len(y)*12*len(OPTIONS),
          comparisons=sum(t["checks"]for t in traces),matching=max(t["matching"]for t in traces),
          prior=float(d["disagreement"].max()),explicit_info=int(d["probe"].sum()),
          roots=ROOTS,large_options=len(large)))
def plan():
    q={}
    for r,i in GRID:
        k=tag(r,i);q[k]=Task("mx_wmtrial.py",("lock",r,i),files=F)
        q["x"+k]=Task("mx_wmtrial.py",("test",r,i),(k,))
    q["summary"]=Task("mx_wmtrial.py",("report",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="report":report(out)
    else:dict(lock=build,test=test)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
