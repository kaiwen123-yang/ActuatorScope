"""Counterfactual replay of new B and C on the already documented cases. No fitting on these actors."""
from mx_nrjoint import *
from nr_energy import CASES,source
from mx_lhgrid import GRID_NAMES
from mx_lhconfirm import FROZEN
from mx_flow import verify_graph
POL=("lh","known","score_same","old_expanded","parts","primary","joint")
def plan_one(c,out):
    root,i=CASES[c];s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    orig=dict(np.load(verify(source(root,i))/("legal.npz"if c==0 else"plans.npz")))
    k=10 if not c else 5
    records=[];scores=[];pred=[]
    oldnames=GRID_NAMES if c==0 else FROZEN
    for j in range(3):
        a=weights(j)
        pkt,_,h,late,cmd=origin(s,m,w[j][0],root,i)
        np.testing.assert_array_equal(cmd,orig["cmd"][j])
        assert h==orig["hyp"][j]
        info=derivatives(worlds(pkt,m))
        old=synthesize(pkt,info,h,late,orig["moves"][j,:k],orig["gain"][j,:k])
        np.testing.assert_allclose(old["trace"],orig["trace"][j,:k],rtol=0.,atol=1.e-7)
        x={key:val[None]for key,val in old.items()}
        # No bonus for the common hypotheses when evaluating the historical action set.
        feat=inputs(x,"parts")
        cost,p,hit=assess_weight(x,a,"parts",feat)
        aux,r,h0=assess_weight(x,a,"cause",feat)
        q=pick(.5*(cost+aux),x["gain"]>0.)
        new=synthesize(pkt,info,h,late,*menu(pkt,info,h,False))
        y={key:val[None]for key,val in new.items()}
        selected=route(y,a)
        oldpick=int(orig["picks"][j,0 if c==0 else 2])
        known=7 if c==0 else 3
        assert oldpick==int(decisions(x,a["old"],True)[0])
        oldix=[oldpick,known,int(q[0])]
        newix=[int(selected["old_more"][0]),int(selected["parts"][0]),int(selected["primary"][0]),
              int(selected["fixed_joint"][0])]
        moves=np.concatenate([old["moves"][oldix],new["moves"][newix]])
        records.append(dict(moves=moves,cmd=cmd))
        for name,slot in zip(POL,[oldnames[t]for t in oldix]+[NAMES[t]for t in newix]):
            scores.append(dict(root=root,parent=i,seed=SEEDS[j],policy=name,direction=slot))
        for a0 in sorted(set([oldpick,known,int(q[0])])):
            prev=risk(signals(x),*load_rise("aware",44101+j))[0]
            pred.append(dict(root=root,parent=i,seed=SEEDS[j],motion=oldnames[a0],old_up=int((prev[0,a0,:,2]>.32).sum()),
             new_up=int((p[0,a0]>.32).sum()),cause_up=int((r[0,a0]>.285).sum()),
             old_risk=prev[0,a0,:,2].mean(),new_risk=p[0,a0].mean()))
    save(out/"plans.npz",**pack(records));export(out/"picks.csv",scores);export(out/"risks.csv",pred)
    result(dict(root=root,parent=i))
def run(c,r,out):
    root,i=CASES[c];v=dict(np.load(dep("d"+str(c))/"plans.npz"))
    s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    values=[];calls=0
    for j in range(3):
        pair=[]
        for sub in (2,4):
            base=capture(s,m,w[j][0],root,i,np.zeros((44,6)),r,sub);calls+=1
            if sub==2:np.testing.assert_array_equal(base["cmd"][:25],v["cmd"][j])
            cache={};q=[base["scores"]]
            for move in v["moves"][j]:
                key=move.tobytes()
                if key not in cache:
                    a=capture(s,m,w[j][0],root,i,move,r,sub);calls+=1
                    paired(base,a);cache[key]=a["scores"]
                q.append(cache[key])
            pair.append(q)
        values.append(pair)
    save(out/"trials.npz",y=np.array(values))
    result(dict(root=root,parent=i,r=r,runs=calls))
def collect(out):
    import csv
    rows=[];picks=[];risks=[];total=0
    for c,(root,i)in enumerate(CASES):
        for filename,where in (("picks",picks),("risks",risks)):
            with (dep("d"+str(c))/(filename+".csv")).open()as f:where.extend(csv.DictReader(f))
        p=[dep(f"p{c}r{r}")for r in range(34,50)]
        total+=sum(json.loads((v/"result.json").read_text())["runs"]for v in p)
        y=np.stack([np.load(v/"trials.npz")["y"]for v in p])
        for j,name in enumerate(POL,1):
            z=y[:,:,:,j,:40];base=y[:,:,:,0,:40]
            flags=joint_contact(z,base);gain=base[...,1]-z[...,1]
            q=flags["joint"].all((1,2))
            rows.append(dict(root=root,parent=i,method=name,futures=len(q),task=int(flags["task"].all((1,2)).sum()),
                     joint=int(q.sum()),large=int((q&(gain>.01).all((1,2))).sum()),gain_N=gain.mean(),
                     rms_fail=int(((z-base)[...,16:28]>DRY).any((1,2,3)).sum()),peak_fail=int(((z-base)[...,28:40]>DRY).any((1,2,3)).sum())))
    for k,t in (("picks",picks),("risks",risks),("scores",rows)):export(out/(k+".csv"),t)
    result(dict(cases=CASES,first=34,last=49,policies=POL,runs=total))
def plan():
    for tag in ("nrresult","nrcases"):verify_graph(tag,True)
    f=SELECT_FILES+("mx_nrjoint.py","mx_nrcases.py",DIR/"nrresult/summary/done.json",DIR/"nrcases/summary/done.json")
    jobs={f"d{c}":Task("mx_nrrevisit.py",("plan",c),files=f+(source(*CASES[c])/"done.json",))for c in (0,1)}
    for r in range(34,50):
        for c in (0,1):jobs[f"p{c}r{r}"]=Task("mx_nrrevisit.py",("test",c,r),(f"d{c}",))
    jobs["summary"]=Task("mx_nrrevisit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":collect(out)
    elif key=="plan":plan_one(int(sys.argv[2]),out)
    else:run(int(sys.argv[2]),int(sys.argv[3]),out)
