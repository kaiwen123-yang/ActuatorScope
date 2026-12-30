"""A third cohort: expand to all adjustable slots and compare one earlier packet and masked evidence."""
from lh_freedom import *
from lh_select import CHOICE_FILES,read_models,decisions,RULES,PRIMARY
from dx_contactctl import joint_contact
from scipy.stats import t as student
L=72
PRIMARY_GRID="margin"
MULTI=tuple(dict.fromkeys(GRID_FILES+CHOICE_FILES+("mx_lhjudge.py",DIR/"lhjudge/summary/done.json")))
POLICIES=GRID_NAMES+("robust","row","best_gain")
def prepare(i,m,w):
    s=sw_sample(C_ROOT,i);items=[];gap=0.
    for j,weights in enumerate(w):
        d=offers(s,m,weights[0],C_ROOT,i)
        if not j:
            q=make(s,m,weights[0],C_ROOT,i)
            gap=float(abs(q["moves"][7]-d["moves"][1]).max())
        legal={k:np.array([v])for k,v in d.items()}
        # Early and blind plans are fixed separate comparators, not eligible for a late choice.
        legal["gain"][:,10:]=0.
        ids,_,_,_=decisions(legal,read_models(j))
        picks=np.array([ids[0,RULES.index(a)]for a in ("robust","row","expanded")])
        assert np.max(picks)<10
        items.append(dict(**d,picks=picks))
    plant.robot.cache_clear()
    return pack(items),gap
def test(i,d,m,w):
    s=sw_sample(C_ROOT,i);rows=[];runs=0;checks=0
    for j,weights in enumerate(w):
        futures=[]
        for rep in (0,1):
            for sub in (2,4):
                memo={};vals=[];active=[]
                for k,move in enumerate(d["moves"][j]):
                    early=GRID_NAMES[k].startswith("early")
                    key=move.tobytes()
                    if key not in memo:
                        if early:z=execute_early(s,m,weights[0],C_ROOT,i,rep,sub,move)
                        else:z=episode(s,m,weights[0],C_ROOT,i,rep,sub,forced=move)
                        if k==0:
                            base=z
                            if sub==2:np.testing.assert_array_equal(z["cmd"][:25],d["cmd"][j])
                        n=24 if early else 25
                        np.testing.assert_array_equal(base["cmd"][:n],z["cmd"][:n])
                        runs+=1;checks+=int(k>0)
                        memo[key]=(z["y"],abs(z["cmd"]-base["cmd"]).max()>1.e-10)
                    y,b=memo[key];vals.append(y);active.append(b)
                idx=np.r_[np.arange(len(vals)),d["picks"][j]]
                futures.append(dict(y=np.stack(vals)[idx],active=np.array(active)[idx]))
        rows.append({k:v.reshape(2,2,*v.shape[1:])for k,v in pack(futures).items()})
    plant.robot.cache_clear()
    return dict(**pack(rows),runs=runs,checks=checks)
def run(i,op,out):
    m=load_control(["fuse"]);w=weigh()
    if op=="d":
        d,gap=prepare(i,m,w)
        save(out/"legal.npz",**d);result(dict(i=i,gap=gap))
    else:
        vals=test(i,dict(np.load(dep("d"+str(i))/"legal.npz")),m,w)
        assert np.isfinite(vals["y"]).all()
        save(out/"actual.npz",**vals);result(dict(i=i))
def grade(out):
    q=pack([dict(np.load(dep(f"t{i}")/"actual.npz"))for i in range(L)])
    y=q["y"];a=q["active"]
    assert y.shape==(L,3,2,2,len(POLICIES),41)
    baseline=y[...,:1,:40];difference=y[...,:40]-baseline
    marks=joint_contact(y[...,:40],baseline)
    tags={k:v.all(3)for k,v in marks.items()if k in ("force","task","joint")}
    tags["large"]=tags["joint"]&(difference[...,1]<-.01).all(3)
    curves=[];rows=[];seeds=[];tests=[];pairs=[]
    for panel,idx in (("all",np.arange(L)),("new",np.flatnonzero(np.arange(L)%4>=2))):
        for j,k in enumerate(POLICIES):
            z=y[idx,:,:,:,j]
            strict={m:int(t[idx,:,:,j].all((1,2)).sum())for m,t in tags.items()}
            rows.append(dict(group=panel,method=k,n=len(idx),active=int(a[idx,:,:,:,j].all((1,2,3)).sum()),**strict,
                    any_joint=int(tags["joint"][idx,:,:,j].any((1,2)).sum()),
                    over5=int(marks["over5"][idx,:,:,:,j].any((1,2,3)).sum()),full_N=z[...,0].mean(),
                    slide_N=z[...,1].mean(),xy_mm=z[...,3].mean(),peak_N=z[...,4].mean()))
            for t in range(3):
                flags={m:int(v[idx,t,:,j].sum())for m,v in tags.items()}
                seeds.append(dict(group=panel,method=k,seed=43201+t,n=len(idx),futures=2*len(idx),**flags,
                       both=int(tags["joint"][idx,t,:,j].all(1).sum()),burden=int(marks["burden"][idx,t,:,:,j].any(2).sum())))
        for k,v in tags.items():
            for family,choice in (("single",[1]),("three",[1,2,3]),("all_late",list(range(1,10))),
                                  ("with_earlier",list(range(1,12))),("with_masked",list(range(1,14)))):
                ok=v[idx][...,choice]
                curves.append(dict(group=panel,metric=k,menu=family,n=len(idx),
                    per_future=int(ok.any(-1).sum()),robust=int(ok.all(2).any(-1).all(1).sum()),
                    same_slot=int(ok.all((1,2)).any(-1).sum())))
        for left,right in (("margin","stay"),("margin7","margin"),("free","margin"),("free7","free"),
               ("early","free"),("early7","free7"),("blind","margin"),("blind7","margin7"),
               ("robust","margin"),("robust","best_gain"),("row","margin")):
            ia=POLICIES.index(left);ib=POLICIES.index(right)
            for col,key in ((0,"full_N"),(1,"slide_N"),(4,"peak_N")):
                d=y[idx,:,:,:,ia,col]-y[idx,:,:,:,ib,col]
                tests.append((dict(group=panel,method=left,reference=right,metric=key),d.mean((1,2,3))))
    for row,v in tests:
        h=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**row,n=len(v),delta=v.mean(),lo=v.mean()-h,hi=v.mean()+h))
    for k,tab in (("strict",rows),("seeds",seeds),("ceiling",curves),("pairs",pairs)):export(out/(k+".csv"),tab)
    par=[json.loads((dep(f"d{i}")/"result.json").read_text())["gap"]for i in range(L)]
    result(dict(n=L,seed=C_ROOT,methods=POLICIES,primary=PRIMARY_GRID,runs=int(q["runs"].sum()),checks=int(q["checks"].sum()),
           max_coordinate_difference=max(par),parity=int((np.asarray(par)<1.e-8).sum()),tests=len(tests)))
def plan():
    for q in ("lhjudge","lhrisk"):verify_graph(q,True)
    jobs={f"d{i}":Task("mx_lhgrid.py",("d",i),files=MULTI)for i in range(L)}
    for i in range(L):jobs[f"t{i}"]=Task("mx_lhgrid.py",("t",i),(f"d{i}",))
    jobs["summary"]=Task("mx_lhgrid.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":grade(out)
    else:run(int(sys.argv[2]),k,out)
