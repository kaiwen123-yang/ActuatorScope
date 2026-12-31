"""Held panel prediction checks, not re-training. The risk estimator never sees teacher variables at choice time."""
from mx_ygrank import keys,GRID,POP,DIR,verify,dep,Task,result,Path,sys,os,json,np,export,tag,task,F
from mx_ycexec import policies,teacher,acts
from mx_ycgrade import panels441,scorevals
from qx_stats import compare
from zs_basis import IDX
from dx_contactctl import joint_contact
import itertools
def read():
    p=verify(DIR/"ygrank/summary")
    names=json.loads((p/"result.json").read_text())["methods"]
    data=[dict(np.load(verify(DIR/"ygrank"/("b"+str(j)))/"forecast.npz"))for j in keys()]
    forecast,choice=[np.concatenate([v[k]for v in data])for k in ("prediction","choice")]
    assert tuple(policies(0)[:len(GRID)])==GRID
    truth=[];base=[]
    for r,i in POP:
        y=teacher(r,i)[0]
        v=np.load(verify(DIR/"ycexec"/task(r,i,0))/"closed.npz")["y"]
        truth.append(v[:,:,:len(GRID)])
        base.append(y[:,:,:1])
    return names,forecast,choice,np.stack(truth),np.stack(base)
def rates(q,v):
    # q [n,g,model,slot,cost] and v [n,g,condition,slot,cost].
    y=v[:,:,None];pred=q[:,:,:,None]
    avg=lambda a:a.transpose(0,2,1,*range(3,a.ndim)).reshape(len(a),len(q[0,0]),-1).mean(-1)
    out={}
    for name,z in (("force",slice(0,2)),("I",slice(6,12)),("T",slice(12,18)),("Ipeak",slice(18,24)),("Tpeak",slice(24,30))):
        a=pred[...,z];b=y[...,z];threshold=-1.e-7 if name=="force"else 1.e-7
        out[name+"_mae"]=avg(abs(a-b))*1000.
        out[name+"_wrong"]=avg((a>threshold)!=(b>threshold))
        out[name+"_under"]=avg(a-b)*1000.
    for name,z in (("all",slice(6,30)),("rms",slice(6,18)),("peak",slice(18,30))):
        a=pred[...,z].max(-1)>1.e-7;b=y[...,z].max(-1)>1.e-7
        for s,t in dict(fp=a&~b,fn=~a&b,correct_clear=~a&~b,blocked=a&b,error=a!=b).items():
            out[name+"_"+s]=avg(t)
    return out
def summary(out):
    names,q,c,y,b=read()
    n=len(q);m=len(names)
    change=(y-b)[...,IDX]
    diffs=rates(q,change)
    tests=[("yb_joint","physics"),("yd_event","yb_joint"),("physics_finite","physics"),("yb_joint_finite","yb_joint"),
             ("yd_event_finite","yd_event"),("mixed","yb_joint"),("firm","yd_event")]
    r,p=compare(names,np.stack(list(diffs.values()),-1),list(diffs),tests)
    for u in r:
        u["group"]={"r31":"4410031","r32":"4410032"}.get(u["group"],u["group"])
        for f in ("all","rms","peak"):
            den=u[f+"_fn"]+u[f+"_correct_clear"]
            u[f+"_clear"]=den
            u[f+"_miss_if_clear"]=u[f+"_fn"]/den if den else ""
    export(out/"errors.csv",r);export(out/"errors_pairs.csv",p)
    actual=np.concatenate((b,y),3)
    names2=[rule+"_"+k for rule in ("all","task","least")for k in names]
    ids=c.transpose(0,1,3,2).reshape(n,3,3*m)+1
    realized=np.take_along_axis(actual,ids[:,:,None,:,None],3)
    assert realized.shape==(n,3,4,3*m,40)
    a=names2.index("all_physics")
    s=scorevals(realized,b)
    s["issued"]=(ids>0).mean(1);s["all_issued"]=(ids>0).all(1)
    s["different"]=(ids!=ids[:,:,a,None]).any(1)
    pair=[("all_"+v,"all_"+z)for v,z in tests]
    ra,pa=compare(names2,np.stack(list(s.values()),-1),list(s),pair)
    for u in ra:
        u["group"]={"r31":"4410031","r32":"4410032"}.get(u["group"],u["group"])
        for f in ("task","joint","large","over5","both_gain","slide_large","effort","all_issued","different"):
            u[f]=int(round(u[f]*u["n"]))
    export(out/"selection.csv",ra);export(out/"selection_pairs.csv",pa)
    outcome=joint_contact(y,b)
    coverage=[]
    for g,I in panels441():
        for j in ("task","joint","force"):
            hit=outcome[j][I]
            single=hit.all((1,2)).any(-1)
            grouped=hit.all(2).any(-1).all(-1)
            separate=hit.any(-1).all((1,2))
            assert np.all((single<=grouped)&(grouped<=separate))
            coverage.append(dict(group=g,metric=j,n=len(I),same_rule=int(single.sum()),
                              per_history=int(grouped.sum()),per_future=int(separate.sum())))
    export(out/"ceiling.csv",coverage)
    result(dict(n=len(y),candidates=len(GRID),forecasts=m,slots=int(np.prod(y.shape[:-1])),
                total=int(np.prod(q.shape[:-1])),metrics=len(diffs),selections=len(names2)))
def plan():
    f=F+("mx_ygtable.py","mx_ycexec.py","mx_ycgrade.py","mx_qxscore.py","qx_stats.py","zs_basis.py",
      DIR/"ygrank/summary/done.json",DIR/"ycexec/summary/done.json")
    f+=tuple(DIR/"ygrank"/("b"+str(j))/"done.json"for j in keys())
    f+=tuple(DIR/"ycexec"/task(r,i,0)/"done.json"for r,i in POP)+tuple(DIR/"ycbench"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_ygtable.py",files=f)}
if __name__=="__main__":summary(Path(os.environ["MX_OUT"]))
