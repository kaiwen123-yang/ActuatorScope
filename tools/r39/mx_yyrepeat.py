"""Post-selection challenge of the sole large finite-response candidate. Frozen action and fixed feedback maps."""
from mx_yyfinite import *
from mx_yadirect import bound
from mx_wameasure import draw
from zk_io import episode,load_control,weigh
from zk_solve import wrap
from zs_basis import IDX
from yc_feedback import evaluate,privileged
from dx_contactctl import joint_contact
ID=45
LABELS=("hold","online","physical","blind","ideal")
NMEAS=34
def single(h,den,rep,s,r,arms,m,w,z,drift,prior,raw):
    suffix=draw(r,ID,rep)
    def env(*args):
        o=init_world(*args)
        o.c["noise"][25:64]=suffix
        return o
    neutral,causal,ideal=(bound(f,init_world=env)for f in (episode,evaluate,privileged))
    observations=[]
    for j,arm in enumerate(arms):
        base=neutral(s,m,w,r,arm,0,wrap(np.zeros((39,6))),sub=den,rep=0)
        lines=[base["y"]]
        for k in ("online","physical","blind"):
            item=causal(s,m,w,r,arm,0,den,0,z[j],prior[j]if k=="physical"else drift[j],raw[j],
                        "blind"if k=="blind"else"full")
            np.testing.assert_array_equal(item["cmd"][:30],base["cmd"][:30]);lines.append(item["y"])
        hit=ideal(s,m,w,r,arm,den,0,base["cmd"],z[j])
        np.testing.assert_array_equal(hit[1][:30],base["cmd"][:30]);lines.append(hit[0])
        observations.append(np.stack(lines))
    return np.stack(observations)
def inputs():
    with np.load(verify(DIR/"yyfinite/d36")/"actions.npz")as f:
        u=f["alpha"][ID%12,:,1,1,2];actual=f["delta"][ID%12,:,:,1,1,2]
    with np.load(verify(DIR/"ybpredict/joint")/"dev.npz")as t:M=t["W"][ID,:,:,49:].astype(float)
    with np.load(verify(DIR/"yadirect/dev36")/"observed.npz")as t:
        K=t["K"][ID%12,:,:,49:].astype(float);raw=t["meter"][ID%12].astype(float)
    z=(u@T.T).reshape(2,39,6)
    p=lambda m:np.einsum("htca,ha->htc",m,u)
    return z,p(M),p(K),raw,actual
def compute(h,d,j,end):
    r,i,s,*_=prepare("dev",ID)
    m=load_control(["fuse"]);w=weigh()[h][0]
    z,H,P,K,A=inputs()
    values=np.stack([single(h,d,v,s,r,keys(i),m,w,z,H,P,K)for v in range(j,end)])
    assert np.isfinite(values).all()
    gap=0.
    if not j and h==0 and d==2:
        delta=values[:2,:,-1]-values[:2,:,0]
        physical=delta[...,np.r_[IDX,6]].transpose(1,0,2)
        gap=float(abs(A-physical).max());assert gap<1.e-7,gap
    plant.robot.cache_clear()
    return values,gap
def groups():return [(h,d,j)for j in (0,17)for h in range(3)for d in (2,4)]
def unit(h,d,j):return f"s{h}i{d}e{j}"
def plan():
    f=SOURCE+("mx_yyfinite.py","mx_yyrepeat.py","mx_yadirect.py","yc_feedback.py","mx_wameasure.py",
       DIR/"yyfinite/d36/done.json",DIR/"yaports/dev44/done.json",DIR/"yadirect/dev36/done.json",DIR/"ybpredict/joint/done.json",
       DIR/"wameasure"/token("dev",ID,0)/"done.json",DIR/"zsdata/pdev44/done.json")
    q={unit(h,d,j):Task("mx_yyrepeat.py",(h,d,j),files=f)for h,d,j in groups()}
    q["summary"]=Task("mx_yyrepeat.py",("summary",),tuple(q));return q
def grade(out):
    values=np.stack([np.stack([np.concatenate([np.load(dep(unit(h,d,j))/"observed.npz")["y"]for j in (0,17)])for d in (2,4)])for h in range(3)])
    assert values.shape==(3,2,34,2,5,40)
    rows=[]
    for block,a in (("original_setting",values[:1,:1]),("all_settings",values)):
        for group,s in (("original",slice(0,2)),("new",slice(2,34)),("all",slice(0,34))):
            y=a[:,:,s];p=joint_contact(y,y[:,:,:,:,:1]);g=y[:,:,:,:,:1,1]-y[...,1]
            for j,k in enumerate(LABELS):
                v=p["joint"][...,j];score=g[...,j];allof=lambda x:x.all((0,1,3))
                rows.append(dict(block=block,subset=group,method=k,dials=v.size,draws=v.shape[2],
                   cases=int(v.sum()),complete=int(allof(v).sum()),large=int(allof(v&(score>.01)).sum()),
                   task=int(allof(p["task"][...,j]).sum()),over5=int(p["over5"][...,j].any((0,1,3)).sum()),
                   slide_mN=float(score.mean()*1000.),worst_mN=float(score.min()*1000.)))
    export(out/"check.csv",rows)
    result(dict(index=ID,independent_systems=1,logical=int(np.prod(values.shape[:-1])),
            gap=max(json.loads((dep(unit(*q))/"result.json").read_text())["gap"]for q in groups())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        h,d,j=map(int,sys.argv[1:]);v,e=compute(h,d,j,j+17)
        np.savez(out/"observed.npz",y=v);result(dict(h=h,d=d,j=j,gap=e))
