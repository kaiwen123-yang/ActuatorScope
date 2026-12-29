"""Audit estimated common descent, chronology and command parity. No policy selection here."""
from mx_descent import *
from mx_flow import verify_graph,write
import csv
from scipy.stats import t as student

def control_check(name,d):
    setup(39087)
    if name=="linear":m=None
    else:
        kind,version=name.split("_")
        m=fitted(kind,version,39071)
        m.requires_grad_(False)
    x={k:torch.as_tensor(v.reshape(-1,*v.shape[2:]),device="cuda") for k,v in d.items()}
    vec=torch.randn_like(x["base"])*.25
    g=differentiate(x,m)
    est=(g*vec[:,None]).sum((2,3))
    h=1.e-5
    num=(price(x,vec*h,m)-price(x,-vec*h,m))/(2*h)
    d=(num-est).abs()/(1.+est.abs())
    return dict(model=name,rows=len(d),median=float(d.median()),q95=float(d.quantile(.95)),maximum=float(d.max()))

def checks(out):
    verify_graph("descent",True)
    root=DIR/"descent"
    meta=lambda n:json.loads((root/n/"done.json").read_text())
    end=max(meta("m_"+m)["ended"]for m in C_MODELS)
    start=min(meta(f"s{i}")["started"]for i in range(0,ND,STEP))
    assert end<=start
    P=[]
    for m in C_MODELS:
        f=verify(root/("m_"+m))
        with np.load(f/"plan.npz")as d:
            for key in (0,12):
                np.testing.assert_array_equal(d["policy"][:,key],d["policy"][:,key+1])
            P.append(d["policy"])
    # Re-integrate all selected alternatives from one frozen parent at each density.
    q=verify(root/"p0")
    with np.load(q/"legal.npz")as f:legal={k:v[0]for k,v in f.items()}
    with np.load(q/"plant.npz")as f:state={k:v[0]for k,v in f.items()}
    u=np.concatenate([np.zeros((16,1,4,6),np.float32),*[v[0]for v in P]],1)
    with np.load(verify(root/"s0")/"legs.npz")as r:
        for j,sub in enumerate((2,4)):
            z=simulate(legal,state,ROOT_D,0,u,sub)
            np.testing.assert_array_equal(z,r["score"][j,0])
    st=verify(root/"summary")
    out.mkdir(exist_ok=False)
    data=legal_arrays([q])
    items=[control_check(name,data) for name in C_MODELS]
    export(out/"mx_gradient.csv",items)
    (out/"mx_margin.csv").write_bytes((st/"margin.csv").read_bytes())
    a=np.load(st/"parents.npz")
    rows=[]
    for t,m,l in it.product(TASKS,C_MODELS,POLICIES):
        b={k:a[t+"_"+m+"_"+l+"_"+k]for k in ("gain","charge","valid","guarded","change")}
        valid=b["valid"]
        z=b["gain"].mean(1)
        rows.append(dict(task=t,model=m,policy=l,n=len(z),parent_win=int((z>EPS).sum()),
          strict_any=int(valid.any(1).sum()),strict_all=int(valid.all(1).sum()),
          any_extra=int(b["charge"].any(1).sum()),mean=z.mean(),se=z.std(ddof=1)/np.sqrt(len(z))))
    for row in rows:
        band=student.ppf(1-.025/len(rows),row["n"]-1)*row["se"]
        row.update(low=row["mean"]-band,high=row["mean"]+band)
    export(out/"mx_margin_parents.csv",rows)
    write(out/"mx_guard.json",dict(last_forecast=end,first_actual=start,command_replay=16*29*2,
                         report=json.loads((st/"result.json").read_text())))

if __name__=="__main__":checks(Path(sys.argv[1]))
