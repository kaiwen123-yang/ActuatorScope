"""Fit causal observers and controlled branch predictors. No development-test cut selection."""
from dx_duonet import *

def audit_inputs(x,y):
    setup(41100)
    d=flatten_data(x);lab=flatten_data(y)
    grad=[];stamps=[]
    for kind in DUO_NETS:
        m=Duo(kind)
        assert d["x"][:,:,list(MASKED)].abs().max()==0.
        with torch.no_grad():
            z=m(d)
            shuffled={k:v.clone()for k,v in d.items()}
            for col in ("act","forecast"):
                shuffled[col]=torch.randn_like(d[col])
            r=m(shuffled)
            for k in (0,1,3):torch.testing.assert_close(r[k],z[k],rtol=0.,atol=0.)
            stamps.append((r[2]-z[2]).abs().max().item())
            assert stamps[-1]>1.e-7
            # Non-physical baselines may not read the branch rollout or the extra filter channels.
            if kind in ("plain","bias"):
                clean={k:v.clone()for k,v in d.items()}
                for col in ("forecast","prior","split","aux"):clean[col]=torch.randn_like(clean[col])
                clean["x"][:,:,NREAD:]=torch.randn_like(clean["x"][:,:,NREAD:])
                if kind=="bias":clean["x"][:,:,NREAD+3]=d["x"][:,:,NREAD+3]
                else:clean["static"]=torch.randn_like(clean["static"])
                after=m(clean)
                for lhs,rhs in zip(after,z):torch.testing.assert_close(lhs,rhs,rtol=0.,atol=0.)
            shifted={k:v.clone()for k,v in d.items()}
            for col in shifted:shifted[col][:,25:]=torch.randn_like(shifted[col][:,25:])
            same=m(shifted)
            for j in range(3):torch.testing.assert_close(same[j][:,:25],z[j][:,:25],rtol=0.,atol=0.)
        if kind in USE_PAIR:
            # Test the interaction gradient alone. Common predicted histories could cancel.
            error=m(d)[2]-lab["response"]
            effect=error[:,:,2:]-error[:,:,1:2]
            objective=torch.sqrt(1.+((effect[1::2]-effect[::2])/m.se).square()).mean()
            objective.backward()
            derivatives=[v.grad for v in m.parameters()if v.grad is not None]
            norm=sum(v.square().sum()for v in derivatives).sqrt().item()
            assert np.isfinite(norm)and norm>1.e-8
            grad.append(dict(method=kind,norm=norm))
    return dict(rows=len(d["x"]),interactions=grad,min_plan_response=min(stamps),methods=DUO_NETS)

def audit():
    x,y,_=load_duet("train",batch_count=1)
    result(audit_inputs(tens(x,"cpu"),tens(y,"cpu")))

def plan():
    verify_graph("dxduet",True)
    jobs={"audit":Task("mx_dxduofit.py",("audit",),files=UF)}
    for s in PSEED:
        for k in DUO_NETS:jobs[f"{k}_{s}"]=Task("mx_dxduofit.py",(k,s),("audit",),gpu=5200)
    jobs["summary"]=Task("mx_dxduofit.py",("summary",),tuple(jobs))
    return jobs

def summary_duo():
    fits=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])if k!="audit"]
    assert len(fits)==len(PSEED)*len(DUO_NETS)
    assert all(q["parents"]==DATA_D["train"][1]and q["steps"]==U_STEPS for q in fits)
    assert len({q["parameters"]for q in fits})==1
    result(dict(audit=json.loads((dep("audit")/"result.json").read_text()),fits=fits,seeds=PSEED))

if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="audit":audit()
    elif arg=="summary":summary_duo()
    else:learn_duo(arg,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
