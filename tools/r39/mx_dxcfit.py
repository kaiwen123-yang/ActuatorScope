"""No joint gradients into B. Match observations, seed, batch and step count across action critics."""
from dx_crossfit import *
def sanity():
    setup(41200);report=[]
    for kind in FROZEN_B:
        d,t=c_inputs("train",kind)
        m=new_head()
        x=torch.as_tensor(d["x"][:32])
        y=torch.as_tensor(t["effect"][:32]/C_SIG,dtype=torch.float32)
        r=m(x).reshape_as(y)-y
        a=(r[:,1]-r[:,0])
        loss=torch.sqrt(1.+a*a).mean()
        loss.backward()
        grad=float(torch.sqrt(sum(p.grad.square().sum()for p in m.parameters())))
        assert grad>1.e-7
        report.append(dict(source=kind,n=len(x),gradient=grad))
    result(dict(gradient=report))

def plan():
    verify_graph("dxcviews",True)
    jobs={"audit":Task("mx_dxcfit.py",("audit",),files=C_FIT_FILES)}
    for seed in C_SEEDS:
        for k in FROZEN_B:
            for m in C_LEVEL[1:]:
                jobs[c_key(k,m,seed)]=Task("mx_dxcfit.py",(k,m,seed),("audit",),gpu=2600)
    jobs["summary"]=Task("mx_dxcfit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1]
    if op=="audit":sanity()
    elif op=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])if k!="audit"]
        assert len(rows)==18 and len({v["params"]for v in rows})==1
        assert all(v["parents"]==2048 and v["iterations"]==N_C for v in rows)
        result(dict(models=rows,audit=json.loads((dep("audit")/"result.json").read_text())))
    else:train_head(op,sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
