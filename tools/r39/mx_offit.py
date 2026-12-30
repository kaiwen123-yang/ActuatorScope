"""One fitting graph for every ablation and initialization, no evaluation scores."""
from of_response import *
def fit(k,s,out):
    net,stats0,trace=fit_of(k,s)
    save(out/"stats.npz",**stats0);save(out/"loss.npz",trace=trace)
    torch.save(net.state_dict(),out/"net.pt")
    a=load_data("train",pilot=True);p=predict_of(a,net,stats0)
    for name in ("moves","values","trace","features","gain"):a[name][:,1]=a[name][:,0]
    z=predict_of(a,net,stats0)
    err=max(abs(z[key][:,2:]-p[key][:,2:]).max()for key in p)
    assert not z["amount"][:,:2].any()and (z["prob"][:,:2,:,2]==1.).all()and err<1.e-6
    assert np.all(np.diff(p["amount"],axis=-1)>=0.)
    result(dict(method=k,seed=s,updates=len(trace),n=288,loss=float(trace[-40:,0].mean()),gap=float(err),
           stored=sum(p.numel()for p in net.parameters()),active=sum(p.numel()for p in net.parameters()if p.grad is not None)))
def close():
    rows=[json.loads((dep(task(k,s))/"result.json").read_text())for k in NETS for s in OF_SEEDS]
    cut=[np.load(dep(task(k,s))/"stats.npz")["cut"]for k in NETS for s in OF_SEEDS]
    assert all(np.array_equal(cut[0],v)for v in cut)
    result(dict(runs=rows,cut=cut[0].tolist(),seeds=OF_SEEDS,keys=NETS))
def plan():
    verify_graph("nrdata",True)
    jobs={task(k,s):Task("mx_offit.py",(k,s),files=OF_TRAIN,gpu=4000)for s in OF_SEEDS for k in NETS}
    jobs["summary"]=Task("mx_offit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:fit(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
