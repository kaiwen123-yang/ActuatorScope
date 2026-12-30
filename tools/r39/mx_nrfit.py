"""Fit on 4050011 only. Seal full candidate forecasts before reading calibration/evaluation labels."""
from nr_model import *
def fit(k,s,out):
    model,stats0,curve=train(k,s)
    save(out/"stats.npz",**stats0);save(out/"loss.npz",curve=curve)
    torch.save(model.state_dict(),out/"state.pt")
    d={name:v[:1].copy()for name,v in load_data("train",pilot=True).items()}
    p=infer(d,model,stats0)
    # Replace a candidate, verify all other candidates including no-edit.
    d["moves"][:,1]=0.
    for name in ("trace","values","features","gain"):d[name][:,1]=d[name][:,0]
    q=infer(d,model,stats0)
    assert not q["quant"][:,1].any()and (q["prob"][:,1,:,1]==1.).all()
    err=float(max(abs(p[key][:,2:]-q[key][:,2:]).max()for key in p))
    assert err<1.e-6 and np.isfinite(curve).all()
    result(dict(method=k,seed=s,n=288,steps=len(curve),unchanged=err,tail=float(curve[-40:,0].mean()),
           parameters=sum(p.numel()for p in model.parameters())))
def predict(k,out):
    setup(45100)
    for part in ("cal","dev"):
        d=load_data(part)
        x=inputs(d,k)
        forecasts=[]
        for s in SEEDS:
            net,spec=load_net(k,s)
            pred=infer(d,net,spec,x)
            assert all(np.isfinite(q).all()for q in pred.values())
            forecasts.append(pred)
        save(out/(part+".npz"),**pack(forecasts))
    result(dict(method=k,seeds=SEEDS))
def close():
    fits=[json.loads((dep(task(k,s))/"result.json").read_text())for k in VARIANTS for s in SEEDS]
    assert len(set(q["parameters"]for q in fits))==1
    result(dict(fits=fits,methods=VARIANTS,seeds=SEEDS))
def plan():
    verify_graph("nrdata",True)
    jobs={task(k,s):Task("mx_nrfit.py",("fit",k,s),files=TRAIN,gpu=3100)for s in SEEDS for k in VARIANTS}
    for k in VARIANTS:jobs["pred_"+k]=Task("mx_nrfit.py",("pred",k),tuple(task(k,s)for s in SEEDS))
    jobs["summary"]=Task("mx_nrfit.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="fit":fit(sys.argv[2],int(sys.argv[3]),out)
    elif op=="pred":predict(sys.argv[2],out)
    else:close()
