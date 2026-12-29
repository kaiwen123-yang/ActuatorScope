"""Frozen P1 and P2 forecasts on the seven driver interventions.
The input signature deliberately excludes label files, reference telemetry and family IDs.
"""
import json
from dx_bench import *
from mx_dxfit import name,KINDS,SEEDS,NETFILES,setup,read,tens,load_net,torch,INPUTS

@torch.inference_mode()
def forecast(k,s,out):
    setup(s)
    path=verify(DIR/"dxfit"/name(k,s))
    net=load_net(path,k,"cuda")
    a=tens(read("check","packets",INPUTS))
    preds=[]
    for j in range(0,len(a["q"]),96):
        b={v:t[j:j+96]for v,t in a.items()}
        y,u,m=net(b)
        assert (torch.diff(u,dim=2).abs()<=.025001).all()
        assert (u[:,:,0]-b["u"][:,None,-1]).abs().max()<1.e-6
        assert (u[:,0,0]-b["u"][:,-1]).abs().max()<1.e-6
        assert (y[:,:,0]-y[:,:1,0]).abs().max()<2.e-5
        preds.append(y.cpu().numpy())
    pred=np.concatenate(preds,0)
    same=float(abs(pred[3::7]-pred[6::7]).max())
    assert same<1.e-5 and np.isfinite(pred).all(),same
    target=read("check","labels",("Y",))["Y"]
    a=score(pred,target)
    save(out/"errors.npz",scores=a)
    result(dict(kind=k,seed=int(s),rows=len(pred),branches=8,switch_max=same))

def physics(out):
    allscores=[];twins=[];count=np.zeros((FAM,len(MODES)),dtype=int)
    for i in range(0,SHIFT,4):
        y=part(i,4,"labels",("Y",))["Y"]
        d=verify(DIR/"dxphys"/f"h{i}")
        with np.load(d/"solutions.npz")as f:
            v=f["Y"];j=f["modes"][:,2].reshape(4,-1)
        twins.append(switch_floor(y))
        allscores.append(np.stack([score(v[:,q],y)for q in range(len(BASIC))]))
        for k in range(FAM):count[k]+=np.bincount(j[:,k],minlength=4)
    save(out/"errors.npz",scores=np.concatenate(allscores,1),floor=np.concatenate(twins))
    result(dict(mechanisms=TRAINING,columns=MODES,selected=count.tolist()))

def plan():
    for g in ("dxfit","dxphys","dxdata"):verify_graph(g,True)
    files=BENCH+NETFILES+("mx_dxfit.py","mx_dxphys.py",DIR/"dxfit/summary/done.json",DIR/"dxphys/summary/done.json")
    jobs={"physical":Task("mx_dxmargin.py",("physical",),files=files)}
    for k in KINDS:
        for s in SEEDS:jobs[name(k,s)]=Task("mx_dxmargin.py",(k,s),gpu=2900)
    jobs["summary"]=Task("mx_dxmargin.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1]
    out=Path(os.environ["MX_OUT"])
    if arg=="summary":
        with np.load(dep("physical")/"errors.npz")as f:scores=list(f["scores"]);floor=f["floor"]
        keys=list(BASIC)
        for k in KINDS:
            for s in SEEDS:
                scores.append(np.load(dep(name(k,s))/"errors.npz")["scores"])
                keys.append(f"{k}_{s}")
        save(out/"errors.npz",scores=np.stack(scores),floor=floor)
        result(dict(methods=keys,parents=SHIFT,forecasts=len(scores)*SHIFT*FAM*8,profiles=TRAINING))
    elif arg=="physical":physics(out)
    else:forecast(arg,int(sys.argv[2]),out)
