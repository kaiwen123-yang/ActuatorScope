"""Single-packet numerical validation of the fixed first-seed evaluation code."""
from dx_duoscore import *
from dx_duocpu import *

def as_cpu(net,kind):
    w={k:v.detach().cpu().numpy().copy()for k,v in net.state_dict().items()}
    w["switch"]=np.array([kind in USE_DIRECTIONS,kind in APPLY_MECH,kind in USE_ROLL,kind in BLEND_D],int)
    return w

def compare(kind,x,w,s,a,t):
    diff=[]
    for j in range(len(s)):
        p=Predictor(kind,{kind:w});rows=[]
        for k in range(LEN_D):
            rows.append(p.forward({n:b[j,k]for n,b in x.items()}))
        errors=[abs(np.stack(u)-ref[j]).max()for u,ref in zip(zip(*rows),(s,a,t))]
        diff.append(errors)
    assert np.max(diff)<1.e-4,(kind,np.max(diff,0))
    return np.max(diff,0)

def convert(out):
    setup(PSEED[0])
    data,_,_=load_duet("test","features",1)
    x={n:v[:2].reshape(-1,*v.shape[2:])for n,v in data.items()}
    names=[];report=[]
    for kind in READERS:
        if kind in DUO_NETS:
            net=get_duo(kind,PSEED[0])
            w=as_cpu(net,kind)
            with torch.no_grad():
                y,h,q,_=net(tens(x,"cpu"))
            s=y.numpy();a=q.numpy();t=h.numpy()
        elif kind in LINEAR:
            path=verify(DIR/"dxduoscore"/("fit_"+kind))
            w=dict(np.load(path/"linear.npz"));w["scale"]=SIG_R
            s,a=ridge_predict_d({k:v[None]for k,v in x.items()},kind,w)
            s=s[0];a=a[0];t=np.zeros_like(x["aux"][...,24:])
        else:
            w={}
            s,a=fixed_prediction(x,kind)
            t=x["aux"][...,24:]if kind=="local"else np.zeros_like(x["aux"][...,24:])
        diff=compare(kind,x,w,s,a,t)
        report.append(dict(method=kind,state=float(diff[0]),response=float(diff[1]),mechanism=float(diff[2])))
        names.append(kind)
        if w:save(out/(kind+".npz"),**w)
    result(dict(seed=PSEED[0],readers=names,packets=LEN_D*len(s),errors=report))

def plan():
    verify_graph("dxduoscore",True)
    return {"weights":Task("mx_dxduocpu.py",files=COMPACT_D)}
if __name__=="__main__":convert(Path(os.environ["MX_OUT"]))
