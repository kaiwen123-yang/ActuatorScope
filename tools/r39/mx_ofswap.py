"""Freeze opposite-root forecasts and matched decisions before comparing execution scores."""
from of_adapt import *
SWAP_SIG=CROSS_FILES+("mx_ofadapt.py",DIR/"ofadapt/summary/done.json")
def run_swap(r,out):
    setup(46600);other=opposite(r)
    cal=range(48,72);a,b,valid=get_inputs(other,cal);y,_=get_truth(other,cal)
    d,p,live=get_inputs(r,range(72))
    arr=dict(valid=live,drive=p["risk"],val_drive=p["pred"][...,1],
             pick_drive=p["picked"][:,POLICIES.index("drive")])
    limits={}
    for k in ADAPT:
        nets=models_a(other,k)
        z=predict_a(a,b,k,nets);q=predict_a(d,p,k,nets)
        cut=[]
        for j,th in enumerate(oldcut()):
            neg=valid[:,None]&(y[...,j]<=DRY)
            budget=int(((b["risk"][:,None,:,j]>th)&neg).sum())
            score=z["risk"][...,j];v=matched(score,neg,budget)
            assert ((score[:,None]>v)&neg).sum()<=budget
            # If the reference alarms on every negative, the matched() sentinel
            # may be negative. Use zero for the strictly positive forecast.
            cut.append(max(0.,v))
        limits[k]=cut
        pressure=np.log1p(q["risk"]/np.maximum(cut,1.e-4))
        severity=np.log1p(np.maximum(q["amount"][...,2],0.)/sizes())
        score=lambda t:.55*t.max(-1)+.45*t.mean(-1)
        cost=score(pressure)+.45*score(severity)-.42*np.log1p(d["gain"]/.002)
        arr[k]=q["risk"];arr["val_"+k]=q["amount"][...,1];arr["pick_"+k]=choose(cost,d["gain"])
    save(out/"swap.npz",**arr)
    result(dict(train=other,evaluate=r,limits=limits))
def compare(out):
    info=[];errors=[];choice=[];stats=[];by_model={}
    for r in CPARENTS:
        p=dep(str(r));limits=json.loads((p/"result.json").read_text())["limits"]
        limits["drive"]=oldcut();z=dict(np.load(p/"swap.npz"))
        valid=z["valid"];mask=valid[:,None,:,None];delta,y=get_truth(r,range(72))
        size=sizes();big=mask&(delta>size)
        for k in ("drive",*ADAPT):
            alert=z[k]>np.array(limits[k]);count=per_parent(alert,delta,valid).reshape(72,3,-1).sum(1)
            s=count.sum(0);a=aggregate(count)
            missed=(big&~alert[:,None])
            info.append(dict(root=r,method=k,n=72,**dict(zip(HEADS,a)),up=int(s[0]),other=int(s[1]),
               miss=int(s[2]),alarm=int(s[3]),big=int(big.sum()),miss_big=int(missed.sum())))
            for j in range(4):
                sl=slice(6*j,6*j+6);m=mask&(abs(delta[...,sl])>size[sl])
                err=abs(z["val_"+k][:,None,:,sl]-delta[...,sl])
                errors.append(dict(root=r,method=k,quantity=HEADS[4+j],n=int(m.sum()),mae=err[m].mean()))
            ix=z["pick_"+k];base=y[:,:,0,:40]
            v=y[np.arange(len(y)),:,ix,:40]
            ok=joint_contact(v,base);gain=(base-v)[...,1]
            allcond=lambda q:q.reshape(72,12).all(1)
            joint=allcond(ok["joint"])
            choice.append(dict(root=r,method=k,n=72,task=int(allcond(ok["task"]).sum()),joint=int(joint.sum()),
                   large=int((joint&allcond(gain>.01)).sum()),over5=int(ok["over5"].reshape(72,12).any(1).sum()),
                   changed=int((ix!=z["pick_drive"]).reshape(72,3).any(1).sum())))
            by_model[r,k]=np.column_stack((count,missed.reshape(72,-1).sum(1),big.reshape(72,-1).sum(1),joint))
        for ref in ("drive","masked","sequence"):
            def measure(k,ix):
                w=by_model[r,k][ix]
                return np.concatenate((aggregate(w[...,:12]),(w[...,-3].sum(-1)/w[...,-2].sum(-1).clip(1))[...,None],w[...,-1].mean(-1)[...,None]),-1)
            rng=np.random.default_rng(46691)
            diff=lambda ix:measure("explicit",ix)-measure(ref,ix)
            change=diff(np.arange(72));q=np.vstack([diff(rng.integers(72,size=(250,72)))for _ in range(80)])
            a,b=np.quantile(q,[.025/60,1.-.025/60],axis=0)
            for j,label0 in enumerate((*HEADS,"big_miss","joint")):
                stats.append(dict(root=r,method="explicit",ref=ref,quantity=label0,delta=change[j],lo=a[j],hi=b[j]))
    for f,rows in (("rates",info),("control",choice),("magnitudes",errors),("contracts",stats)):export(out/(f+".csv"),rows)
    result(dict(groups=CPARENTS,n=144,bootstrap=20000,comparisons=len(stats),rng=46691))
def plan():
    verify_graph("ofadapt",True)
    tasks={str(r):Task("mx_ofswap.py",(r,),files=SWAP_SIG)for r in CPARENTS}
    tasks["summary"]=Task("mx_ofswap.py",("summary",),tuple(tasks),files=SWAP_SIG)
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":compare(out)
    else:run_swap(int(sys.argv[1]),out)
