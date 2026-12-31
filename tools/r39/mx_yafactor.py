"""Which missed direction is due to the command response, and which to the predicted powertrain response?
The authority of the corresponding no-action history is identical in both independent measurements."""
from mx_yaports import F,N,GROUP,blocks,key,DIR,verify,dep,Task,Path,result,export,os,np,json,sys,token,SCALES,matrix
from wa_fields import actual,unit,length,safe
from wa_metrics import fields,comparison,splits
from mx_flow import TOP
F0=F+("mx_yafactor.py","wa_fields.py","wa_metrics.py","mx_yameter.py","mx_yadirect.py","ya_kin.py",TOP/"experiments/r39/ya_equation.md",
       DIR/"yaports/summary/done.json",DIR/"yadirect/summary/done.json")
COSTS={"force":np.arange(2),"position":np.arange(2,4),"I":np.arange(6,12),"T":np.arange(12,18),
       "Ipeak":np.arange(18,24),"Tpeak":np.arange(24,30),"I1":np.array([6]),"T1":np.array([12])}
def av(x):return x.reshape(len(x),-1).mean(1)
def scope(x,truth,P):
    est=x@P;actual=truth@P
    ang=(unit(x)*unit(truth)).sum(-1)
    mis=(est>1.e-7)!=(actual>1.e-7)
    rel=length(x-truth)/np.maximum(1.e-9,length(x)+length(truth))
    data={}
    for name,z in COSTS.items():
        data[name+"_diff"]=av(rel[...,z])
        data[name+"_sign"]=av(mis[...,z,:])
        data[name+"_step"]=np.sqrt(av((x[...,z,:]-truth[...,z,:])**2))*SCALES[0]*1.e3
        if "peak"not in name:data[name+"_angle"]=av(1.-ang[...,z])
    hazard=lambda q:(q[...,6:,:6]>1.e-7).any(-2)
    data["joint"]=av(hazard(est)!=hazard(actual))
    return data
def read(k,j):
    v=key(k,j)
    with np.load(verify(DIR/"yaports"/v)/"response.npz")as f:
        direct=f["G"];directU=f["W"][...,43:49].reshape(N,2,2,2,48,234).swapaxes(-1,-2).astype(float)
        clipping=f["clips"]
    with np.load(verify(DIR/"wtbasis"/v)/"anchors.npz")as q:
        base=q["G"][:,:,0,None,:,12:];D=q["D"][:,:,0,None];J0=q["du"][:,:,0,None,:,12:]
    T=fields(k,slice(j,j+N));R=T["L"][:,:,12:];B=T["probe"].astype(float)
    A=R@B.swapaxes(-1,-2)
    P=(A*SCALES[0]/np.maximum(abs(A).max(-2,keepdims=True),1.e-12))[:,:,None]
    obs=[actual(k,i,0,True)for i in range(j,j+N)]
    ref=np.stack([q[0]for q in obs])[...,12:]
    J=np.stack([q[1][...,12:,:,43:49]for q in obs]).reshape(N,2,2,48,234).swapaxes(-1,-2).astype(float)
    with np.load(verify(DIR/"yadirect"/key(k,j//12*12))/"observed.npz")as x:
        check=x["gradients"][j%12:j%12+N,:,0,None]
    gap=max(abs(D@J0-base).max(),abs(D@matrix()[:,12:]-check).max())
    assert gap<1.e-6 and J.shape==(N,2,2,234,48)
    observed=direct[:,:,:,0]
    U=directU[:,:,:,0]
    error_command=D@(J-J0);error_plant=observed-D@U
    residue=ref-observed-D@(J-U)
    closure=float(abs(ref-base-error_command-error_plant-residue).max())
    assert closure<1.e-6
    metrics={}
    for option,val in {"estimated":base,"actual_port":base+error_plant,"actual_command":base+error_command,
             "both":base+error_plant+error_command}.items():
        metrics[option]=scope(np.broadcast_to(val,ref.shape),ref,P)
    for k0,model in (("physical_direct",np.broadcast_to(check,ref.shape)),("clamped_direct",D@U),("tenfold",direct[:,:,:,1])):
        metrics[k0]=scope(model,observed,P)
    metrics["unmodified_reference"]=scope(ref,observed,P)
    summary={}
    for key0,z in COSTS.items():
        a,b,c=[v[...,z,:]for v in (error_command,error_plant,residue)]
        for f,signal in (("all",(a+b+c)**2),("command",a*a),("actuator",b*b),("extra",c*c),
                      ("cp",2.*a*b),("cr",2.*a*c),("pr",2.*b*c)):
            summary[key0+"_"+f]=av(signal)*(SCALES[0]*1000.)**2
    return metrics,summary,float(gap),closure,clipping
def run(k,j,out):
    m,s,g,e,z=read(k,j)
    data={n+"."+field:v for n,o in m.items()for field,v in o.items()}
    np.savez(out/"values.npz",**data,**s)
    result(dict(split=k,j=j,n=N,gap=g,closure=e,clipped=z.sum((0,1,2)).tolist()))
def report(out):
    rows=[];pairs=[];power=[];logs=[]
    for t,(r,n)in GROUP.items():
        collection=[]
        for i in range(0,n,N):
            p=dep(key(t,i));collection.append(dict(np.load(p/"values.npz")))
            logs.append(json.loads((p/"result.json").read_text()))
        M={};data={}
        for k in collection[0]:
            value=np.concatenate([v[k]for v in collection])
            if "."in k:
                j,q=k.split(".");M.setdefault(j,{})[q]=value
            else:data[k]=value
        for mode in ("reference","direct"):
            z={k:v for k,v in M.items()if (k in ("estimated","actual_command","actual_port","both"))==(mode=="reference")}
            a,b=comparison(z,splits(t,n),"estimated"if mode=="reference"else"physical_direct",65311)
            rows.extend(dict(split=t,mode=mode,**q)for q in a);pairs.extend(dict(split=t,mode=mode,**q)for q in b)
        for group,ids in splits(t,n).items():
            for f in COSTS:
                parts={q.split("_",1)[1]:v[ids].mean()for q,v in data.items()if q.startswith(f+"_")}
                assert abs(sum(v for k,v in parts.items()if k!="all")-parts["all"])<1.e-8
                power.append(dict(split=t,group=group,n=len(ids),cost=f,**parts))
    for k,d in (("errors",rows),("comparisons",pairs),("power",power)):export(out/(k+".csv"),d)
    result(dict(n=sum(v["n"]for v in logs),gap=max(v["gap"]for v in logs),closure=max(v["closure"]for v in logs)))
def plan():
    q={}
    for k,j in blocks():
        a=key(k,j);f=F0+tuple(DIR/g/t/"done.json"for g,t in (("wtbasis",a),("yaports",a),("wabase",k),
             ("yadirect",key(k,j//12*12))))+tuple(DIR/"wameasure"/token(k,i,0)/"done.json"for i in range(j,j+N))
        q[a]=Task("mx_yafactor.py",(k,j),files=f)
    q["summary"]=Task("mx_yafactor.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:run(sys.argv[1],int(sys.argv[2]),out)
